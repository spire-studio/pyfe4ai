"""
Identity-Based Unbounded Inner-Product Functional Encryption from LWE (toy only)
| Based on Sec. 5 (``Pi_3``, strict) of
| "(Fine-Grained) Unbounded Inner-Product Functional Encryption from LWE"
| By Valerio Cini, Erkan Tairi
| ePrint 2026/062 (preprint of 2026-01-16)

* type:     identity-based encryption, single input, vectors of any length
* setting:  LWE, standard model (no random oracle)

The key centre publishes ``A``, ``B`` (MP12 trapdoors), ``W``, ``Y``, ``v``
and ``A_1 .. A_256``; an identity is hashed to 256 bits ``b`` and ``A_id = G
+ sum_i b_i A_i`` (CT26 takes identities as bit strings). A ciphertext for ``(id, x)``, ``x`` of length ``l``, holds
``c0 = s [A | A_id] + e0`` and for each ``j <= l``: ``c1 = s_j v + floor(q /
K) x_j + e1``, ``c2 = s_j B + e2``, ``c3 = s_j (W + j G) - s G + e3``, ``c4 =
s_j (Y + l G) + e4``. A key for ``(id, y)``, ``y`` of length ``l``, holds
``k_{j,l}``, short with ``[B | W + j G | Y + l G] k_{j,l} = v`` (the same in
every key of length ``l``), and ``t_y = T_{l,id} y`` with ``[A | A_id]
T_{l,id} = D_l``, ``D_l = [G r_{1,l} | ...]``. Decryption needs the same
identity and the same length (strict): ``sum_j y_j (c1_j - <(c2_j, c3_j,
c4_j), k_{j,l}>) - <c0, t_y>`` is ``floor(q / K) <x, y>`` plus noise.

The implementation (parameters in
:mod:`pyfe4ai.primitives.lattice.ib_unbounded_lwe_params`):

* the coins of each key come from SHAKE-256 of a PRF key of the master key;
* explicit constants for the paper's ``O(.)`` and ``lambda^omega(1)``
  (flooding at ``2^-stat_param``), the width condition of ACGU20's Lemma A.4
  and its min-entropy bound for the inner ALS layer, MP12 computational
  trapdoors (so the TrapGen steps of the proof become computational, and its
  leftover-hash steps apply to a structured ``B``; ``m`` meets the bound of
  that lemma), a prime ``q``; signed inputs ``|x_i| <= X``, ``|y_i| <= Y``,
  ``K = 2 l_max X Y + 1``, centred decoding;
* lengths up to ``max_length`` (the paper bounds ``l`` by ``lambda1``).

**No security proof.** The published security argument does not cover this
construction as printed; the authors were notified on 2026-12-21. No other proof
is known. No attack on this implementation is
known beyond the generic one on the identity hash (two identity strings with the
same 256 bits share ``A_id``, ``2^128`` work). Read *Identity-based unbounded
IPFE from LWE* in ``docs/security.rst``.

**Toy only.** With flooding at ``2^-128`` the LWE problem of the proof needs
a dimension beyond the estimator table (``n > 6144``), where the public key's
trapdoor blocks have more than 1 TB and a ciphertext more than 300 MB per
coordinate
(:func:`~pyfe4ai.primitives.lattice.ib_unbounded_lwe_params.ib_unbounded_lwe_standard_point`), so the ``standard`` profile refuses the
scheme and it has no ML adapter.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
from fractions import Fraction

import numpy as np

from pyfe4ai._validation import int_vector
from pyfe4ai.core.base import IPFEAbsCrypto, IPFEAbsKeyGenerator, ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.ib_unbounded_lwe import (
    IBULWECiphertext,
    IBULWEEncryptionKey,
    IBULWEFunctionalKey,
    IBULWEParameters,
    IBULWERecord,
)
from pyfe4ai.core.versions import SIFE_IB_UNBOUNDED_LWE_RECORD, record_matches
from pyfe4ai.primitives.lattice.ib_unbounded_lwe_params import derive_ib_unbounded_lwe_parameters
from pyfe4ai.primitives.lattice.lwe_matrix import SeededMatrix
from pyfe4ai.primitives.lattice.lwe_utils import decode_scaled
from pyfe4ai.primitives.lattice.trapdoor import MP12Trapdoor, pack_block, unpack_block
from pyfe4ai.primitives.sampling import XofRandom, discrete_gaussian_facct, rand_uniform_vector
from pyfe4ai.schemes.sife.ib_lwe import identity_bytes

logger = logging.getLogger(__name__)

SCHEME_ID = "sife/ib_unbounded_lwe"
#: Bits of an identity (``A_id = G + sum_i b_i A_i``; CT26 takes identities in ``{0,1}^lambda``): 256, so that
#: two identity strings with the same ``A_id`` take ``2^128`` work to find.
ID_BITS = 256
#: Domains of the derived values.
DOMAIN_PUB = b"pyfe4ai/sife/ib_unbounded_lwe/pub/v1|"
DOMAIN_ID = b"pyfe4ai/sife/ib_unbounded_lwe/id/v1|"
DOMAIN_K = b"pyfe4ai/sife/ib_unbounded_lwe/k/v1|"
DOMAIN_T = b"pyfe4ai/sife/ib_unbounded_lwe/T/v1|"
DOMAIN_PP = b"pyfe4ai/sife/ib_unbounded_lwe/pp/v1|"
#: Entries a key generator keeps of ``k_{j,l}`` and of ``T_{l,id}``.
MAX_CACHED = 64
_NOT_FOR_FL = (
    "sife/ib_unbounded_lwe is toy only and has no ndarray helpers: with flooding at 2^-128 a ciphertext has more "
    "than 300 MB per coordinate and the public key more than 1 TB; use the identity directory of pyfe4ai.ac for "
    "federated learning"
)


def _fraction_str(value: Fraction) -> str:
    return "{}/{}".format(value.numerator, value.denominator)


def _parse_fraction(text) -> Fraction:
    try:
        num, den = str(text).split("/")
        return Fraction(int(num), int(den))
    except (ValueError, ZeroDivisionError) as exc:
        raise FEValidationError("a width is written num/den, got {!r}".format(text)) from exc


def _row(part, j: int, name: str):
    if not isinstance(part, list) or j >= len(part):
        raise FEValidationError("{} is a list of rows, one per coordinate".format(name))
    return part[j]


_DECIMAL = re.compile(r"-?(0|[1-9][0-9]*)")


def _int_list(values, length: int, name: str, modulus: int | None = None) -> list:
    """*values* as ints: a list of exactly *length* ints or canonical ASCII
    decimal strings (no sign but ``-``, no leading zeros, spaces or
    underscores; in ``[0, modulus)`` when given), else ``FEValidationError``,
    so that a value has one spelling."""
    if not isinstance(values, list) or len(values) != length:
        raise FEValidationError("{} is a list of {} values".format(name, length))
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, str)):
            raise FEValidationError("{} holds ints or decimal strings".format(name))
        if isinstance(v, str) and (not v.isascii() or _DECIMAL.fullmatch(v) is None or v == "-0"):
            raise FEValidationError("{} holds canonical decimal strings".format(name))
        try:
            iv = int(v)
        except ValueError as exc:                   # beyond the interpreter's limit on int digits
            raise FEValidationError("{} holds a value too long to read".format(name)) from exc
        if modulus is not None and not 0 <= iv < modulus:
            raise FEValidationError("{} holds values mod q".format(name))
        out.append(iv)
    return out


def sub_seed(pub_seed: str, label: bytes) -> str:
    """The hex seed of one public matrix: SHAKE-256 of the public seed and *label*."""
    return hashlib.shake_256(DOMAIN_PUB + bytes.fromhex(pub_seed) + label).hexdigest(32)


def identity_bits(identity, pub_seed: str) -> list:
    """The :data:`ID_BITS` bits of *identity* (least significant first; all
    zero is refused where they are used, :meth:`PublicMatrices.a_id`):
    SHAKE-256 of the public seed and the identity's UTF-8 bytes (with
    :func:`~pyfe4ai.schemes.sife.ib_lwe.identity_bytes`' rules)."""
    data = identity_bytes(identity)
    digest = hashlib.shake_256(DOMAIN_ID + bytes.fromhex(pub_seed) + len(data).to_bytes(4, "big") + data
                               ).digest(ID_BITS // 8)
    value = int.from_bytes(digest, "little")
    return [(value >> i) & 1 for i in range(ID_BITS)]


def pp_digest(pp: dict) -> str:
    """Hex SHA-256 of the public parameters: every field but ``pp_digest``,
    as canonical JSON (sorted keys, no spaces, ASCII)."""
    body = {k: v for k, v in pp.items() if k != "pp_digest"}
    try:
        data = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FEValidationError("public parameters that are not JSON: {}".format(exc)) from exc
    return hashlib.sha256(DOMAIN_PP + data.encode("ascii")).hexdigest()


class PublicMatrices:
    """The public matrices of one parameter set, as ``numpy`` object arrays of
    Python ints mod ``q``: ``A = [I | Ahat_A | A_block | E_A]``, ``B``
    likewise, ``W``, ``Y``, ``v``, ``A_1 .. A_128`` and the padded gadget
    ``G`` (``n x m``, in the columns of the trapdoor's gadget block)."""

    def __init__(self, q: int, n: int, m: int, pub_seed: str, a_block: list, b_block: list) -> None:
        self.q, self.n, self.m = q, n, m
        self.k = k = q.bit_length()
        self.core = core = 2 * n + n * k
        self.pad = pad = m - core
        if pad < 0:
            raise FEValidationError("m = {} is below the trapdoor's 2n + nk = {}".format(m, core))
        self.pub_seed = pub_seed
        self.a_hat = self._seeded(b"A_hat", n, n)
        self.b_hat = self._seeded(b"B_hat", n, n)
        self.A = self._full(self.a_hat, a_block, self._seeded(b"A_pad", n, pad))
        self.B = self._full(self.b_hat, b_block, self._seeded(b"B_pad", n, pad))
        self.W = self._seeded(b"W", n, m)
        self.Y = self._seeded(b"Y", n, m)
        self.v = self._seeded(b"v", n, 1)[:, 0]
        self.A_i = [self._seeded(b"A_i" + i.to_bytes(2, "big"), n, m) for i in range(ID_BITS)]
        self.G = np.zeros((n, m), dtype=object)
        for i in range(n):
            for t in range(k):
                self.G[i, 2 * n + i * k + t] = 1 << t

    def _seeded(self, label: bytes, rows: int, cols: int):
        if cols == 0:
            return np.zeros((rows, 0), dtype=object)
        seed = sub_seed(self.pub_seed, label)
        return np.array([[int(v) for v in row] for row in SeededMatrix(seed, rows, cols, self.q).entries()],
                        dtype=object)

    def _full(self, hat, block, pad):
        n = self.n
        ident = np.zeros((n, n), dtype=object)
        for i in range(n):
            ident[i, i] = 1
        return np.concatenate([ident, hat, np.array(block, dtype=object).reshape(n, n * self.k), pad], axis=1)

    def a_id(self, bits: list):
        """``A_id = G + sum_i b_i A_i mod q``.

        Raises:
            FEValidationError: For bits that are all zero, which a hashed
                identity has with probability ``2^-256``.
        """
        if len(bits) != ID_BITS or not any(bits):
            raise FEValidationError("an identity whose {} hashed bits are all zero is refused".format(ID_BITS))
        acc = self.G.copy()
        for b, mat in zip(bits, self.A_i):
            if b:
                acc = acc + mat
        return acc % self.q

    def gadget_times(self, r) -> list:
        """``G r mod q`` for ``r`` of length ``m``."""
        n, k = self.n, self.k
        return [sum(int(r[2 * n + i * k + t]) << t for t in range(k)) % self.q for i in range(n)]


class SIFEIBUnboundedLWEKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key centre of the lattice identity-based unbounded IPFE (toy only).

    Config: ``lwe_n``, ``max_length``, ``bound_x``, ``bound_y``,
    ``lwe_sigma``, ``stat_param`` (see
    :class:`~pyfe4ai.core.config.SIFEIBUnboundedLWEConfig`).
    """

    _scheme_type = CryptoCONST.TYPE_SIFE_IB_UNBOUNDED_LWE

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.lwe_n = int(config.get("lwe_n", 16))
        self.max_length = int(config.get("max_length", 8))
        self.bound_x = int(config.get("bound_x", 8))
        self.bound_y = int(config.get("bound_y", 8))
        self.lwe_sigma = int(config.get("lwe_sigma", 4))
        self.stat_param = int(config.get("stat_param", 16))
        if (self.lwe_n < 4 or self.max_length < 1 or self.bound_x < 0 or self.bound_y < 0 or self.lwe_sigma < 1
                or self.stat_param < 8):
            raise FEValidationError("sife/ib_unbounded_lwe needs lwe_n >= 4, max_length >= 1, bounds >= 0, "
                                    "lwe_sigma >= 1 and stat_param >= 8")
        self.trap_a = None
        self.trap_b = None
        self.pub = None
        self._pp = None
        self._prf_key = None
        self._k_cache: dict = {}
        self._t_cache: dict = {}
        self._load_parameters()

    # -- parameter record ---------------------------------------------------------------

    def _derive(self):
        return derive_ib_unbounded_lwe_parameters(self.lwe_n, self.max_length, self.bound_x, self.bound_y,
                                                  self.lwe_sigma, self.stat_param, self.sec_param)

    def _record_fields(self, p) -> dict:
        return {"q": str(p.q), "m": p.m, "tau1": _fraction_str(p.tau1), "tau2": _fraction_str(p.tau2),
                "chi1": str(p.chi1), "chi2": str(p.chi2)}

    def _param_verification(self, param: dict) -> bool:
        if not record_matches(param, {
            "construction": SIFE_IB_UNBOUNDED_LWE_RECORD, "sec_param": self.sec_param,
            "stat_param": self.stat_param, "lwe_n": self.lwe_n, "max_length": self.max_length,
            "bound_x": str(self.bound_x), "bound_y": str(self.bound_y), "lwe_sigma": self.lwe_sigma,
        }):
            return False
        if not record_matches(param, self._record_fields(self._derive())):
            return False
        seed = IBULWERecord(param).get("pub_seed")
        return isinstance(seed, str) and len(seed) == 64 and len(bytes.fromhex(seed)) == 32

    def _apply_parameters(self, param: dict) -> None:
        self.params = self._derive()
        self.pub_seed = IBULWERecord(param).pub_seed

    def _generate_and_save(self, param_file: str) -> None:
        self.params = self._derive()
        self.pub_seed = secrets.token_hex(32)
        p = self.params
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(param_file),
                                         delete=False) as f:
            json.dump(IBULWERecord.new(
                construction=SIFE_IB_UNBOUNDED_LWE_RECORD, sec_param=self.sec_param, stat_param=self.stat_param,
                lwe_n=self.lwe_n, max_length=self.max_length, bound_x=str(self.bound_x), bound_y=str(self.bound_y),
                lwe_sigma=self.lwe_sigma, pub_seed=self.pub_seed, **self._record_fields(p),
            ).to_dict(), f)
            temp_name = f.name
        os.replace(temp_name, param_file)

    # -- keys -----------------------------------------------------------------------------

    def setup(self) -> None:
        """Generate the master keys: the trapdoors of ``A`` and ``B`` (from
        fresh secret seeds) and the PRF key of the key generation."""
        self._setup_from(secrets.token_bytes(32), secrets.token_bytes(32), secrets.token_bytes(32))
        logger.info("SIFE IB-unbounded-LWE setup successfully")

    def _setup_from(self, r_seed_a: bytes, r_seed_b: bytes, prf_key: bytes) -> None:
        """:meth:`setup` with given secret seeds (known-answer tests)."""
        p = self.params
        self.trap_a = MP12Trapdoor(p.q, p.lwe_n, sub_seed(self.pub_seed, b"A_hat"), r_seed_a, p.sigma_p_a)
        self.trap_b = MP12Trapdoor(p.q, p.lwe_n, sub_seed(self.pub_seed, b"B_hat"), r_seed_b, p.sigma_p_b)
        if self.trap_a.m != p.m - p.m_pad:
            raise FESchemeError("trapdoor dimension {} differs from m - pad = {}".format(self.trap_a.m,
                                                                                         p.m - p.m_pad))
        self.pub = PublicMatrices(p.q, p.lwe_n, p.m, self.pub_seed, self.trap_a.B, self.trap_b.B)
        self._prf_key = bytes(prf_key)
        self._k_cache = {}
        self._t_cache = {}
        self._pp = None
        self._pp = self.get_public_parameters()

    def _check_setup(self) -> None:
        if self.trap_a is None:
            raise FEKeyError("call setup() first")

    def get_public_parameters(self) -> dict:
        """Everything an encryptor needs: the parameters, the public seed and
        the two trapdoor blocks."""
        self._check_setup()
        if self._pp is not None:
            return dict(self._pp)
        p = self.params
        pp = IBULWEParameters.new(
            scheme=SCHEME_ID, construction=SIFE_IB_UNBOUNDED_LWE_RECORD, security_profile=self.security_profile,
            sec_param=self.sec_param, stat_param=self.stat_param, lwe_n=p.lwe_n, max_length=p.max_length,
            bound_x=str(p.bound_x), bound_y=str(p.bound_y), lwe_sigma=p.lwe_sigma, q=str(p.q), m=p.m,
            tau1=_fraction_str(p.tau1), tau2=_fraction_str(p.tau2), chi1=str(p.chi1), chi2=str(p.chi2),
            pub_seed=self.pub_seed, A_block=pack_block(self.trap_a.B, p.q).hex(),
            B_block=pack_block(self.trap_b.B, p.q).hex(), pp_digest="",
        ).to_dict()
        pp["pp_digest"] = pp_digest(pp)
        return pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict:
        """The encryption key: nothing secret, the digest of the public
        parameters."""
        self._check_setup()
        return IBULWEEncryptionKey.new(pp_digest=self._pp["pp_digest"]).to_dict()

    @staticmethod
    def _remember(cache: dict, key, value) -> None:
        if len(cache) >= MAX_CACHED:
            cache.pop(next(iter(cache), None), None)
        cache[key] = value

    def _k_jl(self, j: int, length: int) -> list:
        """``k_{j,l} = (z, r, p)`` (``3 m`` ints): SampleLeft (CT26 Lemma 4)
        for ``[B | W + j G | Y + l G]`` and ``v`` at width ``tau1``, with bits
        from SHAKE-256 of the PRF key, ``j`` and ``l``: first the padding
        columns of ``B``, ``r`` and ``p`` (FACCT), then the preimage under
        ``B``'s trapdoor block."""
        self._check_setup()
        cached = self._k_cache.get((j, length))
        if cached is not None:
            return cached
        p, pub = self.params, self.pub
        rng = XofRandom(hashlib.shake_256(DOMAIN_K + self._prf_key + j.to_bytes(4, "big")
                                          + length.to_bytes(4, "big")).digest(32))
        ext = np.array([int(v) for v in discrete_gaussian_facct(p.tau1, p.m_pad + 2 * p.m, rng)], dtype=object)
        z_pad, r, pv = ext[:p.m_pad], ext[p.m_pad:p.m_pad + p.m], ext[p.m_pad + p.m:]
        core = pub.core
        target = (pub.v - pub.B[:, core:].dot(z_pad) - (pub.W + j * pub.G).dot(r)
                  - (pub.Y + length * pub.G).dot(pv)) % p.q
        z_core = self.trap_b.preimage([int(t) for t in target], rng)
        out = [int(v) for v in z_core] + [int(v) for v in z_pad] + [int(v) for v in r] + [int(v) for v in pv]
        self._remember(self._k_cache, (j, length), out)
        return out

    def _t_columns(self, identity: str, length: int) -> list:
        """``T_{l,id}``: ``l`` columns of ``2 m`` ints, column ``j`` by
        SampleLeft for ``[A | A_id]`` and ``d_{j,l} = G r_{j,l}`` at width
        ``tau2`` with bits from SHAKE-256 of the PRF key, the identity, ``l``
        and ``j``."""
        self._check_setup()
        cached = self._t_cache.get((identity, length))
        if cached is not None:
            return cached
        p, pub = self.params, self.pub
        a_id = pub.a_id(identity_bits(identity, self.pub_seed))
        cols = []
        for j in range(1, length + 1):
            rng = XofRandom(self._t_seed(identity, length, j))
            ext = np.array([int(v) for v in discrete_gaussian_facct(p.tau2, p.m_pad + p.m, rng)], dtype=object)
            pad, bottom = ext[:p.m_pad], ext[p.m_pad:]
            k = self._k_jl(j, length)
            d = pub.gadget_times(k[p.m:2 * p.m])
            target = (np.array(d, dtype=object) - pub.A[:, pub.core:].dot(pad) - a_id.dot(bottom)) % p.q
            top = self.trap_a.preimage([int(t) for t in target], rng)
            cols.append([int(v) for v in top] + [int(v) for v in pad] + [int(v) for v in bottom])
        self._remember(self._t_cache, (identity, length), cols)
        return cols

    def _t_seed(self, identity: str, length: int, j: int) -> bytes:
        """The seed of column ``j`` of ``T_{l,id}``: SHAKE-256 of the PRF key,
        the identity, ``l`` and ``j``."""
        data = identity.encode("utf-8")
        return hashlib.shake_256(DOMAIN_T + self._prf_key + len(data).to_bytes(4, "big") + data
                                 + length.to_bytes(4, "big") + j.to_bytes(4, "big")).digest(32)

    def get_decryption_keys(self, sid: str, **kwargs) -> dict:
        """The functional key for ``credentials = {"identity": id,
        "fusion_weight": y}``, ``y`` of any length from 1 to ``max_length``.

        Raises:
            FEKeyError: Without credentials or before :meth:`setup`.
            FEValidationError: For an identity the key centre may not add
                (:func:`~pyfe4ai.ac.identity_directory.check_identity`), or
                weights longer than ``max_length`` or beyond ``bound_y``.
        """
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials (identity, fusion_weight) for an sife/ib_unbounded_lwe key")
        self._check_setup()
        from pyfe4ai.ac.identity_directory import check_identity  # the key centre's rule (a cycle at import)

        identity = check_identity(credentials.get("identity"))
        p = self.params
        y = int_vector(credentials.get("fusion_weight"), "fusion weight", bound=p.bound_y)
        if not 1 <= len(y) <= p.max_length:
            raise FEValidationError("the weights have length {}; allowed 1 to {}".format(len(y), p.max_length))
        ks = [self._k_jl(j, len(y)) for j in range(1, len(y) + 1)]
        cols = self._t_columns(identity, len(y))
        t_y = [sum(yj * col[i] for yj, col in zip(y, cols)) for i in range(2 * p.m)]
        return IBULWEFunctionalKey.new(identity=identity, y=y, k=[[str(v) for v in kj] for kj in ks],
                                       t_y=[str(v) for v in t_y], pp_digest=self._pp["pp_digest"]).to_dict()


class SIFEIBUnboundedLWE(IPFEAbsCrypto):
    """Encryption and decryption of the lattice identity-based unbounded IPFE
    (toy only).

    Config: ``keys = {"pp": public parameters}`` (plus ``"sk"``, the
    encryption key, optional). Ciphertexts record their identity; decryption
    refuses a key of another identity or of another length.
    """

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        if not self._has_public_parameters():
            raise FEKeyError("no public parameters provided")
        raw = self.keys["pp"]
        if not isinstance(raw, dict):
            raise FEValidationError("the public parameters are a dict")
        pp = IBULWEParameters(raw)
        if pp.get("scheme") != SCHEME_ID or pp.get("construction") != SIFE_IB_UNBOUNDED_LWE_RECORD:
            raise FEKeyError("these are not sife/ib_unbounded_lwe public parameters")
        if pp_digest(raw) != pp.get("pp_digest"):
            raise FEValidationError("the public parameters' pp_digest does not match their fields")
        self.pp = pp
        try:
            self._load(pp)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise FEValidationError("malformed public parameters: {!r}".format(exc)) from exc
        self.delta = self.q // self.params.K
        self._check_private_key()
        if self._has_private_keys() and IBULWEEncryptionKey(self.keys["sk"]).get("pp_digest") != pp.pp_digest:
            raise FEKeyError("the encryption key is for other public parameters")

    def _load(self, pp) -> None:
        """Parse and check the public parameters (``ValueError``, ``KeyError``
        and the like become ``FEValidationError`` in ``__init__``)."""
        self.q, self.n, self.m = int(pp.q), int(pp.lwe_n), int(pp.m)
        self.max_length = int(pp.max_length)
        self.bound_x, self.bound_y = int(pp.bound_x), int(pp.bound_y)
        lwe_sigma, stat_param, sec_param = int(pp.lwe_sigma), int(pp.stat_param), int(pp.sec_param)
        if (self.n < 4 or self.max_length < 1 or self.bound_x < 0 or self.bound_y < 0 or lwe_sigma < 1
                or stat_param < 8):
            raise FEValidationError("public parameters outside lwe_n >= 4, max_length >= 1, bounds >= 0, "
                                    "lwe_sigma >= 1, stat_param >= 8")
        seed = pp.pub_seed
        if not isinstance(seed, str) or len(seed) != 64:
            raise FEValidationError("pub_seed is 64 hex characters")
        bytes.fromhex(seed)
        derived = derive_ib_unbounded_lwe_parameters(self.n, self.max_length, self.bound_x, self.bound_y,
                                                     lwe_sigma, stat_param, sec_param)
        if ((derived.q, derived.m, _fraction_str(derived.tau1), _fraction_str(derived.tau2), str(derived.chi1),
             str(derived.chi2)) != (self.q, self.m, pp.tau1, pp.tau2, pp.chi1, pp.chi2)):
            raise FEValidationError("the public parameters' q, m or widths are not those derived from lwe_n, "
                                    "max_length, the bounds, lwe_sigma, stat_param and sec_param")
        self.params = derived
        k = self.q.bit_length()
        try:
            a_block = unpack_block(bytes.fromhex(pp.A_block), self.n, self.n * k, self.q)
            b_block = unpack_block(bytes.fromhex(pp.B_block), self.n, self.n * k, self.q)
        except ValueError as exc:
            raise FEValidationError("malformed trapdoor block: {}".format(exc)) from exc
        self.pub = PublicMatrices(self.q, self.n, self.m, seed, a_block, b_block)

    def _check_digest(self, record, what: str) -> None:
        if record.get("pp_digest") != self.pp.pp_digest:
            raise FESchemeError("the {} is for other public parameters".format(what))

    def encrypt(self, lst_pt: list, identity: str | None = None) -> dict:
        """Encrypt ``x`` (1 to ``max_length`` ints, ``|x_i| <= bound_x``) for *identity*.

        Raises:
            FEValidationError: For a missing or malformed identity or plaintext.
        """
        if identity is None:
            raise FEValidationError("sife/ib_unbounded_lwe encrypts for an identity: encrypt(x, identity=...)")
        x = int_vector(lst_pt, "plaintext", bound=self.bound_x)
        if not 1 <= len(x) <= self.max_length:
            raise FEValidationError("the plaintext has length {}; allowed 1 to {}".format(len(x), self.max_length))
        q, n, m, length, pub, p = self.q, self.n, self.m, len(x), self.pub, self.params

        def gauss(width, count):
            return np.array([int(v) for v in discrete_gaussian_facct(width, count)], dtype=object)

        def uniform():
            return np.array([int(v) for v in rand_uniform_vector(n, q)], dtype=object)

        s = uniform()
        a_id = pub.a_id(identity_bits(identity, self.pp.pub_seed))
        c0 = (np.concatenate([s.dot(pub.A), s.dot(a_id)]) + gauss(p.chi2, 2 * m)) % q
        sg = s.dot(pub.G)
        c1, c2, c3, c4 = [], [], [], []
        for j, xj in enumerate(x, start=1):
            sj = uniform()
            c1.append((int(sj.dot(pub.v)) + self.delta * xj + int(gauss(p.chi2, 1)[0])) % q)
            c2.append((sj.dot(pub.B) + gauss(p.lwe_sigma, m)) % q)
            c3.append((sj.dot(pub.W + j * pub.G) - sg + gauss(p.chi1, m)) % q)
            c4.append((sj.dot(pub.Y + length * pub.G) + gauss(p.chi1, m)) % q)

        def strs(vec):
            return [str(int(v)) for v in vec]

        return IBULWECiphertext.new(identity=identity, c0=strs(c0), c1=[str(v) for v in c1],
                                    c2=[strs(v) for v in c2], c3=[strs(v) for v in c3], c4=[strs(v) for v in c4],
                                    pp_digest=self.pp.pp_digest).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list):
        """Decrypt ``<x, y>`` with a key of the ciphertext's identity and length.

        Returns:
            The inner product, or ``None`` if it decodes beyond ``l X Y``
            (no integrity is claimed: a ciphertext changed in transit can
            decode to a wrong value, and at ``l = max_length`` every residue
            decodes to some value).

        Raises:
            FEKeyError: Without a key.
            FESchemeError: For a key or ciphertext of other public parameters,
                weights other than the key's, a key of another identity or of
                another length than the ciphertext (strict).
            FEValidationError: For malformed inputs.
        """
        if not dk:
            raise FEKeyError("no decryption key provided")
        if not isinstance(dk, dict) or not isinstance(dct_ct, dict):
            raise FEValidationError("the decryption key and the ciphertext are dicts")
        key = IBULWEFunctionalKey(dk)
        ct = IBULWECiphertext(dct_ct)
        self._check_digest(key, "decryption key")
        self._check_digest(ct, "ciphertext")
        y = int_vector(fusion_weight, "fusion weight", bound=self.bound_y)
        try:
            if y != key.y:
                raise FESchemeError("fusion weights differ from those of the decryption key")
            if ct.identity != key.identity:
                raise FESchemeError("the ciphertext is for another identity than the key")
            length, m, q = len(y), self.m, self.q
            c1_raw = ct.c1
            if not isinstance(c1_raw, list):
                raise FEValidationError("c1 is a list")
            if len(c1_raw) != length:
                raise FESchemeError("the ciphertext has length {}, the key {} (keys decrypt only their length)"
                                    .format(len(c1_raw), length))
            c1 = _int_list(c1_raw, length, "c1", q)
            rows = [[np.array(_int_list(_row(part, j, "c" + name), m, "c" + name, q), dtype=object)
                     for part, name in ((ct.c2, "2"), (ct.c3, "3"), (ct.c4, "4"))] for j in range(length)]
            for part, name in ((ct.c2, "c2"), (ct.c3, "c3"), (ct.c4, "c4")):
                if len(part) != length:
                    raise FEValidationError("{} has {} rows, expected {}".format(name, len(part), length))
            c0 = np.array(_int_list(ct.c0, 2 * m, "c0", q), dtype=object)
            if not isinstance(key.k, list) or len(key.k) != length:
                raise FEValidationError("the key holds {} k_j, expected {}".format(
                    len(key.k) if isinstance(key.k, list) else "no list of", length))
            ks = [np.array(_int_list(kj, 3 * m, "k_j"), dtype=object) for kj in key.k]
            t_y = np.array(_int_list(key.t_y, 2 * m, "t_y"), dtype=object)
        except KeyError as exc:
            raise FEValidationError("ciphertext or key without the field {}".format(exc)) from exc
        acc = 0
        for yj, c1j, (c2j, c3j, c4j), kj in zip(y, c1, rows, ks):
            acc += yj * (c1j - int(c2j.dot(kj[:m])) - int(c3j.dot(kj[m:2 * m])) - int(c4j.dot(kj[2 * m:])))
        mu = (acc - int(c0.dot(t_y))) % q
        return decode_scaled(mu, self.delta, q, length * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)
