"""
Key-Policy Attribute-Based Inner-Product Functional Encryption from LWE (toy only)
| Based on Sec. 4 of
| "Attribute-Based Access Control for Inner Product Functional Encryption from LWE"
| By Tapas Pal, Ratna Dutta
| LATINCRYPT 2021; followed here: ePrint 2021/178 (version of 2021-02-21)
| with the evaluation algorithms of BGG+14 (EUROCRYPT 2014) Sec. 4

* type:     public-key encryption of a vector under a set of attribute labels of
  a fixed universe; a functional key for a policy (a monotone formula of
  :mod:`pyfe4ai.policy`) and weights ``y`` opens ``<x, y>`` when the labels
  satisfy the policy
* setting:  LWE, standard model

The key centre publishes ``A = [I | Ahat | G - Abar R | E]`` (MP12 trapdoor
``R``, uniform padding ``E``), one uniform ``B_i`` (``n x m``) per label of the
universe and a uniform ``D`` (``n x eta``). A policy ``P`` is compiled to a
boolean circuit over the label bits
(:func:`~pyfe4ai.primitives.lattice.bgg_eval.formula_circuit`) and ``f = not P``, so ``f(a) = 0`` exactly when the
labels satisfy ``P``; ``B_f = Evalpk(f, B_1 .. B_l)``.

* KeyGen(P, y): ``R_f`` (``2 m x eta``, columns ``D_rho`` over ``[A | B_f] r =
  d_j``: first the padding and ``B_f`` parts by FACCT, then the preimage under
  the trapdoor); the key is ``sk = R_f y``.
* Enc(x, labels): ``a`` the label bits, ``s`` uniform, ``e1 <- D_chi^m``,
  fresh ``S_i in {+-1}^{m x m}``: ``c0 = A^T s + e1``, ``c_i = (a_i G +
  B_i)^T s + S_i^T e1``, ``ct2 = D^T s + e2 + e3 + floor(q / K) x`` with ``e2
  <- D_chi``, ``e3 <- D_tau``.
* Dec: ``c_f = Evalct(f, a, B, c)``; ``y^T ct2 - sk^T (c0 | c_f)`` is
  ``floor(q / K) <x, y>`` plus noise.

The implementation (parameters in :mod:`pyfe4ai.primitives.lattice.kp_ab_lwe_params`):

* the coins of column ``j`` of ``R_f`` come from SHAKE-256 of the PRF key,
  the digest of ``B_f`` and ``j``;
* the noise widths, ``tau`` of ``e3`` among them, are those of the parameter
  module;
* ``B_i = A S_i - a*_i G`` as in BGG+14, MP12 computational trapdoors with the
  leftover-hash steps on uniform padding columns, explicit constants for the
  asymptotic parameter list, the width condition of ACGU20's Lemma A.4 and
  its min-entropy bound for the final ALS argument; a prime ``q``;
  signed inputs, ``K = 2 eta X Y + 1``, centred decoding;
* policies are the library's monotone formulas, compiled to ``and`` / ``or``
  gates of fan-in 2 (the paper allows any circuit of depth ``d``); a policy
  whose circuit has multiplicative depth above ``max_depth`` is refused.

**Security.** The published security argument (PD21 Thm. 6) does not cover
this construction as printed; the authors were notified on 2026-12-21. The
project's own argument (checked, not externally
reviewed) gives co-selective security for **one** policy that accepts the
challenge attributes, named with them before the public parameters, and any
number of keys for that policy (vectors orthogonal to ``x0 - x1``), plus any
keys of policies that reject the challenge attributes. A "policy" is one
compiled circuit, one ``B_f``: logically equivalent spellings such as
``and(a, b)`` and ``and(b, a)`` are different policies. **Keys of two or more
policies that accept the same labels are outside the proof** and are not
safe to issue: issue keys of at most one policy that accepts each set of
labels you encrypt under.
Ciphertexts are malleable and carry their labels in the clear.

**Toy only.** With flooding at ``2^-128`` the LWE problem of the proof needs
``n`` of 5952 to 6144, the end of the estimator table, at depth 0 with small
bounds, and a dimension beyond the table (``n > 6144``) with larger bounds and
from depth 1; the trapdoor block of the public
key would hold more than 200 GB and a ciphertext more than 60 MB per label of
the universe
(:func:`~pyfe4ai.primitives.lattice.kp_ab_lwe_params.kp_ab_lwe_standard_point`), so the ``standard`` profile refuses the scheme and
it has no ML adapter. At toy sizes the computational trapdoor itself is not
secure (:mod:`pyfe4ai.primitives.lattice.trapdoor`).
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
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.kp_ab_lwe import (
    KPABLWECiphertext,
    KPABLWEEncryptionKey,
    KPABLWEFunctionalKey,
    KPABLWEParameters,
    KPABLWERecord,
)
from pyfe4ai.core.versions import SIFE_KP_AB_LWE_RECORD, record_matches
from pyfe4ai.policy.attributes import Universe, clip
from pyfe4ai.policy.encoding import canonical_encoding, from_canonical
from pyfe4ai.primitives.lattice.bgg_eval import GadgetLayout, eval_ct, eval_pk, formula_circuit
from pyfe4ai.primitives.lattice.kp_ab_lwe_params import derive_kp_ab_lwe_parameters
from pyfe4ai.primitives.lattice.lwe_matrix import SeededMatrix
from pyfe4ai.primitives.lattice.lwe_utils import decode_scaled
from pyfe4ai.primitives.lattice.trapdoor import MP12Trapdoor, pack_block, unpack_block
from pyfe4ai.primitives.sampling import XofRandom, discrete_gaussian_facct, rand_uniform_vector
from pyfe4ai.schemes.common.kp_ab import check_policy_length, policy_length_limit, read_policy

logger = logging.getLogger(__name__)

SCHEME_ID = "sife/kp_ab_lwe"
#: The most labels a universe may have (a ciphertext has ``m`` values per label).
MAX_ATTRIBUTES = 64
#: The largest ``max_depth`` (the modulus grows by about ``log2(4 n k m)`` bits per level).
MAX_DEPTH = 8
#: The largest ``lwe_sigma`` (``S_i^T e1`` is computed in ``int64``: ``m |e1| < 2^62``).
MAX_LWE_SIGMA = 1 << 32
#: The most characters of a policy's canonical encoding (as for ``sife/kp_ab_pairing`` with 64 rows).
MAX_POLICY_CHARS = policy_length_limit(64)
#: Domains of the derived values.
DOMAIN_PUB = b"pyfe4ai/sife/kp_ab_lwe/pub/v1|"
DOMAIN_R = b"pyfe4ai/sife/kp_ab_lwe/R/v1|"
DOMAIN_BF = b"pyfe4ai/sife/kp_ab_lwe/Bf/v1|"
DOMAIN_PP = b"pyfe4ai/sife/kp_ab_lwe/pp/v1|"
#: Policies whose ``B_f`` and ``R_f`` an object keeps.
MAX_CACHED = 32
_NOT_FOR_FL = (
    "sife/kp_ab_lwe is toy only and has no ndarray helpers: with flooding at 2^-128 a ciphertext has more than "
    "60 MB per attribute label and the public key more than 200 GB; use sife/kp_ab_pairing for attribute-based "
    "access control in federated learning"
)


def _fraction_str(value: Fraction) -> str:
    return "{}/{}".format(value.numerator, value.denominator)


_DECIMAL = re.compile(r"-?(0|[1-9][0-9]*)")


def _int_list(values, length: int, name: str, modulus: int | None = None) -> list:
    """*values* as ints: a list of exactly *length* ints or canonical ASCII
    decimal strings (no sign but ``-``, no leading zeros, spaces or
    underscores; in ``[0, modulus)`` when given), else ``FEValidationError``."""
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


def pp_digest(pp: dict) -> str:
    """Hex SHA-256 of the public parameters: every field but ``pp_digest``,
    as canonical JSON (sorted keys, no spaces, ASCII)."""
    body = {k: v for k, v in pp.items() if k != "pp_digest"}
    try:
        data = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FEValidationError("public parameters that are not JSON: {}".format(exc)) from exc
    return hashlib.sha256(DOMAIN_PP + data.encode("ascii")).hexdigest()


def matrix_digest(B, q: int) -> bytes:
    """SHA-256 of an ``n x m`` matrix mod ``q`` (row-major, fixed-width big-endian entries)."""
    rows = [[int(v) for v in row] for row in np.asarray(B, dtype=object)]
    return hashlib.sha256(DOMAIN_BF + pack_block(rows, q)).digest()


def _universe(labels) -> Universe:
    universe = Universe(labels, 1)
    if len(universe.labels) > MAX_ATTRIBUTES:
        raise FEValidationError("a universe of {} labels is more than {}".format(len(universe.labels),
                                                                               MAX_ATTRIBUTES))
    return universe


def policy_circuit(formula, universe: Universe, max_depth: int):
    """The circuit ``f = not P`` of the policy *formula* over the labels of
    *universe* (``f(a) = 0`` when the labels satisfy ``P``).

    Raises:
        FEValidationError: For a label outside the universe, or a circuit of
            multiplicative depth above *max_depth*.
    """
    circuit = formula_circuit(formula, universe.labels)
    if circuit.depth() > max_depth:
        raise FEValidationError("the policy's circuit has multiplicative depth {}, more than max_depth = {}"
                                .format(circuit.depth(), max_depth))
    return circuit.negated()


class PublicMatrices:
    """The public matrices of one parameter set, as ``numpy`` object arrays of
    Python ints mod ``q``: ``A = [I | Ahat | A_block | E]``, the ``B_i`` (one
    per label), ``D`` and the gadget layout (``G`` at the trapdoor's gadget
    columns)."""

    def __init__(self, q: int, n: int, m: int, eta: int, labels, pub_seed: str, a_block: list) -> None:
        self.q, self.n, self.m, self.eta = q, n, m, eta
        self.k = k = q.bit_length()
        self.core = core = 2 * n + n * k
        self.pad = pad = m - core
        if pad < 0:
            raise FEValidationError("m = {} is below the trapdoor's 2n + nk = {}".format(m, core))
        self.pub_seed = pub_seed
        ident = np.zeros((n, n), dtype=object)
        for i in range(n):
            ident[i, i] = 1
        self.a_hat = self._seeded(b"A_hat", n, n)
        self.E = self._seeded(b"A_pad", n, pad)
        self.A = np.concatenate([ident, self.a_hat, np.array(a_block, dtype=object).reshape(n, n * k), self.E],
                                axis=1)
        self.Bs = [self._seeded(b"B_i" + i.to_bytes(2, "big"), n, m) for i in range(len(labels))]
        self.D = self._seeded(b"D", n, eta)
        self.layout = GadgetLayout(q, n, m, 2 * n)

    def _seeded(self, label: bytes, rows: int, cols: int):
        if cols == 0:
            return np.zeros((rows, 0), dtype=object)
        seed = sub_seed(self.pub_seed, label)
        return np.array([[int(v) for v in row] for row in SeededMatrix(seed, rows, cols, self.q).entries()],
                        dtype=object)


class _PolicyCache:
    """``B_f`` per canonical policy (at most :data:`MAX_CACHED`)."""

    def __init__(self) -> None:
        self.entries: dict = {}

    def get(self, key, make):
        if key in self.entries:
            return self.entries[key]
        value = make()
        if len(self.entries) >= MAX_CACHED:
            self.entries.pop(next(iter(self.entries)))
        self.entries[key] = value
        return value


class SIFEKPABLWEKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key centre of the lattice key-policy attribute-based IPFE (toy only).

    Config: ``universe`` (required), ``lwe_n``, ``max_depth``, ``eta``,
    ``bound_x``, ``bound_y``, ``lwe_sigma``, ``stat_param`` (see
    :class:`~pyfe4ai.core.config.SIFEKPABLWEConfig`).
    """

    _scheme_type = CryptoCONST.TYPE_SIFE_KP_AB_LWE

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        if config.get("universe") is None:
            raise FEConfigError("sife/kp_ab_lwe needs the config option universe (the attribute labels)")
        self.universe = _universe(config["universe"])
        self.lwe_n = int(config.get("lwe_n", 8))
        self.max_depth = int(config.get("max_depth", 2))
        self.eta = int(config.get("eta", 4))
        self.bound_x = int(config.get("bound_x", 8))
        self.bound_y = int(config.get("bound_y", 8))
        self.lwe_sigma = int(config.get("lwe_sigma", 4))
        self.stat_param = int(config.get("stat_param", 16))
        if (self.lwe_n < 4 or not 0 <= self.max_depth <= MAX_DEPTH or self.eta < 1 or self.bound_x < 0
                or self.bound_y < 0 or not 1 <= self.lwe_sigma <= MAX_LWE_SIGMA or self.stat_param < 8):
            raise FEValidationError("sife/kp_ab_lwe needs lwe_n >= 4, 0 <= max_depth <= {}, eta >= 1, bounds >= 0, "
                                    "1 <= lwe_sigma <= 2^32 and stat_param >= 8".format(MAX_DEPTH))
        self.trap = None
        self.pub = None
        self._pp = None
        self._prf_key = None
        self._bf_cache = _PolicyCache()
        self._r_cache = _PolicyCache()
        self._load_parameters()

    # -- parameter record ---------------------------------------------------------------

    def _derive(self):
        return derive_kp_ab_lwe_parameters(self.lwe_n, len(self.universe.labels), self.max_depth, self.eta,
                                           self.bound_x, self.bound_y, self.lwe_sigma, self.stat_param,
                                           self.sec_param)

    def _record_fields(self, p) -> dict:
        return {"q": str(p.q), "m": p.m, "rho": _fraction_str(p.rho), "tau": str(p.tau)}

    def _config_fields(self) -> dict:
        return {"construction": SIFE_KP_AB_LWE_RECORD, "sec_param": self.sec_param, "stat_param": self.stat_param,
                "lwe_n": self.lwe_n, "universe": list(self.universe.labels), "max_depth": self.max_depth,
                "eta": self.eta, "bound_x": str(self.bound_x), "bound_y": str(self.bound_y),
                "lwe_sigma": self.lwe_sigma}

    def _param_verification(self, param: dict) -> bool:
        if not record_matches(param, self._config_fields()):
            return False
        if not record_matches(param, self._record_fields(self._derive())):
            return False
        seed = KPABLWERecord(param).get("pub_seed")
        return isinstance(seed, str) and len(seed) == 64 and len(bytes.fromhex(seed)) == 32

    def _apply_parameters(self, param: dict) -> None:
        self.params = self._derive()
        self.pub_seed = KPABLWERecord(param).pub_seed

    def _generate_and_save(self, param_file: str) -> None:
        self.params = self._derive()
        self.pub_seed = secrets.token_hex(32)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(param_file),
                                         delete=False) as f:
            json.dump(KPABLWERecord.new(pub_seed=self.pub_seed, **self._config_fields(),
                                        **self._record_fields(self.params)).to_dict(), f)
            temp_name = f.name
        os.replace(temp_name, param_file)

    # -- keys -----------------------------------------------------------------------------

    def setup(self) -> None:
        """Generate the master keys: the trapdoor of ``A`` (from a fresh secret
        seed) and the PRF key of the key generation."""
        self._setup_from(secrets.token_bytes(32), secrets.token_bytes(32))
        logger.info("SIFE KP-AB-LWE setup successfully")

    def _setup_from(self, r_seed: bytes, prf_key: bytes) -> None:
        """:meth:`setup` with given secret seeds (known-answer tests)."""
        p = self.params
        self.trap = MP12Trapdoor(p.q, p.lwe_n, sub_seed(self.pub_seed, b"A_hat"), r_seed, p.sigma_p)
        if self.trap.m != p.m - p.m_pad:
            raise FESchemeError("trapdoor dimension {} differs from m - pad = {}".format(self.trap.m,
                                                                                         p.m - p.m_pad))
        self.pub = PublicMatrices(p.q, p.lwe_n, p.m, p.eta, self.universe.labels, self.pub_seed, self.trap.B)
        self._prf_key = bytes(prf_key)
        self._bf_cache = _PolicyCache()
        self._r_cache = _PolicyCache()
        self._pp = None
        self._pp = self.get_public_parameters()

    def _check_setup(self) -> None:
        if self.trap is None:
            raise FEKeyError("call setup() first")

    def get_public_parameters(self) -> dict:
        """Everything an encryptor needs: the parameters, the universe, the
        public seed and the trapdoor block."""
        self._check_setup()
        if self._pp is not None:
            return dict(self._pp)
        p = self.params
        fields = self._config_fields()
        pp = KPABLWEParameters.new(
            scheme=SCHEME_ID, security_profile=self.security_profile, q=str(p.q), m=p.m,
            rho=_fraction_str(p.rho), tau=str(p.tau), pub_seed=self.pub_seed,
            A_block=pack_block(self.trap.B, p.q).hex(), pp_digest="", **fields,
        ).to_dict()
        pp["pp_digest"] = pp_digest(pp)
        return pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict:
        """The encryption key: nothing secret, the digest of the public
        parameters."""
        self._check_setup()
        return KPABLWEEncryptionKey.new(pp_digest=self._pp["pp_digest"]).to_dict()

    def _b_f(self, encoding: str, circuit):
        return self._bf_cache.get(encoding, lambda: eval_pk(circuit, self.pub.Bs, self.pub.layout))

    def _r_f(self, b_f) -> list:
        """``R_f``: ``eta`` columns of ``2 m`` ints, column ``j`` by SampleRight
        for ``[A | B_f]`` and ``d_j`` at width ``rho``, with bits from
        SHAKE-256 of the PRF key, the digest of ``B_f`` and ``j``: first the
        padding columns of ``A`` and the ``B_f`` part (FACCT), then the
        preimage under the trapdoor block."""
        p, pub = self.params, self.pub
        digest = matrix_digest(b_f, p.q)

        def make():
            cols = []
            for j in range(p.eta):
                rng = XofRandom(hashlib.shake_256(DOMAIN_R + self._prf_key + digest + j.to_bytes(4, "big"))
                                .digest(32))
                ext = np.array([int(v) for v in discrete_gaussian_facct(p.rho, p.m_pad + p.m, rng)], dtype=object)
                pad, bottom = ext[:p.m_pad], ext[p.m_pad:]
                target = (pub.D[:, j] - pub.E.dot(pad) - b_f.dot(bottom)) % p.q
                top = self.trap.preimage([int(t) for t in target], rng)
                cols.append([int(v) for v in top] + [int(v) for v in pad] + [int(v) for v in bottom])
            return cols

        return self._r_cache.get(digest, make)

    def get_decryption_keys(self, sid: str, **kwargs) -> dict:
        """The functional key for ``credentials = {"policy": P, "fusion_weight":
        y}``: ``P`` a :class:`~pyfe4ai.policy.formula.Formula` or its text over
        labels of the universe, ``y`` of length ``eta``.

        Raises:
            FEKeyError: Without credentials or before :meth:`setup`.
            FEValidationError: For a policy that does not parse, names a label
                outside the universe, is too long or too deep
                (``max_depth``), or weights out of bounds.
        """
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials (policy, fusion_weight) for an sife/kp_ab_lwe key")
        self._check_setup()
        if not isinstance(credentials, dict):
            raise FEValidationError("credentials must be a dict with the entries policy and fusion_weight")
        for entry in ("policy", "fusion_weight"):
            if entry not in credentials:
                raise FEValidationError("credentials need the entry {}".format(entry))
        p = self.params
        y = int_vector(credentials["fusion_weight"], "fusion weight", length=p.eta, bound=p.bound_y)
        formula = read_policy(credentials["policy"])
        circuit = policy_circuit(formula, self.universe, p.max_depth)
        encoding = canonical_encoding(formula)
        check_policy_length(encoding, MAX_POLICY_CHARS)
        cols = self._r_f(self._b_f(encoding, circuit))
        sk = [sum(yj * col[i] for yj, col in zip(y, cols)) for i in range(2 * p.m)]
        return KPABLWEFunctionalKey.new(policy=encoding, y=y, sk=[str(v) for v in sk],
                                        pp_digest=self._pp["pp_digest"]).to_dict()


class SIFEKPABLWE(IPFEAbsCrypto):
    """Encryption and decryption of the lattice key-policy attribute-based IPFE
    (toy only).

    Config: ``keys = {"pp": public parameters}`` (plus ``"sk"``, the
    encryption key, optional). Ciphertexts carry their labels; decryption
    refuses a key whose policy they do not satisfy.
    """

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        if not self._has_public_parameters():
            raise FEKeyError("no public parameters provided")
        raw = self.keys["pp"]
        if not isinstance(raw, dict):
            raise FEValidationError("the public parameters are a dict")
        pp = KPABLWEParameters(raw)
        if pp.get("scheme") != SCHEME_ID or pp.get("construction") != SIFE_KP_AB_LWE_RECORD:
            raise FEKeyError("these are not sife/kp_ab_lwe public parameters")
        if pp_digest(raw) != pp.get("pp_digest"):
            raise FEValidationError("the public parameters' pp_digest does not match their fields")
        self.pp = pp
        try:
            self._load(pp)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise FEValidationError("malformed public parameters: {!r}".format(exc)) from exc
        self.delta = self.q // self.params.K
        self._check_private_key()
        if self._has_private_keys() and KPABLWEEncryptionKey(self.keys["sk"]).get("pp_digest") != pp.pp_digest:
            raise FEKeyError("the encryption key is for other public parameters")

    def _load(self, pp) -> None:
        """Parse and check the public parameters (``ValueError``, ``KeyError``
        and the like become ``FEValidationError`` in ``__init__``)."""
        self.q, self.n, self.m = int(pp.q), int(pp.lwe_n), int(pp.m)
        self.eta, self.max_depth = int(pp.eta), int(pp.max_depth)
        self.bound_x, self.bound_y = int(pp.bound_x), int(pp.bound_y)
        lwe_sigma, stat_param, sec_param = int(pp.lwe_sigma), int(pp.stat_param), int(pp.sec_param)
        if (self.n < 4 or not 0 <= self.max_depth <= MAX_DEPTH or self.eta < 1 or self.bound_x < 0
                or self.bound_y < 0 or not 1 <= lwe_sigma <= MAX_LWE_SIGMA or stat_param < 8):
            raise FEValidationError("public parameters outside lwe_n >= 4, 0 <= max_depth <= {}, eta >= 1, "
                                    "bounds >= 0, 1 <= lwe_sigma <= 2^32, stat_param >= 8".format(MAX_DEPTH))
        if not isinstance(pp.universe, list):
            raise FEValidationError("the universe is a list of labels")
        self.universe = _universe(pp.universe)
        if list(self.universe.labels) != pp.universe:
            raise FEValidationError("the universe is not sorted or has repeated labels")
        seed = pp.pub_seed
        if not isinstance(seed, str) or len(seed) != 64:
            raise FEValidationError("pub_seed is 64 hex characters")
        bytes.fromhex(seed)
        derived = derive_kp_ab_lwe_parameters(self.n, len(self.universe.labels), self.max_depth, self.eta,
                                              self.bound_x, self.bound_y, lwe_sigma, stat_param, sec_param)
        if (derived.q, derived.m, _fraction_str(derived.rho), str(derived.tau)) != (self.q, self.m, pp.rho, pp.tau):
            raise FEValidationError("the public parameters' q, m or widths are not those derived from lwe_n, the "
                                    "universe, max_depth, eta, the bounds, lwe_sigma, stat_param and sec_param")
        self.params = derived
        k = self.q.bit_length()
        try:
            a_block = unpack_block(bytes.fromhex(pp.A_block), self.n, self.n * k, self.q)
        except ValueError as exc:
            raise FEValidationError("malformed trapdoor block: {}".format(exc)) from exc
        self.pub = PublicMatrices(self.q, self.n, self.m, self.eta, self.universe.labels, seed, a_block)

    def _check_digest(self, record, what: str) -> None:
        if record.get("pp_digest") != self.pp.pp_digest:
            raise FESchemeError("the {} is for other public parameters".format(what))

    def _bits(self, labels) -> list:
        held = set(labels)
        return [1 if label in held else 0 for label in self.universe.labels]

    def _held(self, attributes) -> list:
        if isinstance(attributes, (str, bytes, bytearray)):
            raise FEValidationError("attributes must be a collection of labels, not a bare {}".format(
                type(attributes).__name__))
        try:
            items = list(attributes)
        except TypeError as exc:
            raise FEValidationError("attributes must be a collection of labels") from exc
        for label in items:
            if label not in self.universe:
                raise FEValidationError("attribute label {} is not in the universe".format(clip(repr(label))))
        return sorted(set(items))

    def encrypt(self, lst_pt: list, attributes=None) -> dict:
        """Encrypt ``x`` (``eta`` ints, ``|x_i| <= bound_x``) for a set of labels
        of the universe (any collection; the empty one is allowed, and no
        policy is satisfied by it).

        Raises:
            FEValidationError: For a plaintext out of bounds, no attributes, or
                labels outside the universe.
            FESchemeError: If ``m |e1|`` does not fit the ``int64`` product
                ``S_i^T e1`` (not reached with ``lwe_sigma <= 2^32``).
        """
        if attributes is None:
            raise FEValidationError("sife/kp_ab_lwe encrypts for a set of labels: encrypt(x, attributes=...)")
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        labels = self._held(attributes)
        bits = self._bits(labels)
        q, n, m, pub, p = self.q, self.n, self.m, self.pub, self.params

        def gauss(width, count):
            return np.array([int(v) for v in discrete_gaussian_facct(width, count)], dtype=object)

        s = np.array([int(v) for v in rand_uniform_vector(n, q)], dtype=object)
        e1 = gauss(p.lwe_sigma, m)
        if max(abs(int(v)) for v in e1) * m >= 1 << 62:     # lwe_sigma <= 2^32 keeps far below this
            raise FESchemeError("the noise e1 is too large for the int64 product S_i^T e1")
        e1_int = np.array([int(v) for v in e1], dtype=np.int64)
        c0 = (pub.A.T.dot(s) + e1) % q
        cs = []
        for bit, B in zip(bits, pub.Bs):
            raw = np.frombuffer(secrets.token_bytes((m * m + 7) // 8), dtype=np.uint8)
            signs = np.unpackbits(raw, bitorder="little")[:m * m].astype(np.int64).reshape(m, m) * 2 - 1
            noise = (signs.T @ e1_int).astype(object)       # S_i^T e1: |entries| <= m |e1|, exact in int64
            cs.append(((bit * pub.layout.G + B).T.dot(s) + noise) % q)
        ct2 = (pub.D.T.dot(s) + gauss(p.lwe_sigma, self.eta) + gauss(p.tau, self.eta)
               + self.delta * np.array(x, dtype=object)) % q

        def strs(vec):
            return [str(int(v)) for v in vec]

        return KPABLWECiphertext.new(attributes=labels, c0=strs(c0), c=[strs(c) for c in cs], ct2=strs(ct2),
                                     pp_digest=self.pp.pp_digest).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list):
        """Decrypt ``<x, y>`` with a key whose policy the ciphertext's labels satisfy.

        Returns:
            The inner product, or ``None`` if it decodes beyond ``eta X Y`` (no
            integrity is claimed: a ciphertext changed in transit can decode to
            a wrong value).

        Raises:
            FEKeyError: Without a key.
            FESchemeError: For a key or ciphertext of other public parameters,
                weights other than the key's, or labels that do not satisfy the
                key's policy.
            FEValidationError: For malformed inputs.
        """
        if not dk:
            raise FEKeyError("no decryption key provided")
        if not isinstance(dk, dict) or not isinstance(dct_ct, dict):
            raise FEValidationError("the decryption key and the ciphertext are dicts")
        key = KPABLWEFunctionalKey(dk)
        ct = KPABLWECiphertext(dct_ct)
        self._check_digest(key, "decryption key")
        self._check_digest(ct, "ciphertext")
        y = int_vector(fusion_weight, "fusion weight", length=self.eta, bound=self.bound_y)
        m, q = self.m, self.q
        try:
            if y != key.y:
                raise FESchemeError("fusion weights differ from those of the decryption key")
            if not isinstance(key.policy, str):
                raise FEValidationError("the key's policy is a canonical encoding (str)")
            check_policy_length(key.policy, MAX_POLICY_CHARS)
            formula = from_canonical(key.policy)
            circuit = policy_circuit(formula, self.universe, self.max_depth)
            if not isinstance(ct.attributes, list):
                raise FEValidationError("the ciphertext's attributes are a list of labels")
            labels = self._held(ct.attributes)
            if labels != ct.attributes:
                raise FEValidationError("the ciphertext's attributes are not sorted or have repeated labels")
            bits = self._bits(labels)
            if circuit.evaluate(bits) != 0:
                raise FESchemeError("the ciphertext's attributes do not satisfy the key's policy")
            c0 = np.array(_int_list(ct.c0, m, "c0", q), dtype=object)
            if not isinstance(ct.c, list) or len(ct.c) != len(bits):
                raise FEValidationError("c holds one row per label of the universe ({})".format(len(bits)))
            cs = [np.array(_int_list(row, m, "c", q), dtype=object) for row in ct.c]
            ct2 = np.array(_int_list(ct.ct2, self.eta, "ct2", q), dtype=object)
            sk = np.array(_int_list(key.sk, 2 * m, "sk"), dtype=object)
        except KeyError as exc:
            raise FEValidationError("ciphertext or key without the field {}".format(exc)) from exc
        _, c_f = eval_ct(circuit, bits, self.pub.Bs, cs, self.pub.layout)
        mu = (int(np.array(y, dtype=object).dot(ct2)) - int(sk[:m].dot(c0)) - int(sk[m:].dot(c_f))) % q
        return decode_scaled(mu, self.delta, q, self.eta * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)
