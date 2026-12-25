"""
Identity-Based Inner-Product Functional Encryption from LWE (toy only)
| Based on Sec. 4 (Fig. 11) of
| "Inner-Product Functional Encryption with Fine-Grained Access Control"
| By Michel Abdalla, Dario Catalano, Romain Gay, Bogdan Ursu
| Published in: ASIACRYPT 2020 (full version: ePrint 2020/577)

* type:     identity-based encryption, single input
* setting:  LWE, random oracle

GPV identity-based encryption combined with the ALS inner-product scheme (the
WFL19 variant of the paper's App. A). The master public key is a trapdoored
matrix ``A in Z_q^{n x m}``; an identity hashes to ``U_id = H(id) in Z_q^{n x
eta}``. A ciphertext for ``(id, x)`` is ``(A^T s + e1, U_id^T s + e2 + floor(q
/ K) x)``; the key for ``(id, y)`` is ``Z_id y``, where ``A Z_id = U_id`` and
``Z_id`` is a short preimage sampled with the trapdoor; decryption decodes
``<y, ct1> - <Z_id y, ct0>``. A key of identity ``id`` decrypts only
ciphertexts made for ``id``. Security: AD-IND in the random-oracle model,
LWE (ACGU20 Thm. 4.10, a loss of ``Q^2`` in the number of oracle queries, not
counted in the parameters); ciphertexts hide the identity (Case 2 of the
proof) unless the crypto object records it (``anonymous=False``, the default:
then a key of another identity is refused with an error).

The implementation (in :mod:`pyfe4ai.primitives.lattice.ib_lwe_params` and
:mod:`pyfe4ai.primitives.lattice.trapdoor`):

* ``Z_id`` is a deterministic function of the identity: its preimages are
  sampled with bits from SHAKE-256 keyed by a PRF key of the master secret
  key, so every key of an identity uses the same ``Z_id``;
* the widths and the min-entropy condition follow the project's own estimate
  (:mod:`pyfe4ai.primitives.lattice.ib_lwe_params`);
* the MP12 computational trapdoor with ternary ``R`` and a prime ``q``;
  signed inputs ``|x_i| <= X``, ``|y_i| <= Y``, ``K = 2 eta X Y + 1``,
  centred decoding.

**Toy only.** At 128-bit parameters the public key's trapdoor block is 4 to
18 GB, every ciphertext 4 to 11 MB and every key 1 to 3 MB
(:func:`~pyfe4ai.primitives.lattice.ib_lwe_params.ib_lwe_standard_point`), so
the ``standard`` profile refuses the scheme and it has no ML adapter. For
identity-based access control in federated learning use the identity
directory of :mod:`pyfe4ai.ac` (one ``sife/fullysec_ring_lwe`` instance per
identity, reviewed, ``standard`` parameters), which differs: the encryptor
fetches an identity's public parameters from the directory, and the key
centre holds every identity's keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import tempfile

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core.base import IPFEAbsCrypto, IPFEAbsKeyGenerator, ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.ib_lwe import (
    IBLWECiphertext,
    IBLWEEncryptionKey,
    IBLWEFunctionalKey,
    IBLWEParameters,
    IBLWERecord,
)
from pyfe4ai.core.formats.record import ABSENT
from pyfe4ai.core.versions import SIFE_IB_LWE_RECORD, record_matches
from pyfe4ai.primitives.hashing import hash_to_zq_values
from pyfe4ai.primitives.lattice.ib_lwe_params import derive_ib_lwe_parameters
from pyfe4ai.primitives.lattice.lwe_matrix import SeededMatrix
from pyfe4ai.primitives.lattice.lwe_utils import decode_scaled
from pyfe4ai.primitives.lattice.trapdoor import (
    MP12Trapdoor,
    pack_block,
    public_matrix_digest,
    unpack_block,
)
from pyfe4ai.primitives.sampling import XofRandom, discrete_gaussian_facct, rand_uniform_vector

logger = logging.getLogger(__name__)

SCHEME_ID = "sife/ib_lwe"
#: Domain of the random oracle ``H(id) = U_id`` (with the public matrix's digest).
DOMAIN_H = b"pyfe4ai/sife/ib_lwe/H/v1|"
#: Domain of the bits of ``Z_id``'s preimages (with the PRF key).
DOMAIN_Z = b"pyfe4ai/sife/ib_lwe/Z/v1|"
#: The label hash of ``H`` (exactly uniform, :mod:`pyfe4ai.primitives.hashing`).
H_MODE = "shake128-rejection"
#: The longest identity, in characters (that of :mod:`pyfe4ai.ac.identity_directory`, which imports this package:
#: the rule is imported when a key is issued).
MAX_IDENTITY_LENGTH = 256
#: Identities whose ``Z_id`` a key generator keeps in memory.
MAX_CACHED_IDENTITIES = 64
_NOT_FOR_FL = (
    "sife/ib_lwe is toy only and has no ndarray helpers: at 128-bit parameters a ciphertext is 4 to 11 MB "
    "and the public key 4 to 18 GB; use the identity directory of pyfe4ai.ac for federated learning"
)


def identity_bytes(identity) -> bytes:
    """The UTF-8 bytes of *identity*: a ``str`` of 1 to
    :data:`MAX_IDENTITY_LENGTH` characters
    (what an encryptor or decryptor checks; the key generator checks more,
    :func:`~pyfe4ai.ac.identity_directory.check_identity`).

    Raises:
        FEValidationError: Otherwise.
    """
    if not isinstance(identity, str) or not identity:
        raise FEValidationError("an identity is a non-empty str, got {!r}".format(identity))
    if len(identity) > MAX_IDENTITY_LENGTH:
        raise FEValidationError("an identity has at most {} characters".format(MAX_IDENTITY_LENGTH))
    try:
        return identity.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise FEValidationError("an identity must encode to UTF-8 (no lone surrogates)") from exc


def hash_identity(identity, q: int, n: int, eta: int, digest: bytes) -> list:
    """``U_id = H(id)``, as ``eta`` columns of ``n`` values mod q: the first
    ``n eta`` values of :func:`~pyfe4ai.primitives.hashing.hash_to_zq_values`
    (``shake128-rejection``) of ``DOMAIN_H || digest || len(id) || id``,
    column-major. *digest* is the public matrix's
    (:func:`~pyfe4ai.primitives.lattice.trapdoor.public_matrix_digest`), so
    each key centre has its own oracle."""
    data = identity_bytes(identity)
    material = DOMAIN_H + digest + len(data).to_bytes(4, "big") + data
    values = [int(v) for v in hash_to_zq_values(material, q, n * eta, mode=H_MODE)]
    return [values[j * n:(j + 1) * n] for j in range(eta)]


#: Domain of the digest of the public parameters.
DOMAIN_PP = b"pyfe4ai/sife/ib_lwe/pp/v1|"


def pp_digest(pp: dict) -> str:
    """Hex SHA-256 of the public parameters: every field but ``pp_digest``,
    as canonical JSON (sorted keys, no spaces, ASCII). Encryption keys,
    functional keys and ciphertexts carry it."""
    body = {k: v for k, v in pp.items() if k != "pp_digest"}
    try:
        data = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FEValidationError("public parameters that are not JSON: {}".format(exc)) from exc
    return hashlib.sha256(DOMAIN_PP + data.encode("ascii")).hexdigest()


def _z_seed(prf_key: bytes, identity: str, column: int) -> bytes:
    data = identity.encode("utf-8")
    return hashlib.shake_256(DOMAIN_Z + prf_key + len(data).to_bytes(4, "big") + data
                             + column.to_bytes(4, "big")).digest(32)


class SIFEIBLWEKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key centre of the lattice identity-based IPFE (toy only).

    Config: ``eta`` (vector length), ``lwe_n``, ``bound_x``, ``bound_y``,
    ``lwe_sigma`` (see :class:`~pyfe4ai.core.config.SIFEIBLWEConfig`).
    """

    _scheme_type = CryptoCONST.TYPE_SIFE_IB_LWE

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.eta = int(config.get("eta", 4))
        self.lwe_n = int(config.get("lwe_n", 64))
        self.bound_x = int(config.get("bound_x", 16))
        self.bound_y = int(config.get("bound_y", 16))
        self.lwe_sigma = int(config.get("lwe_sigma", 4))
        if self.eta < 1 or self.lwe_n < 8 or self.bound_x < 0 or self.bound_y < 0 or self.lwe_sigma < 1:
            raise FEValidationError("sife/ib_lwe needs eta >= 1, lwe_n >= 8, bounds >= 0 and lwe_sigma >= 1")
        self.trapdoor = None
        self._pp = None
        self._prf_key = None
        self._z_cache: dict = {}
        self._load_parameters()

    # -- parameter record ---------------------------------------------------------------

    def _derive(self):
        return derive_ib_lwe_parameters(self.lwe_n, self.eta, self.bound_x, self.bound_y, self.lwe_sigma,
                                        self.sec_param)

    def _param_verification(self, param: dict) -> bool:
        if not record_matches(param, {
            "construction": SIFE_IB_LWE_RECORD, "sec_param": self.sec_param, "eta": self.eta,
            "lwe_n": self.lwe_n, "bound_x": str(self.bound_x), "bound_y": str(self.bound_y),
            "lwe_sigma": self.lwe_sigma,
        }):
            return False
        p = self._derive()
        if not record_matches(param, {"q": str(p.q), "m": p.m, "sigma_p": p.sigma_p, "sigma_ct": p.sigma_ct}):
            return False
        seed = IBLWERecord(param).get("A_seed")
        return isinstance(seed, str) and len(seed) == 64 and len(bytes.fromhex(seed)) == 32

    def _apply_parameters(self, param: dict) -> None:
        self.params = self._derive()
        self.a_seed = IBLWERecord(param).A_seed

    def _generate_and_save(self, param_file: str) -> None:
        self.params = self._derive()
        self.a_seed = secrets.token_hex(32)
        p = self.params
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(param_file),
                                         delete=False) as f:
            json.dump(IBLWERecord.new(
                construction=SIFE_IB_LWE_RECORD, sec_param=self.sec_param, eta=self.eta, lwe_n=self.lwe_n,
                bound_x=str(self.bound_x), bound_y=str(self.bound_y), lwe_sigma=self.lwe_sigma, q=str(p.q),
                m=p.m, sigma_p=p.sigma_p, sigma_ct=p.sigma_ct, A_seed=self.a_seed,
            ).to_dict(), f)
            temp_name = f.name
        os.replace(temp_name, param_file)

    # -- keys -----------------------------------------------------------------------------

    def setup(self) -> None:
        """Generate the master keys: the trapdoor ``R`` (from a fresh secret
        seed) with the public block ``B = G - Abar R``, and the PRF key of
        ``Z_id``."""
        r_seed = secrets.token_bytes(32)
        self._setup_from(r_seed, secrets.token_bytes(32))
        logger.info("SIFE IB-LWE setup successfully")

    def _setup_from(self, r_seed: bytes, prf_key: bytes) -> None:
        """:meth:`setup` with given secret seeds (known-answer tests)."""
        p = self.params
        self.trapdoor = MP12Trapdoor(p.q, p.lwe_n, self.a_seed, r_seed, p.sigma_p)
        if self.trapdoor.m != p.m:
            raise FESchemeError("trapdoor dimension {} differs from the record's m = {}".format(
                self.trapdoor.m, p.m))
        self._prf_key = bytes(prf_key)
        self._z_cache = {}
        self._block = pack_block(self.trapdoor.B, p.q)
        self._digest = public_matrix_digest(p.q, p.lwe_n, self.a_seed, self._block)
        self._pp = None
        self._pp = self.get_public_parameters()

    def _check_setup(self) -> None:
        if self.trapdoor is None:
            raise FEKeyError("call setup() first")

    def get_public_parameters(self) -> dict:
        """Everything an encryptor needs: the parameters, the seed of ``Ahat``,
        the block ``B`` and the matrix's digest."""
        self._check_setup()
        if self._pp is not None:
            return dict(self._pp)
        p = self.params
        pp = IBLWEParameters.new(
            scheme=SCHEME_ID, construction=SIFE_IB_LWE_RECORD, security_profile=self.security_profile, eta=p.eta,
            lwe_n=p.lwe_n, bound_x=str(p.bound_x), bound_y=str(p.bound_y), q=str(p.q), m=p.m,
            sec_param=self.sec_param, lwe_sigma=p.lwe_sigma, sigma_ct=p.sigma_ct, A_seed=self.a_seed,
            B=self._block.hex(), digest=self._digest.hex(), pp_digest="",
        ).to_dict()
        pp["pp_digest"] = pp_digest(pp)
        return pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict:
        """The encryption key: nothing secret, the digest of the public matrix
        (identity-based encryption needs only the public parameters)."""
        self._check_setup()
        return IBLWEEncryptionKey.new(pp_digest=self._pp["pp_digest"]).to_dict()

    def z_id(self, identity: str) -> list:
        """``Z_id``: ``eta`` preimages (columns of ``m`` ints) of the columns
        of ``H(id)``, each sampled with bits from SHAKE-256 of the PRF key, the
        identity and the column; the same for every call (kept for
        :data:`MAX_CACHED_IDENTITIES` identities)."""
        self._check_setup()
        cached = self._z_cache.get(identity)
        if cached is not None:
            return cached
        p = self.params
        u = hash_identity(identity, p.q, p.lwe_n, p.eta, self._digest)
        z = [self.trapdoor.preimage(u[j], XofRandom(_z_seed(self._prf_key, identity, j))) for j in range(p.eta)]
        if len(self._z_cache) >= MAX_CACHED_IDENTITIES:
            self._z_cache.pop(next(iter(self._z_cache), None), None)
        self._z_cache[identity] = z
        return z

    def get_decryption_keys(self, sid: str, **kwargs) -> dict:
        """The functional key ``Z_id y`` for ``credentials = {"identity": id,
        "fusion_weight": y}``.

        Raises:
            FEKeyError: Without credentials or before :meth:`setup`.
            FEValidationError: For an identity the key centre may not add
                (:func:`~pyfe4ai.ac.identity_directory.check_identity`) or
                weights of another length or beyond ``bound_y``.
        """
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials (identity, fusion_weight) for an sife/ib_lwe key")
        self._check_setup()
        from pyfe4ai.ac.identity_directory import check_identity  # the key centre's rule (a cycle at import)

        identity = check_identity(credentials.get("identity"))
        p = self.params
        y = int_vector(credentials.get("fusion_weight"), "fusion weight", length=p.eta, bound=p.bound_y)
        z = self.z_id(identity)
        sk = [sum(yj * col[t] for yj, col in zip(y, z)) for t in range(p.m)]
        return IBLWEFunctionalKey.new(identity=identity, y=y, sk_y=[str(v) for v in sk],
                                      pp_digest=self._pp["pp_digest"]).to_dict()


class SIFEIBLWE(IPFEAbsCrypto):
    """Encryption and decryption of the lattice identity-based IPFE (toy only).

    Config: ``keys = {"pp": public parameters}`` (plus ``"sk"``, the
    encryption key, optional), ``anonymous`` (default False: ciphertexts
    record their identity, so that a key of another identity is refused).
    """

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config, **kwargs)
        if not self._has_public_parameters():
            raise FEKeyError("no public parameters provided")
        pp = IBLWEParameters(self.keys["pp"])
        if pp.get("scheme") != SCHEME_ID:
            raise FEKeyError("these are not sife/ib_lwe public parameters")
        self.pp = pp
        self.q = int(pp.q)
        self.n = int(pp.lwe_n)
        self.eta = int(pp.eta)
        self.m = int(pp.m)
        self.k = self.q.bit_length()
        if self.m != 2 * self.n + self.n * self.k:
            raise FEValidationError("m = {} does not match lwe_n and q".format(self.m))
        block = bytes.fromhex(pp.B)
        self.B = unpack_block(block, self.n, self.n * self.k, self.q)
        self.digest = public_matrix_digest(self.q, self.n, pp.A_seed, block)
        if self.digest.hex() != pp.digest:
            raise FEValidationError("the public parameters' digest does not match their matrix")
        if pp_digest(self.keys["pp"]) != pp.get("pp_digest"):
            raise FEValidationError("the public parameters' pp_digest does not match their fields")
        derived = derive_ib_lwe_parameters(self.n, self.eta, int(pp.bound_x), int(pp.bound_y), int(pp.lwe_sigma),
                                           int(pp.sec_param))
        if (derived.q, derived.m, derived.sigma_ct) != (self.q, self.m, int(pp.sigma_ct)):
            raise FEValidationError("the public parameters' q, m or sigma_ct are not those derived from lwe_n, eta, "
                                    "the bounds, lwe_sigma and sec_param")
        self.a_hat = [[int(v) for v in row] for row in SeededMatrix(pp.A_seed, self.n, self.n, self.q).entries()]
        self.delta = self.q // (2 * self.eta * int(pp.bound_x) * int(pp.bound_y) + 1)
        self.anonymous = bool(config.get("anonymous", False))
        self._check_private_key()
        if self._has_private_keys() and IBLWEEncryptionKey(self.keys["sk"]).get("pp_digest") != pp.pp_digest:
            raise FEKeyError("the encryption key is for other public parameters")

    def _check_digest(self, record, what: str) -> None:
        if record.get("pp_digest") != self.pp.pp_digest:
            raise FESchemeError("the {} is for other public parameters".format(what))

    def encrypt(self, lst_pt: list, identity: str | None = None) -> dict:
        """Encrypt ``x`` (``eta`` ints, ``|x_i| <= bound_x``) for *identity*.

        Raises:
            FEValidationError: For a missing or malformed identity or plaintext.
        """
        if identity is None:
            raise FEValidationError("sife/ib_lwe encrypts for an identity: encrypt(x, identity=...)")
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=int(self.pp.bound_x))
        q, n = self.q, self.n
        u = hash_identity(identity, q, n, self.eta, self.digest)
        s = [int(v) for v in rand_uniform_vector(n, q)]
        sigma = int(self.pp.sigma_ct)
        e1 = [int(v) for v in discrete_gaussian_facct(sigma, self.m)]
        e2 = [int(v) for v in discrete_gaussian_facct(sigma, self.eta)]
        c0 = list(s)
        c0 += [sum(self.a_hat[i][j] * s[i] for i in range(n)) for j in range(n)]
        bts = [0] * (n * self.k)
        for i in range(n):
            si = s[i]
            bts = [acc + si * b for acc, b in zip(bts, self.B[i])]
        c0 += bts
        c0 = [str((v + e) % q) for v, e in zip(c0, e1)]
        c1 = [str((sum(a * b for a, b in zip(col, s)) + e + self.delta * xj) % q)
              for col, e, xj in zip(u, e2, x)]
        return IBLWECiphertext.new(ct0=c0, ct1=c1, identity=ABSENT if self.anonymous else identity,
                                   pp_digest=self.pp.pp_digest).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list):
        """Decrypt ``<x, y>`` with a key of the ciphertext's identity.

        Returns:
            The inner product, or ``None`` if it decodes beyond ``eta X Y``
            (another identity's key on an anonymous ciphertext, or a
            corrupted one; it may also decode to a wrong value then).

        Raises:
            FEKeyError: Without a key.
            FESchemeError: For a key or ciphertext of other public parameters,
                weights other than the key's, or a key of another identity than
                the one the ciphertext records.
            FEValidationError: For malformed inputs.
        """
        if not dk:
            raise FEKeyError("no decryption key provided")
        key = IBLWEFunctionalKey(dk)
        ct = IBLWECiphertext(dct_ct)
        self._check_digest(key, "decryption key")
        self._check_digest(ct, "ciphertext")
        y = int_vector(fusion_weight, "fusion weight", length=self.eta, bound=int(self.pp.bound_y))
        if y != key.get("y"):
            raise FESchemeError("fusion weights differ from those of the decryption key")
        if "identity" in ct and ct.identity != key.identity:
            raise FESchemeError("the ciphertext is for another identity than the key")
        q = self.q
        c0 = [gp.mpz(v) for v in ct.ct0]
        c1 = [gp.mpz(v) for v in ct.ct1]
        sk = [gp.mpz(v) for v in key.sk_y]
        if len(c0) != self.m or len(c1) != self.eta or len(sk) != self.m:
            raise FEValidationError("ciphertext or key of the wrong dimensions")
        mu = (sum(gp.mpz(a) * b for a, b in zip(y, c1)) - sum(a * b for a, b in zip(sk, c0))) % q
        bound = self.eta * int(self.pp.bound_x) * int(self.pp.bound_y)
        return decode_scaled(mu, self.delta, q, bound)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        raise NotImplementedError(_NOT_FOR_FL)
