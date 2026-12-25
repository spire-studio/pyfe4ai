"""
Ring-LWE-Based Single-Input Inner-Product Functional Encryption
| Based on
| "Efficient Lattice-Based Inner-Product Functional Encryption"
| By Bermudo Mera, Karmakar, Marc, Soleimanian
| ePrint: 2021/046
|
| (PKC 2022), Section 4 (selectively secure Ring-LWE IPFE) with the batching
| of Remark 1; also informed by GoFE's ``innerprod/simple/ringlwe.go``.

* type:     public-key encryption
* setting:  R_q = Z_q[x] / (x^ring_n + 1), ring_n a power of two

Public ``a``; ``s_i, e_i <- D_sigma1``, ``pk_i = a s_i + e_i``. The key for ``y``
is ``sk_y = sum y_i s_i``. A plaintext is an ``eta x k`` matrix (``k <= ring_n``,
column ``j`` in coefficient ``j``): ``ct0 = a r + f0``,
``ct_i = pk_i r + f_i + Delta x_i`` with ``r, f0 <- D_sigma2``,
``f_i <- D_sigma3``; decryption rounds ``sum y_i ct_i - ct0 sk_y``. Parameters
come from :func:`pyfe4ai.primitives.lattice.ring_lwe_utils.bmms21_selective_parameters`
with ``sigma1`` times
:func:`~pyfe4ai.primitives.lattice.ring_lwe_utils.bmms21_packing_factor`
(``sqrt(min(eta - 1, ring_n))``, 1 for ``eta <= 2``), so that the proof covers
a ciphertext of up to ``ring_n`` vectors (:func:`ring_lwe_parameters`).
Versions 0.5.0 and earlier derived the widths for one vector per
ciphertext: their parameter records with ``eta >= 3`` are regenerated, and
their public parameters of the ``standard`` profile (or of no profile,
versions <= 0.3.0) encrypt one vector per ciphertext only. ``ring_n`` defaults to the toy value ``DEFAULT_RING_N``
(versions <= 0.2.0 claimed to derive it but always chose 32).
"""

from __future__ import annotations

import json
import secrets
import logging

import gmpy2 as gp

from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.core.profiles import STANDARD
from pyfe4ai.core.profiles import TOY
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.primitives.lattice.ring_lwe_utils import (
    bmms21_packing_factor,
    bmms21_selective_parameters,
    center_matrix,
    check_key_rows,
    check_ring_lwe,
    decode_vector,
    mat_vec_mul,
    matrix_check_bound,
    poly_add,
    poly_mul,
    poly_mul_negacyclic,
    poly_neg,
    resolve_ring_n,
    RingNTT,
    transpose,
)
from pyfe4ai import backend
from pyfe4ai.backend.interface import ReferenceKey
from pyfe4ai.primitives.sampling import discrete_gaussian_matrix, scheme_sampler
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError, warn_at_caller
from pyfe4ai.core.formats.ring_lwe import SIFERingLWECiphertext
from pyfe4ai.core.formats.ring_lwe import SIFERingLWEEncryptionKey
from pyfe4ai.core.formats.ring_lwe import SIFERingLWEFunctionalKey
from pyfe4ai.core.formats.ring_lwe import SIFERingLWEParameters
from pyfe4ai.core.formats.ring_lwe import SIFERingLWERecord
from pyfe4ai.core.versions import record_matches
from pyfe4ai.core.versions import SIFE_RING_LWE_PACKED_RECORD
from pyfe4ai.core.versions import SIFE_RING_LWE_RECORD
from pyfe4ai._validation import int_vector
from pyfe4ai.primitives.lattice.ring_lwe_utils import seeded_polynomial

logger = logging.getLogger(__name__)


# Backward-compatible aliases (private names used by internal callers)
_poly_add = poly_add
_poly_neg = poly_neg
_poly_mul_negacyclic = poly_mul_negacyclic
_poly_mul = poly_mul
_matrix_check_bound = matrix_check_bound
_transpose = transpose
_mat_vec_mul = mat_vec_mul
_center_matrix = center_matrix
_decode_vector = decode_vector


def ring_lwe_parameters(sec_param: int, eta: int, bound_x, bound_y, ring_n: int) -> dict:
    """The parameters of SIFE Ring-LWE for *ring_n*: those of
    :func:`~pyfe4ai.primitives.lattice.ring_lwe_utils.bmms21_selective_parameters`
    with ``sigma1`` times
    :func:`~pyfe4ai.primitives.lattice.ring_lwe_utils.bmms21_packing_factor`,
    ``sqrt(D*)`` with ``D* = min(eta - 1, ring_n)`` (1 for ``eta <= 2``), so
    that a ciphertext may hold up to ``ring_n`` vectors (BMMS21 Remark 1).

    The proof of BMMS21 Sec. 4 rewrites the keys along one plaintext
    difference ``alpha`` (step G3 -> G4, Lemma 1, ``||alpha|| <= 2 X
    sqrt(eta)``). With ``k`` packed vectors it rewrites them along ``d``
    of the differences instead, ``d`` their rank, chosen after the challenge
    so that every difference is an integer combination of them modulo the
    prime ``q``; their spectral norm is at most ``2 X sqrt(eta) sqrt(d)``,
    and ``d = eta`` needs only the identity (no key but ``y = 0`` is legal),
    hence ``d <= D*``.
    """
    factor = bmms21_packing_factor(eta, ring_n)
    return bmms21_selective_parameters(
        sec_param, eta, bound_x, bound_y, ring_n,
        security_bound_x=None if factor == 1.0 else float(bound_x) * factor,
    )


def _record_version(eta: int, ring_n: int) -> str:
    """The ``param_version`` of a record of these parameters (:mod:`pyfe4ai.core.versions`)."""
    return SIFE_RING_LWE_RECORD if bmms21_packing_factor(eta, ring_n) == 1.0 else SIFE_RING_LWE_PACKED_RECORD


class SIFERingLWEKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator for Ring-LWE-based single-input inner-product FE."""

    _scheme_type = CryptoCONST.TYPE_SIFE_RING_LWE
    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the SIFE Ring-LWE key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``sec_param``
                (``kappa`` of the noise bounds), ``eta``, ``bound_x``,
                ``bound_y`` and ``ring_n`` (default
                :data:`~pyfe4ai.primitives.lattice.ring_lwe_utils.DEFAULT_RING_N`;
                ``"auto"`` for the smallest dimension meeting the 128-bit
                table, the ``standard`` profile's choice) and
                ``gaussian_sampler`` (``"facct"``, the default, or
                ``"rounded"``; see
                :func:`~pyfe4ai.primitives.sampling.scheme_sampler`).
                ``ring_modulus`` must stay ``"prime"``: the opt-in RNS modulus
                is implemented for the MIFE / MCFE family only.
        """
        if config.get("ring_modulus", "prime") != "prime":
            raise FEValidationError("sife/ring_lwe supports ring_modulus 'prime' only")
        super().__init__(config, **kwargs)
        self.gaussian_sampler = scheme_sampler(config, profile=self.security_profile)
        self.eta = config.get("eta", CryptoCONST.SIFE_DEFAULT_ETA)
        self.bound_x = gp.mpz(config.get("bound_x", 4))
        self.bound_y = gp.mpz(config.get("bound_y", 4))
        self.ring_n = resolve_ring_n(config.get("ring_n"), self._params_for)
        self._load_parameters()
        if self.security_profile == STANDARD:
            check_ring_lwe(self.ring_n, self.q, self._params_for(self.ring_n)[1])

    def _bmms21(self, ring_n: int) -> dict:
        """The parameters of :func:`ring_lwe_parameters` for *ring_n* (packing
        factor included, recomputed for every candidate of ``ring_n="auto"``)."""
        return ring_lwe_parameters(self.sec_param, self.eta, self.bound_x, self.bound_y, ring_n)

    def _params_for(self, ring_n: int) -> tuple:
        """``(q, rlwe_width)`` that :meth:`_generate_and_save` derives for *ring_n*."""
        P = self._bmms21(ring_n)
        return P["q"], P["rlwe_width"]

    def _apply_parameters(self, param: dict) -> None:
        record = SIFERingLWERecord.from_dict(param)
        self.p = gp.mpz(record.p)
        self.q = gp.mpz(record.q)
        self.ring_n = int(record.ring_n)
        self.sigma1 = float(record.sigma1)
        self.sigma2 = float(record.sigma2)
        self.sigma3 = float(record.sigma3)
        self.a_seed = record.A_seed
        self.A = seeded_polynomial(self.a_seed, self.q, self.ring_n)

    def _param_verification(self, param: dict) -> bool:
        """The cached record must match the config and the parameters derived
        from it; only the seed of ``a`` is random."""
        if not record_matches(param, {
            "param_version": _record_version(self.eta, self.ring_n), "sec_param": self.sec_param,
            "eta": self.eta, "bound_x": gp.digits(self.bound_x), "bound_y": gp.digits(self.bound_y),
            "ring_n": self.ring_n,
        }):
            return False
        P = self._bmms21(self.ring_n)
        return record_matches(param, {
            "p": gp.digits(P["p"]), "q": gp.digits(P["q"]), "sigma1": P["sigma1"], "sigma2": P["sigma2"],
            "sigma3": P["sigma3"],
        })

    def _generate_and_save(self, param_file: str) -> None:
        P = self._bmms21(self.ring_n)
        self.p, self.q, self.sigma1, self.sigma2, self.sigma3 = P["p"], P["q"], P["sigma1"], P["sigma2"], P["sigma3"]
        self.a_seed = secrets.token_hex(32)
        self.A = seeded_polynomial(self.a_seed, self.q, self.ring_n)

        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(
                SIFERingLWERecord.new(
                    param_version=_record_version(self.eta, self.ring_n),
                    sec_param=self.sec_param,
                    eta=self.eta,
                    ring_n=self.ring_n,
                    bound_x=gp.digits(self.bound_x),
                    bound_y=gp.digits(self.bound_y),
                    p=gp.digits(self.p),
                    q=gp.digits(self.q),
                    sigma1=self.sigma1,
                    sigma2=self.sigma2,
                    sigma3=self.sigma3,
                    A_seed=self.a_seed,
                ).to_dict(),
                f,
            )

    def setup(self) -> None:
        sk = discrete_gaussian_matrix(self.eta, self.ring_n, self.sigma1, sampler=self.gaussian_sampler)
        noise = discrete_gaussian_matrix(self.eta, self.ring_n, self.sigma1, sampler=self.gaussian_sampler)
        pk = []
        for i in range(self.eta):
            pk_i = _poly_mul(self.A, sk[i], self.q)
            pk.append(_poly_add(pk_i, noise[i], self.q))
        self.msk = {"sk": sk}
        self.mpk = {"pk": pk}
        logger.info("SIFE Ring-LWE setup successfully")

    def get_public_parameters(self) -> dict:
        return SIFERingLWEParameters.new(
            A=[gp.digits(v) for v in self.A],
            p=gp.digits(self.p),
            q=gp.digits(self.q),
            eta=self.eta,
            ring_n=self.ring_n,
            bound_x=gp.digits(self.bound_x),
            bound_y=gp.digits(self.bound_y),
            sigma1=self.sigma1,
            sigma2=self.sigma2,
            sigma3=self.sigma3,
            sec_param=self.sec_param,
            gaussian_sampler=self.gaussian_sampler,
            security_profile=self.security_profile,
        ).to_dict()

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Return the encryption key (public key polynomials ``pk``).

        Args:
            nid: Client identifier (unused for single-input schemes).
        """
        return SIFERingLWEEncryptionKey.new(pk=[[gp.digits(v) for v in row] for row in self.mpk["pk"]]).to_dict()

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive a functional decryption key for the given fusion weights.

        Args:
            sid: Session identifier.
            **kwargs: Must include ``credentials`` with ``fusion_weight`` (list of
                int).
        """
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials for SIFE Ring-LWE decryption key generation")
        y = int_vector(
            credentials.get("fusion_weight"), "fusion weight", length=self.eta, bound=self.bound_y
        )
        sk_y = _mat_vec_mul(_transpose(self.msk["sk"]), [gp.mpz(v) for v in y], self.q)
        return SIFERingLWEFunctionalKey.new(sk_y=[gp.digits(v) for v in sk_y], y=y).to_dict()


#: Relative tolerance of :func:`check_packing_covered`: a ``sigma1`` written with 15 significant digits stays
#: within it, while the smallest packing factor above 1 (``sqrt(1 + 1/(4 n))`` for ``n`` MIFE slots and an RNS
#: ``q``, ``F`` being a multiple of 1/4) exceeds 1 by far more for any realistic ``n``.
_SIGMA1_RTOL = 1e-9
#: The public-parameter fields :func:`check_packing_covered` derives from (its verdict is kept for these values).
_PACKING_FIELDS = ("sigma1", "sec_param", "eta", "n", "bound_x", "bound_y", "ring_n", "q_factors", "security_profile")


def check_packing_covered(crypto, pp: dict, derive=None) -> None:
    """Refuse to pack several vectors into one ciphertext under public
    parameters *pp* whose ``sigma1`` is below the one this version derives for
    them (:func:`ring_lwe_parameters`, or *derive*, a function of *pp* that
    returns the derived parameters; up to a relative ``1e-9``): those of
    versions 0.5.0 and earlier with ``eta >= 3``, derived for one vector per
    ciphertext. This applies to public parameters of the ``standard`` profile
    and to those without a ``security_profile`` (versions <= 0.3.0, taken as
    ``standard``); under ``toy`` (no security claim) nothing is refused.
    Their ciphertexts of one vector stay within that derivation's proof, and
    their records still decrypt. The verdict is kept on *crypto* for the
    values of the public-parameter fields it depends on.

    Raises:
        FEKeyError: For such public parameters (set up new keys with this
            version to pack).
    """
    if pp.get("security_profile") == TOY or int(pp.get("eta", 1)) <= 2:
        return
    key = tuple(str(pp.get(field)) for field in _PACKING_FIELDS)
    cached = crypto.__dict__.get("_packing_covered")
    if cached is None or cached[0] != key:
        if derive is None:
            derived = ring_lwe_parameters(
                pp["sec_param"], int(pp["eta"]), gp.mpz(pp["bound_x"]), gp.mpz(pp["bound_y"]), int(pp["ring_n"]))
        else:
            derived = derive(pp)
        cached = crypto._packing_covered = (key, float(pp["sigma1"]) >= derived["sigma1"] * (1 - _SIGMA1_RTOL))
    if not cached[1]:
        raise FEKeyError(
            "these public parameters (eta = {}; standard profile, or versions <= 0.3.0, which record none) have the "
            "widths that versions 0.5.0 and earlier derived for one vector per ciphertext, which do not cover "
            "several vectors in one ciphertext: encrypt one vector per ciphertext, or set up new keys with this "
            "version to pack".format(pp["eta"])
        )


class SIFERingLWE(IPFEAbsCrypto):
    """Crypto operations for Ring-LWE-based single-input inner-product FE."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the SIFE Ring-LWE crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters) and
                optionally ``sk`` (encryption keys); ``gaussian_sampler``: that
                of the encryption noise (default: that of ``pp``, else
                ``"facct"``).
        """
        super().__init__(config, **kwargs)
        self.pp = self.keys["pp"]
        self.gaussian_sampler = scheme_sampler(config, self.pp)
        self.A = [gp.mpz(v) for v in self.pp["A"]]
        if self._has_private_keys():
            self.sk = self.keys["sk"]

    def __getstate__(self) -> dict:
        """Pickling and copying without the key caches (they may hold native
        objects; rebuilt on use)."""
        state = self.__dict__.copy()
        state.pop("_enc_key", None)
        state.pop("_nkey", None)
        return state

    def _encryption_key(self) -> ReferenceKey:
        """This key as the backend reference's
        (:class:`~pyfe4ai.backend.interface.ReferenceKey`: ``pk``, ``NTT(a)``,
        ``[NTT(pk_i)]``, computed once; the transforms are ``None`` without an
        NTT-friendly ``q``)."""
        sk = SIFERingLWEEncryptionKey(self.sk)
        src = (id(sk.pk), id(self.A))
        cache = self.__dict__.get("_enc_key")
        if cache is None or cache[0] != src:
            pk = [[gp.mpz(v) for v in row] for row in sk.pk]
            ring = RingNTT.get(self.pp["q"], self.pp["ring_n"])
            hats = (None, None) if ring is None else (ring.forward(self.A), [ring.forward(row) for row in pk])
            key = ReferenceKey(self.A, pk, None, gp.mpz(self.pp["q"]) // gp.mpz(self.pp["p"]), ring, *hats)
            cache = self._enc_key = (src, (sk.pk, self.A), key)
        return cache[2]

    def _native_key(self):
        """The native encryption key (``NTT(a)``, ``NTT(pk_i)``, ``Delta``;
        :meth:`~pyfe4ai.backend.interface.Ring.encryption_key`), or ``None``
        when the backend's reference encrypts (a Python ring, widths or a
        sampler the native code does not reproduce, a malformed key)."""
        ring = backend.ring(self.pp["q"], self.pp["ring_n"])
        if not ring.samples_natively(self.pp["sigma2"], self.pp["sigma3"], sampler=self.gaussian_sampler):
            return None
        sk = SIFERingLWEEncryptionKey(self.sk)
        src = (id(sk.pk), id(self.A))
        cached = self.__dict__.get("_nkey")
        if cached is None or cached[0] is not ring or cached[1] != src:
            try:
                pk, delta = sk.pk, gp.mpz(self.pp["q"]) // gp.mpz(self.pp["p"])
            except (TypeError, ValueError, OverflowError):
                nkey = None  # malformed: the reference reports it
            else:
                nkey = ring.encryption_key(self.A, pk, None, delta)
            cached = self._nkey = (ring, src, nkey)
        return cached[2]

    def encrypt(self, matrix_pt: list[list[int]]) -> dict:
        """Encrypt up to ``ring_n`` vectors at once (BMMS21 Remark 1): a matrix
        of ``eta`` rows, one per coordinate, whose ``k`` columns are the
        vectors.

        Returns:
            The ciphertext (``SIFERingLWECiphertext``: ``ct0``, ``ct1`` and the
            number of vectors ``k``).

        Raises:
            FEKeyError: If the public parameters or the encryption key are
                missing, or for several vectors under public parameters of the
                ``standard`` profile (or of none) whose ``sigma1`` was derived
                for one vector per ciphertext (versions 0.5.0 and earlier,
                ``eta >= 3``; see :func:`check_packing_covered`).
            FEValidationError: If the matrix is not a list of ``eta`` rows of
                ``k`` integers (``1 <= k <= ring_n``), or an entry exceeds
                ``bound_x``.
        """
        if not self._has_public_parameters():
            raise FEKeyError("no public parameters provided for encryption")
        if not self._has_private_keys():
            raise FEKeyError("no encryption key provided")
        if not isinstance(matrix_pt, list) or not matrix_pt or not isinstance(matrix_pt[0], list):
            raise FEValidationError("plaintext matrix must be a list of rows")
        if len(matrix_pt) != self.pp["eta"]:
            raise FEValidationError("invalid plaintext row count")
        k = len(matrix_pt[0])
        if not 0 < k <= self.pp["ring_n"]:
            raise FEValidationError("plaintext column count must be 1..ring_n")
        if k > 1:
            check_packing_covered(self, self.pp)
        matrix_pt = [
            int_vector(row, "plaintext row", length=k, bound=int(self.pp["bound_x"]))
            for row in matrix_pt
        ]

        ring_n = self.pp["ring_n"]
        # a dict, then eta rows of ring_n values (else IndexError / ValueError deep in a backend)
        self._check_private_key()
        check_key_rows({"pk": SIFERingLWEEncryptionKey(self.sk).get("pk")}, self.pp["eta"], ring_n, "pk")
        # ct0_i = pk_i r + e_i + Delta x_i, ct1 = a r + e: the backend's encryption
        # (natively, or its reference: the draws r, the noise rows, e, in that order)
        ring = backend.ring(self.pp["q"], ring_n)
        ct0, ct1 = ring.encrypt_rows(
            self._native_key(), self._encryption_key, [row + [0] * (ring_n - k) for row in matrix_pt],
            self.pp["eta"], (self.pp["sigma2"], self.pp["sigma3"]), self.gaussian_sampler, False,
        )
        return SIFERingLWECiphertext.new(ct0=ct0, ct1=ct1, k=k).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list):
        """Decrypt ciphertexts and recover the inner product.

            Args:
                dct_ct: Ciphertext dict (or dict of per-client ciphertexts).
                dk: Functional decryption key.
                fusion_weight: Fusion weight vector (or dict of per-client weight vectors).
        """
        if not dk:
            raise FEKeyError("no decryption key provided")
        y = int_vector(
            fusion_weight, "fusion weight", length=self.pp["eta"], bound=int(self.pp["bound_y"])
        )
        if y != SIFERingLWEFunctionalKey(dk).get("y"):
            raise FESchemeError("fusion weights differ from those of the decryption key")

        q = gp.mpz(self.pp["q"])
        p = gp.mpz(self.pp["p"])
        ring_n = self.pp["ring_n"]
        ct = SIFERingLWECiphertext(dct_ct)
        ct0 = [[gp.mpz(v) for v in row] for row in ct.ct0]
        ct1 = [gp.mpz(v) for v in ct.ct1]
        sk_y = [gp.mpz(v) for v in SIFERingLWEFunctionalKey(dk).sk_y]
        k = int(ct.k)
        if (
            len(ct0) != len(y) or any(len(row) != ring_n for row in ct0)
            or len(ct1) != ring_n or len(sk_y) != ring_n or not 0 < k <= ring_n
        ):
            raise FEValidationError("ciphertext does not match the parameters")

        # sum_i y_i ct0_i mod q (natively where the extension applies, the same values)
        lhs = [gp.mpz(v) for v in backend.ring(q, ring_n).lincomb(ct0, y)]
        rhs = _poly_mul(ct1, sk_y, q)
        values = _decode_vector(_poly_add(lhs, _poly_neg(rhs, q), q), p, q, k)
        bound = len(y) * int(self.pp["bound_x"]) * int(self.pp["bound_y"])
        if any(abs(v) > bound for v in values):
            logger.error("inner product out of bound (wrong key or ciphertext?)")
            warn_at_caller("inner product out of bound (wrong key or ciphertext?)")
            return None
        return values

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError()

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Compute inner products on encrypted ndarray ciphertexts.

            Args:
                dict_ndarray_ct: Encrypted ndarray ciphertexts (list or dict).
        """
        raise NotImplementedError()

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Decrypt encrypted ndarray ciphertexts element-wise.

            Args:
                dict_ndarray_ct: Encrypted ndarray ciphertexts (list or dict).
        """
        raise NotImplementedError()
