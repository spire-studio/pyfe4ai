"""
Identity-Based Inner-Product Functional Encryption over Pairings, standard model
| "Tight Adaptive Simulation Security for Identity-based Inner-Product FE in the
| (Quantum) Random Oracle Model"
| By Tenma Edamura and Atsushi Takayasu, PKC 2025 (ePrint 2025/398) -- Sec. 3,
| the transformation from AD-IND to AD-SIM, applied to
| "Inner-Product Functional Encryption with Fine-Grained Access Control"
| By Michel Abdalla, Dario Catalano, Romain Gay and Bogdan Ursu, ASIACRYPT 2020
| (ePrint 2020/577) -- Sec. 3.2 Fig. 7 with the identity-based function
| encoding of App. C.1.

* type:     identity-based encryption of a vector ``x``; a functional key for
  an identity ``id`` and a vector ``y`` opens ``<x, y>`` of the ciphertexts
  made for ``id`` and of no other identity's
* setting:  asymmetric pairing group (default BLS12-381), SXDH, standard model
* status:   experimental (registry): ET25 states this composition (Sec. 1.2
  and the row "Section 3 + ACGU20" of its Table 1); the condition it needs
  (below) is checked here, and the code is not externally reviewed

**The inner scheme** is ACGU20 Fig. 7 (:mod:`pyfe4ai.schemes.common.acgu20_fig7`)
in dimension ``d = eta + 1`` with the function encoding of App. C.1: the
variables ``w0`` (a scalar), ``w1`` and ``w2`` (``d`` entries each);

* ``EncCt(x^, id)``:  ``C^T w = w0 x^ + w1 + id w2``, one column per coordinate;
* ``EncKey(y^, id')``:  ``K^T w = y^^T (w1 + id' w2)``, one column;
* ``Decode``:  ``(y^, -1)`` when ``id = id'``.

So a ciphertext is ``c1 = [a s]_1`` and ``c_x[k] = [s (x^_k W_0 + W_(w1,k) +
id W_(w2,k))^T a]_1`` (three elements of G1 each), a key ``k1 = [b r]_2``,
``k3 = [W_0 b r]_2`` and ``k_id = [r sum_k y^_k (W_(w1,k) + id W_(w2,k))
b]_2``, and ``e(prod_k c_x[k]^(y^_k), k1) / e(c1, k_id) = e(c1, k3)^<x^, y^>``.
An identity (a str) is mapped to ``Z_p`` by :func:`identity_scalar`.

**The transformation** (ET25 Sec. 3): encrypt ``x^ = (x, 0)``; the key for
``(id, y)`` is the inner key for ``y^ = (y, t)`` with ``t = <r_id, y> mod p``
and ``r_id = f_k(id)`` from a PRF of the master key, so that every key of an
identity uses the same ``r_id``. Then ``<x^, y^> = <x, y>``.

**Security.** ACGU20 Thm. 3.6 proves Fig. 7 AD-IND (one challenge ciphertext,
keys before and after it; both challenge messages of one identity, which the
ciphertext reveals) from SXDH for any function encoding that meets its
Def. 3.5, with ``Adv <= Adv_DDH(G1) + 4 Q Adv_DDH(G2)`` for ``Q`` keys plus a
statistical term. ET25 Thm. 1 turns an AD-IND IBIPFE of dimension ``eta + 1``
over ``Z_p`` into an AD-SIM one of dimension ``eta`` (adaptive simulation
security, one challenge ciphertext, identities chosen adaptively), with the
PRF's advantage added. Its hypothesis, AD-IND as ET25 Def. 2 defines it, also
asks for challenges of two identities (anonymity), which Fig. 7 does not give;
its proof uses AD-IND only for one identity (Game 3 to 4: ``(x, 0)`` against
``(x^, 1)`` for ``id*``), which Thm. 3.6 covers. ET25 Sec. 1.2 and Table 1
state the result: AD-SIM in the standard model. With the identities mapped
to ``Z_p`` by a hash (:func:`identity_scalar`), two identities of one scalar
share their keys, so the bound is ``Adv <= Adv_PRF + Adv_CR(identity_scalar) +
Adv_DDH(G1) + 4 Q Adv_DDH(G2) + (Q + 2) / p``. The composition needs C.1 to
meet Def. 3.5 for every vector of ``Z_p^(eta+1)`` (the simulator encrypts
``(x^, 1)`` with ``x^`` anywhere in ``Z_p^eta``, and ``t`` is any element of
``Z_p``) and with ``w0`` revealed (every key of Fig. 7 holds ``k3 = [W_0
k1]_2``); the papers state neither, and both hold (``v^T (C|K|e_0)`` is
uniform on the row space of ``(C|K|e_0)``, and the row spaces for ``x0`` and
``x1`` agree whenever the key's identity differs or ``<x0 - x1, y^> = 0 mod
p``), which the tests check.

Printed slips of App. C.1, read as intended: ``Param`` gives ``|sk| = n + 1``
for one column of ``K``; the condition of ``Decode`` reads ``x^T y = 0`` for
``id = id'``.

Limits of the model, which the documentation repeats:

* Ciphertexts are not authenticated, and the proof is against eavesdroppers
  only (CPA); raising every element of a ciphertext to one power gives another
  ciphertext of the same plaintext for the same identity.
* No anonymity: a ciphertext names its identity, and a key of another
  identity is refused with :class:`~pyfe4ai.core.exceptions.FEKeyError`; the
  elements depend on the identity, so a ciphertext whose identity field is
  edited does not decrypt.
* Key escrow: the key generator holds the master key and issues keys for any
  identity.
* Keys reveal ``y`` and ``t``, as in the paper.

Sizes (BLS12-381, 48 bytes per element of G1, 96 per element of G2, before
the text encoding of the records): a ciphertext holds ``2 + 3 (eta + 1)``
elements of G1, a key seven elements of G2 and ``t``, the public parameters
``2 + 3 (2 eta + 3)`` elements of G1 (linear in ``eta``, independent of the
identities). Decryption ends with a discrete log in the base ``e(c1, k3)``,
new for every ciphertext and key, so no table is kept: its cost grows with the
square root of ``eta bound_x bound_y``, limited to ``2^36`` as in
``sife/cp_ab_pairing_adaptive``. Neither path is constant-time.

Deviations:

* ``a = (1, a2)``, ``s``, ``r`` and ``a2`` drawn nonzero (statistical
  distance ``(Q + 2) / p``), the master key kept as scalars, as in
  ``sife/cp_ab_pairing_adaptive``.
* ``x_i`` and ``y_i`` may be negative within their bounds; the discrete log
  covers ``|<x, y>| <= eta bound_x bound_y``.
* The identity map is SHAKE-256 (64 bytes reduced mod ``p``) of the
  ``pp_binding`` and the identity; two identities with the same scalar would
  share keys, which takes a collision of the map (about ``2^127`` work).
* The PRF is SHAKE-256 of the key and the identity, 64 bytes per coordinate
  reduced mod ``p``; the key is a uniform scalar of the group, written as 32
  bytes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging

from pyfe4ai._validation import int_vector
from pyfe4ai.core import versions
from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.pairing import IBPairingCiphertext
from pyfe4ai.core.formats.pairing import IBPairingFunctionalKey
from pyfe4ai.core.formats.pairing import IBPairingParameters
from pyfe4ai.core.formats.pairing import IBPairingRecord
from pyfe4ai.core.versions import record_matches
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, ZR, PairingGroup
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.schemes.common import acgu20_fig7 as fig7
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_length, check_marker, decimal, load_group, positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements, read_record, require_fields, scalar
from pyfe4ai.schemes.common.ib_identity import PRF_KEY_BYTES, check_same_identity, identity_bytes
from pyfe4ai.schemes.common.ib_identity import issuable_identity, length_prefixed, prf_scalars
from pyfe4ai.schemes.sife.cp_ab_pairing_adaptive import check_adaptive_dlog_limit

logger = logging.getLogger(__name__)

#: Version marker of the construction (public parameters ``construction``; :mod:`pyfe4ai.core.versions`).
CONSTRUCTION = versions.IB_PAIRING_CONSTRUCTION
_PP_DOMAIN = b"pyfe4ai/sife/ib-pairing/pp-binding/v1|"
#: Domain of the map of an identity to ``Z_p``.
DOMAIN_ID = b"pyfe4ai/sife/ib-pairing/identity/v1|"
#: Domain of the PRF ``f_k`` that gives ``r_id``.
DOMAIN_R = b"pyfe4ai/sife/ib-pairing/r-id/v1|"
_DEFAULT_ETA = 5
#: The largest ``eta`` (the public parameters hold ``2 + 3 (2 eta + 3)`` elements of G1).
MAX_ETA = 4096


def identity_scalar(pp_binding: str, identity: str, order: int) -> int:
    """The identity in ``Z_p``: ``SHAKE-256(DOMAIN_ID || bytes(pp_binding) || bytes(id))``, 64 bytes, mod *order*;
    each ``bytes(.)`` length-prefixed (``u32``, big-endian)."""
    data = DOMAIN_ID + length_prefixed(pp_binding.encode("ascii")) + length_prefixed(identity_bytes(identity))
    return int.from_bytes(hashlib.shake_256(data).digest(64), "big") % order


class Layout:
    """The variables of the function encoding of App. C.1 in dimension ``eta + 1``, by index."""

    def __init__(self, eta: int) -> None:
        self.eta = eta
        self.dim = eta + 1
        self.count = 1 + 2 * self.dim

    w0 = 0

    def w1(self, k: int) -> int:
        return 1 + k

    def w2(self, k: int) -> int:
        return 1 + self.dim + k

    def ciphertext_columns(self, x_hat: list[int], ident: int, order: int) -> list[list[tuple[int, int]]]:
        """``EncCt(x^, id)``: the column ``x^_k w0 + w1_k + id w2_k`` for each coordinate (zero terms left out)."""
        return [([(self.w0, x_k % order)] if x_k % order else []) + [(self.w1(k), 1), (self.w2(k), ident % order)]
                for k, x_k in enumerate(x_hat)]

    def key_entry(self, y_hat: list[int], ident: int, order: int) -> list[tuple[int, int]]:
        """``EncKey(y^, id)``: the one column ``sum_k y^_k (w1_k + id w2_k)`` (zero terms left out)."""
        entry = []
        for k, y_k in enumerate(y_hat):
            if y_k % order:
                entry += [(self.w1(k), y_k % order), (self.w2(k), ident * y_k % order)]
        return entry


def _check_limits(eta: int, bound_x: int, bound_y: int) -> None:
    if eta > MAX_ETA:
        raise FEValidationError("eta must be at most {} (the public parameters grow linearly in eta)".format(MAX_ETA))
    check_adaptive_dlog_limit(eta, bound_x, bound_y)


class SIFEIBPairingKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7 (App. C.1)."""

    _scheme_type = CryptoCONST.TYPE_SIFE_IB_PAIRING
    _config_only_record = True  # the record holds the configuration only (see ParameterCacheMixin)

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``eta`` (default 5,
                at most 4096), ``bound_x``, ``bound_y`` (default 16;
                ``eta * bound_x * bound_y`` at most ``2^36``) and
                ``pairing_group_param`` (asymmetric group, default
                ``"BLS12-381"``).

        Raises:
            FEValidationError: For a symmetric group, or a limit that is not a
                positive int or is too large.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        self.eta = positive_int(config.get("eta", _DEFAULT_ETA), "eta")
        self.bound_x = positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = positive_int(config.get("bound_y", 16), "bound_y")
        _check_limits(self.eta, self.bound_x, self.bound_y)
        self.layout = Layout(self.eta)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        load_group(self.pairing_group_param)    # FEValidationError for a name that is no group, or a symmetric one
        self.pp = None
        self.msk = None
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = int(self.group.order())

    def _record_fields(self) -> dict:
        return {
            "sec_param": self.sec_param, "eta": self.eta, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "pairing_group_param": self.pairing_group_param,
            "construction": CONSTRUCTION,
        }

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, self._record_fields())

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(IBPairingRecord.new(**self._record_fields()).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        """Draw Fig. 7's ``a``, ``b`` and ``W_i`` for the ``2 eta + 3`` variables of C.1, and the PRF key."""
        group = self.group
        g1, g2, a, b, w_a, w_b = fig7.draw_master(group, self.layout.count)
        prf_key = int(group.random(ZR)).to_bytes(PRF_KEY_BYTES, "big")
        a_elements, w_a_elements = fig7.public_parameters(group, g1, a, w_a)
        body = IBPairingParameters.new(
            eta=self.eta, bound_x=str(self.bound_x), bound_y=str(self.bound_y),
            pairing_group_param=self.pairing_group_param, construction=CONSTRUCTION,
            a=a_elements, w_a=w_a_elements,
        ).to_dict()
        self.pp = IBPairingParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        self.msk = dict(fig7.master_key(group, g2, b, w_b), prf_key=prf_key.hex())
        logger.info("SIFE identity-based IPFE (ET25 Sec. 3 over ACGU20 Fig. 7) setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Identity-based, public-key: encryptors need the public parameters and the identity only."""
        return None

    def r_id(self, identity: str) -> list[int]:
        """``r_id = f_k(id)``, the ``eta`` scalars of the identity (the same for every key of it)."""
        if self.msk is None:
            raise FEKeyError("no master key: run setup() first")
        return prf_scalars(DOMAIN_R, bytes.fromhex(self.msk["prf_key"]), identity, self.eta, self.order)

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive the functional key of an identity: the inner key of ``y^ = (y, <r_id, y>)``.

        Args:
            sid: Session identifier (unused by the scheme).
            **kwargs: Must include ``credentials`` with ``identity`` (a str the
                key centre of :mod:`pyfe4ai.ac` may add) and ``fusion_weight``
                (``eta`` ints, ``|y_i| <= bound_y``).

        Raises:
            FEKeyError: Before :meth:`setup`, or without credentials.
            FEValidationError: For an identity that may not be issued, or
                weights out of bounds.
        """
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before deriving a functional key")
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials (identity, fusion_weight) for an sife/ib_pairing key")
        y = int_vector(credentials.get("fusion_weight"), "fusion weight", length=self.eta, bound=self.bound_y)
        identity = issuable_identity(credentials.get("identity"))
        group, order, layout = self.group, self.order, self.layout
        t = sum(r_l * y_l for r_l, y_l in zip(self.r_id(identity), y)) % order
        ident = identity_scalar(self.pp["pp_binding"], identity, order)
        r = int(random_nonzero_zr(group))
        entry = layout.key_entry(y + [t], ident, order)
        elements = fig7.key_elements(group, self.msk, fig7.key_exponents(self.msk, r, order, [entry]))
        return IBPairingFunctionalKey.new(
            identity=identity,
            y=[str(value) for value in y],
            t=str(t),
            k1=elements[0:3],
            k3=elements[3:5],
            k_id=elements[5:7],
            pp_binding=self.pp["pp_binding"],
        ).to_dict()


class SIFEIBPairing(IPFEAbsCrypto):
    """Encryption and decryption of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7 (App. C.1)."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters);
                encryption is public-key. The object keeps a copy of ``pp``.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters that do not agree with
                their ``pp_binding``, are malformed, or are degenerate (an
                identity element in ``[a]_1``).
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        pp = self.keys.get("pp") if isinstance(self.keys, dict) else None
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        try:
            pp = copy.deepcopy(pp)      # what is checked below stays what is used
        except Exception as exc:        # deepcopy raises what the __reduce_ex__ of any object raises
            raise FEValidationError("public parameters must be JSON data: {}".format(exc)) from exc
        parameters = read_record(IBPairingParameters, pp, "public parameters")
        require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        check_marker(parameters.construction, CONSTRUCTION, "the construction of the public parameters")
        self.eta = positive_int(parameters.eta, "eta")
        self.bound_x = positive_int(decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = positive_int(decimal(parameters.bound_y, "bound_y"), "bound_y")
        _check_limits(self.eta, self.bound_x, self.bound_y)
        self.layout = Layout(self.eta)
        check_length(parameters.a, 2, "a")
        check_length(parameters.w_a, self.layout.count, "w_a")
        for entry in parameters.w_a:
            check_length(entry, 3, "w_a")
        self.group = load_group(parameters.pairing_group_param)
        self.order = int(self.group.order())
        self.pp = pp
        # every element is read: an encryption reads them all
        self._a = read_elements(self.group, parameters.a, G1, "a")
        if any(element == self.group.init(G1) for element in self._a):
            raise FEValidationError("the public parameters are degenerate: [a]_1 holds the identity")
        self._w_a = fig7.triples(read_elements(self.group, [item for entry in parameters.w_a for item in entry], G1,
                                               "w_a"))

    def encrypt(self, lst_pt: list, identity: str | None = None) -> dict:
        """Encrypt ``x`` (``eta`` ints, ``|x_i| <= bound_x``) for *identity*: the inner ciphertext of ``(x, 0)``.

        Raises:
            FEValidationError: For a missing or malformed identity, or a
                plaintext out of bounds.
        """
        if identity is None:
            raise FEValidationError("sife/ib_pairing encrypts for an identity: encrypt(x, identity=...)")
        identity_bytes(identity)
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        group, order = self.group, self.order
        ident = identity_scalar(self.pp["pp_binding"], identity, order)
        s = int(random_nonzero_zr(group))
        columns, c1 = fig7.encrypt_columns(group, s, self.layout.ciphertext_columns(x + [0], ident, order),
                                           lambda i: self._w_a[i], self._a)
        return IBPairingCiphertext.new(identity=identity, c1=c1, c_x=columns,
                                       pp_binding=self.pp["pp_binding"]).to_dict()

    def _read_key(self, key: IBPairingFunctionalKey) -> tuple[list[int], int]:
        """The weights ``y`` and ``t`` of *key*, checked, and the shapes of its elements."""
        check_length(key.k1, 3, "k1")
        check_length(key.k3, 2, "k3")
        check_length(key.k_id, 2, "k_id")
        check_length(key.y, self.eta, "y")
        y = [decimal(value, "y") for value in key.y]
        if any(abs(value) > self.bound_y for value in y):
            raise FEValidationError("y has an entry above the limit bound_y = {}".format(self.bound_y))
        return y, scalar(key.t, "t", self.order)

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list | None = None):
        """Decrypt ``<x, y>`` with a key of the ciphertext's identity.

        Args:
            dct_ct: Ciphertext.
            dk: Functional key.
            fusion_weight: Optional; if given it must be the ``y`` of the key.

        Raises:
            FEKeyError: For a key of another identity than the ciphertext's.
            FEValidationError: For an object made under other public
                parameters, a malformed one, or a ciphertext and key whose
                base ``e(c1, k3)`` is the identity.
            ValueError: If the discrete log is not found: the key and the
                ciphertext do not fit, whatever their fields say (for example
                a ciphertext whose identity field was changed).
        """
        ct = read_record(IBPairingCiphertext, dct_ct, "ciphertext")
        key = read_record(IBPairingFunctionalKey, dk, "functional key")
        check_binding(self.pp, ct, "ciphertext")
        check_binding(self.pp, key, "functional key")
        require_fields(ct, "ciphertext")
        require_fields(key, "functional key")
        check_same_identity(ct.identity, key.identity)
        identity_bytes(ct.identity)
        y, t = self._read_key(key)
        if fusion_weight is not None:
            if int_vector(fusion_weight, "fusion weight", length=self.eta) != y:
                raise FEValidationError("the fusion weight is not the y of the functional key")
        check_length(ct.c1, 2, "c1")
        check_length(ct.c_x, self.layout.dim, "c_x")
        for entry in ct.c_x:
            check_length(entry, 3, "c_x")
        group, order = self.group, self.order
        c1 = read_elements(group, ct.c1, G1, "c1")
        c_x = fig7.triples(read_elements(group, [item for entry in ct.c_x for item in entry], G1, "c_x"))
        k1 = read_elements(group, key.k1, G2, "k1")
        k3 = read_elements(group, key.k3, G2, "k3")
        k_id = read_elements(group, key.k_id, G2, "k_id")
        # Decode = (y^, -1): e(prod_k c_x[k]^(y^_k), k1) e(c1, k_id)^(-1) = e(c1, k3)^<x^, y^>
        return fig7.decrypt(group, c1, c_x, [y_k % order for y_k in y] + [t], k1, k3, [k_id], [order - 1],
                            self.eta * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE; use encrypt")

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE")

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE")
