"""
Identity-Based Inner-Product Functional Encryption over Pairings, random-oracle model
| "Tight Adaptive Simulation Security for Identity-based Inner-Product FE in the
| (Quantum) Random Oracle Model"
| By Tenma Edamura and Atsushi Takayasu, PKC 2025 (ePrint 2025/398) -- Sec. 5,
| the DBDH scheme Pi_DBDH, here in an asymmetric (type-3) pairing group.

* type:     identity-based encryption of a vector ``x``; a functional key for
  an identity ``id`` and a vector ``y`` opens ``<x, y>`` of the ciphertexts
  made for ``id`` and of no other identity's
* setting:  BLS12-381 only (RFC 9380 hashing into G1), random oracle
* status:   experimental (registry): the port to a type-3 group is ours,
  checked here, not externally reviewed

The scheme (ET25 Sec. 5.2, written for a symmetric group ``e: G x G -> GT``)
placed in ``e: G1 x G2 -> GT``:

* Setup:  generators ``g1``, ``g2``; ``a, b`` uniform and nonzero;
  ``h1 = g2^a`` (G2), ``h2 = g1^b`` (G1); a PRF key ``k``. The public
  parameters are ``(g1, g2, h1, h2)``, the master key ``(a, k)``.
* ``H(id) = (H(id)_1, ..., H(id)_eta)`` in ``G1^eta``: one RFC 9380
  ``hash_to_curve`` (suite ``BLS12381G1_XMD:SHA-256_SSWU_RO_``, DST
  :data:`DST_H`) per coordinate, of :func:`h_message`.
* Enc(id, x):  ``s`` uniform and nonzero; ``C = g2^s``,
  ``D = e(h2, h1)^s`` and ``E_l = e(g1, g2)^(x_l) e(H(id)_l, h1)^s``.
* KeyGen(id, y):  ``r_id = f_k(id)`` in ``Z_p^eta``;
  ``sigma = prod_l (H(id)_l h2^(-r_l))^(a y_l)`` (G1) and
  ``kappa = <r_id, y> mod p``; the key is ``(y, sigma, kappa)``.
* Dec:  ``prod_l E_l^(y_l) / (e(sigma, C) D^kappa) = e(g1, g2)^<x, y>``, and
  a bounded discrete log in the fixed base ``e(g1, g2)``.

**Security.** ET25 Thm. 3 proves the symmetric scheme AD-SIM secure (adaptive
simulation security: one challenge ciphertext, keys asked before and after
it, for any identities) in the random-oracle model, tightly:
``Adv <= Adv_PRF + Adv_DBDH``, up to negligible terms. The proof carries over
to the type-3 placement here, step by step, under the assumption we call
**DBDH-a12**: given ``(g1, g2, g1^a, g2^a, g1^b, g2^c)``, ``e(g1, g2)^(abc)``
is indistinguishable from a uniform element of GT. ``a`` is needed in both
groups: the reduction answers key queries with ``(g1^a)^(<t_id, y>)`` in G1
(the group of the keys), and builds ``h1 = g2^a`` and the challenge in G2.
DBDH-a12 is implied by the DBDH problem with all three exponents in both
groups, and it is hard in the generic bilinear group model. It is an
assumption of this port, not of the paper. The proof is in the classical random-oracle model (ET25 proves
only its lattice scheme of Sec. 4 in the quantum one), and pairings are not
post-quantum.

The notion is simulation security for **one** challenge ciphertext; several
ciphertexts are covered in the indistinguishability sense for challenges of
one identity (AD-SIM implies AD-IND only there: the ciphertext names its
identity), with the loss of a hybrid argument. The adversary chooses
identities adaptively.

**The hashes of the coordinates must be independent.** The proof programs
every ``H(id)_l`` separately. Coordinates whose points are related by known
exponents (``H(id)_2 = H(id)_1^2``, say) let anyone compute
``E_1^2 / E_2 = e(g1, g2)^(2 x_1 - x_2)`` without a key. Each coordinate is
therefore its own ``hash_to_curve`` call, with its index in the input.

Limits of the model, which the documentation repeats:

* Ciphertexts are not authenticated and the proof is against eavesdroppers
  only (CPA); ``C, D, E`` can be re-randomised (``C g2^t, D e(h2, h1)^t,
  E_l e(H(id)_l, h1)^t``) and mauled (multiply ``E_l`` by ``e(g1, g2)^d``).
* No anonymity: a ciphertext names its identity, and a key of another
  identity is refused with :class:`~pyfe4ai.core.exceptions.FEKeyError`.
  Its elements also depend on ``H(id)``, so the field cannot simply be
  changed: a ciphertext whose identity field is edited does not decrypt.
* Key escrow: the key generator holds ``(a, k)`` and issues keys for any
  identity. Keys of one identity are deterministic in ``y`` (the same
  ``r_id`` for every key of that identity, as the proof needs).
* Keys reveal ``y`` and ``kappa``, as in the paper.

Sizes (BLS12-381; 48 bytes per G1, 96 per G2, 576 per GT element, before the
text encoding of the records): a ciphertext holds one G2 and ``eta + 1`` GT
elements (``96 + 576 (eta + 1)`` bytes), a key one G1 element and one scalar,
the public parameters two G1 and two G2 elements. Encryption for an identity
first computes ``e(H(id)_l, h1)`` (``eta`` hashes and pairings), kept for
up to :data:`MAX_CACHED_IDENTITIES` identities and :data:`MAX_CACHED_ELEMENTS`
elements per crypto object; then ``eta + 1``
exponentiations in GT. Decryption costs one pairing, a multi-exponentiation
in GT and a discrete log with a cached table (``eta * bound_x * bound_y`` at
most ``2^48``). Neither path is constant-time.

Deviations:

* Type 3 instead of type 1, as above (``H``, ``h2``, ``sigma`` in G1;
  ``C``, ``h1`` in G2), with DBDH-a12 instead of DBDH.
* ``x_i`` and ``y_i`` may be negative within their bounds; the discrete log
  covers ``|<x, y>| <= eta bound_x bound_y``.
* ``a``, ``b`` and ``s`` are drawn nonzero (statistical distance ``3 / p``).
* ``H`` takes the ``pp_binding`` of the public parameters, the identity and
  the coordinate (:func:`h_message`): each setup has an oracle of its own.
* The PRF is SHAKE-256 of the key and the identity, 64 bytes per coordinate
  reduced mod ``p``; the key is a uniform scalar of the group, written as 32
  bytes.
"""

from __future__ import annotations

import json
import logging

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core import versions
from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.pairing import IBPairingROMCiphertext
from pyfe4ai.core.formats.pairing import IBPairingROMFunctionalKey
from pyfe4ai.core.formats.pairing import IBPairingROMParameters
from pyfe4ai.core.formats.pairing import IBPairingROMRecord
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing import bls12_381
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, GT, ZR, PairingGroup
from pyfe4ai.primitives.pairing.pairing_backend import multi_pair_prepared, multiexp, multiexp_many, pair
from pyfe4ai.primitives.pairing.pairing_backend import pow_many, prepare_g2, require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_dlog_limit, check_length, check_marker, copy_parameters
from pyfe4ai.schemes.common.ac_codec import decimal, positive_int, read_elements, read_record
from pyfe4ai.schemes.common.ac_codec import require_fields, scalar, serialize_vec
from pyfe4ai.schemes.common.ib_identity import PRF_KEY_BYTES, check_same_identity, identity_bytes
from pyfe4ai.schemes.common.ib_identity import issuable_identity, length_prefixed, prf_scalars

logger = logging.getLogger(__name__)

#: Version marker of the construction (public parameters ``construction``; :mod:`pyfe4ai.core.versions`).
CONSTRUCTION = versions.IB_PAIRING_ROM_CONSTRUCTION
_PP_DOMAIN = b"pyfe4ai/sife/ib-pairing-rom/pp-binding/v1|"
#: The RFC 9380 DST of ``H`` (suite ``BLS12381G1_XMD:SHA-256_SSWU_RO_``).
DST_H = b"PYFE4AI-V1-IBIPFE-ET25-S5-H_BLS12381G1_XMD:SHA-256_SSWU_RO_"
#: Domain of the PRF ``f_k`` that gives ``r_id``.
DOMAIN_R = b"pyfe4ai/sife/ib-pairing-rom/r-id/v1|"
_DEFAULT_ETA = 5
#: The largest ``eta`` (a ciphertext holds ``eta + 1`` GT elements of 576 bytes).
MAX_ETA = 4096
#: Identities whose ``H(id)`` (key generator) or ``e(H(id)_l, h1)`` (crypto object) an object keeps, at most ...
MAX_CACHED_IDENTITIES = 64
#: ... and group elements in all (``eta`` per identity): for a large ``eta`` fewer identities, one at least.
MAX_CACHED_ELEMENTS = 6400


def h_message(pp_binding: str, identity: str, coordinate: int) -> bytes:
    """The input of ``H(id)_l``: ``bytes(pp_binding) || bytes(id) || u32(l)``, each ``bytes(.)`` length-prefixed
    (``u32``, big-endian), ``l`` from 1 to ``eta``."""
    return length_prefixed(pp_binding.encode("ascii")) + length_prefixed(identity_bytes(identity)) + \
        coordinate.to_bytes(4, "big")


def hash_identity(group, pp_binding: str, identity: str, eta: int) -> list:
    """``H(id) = (H(id)_1, ..., H(id)_eta)``, one ``hash_to_curve`` into G1 per coordinate."""
    return [group.hash(h_message(pp_binding, identity, coordinate), G1, dst=DST_H)
            for coordinate in range(1, eta + 1)]


def _bls_group(name) -> PairingGroup:
    """BLS12-381 for *name*, which must name it; ``FEValidationError`` for any other group."""
    if type(name) is not str or name.upper().replace("_", "-") != bls12_381.NAME:
        raise FEValidationError("sife/ib_pairing_rom runs on BLS12-381 only (RFC 9380 hashing into G1), got {}".format(
            clip(repr(name))))
    require_pairing_backend(bls12_381.NAME)
    return PairingGroup(bls12_381.NAME)


def _check_limits(eta: int, bound_x: int, bound_y: int) -> None:
    if eta > MAX_ETA:
        raise FEValidationError("eta must be at most {} (a ciphertext holds eta + 1 GT elements)".format(MAX_ETA))
    check_dlog_limit(eta, bound_x, bound_y)


class _Cache(dict):
    """A dict of at most ``capacity`` entries of ``eta`` elements each (:func:`_capacity`): full, it is emptied
    before the next one."""

    def __init__(self, eta: int = 1) -> None:
        super().__init__()
        self.capacity = _capacity(eta)

    def put(self, key, value):
        if len(self) >= self.capacity:
            self.clear()
        self[key] = value
        return value


def _capacity(eta: int) -> int:
    """The identities a cache keeps: :data:`MAX_CACHED_IDENTITIES`, fewer if they would hold more than
    :data:`MAX_CACHED_ELEMENTS` elements, and one at least."""
    return max(1, min(MAX_CACHED_IDENTITIES, MAX_CACHED_ELEMENTS // eta))


class SIFEIBPairingROMKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the identity-based IPFE of ET25 Sec. 5 (type-3 port, random oracle)."""

    _scheme_type = CryptoCONST.TYPE_SIFE_IB_PAIRING_ROM
    _config_only_record = True  # the record holds the configuration only (see ParameterCacheMixin)

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``eta`` (default 5,
                at most 4096), ``bound_x``, ``bound_y`` (default 16;
                ``eta * bound_x * bound_y`` at most ``2^48``) and
                ``pairing_group_param`` (BLS12-381 only, the default).

        Raises:
            FEValidationError: For another group, or a limit that is not a
                positive int or is too large.
        """
        super().__init__(config, **kwargs)
        self.pairing_group_param = config.get("pairing_group_param", bls12_381.NAME)
        _bls_group(self.pairing_group_param)
        self.eta = positive_int(config.get("eta", _DEFAULT_ETA), "eta")
        self.bound_x = positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = positive_int(config.get("bound_y", 16), "bound_y")
        _check_limits(self.eta, self.bound_x, self.bound_y)
        self.pp = None
        self.msk = None
        self._h = _Cache(self.eta)
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = _bls_group(self.pairing_group_param)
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
            json.dump(IBPairingROMRecord.new(**self._record_fields()).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        """Draw ``g1``, ``g2``, ``a``, ``b`` and the PRF key; publish ``(g1, g2, g2^a, g1^b)``, keep ``(a, k)``."""
        group = self.group
        g1 = group.random(G1)
        g2 = group.random(G2)
        a = int(random_nonzero_zr(group))
        b = int(random_nonzero_zr(group))
        prf_key = int(group.random(ZR)).to_bytes(PRF_KEY_BYTES, "big")
        h1 = pow_many(g2, [a], group)[0]
        h2 = pow_many(g1, [b], group)[0]
        g1_s, h2_s = serialize_vec(group, [g1, h2])
        g2_s, h1_s = serialize_vec(group, [g2, h1])
        body = IBPairingROMParameters.new(
            eta=self.eta, bound_x=str(self.bound_x), bound_y=str(self.bound_y),
            pairing_group_param=self.pairing_group_param, construction=CONSTRUCTION,
            g1=g1_s, g2=g2_s, h1=h1_s, h2=h2_s,
        ).to_dict()
        self.pp = IBPairingROMParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        self.msk = {"a": gp.digits(gp.mpz(a)), "prf_key": prf_key.hex()}
        self._h = _Cache(self.eta)
        logger.info("SIFE identity-based IPFE (ET25 Sec. 5) setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Identity-based, public-key: encryptors need the public parameters and the identity only."""
        return None

    def _hash(self, identity: str) -> list:
        cached = self._h.get(identity)
        if cached is None:
            cached = self._h.put(identity, hash_identity(self.group, self.pp["pp_binding"], identity, self.eta))
        return cached

    def r_id(self, identity: str) -> list[int]:
        """``r_id = f_k(id)``, the ``eta`` scalars of the identity (the same for every key of it)."""
        if self.msk is None:
            raise FEKeyError("no master key: run setup() first")
        return prf_scalars(DOMAIN_R, bytes.fromhex(self.msk["prf_key"]), identity, self.eta, self.order)

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive the functional key ``(y, sigma, kappa)`` of an identity.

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
            raise FEKeyError("need credentials (identity, fusion_weight) for an sife/ib_pairing_rom key")
        y = int_vector(credentials.get("fusion_weight"), "fusion weight", length=self.eta, bound=self.bound_y)
        identity = issuable_identity(credentials.get("identity"))
        group, order = self.group, self.order
        r = self.r_id(identity)
        kappa = sum(r_l * y_l for r_l, y_l in zip(r, y)) % order
        a = int(self.msk["a"])
        h2 = group.deserialize(self.pp["h2"].encode("ascii"))
        exps = [a * y_l % order for y_l in y] + [(-a * kappa) % order]
        sigma = multiexp(self._hash(identity) + [h2], exps, group)
        return IBPairingROMFunctionalKey.new(
            identity=identity,
            y=[str(value) for value in y],
            sigma=serialize_vec(group, [sigma])[0],
            kappa=str(kappa),
            pp_binding=self.pp["pp_binding"],
        ).to_dict()


class SIFEIBPairingROM(IPFEAbsCrypto):
    """Encryption and decryption of the identity-based IPFE of ET25 Sec. 5 (type-3 port, random oracle)."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters);
                encryption is public-key. The object keeps a copy of ``pp``.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters that do not agree with
                their ``pp_binding``, are malformed, or are degenerate (an
                identity element among ``g1, g2, h1, h2``).
        """
        super().__init__(config, **kwargs)
        pp = self.keys.get("pp") if isinstance(self.keys, dict) else None
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        pp = copy_parameters(pp)        # what is checked below stays what is used
        parameters = read_record(IBPairingROMParameters, pp, "public parameters")
        require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        check_marker(parameters.construction, CONSTRUCTION, "the construction of the public parameters")
        self.group = group = _bls_group(parameters.pairing_group_param)
        self.order = int(group.order())
        self.eta = positive_int(parameters.eta, "eta")
        self.bound_x = positive_int(decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = positive_int(decimal(parameters.bound_y, "bound_y"), "bound_y")
        _check_limits(self.eta, self.bound_x, self.bound_y)
        self.g1, self.h2 = read_elements(group, [parameters.g1, parameters.h2], G1, "g1, h2")
        self.g2, self.h1 = read_elements(group, [parameters.g2, parameters.h1], G2, "g2, h1")
        for element, name in ((self.g1, "g1"), (self.h2, "h2")):
            if element == group.init(G1):
                raise FEValidationError("the public parameters are degenerate: {} is the identity".format(name))
        for element, name in ((self.g2, "g2"), (self.h1, "h1")):
            if element == group.init(G2):
                raise FEValidationError("the public parameters are degenerate: {} is the identity".format(name))
        self.pp = pp
        #: ``e(g1, g2)``, the base of the plaintexts and of the discrete log, and ``e(h2, h1)``.
        self.gt = pair(self.g1, self.g2)
        self.z = pair(self.h2, self.h1)
        self._h1_lines = prepare_g2([self.h1])
        self._bases = _Cache(self.eta)

    def identity_bases(self, identity: str) -> list:
        """``e(H(id)_l, h1)`` for ``l = 1 .. eta`` (computed once per identity, kept for a few)."""
        cached = self._bases.get(identity)
        if cached is None:
            points = hash_identity(self.group, self.pp["pp_binding"], identity, self.eta)
            cached = self._bases.put(identity, multi_pair_prepared([[point] for point in points], self._h1_lines))
        return cached

    def encrypt(self, lst_pt: list, identity: str | None = None) -> dict:
        """Encrypt ``x`` (``eta`` ints, ``|x_i| <= bound_x``) for *identity*.

        Raises:
            FEValidationError: For a missing or malformed identity, or a
                plaintext out of bounds.
        """
        if identity is None:
            raise FEValidationError("sife/ib_pairing_rom encrypts for an identity: encrypt(x, identity=...)")
        identity_bytes(identity)
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        group, order = self.group, self.order
        bases = self.identity_bases(identity)
        s = int(random_nonzero_zr(group))
        c = pow_many(self.g2, [s], group)[0]
        d, *e = multiexp_many([[self.z]] + [[self.gt, base] for base in bases],
                              [[s]] + [[x_l % order, s] for x_l in x], group)
        return IBPairingROMCiphertext.new(
            identity=identity,
            c=serialize_vec(group, [c])[0],
            d=serialize_vec(group, [d])[0],
            e=serialize_vec(group, e),
            pp_binding=self.pp["pp_binding"],
        ).to_dict()

    def _read_key(self, key: IBPairingROMFunctionalKey) -> tuple[list[int], int]:
        """The weights ``y`` and ``kappa`` of *key*, checked."""
        check_length(key.y, self.eta, "y")
        y = [decimal(value, "y") for value in key.y]
        if any(abs(value) > self.bound_y for value in y):
            raise FEValidationError("y has an entry above the limit bound_y = {}".format(self.bound_y))
        return y, scalar(key.kappa, "kappa", self.order)

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list | None = None):
        """Decrypt ``<x, y>`` with a key of the ciphertext's identity.

        Args:
            dct_ct: Ciphertext.
            dk: Functional key.
            fusion_weight: Optional; if given it must be the ``y`` of the key.

        Raises:
            FEKeyError: For a key of another identity than the ciphertext's.
            FEValidationError: For an object made under other public
                parameters, or a malformed one.
            ValueError: If the discrete log is not found: the key and the
                ciphertext do not fit, whatever their fields say (for example
                a ciphertext whose identity field was changed).
        """
        ct = read_record(IBPairingROMCiphertext, dct_ct, "ciphertext")
        key = read_record(IBPairingROMFunctionalKey, dk, "functional key")
        check_binding(self.pp, ct, "ciphertext")
        check_binding(self.pp, key, "functional key")
        require_fields(ct, "ciphertext")
        require_fields(key, "functional key")
        check_same_identity(ct.identity, key.identity)
        identity_bytes(ct.identity)
        y, kappa = self._read_key(key)
        if fusion_weight is not None:
            if int_vector(fusion_weight, "fusion weight", length=self.eta) != y:
                raise FEValidationError("the fusion weight is not the y of the functional key")
        check_length(ct.e, self.eta, "e")
        group, order = self.group, self.order
        (c,) = read_elements(group, [ct.c], G2, "c")
        d, *e = _read_gt(group, [ct.d] + ct.e, "d, e")
        (sigma,) = read_elements(group, [key.sigma], G1, "sigma")
        # prod_l E_l^(y_l) / (e(sigma, C) D^kappa)
        target = multiexp(e + [d, pair(sigma, c)], [y_l % order for y_l in y] + [(-kappa) % order, order - 1],
                          group)
        return bounded_discrete_log_gt(group, self.gt, target, self.eta * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE; use encrypt")

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE")

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helpers are not implemented for the identity-based IPFE")


def _read_gt(group, items, name: str) -> list:
    """*items* as GT elements, or ``FEValidationError`` naming the field *name*."""
    if type(items) is not list or not all(type(item) is str and item.startswith("{}:".format(GT)) for item in items):
        raise FEValidationError("{} must hold serialised elements of GT".format(name))
    return read_elements(group, items, GT, name)
