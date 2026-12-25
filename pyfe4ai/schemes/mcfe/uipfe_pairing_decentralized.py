"""
Dynamic Decentralized Unbounded Inner-Product Functional Encryption over Pairings
| "Multi-Client Attribute-Based Unbounded Inner Product Functional Encryption, and More"
| By Subhranil Dutta, Aikaterini Mitrokotsa, Tapas Pal and Jenit Tomy
| (ePrint 2025/423, version 2025-03-05) -- Sec. 7.1 (DD-UIPFE) over the esUIPFE of Sec. 4.1 and the slotted IPFE of
| Lin and Luo (EUROCRYPT 2020, App. A Construction 52), with the all-or-nothing encapsulation of
| Chotard, Dufour-Sans, Gay, Phan and Pointcheval, "Dynamic Decentralized Functional Encryption" (CRYPTO 2020,
| ePrint 2020/197) Sec. 5.2 and a Diffie-Hellman NIKE; ``k = 1``, ``m = 1``.

* type:     dynamic decentralized: no functional-key authority (but a trusted setup, see the deviations). A party
  encrypts a vector of any length for a user set ``U``
  and a label; every party of a user set issues its share of a functional key for the weights of all of them; the
  shares of every party of ``U`` open a key, which decrypts ``sum_{k in U} <x_k, y_k>`` from the ciphertexts of every
  party of ``U`` under one label
* setting:  asymmetric pairing group (default BLS12-381), SXDH, DBDH, random oracles (the hash to ``G2`` of the key
  mask, the hash to ``G1`` of the AoNE), PRFs from SHAKE-256

Each party ``k`` has a NIKE key pair (``g1^a``), an AoNE key pair (``[t]_2``) and a PRF2 seed. For a user set ``U`` its
esUIPFE instance (sIPFE ``(4, 6)``: 20 elements per coordinate or index) comes from ``PRF2(seed, U)``.

* Key share of ``k`` for ``({y_j}_{j in U}, U)``: ``[alpha]_2 = H({y_j}, U)``,
  ``eSK_k = eKeyGen(eMSK_{k,U}, (y_k, alpha, 0))`` (``alpha`` is never known in ``Z_q``: the share of it sits in the
  exponent of ``[alpha]_2``), AoNE-encapsulated under ``(U, {y_j})``.
* Ciphertext of ``k`` for ``(U, L)``: ``s_k = sum_{v in U, v != k} (-1)^(v < k) PRF1(NIKE(k, v), (U, L))``, ``eCT_k =
  eEnc(eMSK_{k,U}, (x_k, s_k, 0))``, AoNE-encapsulated under ``(U, L)``.
* Decryption: the AoNE opens only when every party of ``U`` contributed under the same ``(U, L)`` (ciphertexts) and the
  same ``(U, {y_j})`` (key shares); then ``prod_k eDec(eSK_k, eCT_k) = [sum <x_k, y_k>]_T`` (the masks cancel).

* status:   **experimental**. DMPT25 Thm. 9: selective symmetric IND security (Def. 19: corrupted parties' challenge
  messages equal) from PRFs, a secure NIKE and AoNE and the function hiding of the esUIPFE. The published security
  argument does not cover this construction as printed; the details will be published once the authors have been
  notified (``docs/security.rst``). The scheme as implemented was checked within the project with every ciphertext,
  and which user sets will be complete, fixed before any key: keys issued first, as in federated learning, are outside
  that check. The AoNE of CDSGPP20 Sec. 5.2 is IND-secure under
  DBDH in the random-oracle model (CDSGPP20 Thm. 24); the NIKE is hashed static Diffie-Hellman.

Rules and limits: a party encrypts once under a ``(U, L)``. This object refuses a pair it has used; a second object of
the same party key, or a forked child, does not know of it, so the rule is the party's to keep across objects and
processes. The parties are the ``lst_nid`` registered at setup (a user set is any subset of them that holds the party;
joining after setup is not provided). Every AoNE share ``S_k`` is checked as a BLS signature of the party on the
record's tag, so the user set, label or function a record claims is the one it was made for; the AoNE payloads are
otherwise malleable, and once a set is complete anyone can re-wrap a record under its tag (integrity, not
confidentiality). ``U``, the label and the weights are public, and a party checks them before it contributes (a user
set where it is the only honest party releases its own inner product). The ML adapter does not run this scheme (no
ndarray helpers, user sets chosen per key and per ciphertext; it runs the other ``*_decentralized`` schemes in one
process): use the scheme classes.

Deviations:

* The ``LocalSetup`` of every party runs in the key generator's ``setup``, for the registered parties: that setup is a
  trusted dealer that holds every party's secrets (and could decrypt everything); the scheme has no authority for
  functional keys, not no trusted party.
* ``PRF1``, ``PRF2``, the NIKE key derivation and the AoNE's one-time cipher are SHAKE-256 under domain tags
  (:data:`DD_HASHES`); the esUIPFE instance of ``(k, U)`` draws its master key from SHAKE-256 of ``PRF2(seed, U)``;
  ``H`` to ``G2`` and the AoNE's hash to ``G1`` are RFC 9380 ``hash_to_curve`` under their own tags (on charm groups,
  the group's hash with the tag prefixed).
* The AoNE message is the JSON of the esUIPFE key or ciphertext; the AoNE tag is ``key|U|{y}`` or ``ct|U|L``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import secrets
import sys
import threading

import numpy as np

from pyfe4ai._validation import int_vector
from pyfe4ai.core import forksafe
from pyfe4ai.core.base import IPFEAbsCrypto, IPFEAbsKeyGenerator, ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FEValidationError
from pyfe4ai.core.formats.ab_uipfe import DDUIPFECiphertext, DDUIPFEFunctionalKey, DDUIPFEKeyShare
from pyfe4ai.core.formats.ab_uipfe import DDUIPFEParameters, DDUIPFEPartyKey, DDUIPFERecord
from pyfe4ai.core.ids import as_id, check_id_list, is_id, issued_id
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing import bls12_381 as _bls
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, hash_to_g1, multi_pair, multiexp_many, pair, pow_many
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, PairingGroup, check_asymmetric
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.schemes.common.ab_uipfe import MBAR, SlotIPFE, es_ct_vectors, es_key_vectors, sipfe_length
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_length as _check_length
from pyfe4ai.schemes.common.ac_codec import check_marker as _check_marker
from pyfe4ai.schemes.common.ac_codec import copy_parameters as _copy_parameters
from pyfe4ai.schemes.common.ac_codec import decimal as _decimal
from pyfe4ai.schemes.common.ac_codec import load_group as _load_group
from pyfe4ai.schemes.common.ac_codec import positive_int as _positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements as _elements
from pyfe4ai.schemes.common.ac_codec import read_record as _record
from pyfe4ai.schemes.common.ac_codec import require_fields as _require_fields
from pyfe4ai.schemes.common.ac_codec import scalar as _scalar
from pyfe4ai.schemes.common.ac_codec import serialize_vec as _serialize_vec
from pyfe4ai.schemes.common.ac_decoded import DecodedElementsMixin
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import DEFAULT_MAX_DIM, _by_client, _check_limits, _draw, _index
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import _length_prefixed, read_weights
from pyfe4ai.schemes.mcfe.labels import encode_label

logger = logging.getLogger(__name__)

_PP_DOMAIN = b"pyfe4ai/mcfe/uipfe-dd/pp-binding/v1|"
#: The version marker of every hash of the scheme -- PRF1, PRF2, the instance stream, the NIKE key derivation, the AoNE
#: cipher and the tags of the hashes to the curve.
DD_HASHES = "PYFE4AI-V10-MCFE-UIPFE-DD-SHAKE256-RFC9380"
_DOMAIN = DD_HASHES.encode("ascii") + b"|"
_ALPHA_DST = b"PYFE4AI-V10-MCFE-UIPFE-DD-ALPHA"
_AONE_DST = b"PYFE4AI-V10-MCFE-UIPFE-DD-AONE"
#: The esUIPFE of Sec. 7.1 -- ``n1 = 0``, ``n2 = m + 1``; its sIPFE ``(n1 + 4, 2 n2 + 2)``.
DD_N2 = MBAR + 1
DD_PUB, DD_PRIV = 4, 2 * DD_N2 + 2
#: Group elements per coordinate of a ciphertext and per weighted index of a key share.
DD_LEN = sipfe_length(DD_PUB, DD_PRIV)
_SEED_BYTES = 32
#: Guards the sets of ``(U, L)`` that the party objects have encrypted under (one lock for all objects; renewed in a
#: forked child).
_PAIRS_LOCK = threading.Lock()
forksafe.renew_lock(sys.modules[__name__], "_PAIRS_LOCK")


def _shake(tag: bytes, *parts: bytes, size: int = 64) -> bytes:
    xof = hashlib.shake_256(_DOMAIN + tag)
    for part in parts:
        xof.update(_length_prefixed(part))
    return xof.digest(size)


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _hash_to_g2(group, msg: bytes, dst: bytes):
    """``H(msg)`` in G2: RFC 9380 on BLS12-381; on a charm group its hash of ``dst || "|" || msg`` (*msg* is a hex
    digest here, so it has no NUL byte)."""
    if isinstance(group, _bls.PairingGroup):
        return group.hash(msg, G2, dst=dst)
    return group.hash(dst + b"|" + msg, G2)


class _Stream:
    """``draw(count)``: values of ``[0, order)`` from SHAKE-256 of *key* and a counter (64 bytes each)."""

    def __init__(self, key: bytes, order: int) -> None:
        self.key, self.order, self.counter = key, order, 0

    def __call__(self, count: int) -> list[int]:
        out = []
        for _ in range(count):
            out.append(int.from_bytes(_shake(b"stream|", self.key, self.counter.to_bytes(8, "big")), "big")
                       % self.order)
            self.counter += 1
        return out


def instance_for(seed: bytes, pp_binding: str, users_text: bytes, order: int) -> SlotIPFE:
    """The esUIPFE instance (its sIPFE master key) of a party for a user set: ``eSetup(PRF2(seed, U))``."""
    rt = _shake(b"prf2|", seed, pp_binding.encode("utf-8"), users_text, size=32)
    return SlotIPFE.generate(DD_PUB, DD_PRIV, order, _Stream(rt, order))


def prf1(seed: bytes, pp_binding: str, users_text: bytes, encoded_label: str, order: int) -> int:
    """``PRF1(seed, (U, L))`` in ``Z_order`` (64 bytes modulo the order)."""
    return int.from_bytes(_shake(b"prf1|", seed, pp_binding.encode("utf-8"), users_text,
                                 encoded_label.encode("utf-8")), "big") % order


def nike_seed(group, sk: int, mine: str, other: str) -> bytes:
    """The seed a party shares with another: SHAKE-256 of both NIKE public keys (sorted) and ``other^sk``."""
    point = group.deserialize(other.encode("utf-8")) ** sk
    low, high = sorted([mine, other])
    return _shake(b"nike|", low.encode("utf-8"), high.encode("utf-8"), group.serialize(point), size=_SEED_BYTES)


def _cipher(group, key_element, data: bytes) -> bytes:
    stream = _shake(b"aone-cipher|", group.serialize(key_element), size=len(data))
    return bytes(a ^ b for a, b in zip(data, stream))


class DecentralizedMCFEUIPFEPairingKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Runs ``GlobalSetup`` and the ``LocalSetup`` of every registered party (DMPT25 Sec. 7.1; experimental, see the
    module documentation). There is no master key and no functional-key issuance: the parties issue key shares."""

    _scheme_type = CryptoCONST.TYPE_MCFE_UIPFE_DD
    _config_only_record = True

    def __init__(self, config: dict, **kwargs) -> None:
        """Args: ``config`` with ``n`` (needed), ``lst_nid``, ``bound_x``, ``bound_y``, ``max_dim`` (default 4096)
        and ``pairing_group_param`` (asymmetric, default ``"BLS12-381"``).

        Raises:
            FEConfigError: Without ``n``.
            FEValidationError: For a limit that is not a positive int, ``n * max_dim * bound_x * bound_y`` above the
                discrete-log limit, or a symmetric group.
        """
        n = config.get("n", None)
        if n is None:
            raise FEConfigError("need n, the number of parties")
        _positive_int(n, "n")
        super().__init__(config, **kwargs)
        require_pairing_backend()
        self.lst_nid = list(self.lst_nid)
        self.bound_x = _positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = _positive_int(config.get("bound_y", 16), "bound_y")
        self.max_dim = _positive_int(config.get("max_dim", DEFAULT_MAX_DIM), "max_dim")
        _check_limits(self.n, self.bound_x, self.bound_y, self.max_dim)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        check_asymmetric(self.pairing_group_param)
        self.pp = None
        self._party_keys = None
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = int(self.group.order())

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, {
            "sec_param": self.sec_param, "n": self.n, "lst_nid": self.lst_nid, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "max_dim": self.max_dim, "pairing_group_param": self.pairing_group_param,
            "dd_hashes": DD_HASHES,
        })

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(DDUIPFERecord.new(
                sec_param=self.sec_param, n=self.n, lst_nid=list(self.lst_nid), bound_x=str(self.bound_x),
                bound_y=str(self.bound_y), max_dim=self.max_dim, pairing_group_param=self.pairing_group_param,
                dd_hashes=DD_HASHES,
            ).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        group, order = self.group, self.order
        g1, g2 = group.random(G1), group.random(G2)
        secrets_of, publics = {}, {}
        for nid in self.lst_nid:
            a, t = secrets.randbelow(order - 1) + 1, secrets.randbelow(order - 1) + 1
            secrets_of[nid] = (a, t, secrets.token_bytes(_SEED_BYTES))
            publics[nid] = {"nike": group.serialize(g1 ** a).decode("utf-8"),
                            "aone": group.serialize(g2 ** t).decode("utf-8")}
        body = DDUIPFEParameters.new(
            n=self.n, lst_nid=list(self.lst_nid), bound_x=str(self.bound_x), bound_y=str(self.bound_y),
            max_dim=self.max_dim, pairing_group_param=self.pairing_group_param, dd_hashes=DD_HASHES,
            g1=group.serialize(g1).decode("utf-8"), g2=group.serialize(g2).decode("utf-8"), publics=publics,
        ).to_dict()
        self.pp = DDUIPFEParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        self._party_keys = {nid: DDUIPFEPartyKey.new(
            nid=nid, nike_sk=str(a), aone_sk=str(t), seed=seed.hex(), pp_binding=self.pp["pp_binding"]).to_dict()
            for nid, (a, t, seed) in secrets_of.items()}
        logger.info("dynamic decentralized unbounded IPFE setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str, **kwargs) -> dict | None:
        """The master secret key ``MSK_k`` of party *nid* (``None`` for no party). Secret.

        Raises:
            FEKeyError: Before :meth:`setup`.
        """
        if self._party_keys is None:
            raise FEKeyError("no party keys: run setup() first")
        nid = issued_id(nid)
        if nid is None or nid not in self._party_keys:
            return None
        return copy.deepcopy(self._party_keys[nid])

    def get_decryption_keys(self, sid: str, **kwargs):
        """There is no functional-key authority (the setup is a trusted dealer): every party of a user set issues
        its share
        (:meth:`DecentralizedMCFEUIPFEPairing.derive_function_decryption_key_share`) and anyone combines them
        (:meth:`DecentralizedMCFEUIPFEPairing.combine_function_decryption_key_share`).

        Raises:
            FEKeyError: Always.
        """
        raise FEKeyError("mcfe/uipfe_pairing_decentralized has no functional-key authority: the parties issue key "
                         "shares")


class DecentralizedMCFEUIPFEPairing(DecodedElementsMixin, IPFEAbsCrypto):
    """A party (with its ``MSK_k``) or anyone (public parameters only) of the dynamic decentralized unbounded IPFE
    (DMPT25 Sec. 7.1; experimental, see the module documentation)."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Args: ``config`` with ``keys``: ``pp`` and, for a party, ``sk`` (its ``MSK_k``) and optionally ``id``.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For parameters that do not agree with their ``pp_binding`` or a party key that is not
                one of these parameters or of the party ``id``.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        pp = self.keys.get("pp")
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        pp = _copy_parameters(pp)
        self._read_parameters(pp)
        self.pp = pp
        self._init_decoded()
        self.group = _load_group(pp["pairing_group_param"])
        self.order = int(self.group.order())
        self._nid = None
        self._secret = None
        self._used_pairs = set()
        if self._has_private_keys():
            self._check_private_key()
            self._read_party_key(_copy_parameters(self.keys["sk"], "the party key"))

    # ------------------------------------------------------------------ records
    def _read_parameters(self, pp: dict) -> None:
        parameters = _record(DDUIPFEParameters, pp, "public parameters")
        _require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        _check_marker(parameters.dd_hashes, DD_HASHES, "the dd_hashes of the public parameters")
        if type(parameters.pairing_group_param) is not str:
            raise FEValidationError("pairing_group_param must be a str")
        self.n = _positive_int(parameters.n, "n")
        check_id_list(parameters.lst_nid, "lst_nid")
        if len(parameters.lst_nid) != self.n:
            raise FEValidationError("lst_nid has {} parties but n = {}".format(len(parameters.lst_nid), self.n))
        self.lst_nid = list(parameters.lst_nid)
        self.bound_x = _positive_int(_decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = _positive_int(_decimal(parameters.bound_y, "bound_y"), "bound_y")
        self.max_dim = _positive_int(parameters.max_dim, "max_dim")
        _check_limits(self.n, self.bound_x, self.bound_y, self.max_dim)
        publics = _by_client(parameters.publics, "publics")
        if set(publics) != set(self.lst_nid) or any(not isinstance(v, dict) or set(v) != {"nike", "aone"}
                                                    for v in publics.values()):
            raise FEValidationError("publics must give every party its nike and aone public keys")
        group = _load_group(parameters.pairing_group_param)
        identities = (group.init(G1), group.init(G2))
        for nid in self.lst_nid:
            nike = _elements(group, [publics[nid]["nike"]], G1, "the nike public key of {}".format(nid))[0]
            aone = _elements(group, [publics[nid]["aone"]], G2, "the aone public key of {}".format(nid))[0]
            if nike == identities[0] or aone == identities[1]:
                raise FEValidationError("the public keys of {} must not be the identity".format(nid))
        self._publics = publics

    def _read_party_key(self, sk: dict) -> None:
        key = _record(DDUIPFEPartyKey, sk, "party key")
        _require_fields(key, "party key")
        check_binding(self.pp, key, "party key")
        nid = as_id(key.nid)
        if not is_id(nid) or nid not in self.lst_nid:
            raise FEValidationError("the party key is for {}, which is no party of the public parameters".format(
                clip(repr(key.nid))))
        if self.id is not None and self.id != nid:
            raise FEValidationError("the party key is for {} but the id of the crypto object is {}".format(
                clip(repr(nid)), clip(repr(self.id))))
        if type(key.seed) is not str or len(key.seed) != 2 * _SEED_BYTES:
            raise FEValidationError("the seed of the party key must be {} hex digits".format(2 * _SEED_BYTES))
        try:
            seed = bytes.fromhex(key.seed)
        except ValueError as exc:
            raise FEValidationError("the seed of the party key is not hex") from exc
        a = _scalar(key.nike_sk, "nike_sk", self.order)
        t = _scalar(key.aone_sk, "aone_sk", self.order)
        g1, g2 = self._generator("g1", G1), self._generator("g2", G2)
        if (self.group.serialize(g1 ** a).decode("utf-8") != self._publics[nid]["nike"]
                or self.group.serialize(g2 ** t).decode("utf-8") != self._publics[nid]["aone"]):
            raise FEValidationError("the party key does not match the public keys of {}".format(clip(repr(nid))))
        self._nid, self._secret = nid, {"a": a, "t": t, "seed": seed}

    def _users(self, value, what: str) -> list:
        """A user set: a collection of registered parties, at least one, in the order of ``lst_nid``."""
        if isinstance(value, (str, bytes)) or value is None:
            raise FEValidationError("{} must be a collection of party ids".format(what))
        try:
            given = [as_id(item) for item in value]
        except TypeError as exc:
            raise FEValidationError("{} must be a collection of party ids".format(what)) from exc
        if not all(is_id(nid) for nid in given):
            raise FEValidationError("{} must be a collection of party ids".format(what))
        if not given or len(set(given)) != len(given) or any(nid not in self.lst_nid for nid in given):
            raise FEValidationError("{} must name registered parties, each once, at least one".format(what))
        return [nid for nid in self.lst_nid if nid in set(given)]

    @staticmethod
    def _users_text(users: list) -> bytes:
        return _canonical(users)

    # ------------------------------------------------------------------ AoNE (CDSGPP20 Sec. 5.2)
    def _aone_encrypt(self, users: list, tag: bytes, message: bytes) -> dict:
        group = self.group
        h = hash_to_g1(group, hashlib.sha256(tag).hexdigest().encode("ascii"), _AONE_DST)
        pks = _elements(group, [self._publics[nid]["aone"] for nid in users], G2, "aone public keys")
        total = pks[0]
        for pk in pks[1:]:
            total = total * pk
        r = secrets.randbelow(self.order - 1) + 1
        key = pair(h, total ** r)
        return {"c": _cipher(group, key, message).hex(),
                "r": group.serialize(self._generator("g2", G2) ** r).decode("utf-8"),
                "s": group.serialize(h ** self._secret["t"]).decode("utf-8")}

    def _aone_open(self, records: list, what: str, users: list, tag: bytes) -> list[bytes]:
        """The messages of the AoNE records of every party of *users*, in order, all under *tag*.

        Each share ``S_k = t_k H(tag)`` is checked against the party's public key, ``e(S_k, g2) = e(H(tag), [t_k]_2)``
        (a BLS signature on the tag), so that a record whose claims (user set, label, function) are not the tag it was
        made for is refused and named. The payloads ``c`` and ``r`` stay malleable.
        """
        group = self.group
        h = hash_to_g1(group, hashlib.sha256(tag).hexdigest().encode("ascii"), _AONE_DST)
        g2 = self._generator("g2", G2)
        one = pair(h, g2) ** 0
        shares, rs, cs = [], [], []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict) or set(rec) != {"c", "r", "s"} or type(rec["c"]) is not str:
                raise FEValidationError("{} {}: the aone field must be {{c, r, s}}".format(what, i))
            shares.append(_elements(group, [rec["s"]], G1, "aone s")[0])
            rs.append(_elements(group, [rec["r"]], G2, "aone r")[0])
            try:
                cs.append(bytes.fromhex(rec["c"]))
            except ValueError as exc:
                raise FEValidationError("{} {}: the aone c is not hex".format(what, i)) from exc
        for nid, share in zip(users, shares):
            pk = _elements(group, [self._publics[nid]["aone"]], G2, "aone public key")[0]
            if multi_pair([share, h ** (self.order - 1)], [g2, pk]) != one:
                raise FEValidationError("the {} of {} was not made for this user set and {} (its AoNE share does not "
                                        "match)".format(what, nid, "function" if what == "key share" else "label"))
        total = shares[0]
        for share in shares[1:]:
            total = total * share
        return [_cipher(group, pair(total, r), c) for r, c in zip(rs, cs)]

    # ------------------------------------------------------------------ the party's algorithms
    def _seed_with(self, other) -> bytes:
        return nike_seed(self.group, self._secret["a"], self._publics[self._nid]["nike"], self._publics[other]["nike"])

    def encrypt(self, lst_pt: list, label, users=None) -> dict:
        """Encrypt a vector for a user set and a label (Sec. 7.1 Enc). A party encrypts once under a ``(U, L)``: this
        object refuses a pair it has used.

        Args:
            lst_pt: 1 to ``max_dim`` ints with ``|x_i| <= bound_x``.
            label: A ``str`` (or an element label of :mod:`pyfe4ai.schemes.mcfe.labels`).
            users: The user set ``U_msg`` (registered parties, holding this one); default every party.

        Raises:
            FEKeyError: Without the party key.
            FEValidationError: For a vector out of bounds, a label that is not valid, a user set that does not hold
                this party, or a ``(U, L)`` this object has encrypted under.
        """
        if self._secret is None:
            raise FEKeyError("no party key: keys needs the entry sk to encrypt")
        if not isinstance(lst_pt, (list, tuple, np.ndarray)) or not 1 <= len(lst_pt) <= self.max_dim:
            raise FEValidationError("the plaintext must be a list of 1 to max_dim = {} ints".format(self.max_dim))
        x = int_vector(list(lst_pt), "plaintext", bound=self.bound_x)
        encoded = encode_label(label)
        users = self._users(self.lst_nid if users is None else users, "users")
        if self._nid not in users:
            raise FEValidationError("the user set must hold the party {}".format(clip(repr(self._nid))))
        users_text = self._users_text(users)
        with _PAIRS_LOCK:
            pair_key = (users_text, encoded)
            if pair_key in self._used_pairs:
                raise FEValidationError("party {} has encrypted under this user set and label already: a party "
                                        "encrypts once under a (U, L)".format(clip(repr(self._nid))))
            self._used_pairs.add(pair_key)
        order, pp_binding = self.order, self.pp["pp_binding"]
        position = users.index(self._nid)
        s_k = 0
        for index, other in enumerate(users):
            if other != self._nid:
                value = prf1(self._seed_with(other), pp_binding, users_text, encoded, order)
                s_k += -value if index < position else value
        instance = instance_for(self._secret["seed"], pp_binding, users_text, order)
        draw = _draw(order)
        exponents = []
        for pub, priv in es_ct_vectors(x, [], [s_k % order, 0], order, draw):
            exponents.extend(instance.ciphertext(pub, priv, draw(1)[0]))
        elements = _serialize_vec(self.group, pow_many(self._generator("g1", G1), exponents))
        c_fe = [elements[DD_LEN * i:DD_LEN * (i + 1)] for i in range(len(x))]
        message = _canonical({"c_fe": c_fe})
        tag = b"ct|" + users_text + b"|" + encoded.encode("utf-8")
        return DDUIPFECiphertext.new(
            nid=self._nid, users=users, label=encoded, length=len(x), aone=self._aone_encrypt(users, tag, message),
            dd_hashes=DD_HASHES, pp_binding=pp_binding,
        ).to_dict()

    def _function(self, fusion_weight) -> tuple[list, dict]:
        given = _by_client(fusion_weight, "fusion weights")
        users = self._users(list(given), "the parties of the fusion weights")
        y = {nid: read_weights(given[nid], self.bound_y, self.max_dim, "the weights of {}".format(nid))
             for nid in users}
        return users, y

    @staticmethod
    def _function_text(users: list, y: dict) -> bytes:
        return _canonical({"users": users, "y": {str(nid): {str(i): w for i, w in y[nid].items()} for nid in users}})

    def _alpha(self, users: list, y: dict):
        digest = hashlib.sha256(self.pp["pp_binding"].encode("utf-8") + b"|" + self._function_text(users, y))
        return _hash_to_g2(self.group, digest.hexdigest().encode("ascii"), _ALPHA_DST)

    def derive_function_decryption_key_share(self, fusion_weight: dict) -> dict:
        """This party's share of the functional key for the weights *fusion_weight* (``{party: weights}``, the user set
        ``U_key`` being its parties, which must hold this one; weights as for ``mcfe/ab_uipfe_pairing``).

        Raises:
            FEKeyError: Without the party key.
            FEValidationError: For weights out of bounds or a user set that does not hold this party.
        """
        if self._secret is None:
            raise FEKeyError("no party key: keys needs the entry sk to issue a key share")
        users, y = self._function(fusion_weight)
        if self._nid not in users:
            raise FEValidationError("the user set must hold the party {}".format(clip(repr(self._nid))))
        order, pp_binding, group = self.order, self.pp["pp_binding"], self.group
        users_text = self._users_text(users)
        instance = instance_for(self._secret["seed"], pp_binding, users_text, order)
        alpha = self._alpha(users, y)
        draw = _draw(order)
        vectors = es_key_vectors(y[self._nid], [], [0, 0], order, draw)     # shares of (0, 0); alpha added below
        indices = list(vectors)
        g2 = self._generator("g2", G2)
        known = []
        for index in indices[:-1]:
            known.extend(instance.key(*vectors[index], draw(1)[0]))
        out = _serialize_vec(group, pow_many(g2, known)) if known else []
        # the last index carries alpha: its key is key(pub, priv, s) + alpha key(0, e_0, 0) (linear in the private slot)
        last = instance.key(*vectors[indices[-1]], draw(1)[0])
        unit = instance.key([0] * DD_PUB, [1] + [0] * (DD_PRIV - 1), 0)
        out += _serialize_vec(group, multiexp_many([[g2, alpha]] * DD_LEN, [[a, b] for a, b in zip(last, unit)], group))
        k_fe = [out[DD_LEN * i:DD_LEN * (i + 1)] for i in range(len(indices))]
        tag = b"key|" + self._function_text(users, y)
        return DDUIPFEKeyShare.new(
            nid=self._nid, users=users, y={str(nid): {str(i): str(w) for i, w in y[nid].items()} for nid in users},
            aone=self._aone_encrypt(users, tag, _canonical({"k_fe": k_fe})), dd_hashes=DD_HASHES,
            pp_binding=pp_binding,
        ).to_dict()

    # ------------------------------------------------------------------ anyone
    def _read_function(self, users_field, y_field, what: str) -> tuple[list, dict]:
        if type(users_field) is not list:
            raise FEValidationError("{}: users must be a list".format(what))
        users = self._users(users_field, what + " users")
        if users != [as_id(u) for u in users_field]:
            raise FEValidationError("{}: users must be in the order of lst_nid".format(what))
        given = _by_client(y_field, what + " y")
        if set(given) != set(users):
            raise FEValidationError("{}: y must weight exactly the parties of users".format(what))
        y = {}
        for nid in users:
            if not isinstance(given[nid], dict):
                raise FEValidationError("{}: the weights of {} must be a dict".format(what, nid))
            y[nid] = read_weights({_index(i, self.max_dim, what): _decimal(w, what) for i, w in given[nid].items()},
                                  self.bound_y, self.max_dim, "{}: the weights of {}".format(what, nid))
        return users, y

    def combine_function_decryption_key_share(self, dct_shares: dict) -> dict:
        """Open the functional key from the shares of every party of its user set (all for one function).

        Raises:
            FEValidationError: For shares of other parameters, of other functions or user sets, a missing or extra
                party, or a share that does not open (the AoNE output is not a key of the right shape).
        """
        shares = {nid: _record(DDUIPFEKeyShare, share, "key share of {}".format(nid))
                  for nid, share in _by_client(dct_shares, "the key shares").items()}
        if not shares:
            raise FEValidationError("need the key shares of every party of the user set")
        first = None
        for nid, share in shares.items():
            check_binding(self.pp, share, "key share of {}".format(nid))
            _require_fields(share, "key share of {}".format(nid))
            _check_marker(share.dd_hashes, DD_HASHES, "the dd_hashes of the key share of {}".format(nid))
            if as_id(share.nid) != nid:
                raise FEValidationError("the key share given for {} is the one of {}".format(
                    nid, clip(repr(share.nid))))
            function = self._read_function(share.users, share.y, "key share of {}".format(nid))
            if first is None:
                first = function
            elif function != first:
                raise FEValidationError("the key shares are for different user sets or weights")
        users, y = first
        if set(shares) != set(users):
            raise FEValidationError("need the key shares of every party of the user set {} and no other".format(
                clip(repr(users))))
        messages = self._aone_open([shares[nid].aone for nid in users], "key share", users,
                                   b"key|" + self._function_text(users, y))
        k_fe = {}
        for nid, message in zip(users, messages):
            try:
                opened = json.loads(message.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise FEValidationError("the key share of {} does not open".format(nid)) from exc
            vectors = opened.get("k_fe") if isinstance(opened, dict) else None
            _check_length(vectors, len(y[nid]), "k_fe of {}".format(nid))
            for vector in vectors:
                _check_length(vector, DD_LEN, "k_fe of {}".format(nid))
            k_fe[nid] = vectors
        return DDUIPFEFunctionalKey.new(
            users=users, y={str(nid): {str(i): str(w) for i, w in y[nid].items()} for nid in users}, k_fe=k_fe,
            dd_hashes=DD_HASHES, pp_binding=self.pp["pp_binding"],
        ).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, label=None):
        """Recover ``sum_{k in U} <x_k, y_k>`` from the ciphertexts of every party of the key's user set under one
        label.

        Raises:
            FEKeyError: If a party's vector is shorter than the highest index its weights name.
            FEValidationError: For records of other parameters, ciphertexts of other user sets or labels (or *label*),
                a missing or extra party, a key vector that does not carry the weight and index its record names, or a
                ciphertext that does not open.
            ValueError: If the discrete log is not found.
        """
        key = _record(DDUIPFEFunctionalKey, dk, "functional key")
        check_binding(self.pp, key, "functional key")
        _require_fields(key, "functional key")
        _check_marker(key.dd_hashes, DD_HASHES, "the dd_hashes of the functional key")
        users, y = self._read_function(key.users, key.y, "functional key")
        k_fe = _by_client(key.k_fe, "k_fe of the functional key")
        if set(k_fe) != set(users):
            raise FEValidationError("k_fe of the functional key must cover its user set")
        cts = {nid: _record(DDUIPFECiphertext, ct, "ciphertext of {}".format(nid))
               for nid, ct in _by_client(dct_ct, "the ciphertexts").items()}
        if set(cts) != set(users):
            raise FEValidationError("need the ciphertexts of every party of the user set {} and no other".format(
                clip(repr(users))))
        labels = set()
        for nid, ct in cts.items():
            check_binding(self.pp, ct, "ciphertext of {}".format(nid))
            _require_fields(ct, "ciphertext of {}".format(nid))
            _check_marker(ct.dd_hashes, DD_HASHES, "the dd_hashes of the ciphertext of {}".format(nid))
            if as_id(ct.nid) != nid:
                raise FEValidationError("the ciphertext given for {} is the one of {}".format(nid, clip(repr(ct.nid))))
            if type(ct.users) is not list or self._users(ct.users, "ciphertext users") != users:
                raise FEValidationError("the ciphertext of {} is for another user set than the key".format(nid))
            if type(ct.label) is not str:
                raise FEValidationError("the label of the ciphertext of {} must be a str".format(nid))
            labels.add(ct.label)
            length = _positive_int(ct.length, "length")
            if max(y[nid]) > length:
                raise FEKeyError("the key weights index {} of {}, whose vector has {} entries".format(
                    max(y[nid]), nid, length))
        if len(labels) != 1:
            raise FEValidationError("the ciphertexts are for different labels")
        if label is not None and encode_label(label) not in labels:
            raise FEValidationError("the ciphertexts claim another label")
        messages = self._aone_open([cts[nid].aone for nid in users], "ciphertext", users,
                                   b"ct|" + self._users_text(users) + b"|" + next(iter(labels)).encode("utf-8"))
        group, order = self.group, self.order
        g2 = self._generator("g2", G2)
        lhs, rhs, checks, exps = [], [], [], []
        for nid, message in zip(users, messages):
            try:
                opened = json.loads(message.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise FEValidationError("the ciphertext of {} does not open (another user set, label or party)"
                                        .format(nid)) from exc
            c_fe = opened.get("c_fe") if isinstance(opened, dict) else None
            _check_length(c_fe, cts[nid].length, "c_fe of {}".format(nid))
            _check_length(k_fe[nid], len(y[nid]), "k_fe of {}".format(nid))
            for t, (index, weight) in enumerate(y[nid].items()):
                _check_length(c_fe[index - 1], DD_LEN, "c_fe of {}".format(nid))
                _check_length(k_fe[nid][t], DD_LEN, "k_fe of {}".format(nid))
                vector = _elements(group, k_fe[nid][t], G2, "k_fe of {}".format(nid))
                checks += [[vector[3], vector[2]], [g2, vector[4]]]   # [pi i]_2 = i [pi]_2, [y_i]_2 = y_i g2
                exps += [[index % order, order - 1], [weight % order, order - 1]]
                lhs.extend(_elements(group, c_fe[index - 1], G1, "c_fe of {}".format(nid)))
                rhs.extend(vector)
        identity = group.init(G2)
        if any(value != identity for value in multiexp_many(checks, exps, group)):
            raise FEValidationError("a vector of the functional key does not carry the index and weight its record "
                                    "names")
        bound = max(1, self.bound_x * sum(abs(w) for weights in y.values() for w in weights.values()))
        return bounded_discrete_log_gt(group, self._generator_pair(), multi_pair(lhs, rhs), bound)

    # ------------------------------------------------------------------ no ndarray helpers
    _NO_ARRAYS = ("mcfe/uipfe_pairing_decentralized has no ndarray helpers: its keys come from the parties "
                  "(derive_function_decryption_key_share, combine_function_decryption_key_share); encrypt a vector "
                  "per party and label with encrypt")

    def encrypt_lst_ndarray(self, *args, **kwargs):
        raise NotImplementedError(self._NO_ARRAYS)

    def decrypt_lst_ndarray_ct(self, *args, **kwargs):
        raise NotImplementedError(self._NO_ARRAYS)

    def compute_lst_ndarray_ct(self, *args, **kwargs):
        raise NotImplementedError(self._NO_ARRAYS)
