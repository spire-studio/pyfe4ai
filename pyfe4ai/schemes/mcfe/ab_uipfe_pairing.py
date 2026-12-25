"""
Multi-Client Attribute-Based Unbounded Inner-Product Functional Encryption over Pairings
| "Multi-Client Attribute-Based Unbounded Inner Product Functional Encryption, and More"
| By Subhranil Dutta, Aikaterini Mitrokotsa, Tapas Pal and Jenit Tomy
| (ePrint 2025/423, version 2025-03-05) -- Sec. 6.1 over Sec. 5.1 (AB-sUIPFE) over Sec. 4.1 (esUIPFE), with the
| slotted IPFE of Lin and Luo, EUROCRYPT 2020 (ePrint 2020/318), App. A Construction 52; ``k = 1``, ``mbar = 1``.

* type:     multi-client encryption of a vector of any length per client under a label and a set of attribute labels
  (:mod:`pyfe4ai.policy`); a functional key for a policy and a weight vector ``y_k`` per client (any index set)
  opens ``sum_k <x_k, y_k>`` when every client's attributes satisfy the policy, every client's vector covers the
  indices of its weights, and all ciphertexts are for one label
* setting:  asymmetric pairing group (default BLS12-381), SXDH and a PRF, standard model (no random oracle)

Each client ``k`` has its own AB-sUIPFE: two instances of the slotted IPFE (:mod:`pyfe4ai.schemes.common.ab_uipfe`),
one for the attributes (15 elements per attribute or policy row) and one for the esUIPFE (41 elements per coordinate
or index). Its encryption key ``EK_k = (aMSK_k, seeds)`` holds the master keys of both instances and a PRF seed for
every other client; the master key is ``{aMSK_k}``.

* KeyGen(P, (y_k)_k): one ``alpha`` for the key; for every client the AB-sUIPFE key of ``(y_k, (alpha, 0))`` under
  the span program of ``P``: a fresh ``a0``, shares, ``z`` and ``pi``'s for each client, a vector of 15 ``G2``
  elements per row and one of 41 per index of ``y_k``.
* Enc_k(x_k, L, S_k): ``s_k = sum_{i != k} (-1)^(i < k) PRF(seed_{i,k}, L)`` (``i < k`` in the order of
  ``lst_nid``), and the AB-sUIPFE ciphertext of ``(x_k, (s_k, 0))`` for ``S_k``: 15 ``G1`` elements per attribute and
  41 per coordinate.
* Dec: per client, ``prod_i e(c_i, k_i) / prod_rows e(c_row, k_row)^(w_row) = [<x_k, y_k> + s_k alpha]_T`` for the
  reconstruction coefficients ``w_row`` of its attributes; the product over the clients cancels the ``s_k alpha``
  (``sum_k s_k = 0``), and a bounded discrete log gives the result. One ``multi_pair`` of
  ``sum_k (41 |I_k| + 15 rows_k)`` pairs.

* status:   **experimental**. DMPT25 Thm. 8: selective IND security (Def. 16, one challenge label, static corruption)
  from the selective function hiding of the AB-sUIPFE (Thm. 7) and MDDH. The published security argument does not
  cover this construction as printed; the details will be published once the authors have been notified. The scheme as
  implemented was checked within the project, not externally (``docs/security.rst``).

Rules and limits:

* A client encrypts once under a label. A crypto object of a client refuses a label it has encrypted under
  (``encrypt`` and ``encrypt_lst_ndarray``, whose elements each get a label of their own); a copy, a pickle, a forked
  process or a new object of the same client does not know of the labels used, so a client keeps one object, or its
  own record of the labels, across rounds. The ML adapter also reserves each ``(client, label)`` pair per wrapper.
* Selective security: the theorem covers inputs fixed before the key is issued. In federated learning the key comes
  first and the aggregator's model shapes the next inputs; the theorem says nothing of inputs chosen after the key.
* Several labels (rounds) follow from one by a hybrid over the labels, with a loss of the number of labels.
* A key shows the public slots of its vectors in ``G2``: the weights ``y_k``, the shares ``a_row z`` and ``a0 z``
  of each client's sharing. They are not secret in the paper either (Def. 10 keeps the public slots equal).
* A client's encryption key opens its own component of every functional key (its weights and ``[alpha]_2``) and
  every ciphertext of its own: it is the master key of its instance.
* Ciphertexts are malleable and not authenticated; the ``label`` and the ``attributes`` of a ciphertext are claims of
  its client (the attributes sit in ``c_attr``; a client that lies about them gets no value, a wrong ``label`` with
  the right ``s_k`` is the relabelled replay of :meth:`MCFEABUIPFEPairing.check_ndarray_ct`).

Deviations:

* ``g1`` and ``g2`` are random generators drawn at setup. A client key holds ``A`` and ``A_in`` of its instances in
  ``Z_q`` (LL20 keeps them in the groups): the holder of ``W``, ``W_in`` opens the instance anyway, and the exponents
  make a key or a ciphertext one power of a generator per element.
* ``x`` and ``y`` may be negative within their bounds; indices start at 1. The discrete log covers
  ``bound_x * sum |y_k,i|``, and ``n * max_dim * bound_x * bound_y`` is at most ``2^48``.
* ``PRF(seed, L) = SHAKE-256(domain, seed, pp_binding, encoded label)`` read to 64 bytes modulo ``q``
  (:data:`MASK_PRF`); seeds are 32 random bytes per pair of clients.
* A label is an attribute by its hash to ``Z_q`` (:func:`~pyfe4ai.policy.attributes.attribute_to_zq`); the policy
  is compiled by :func:`~pyfe4ai.policy.msp.compile_formula`, with at most ``max_rows`` rows; a label on several rows
  takes a ``pi`` per row (``List-Att(A)`` of the paper allows repetitions).
* Vectors and index sets are bounded by ``max_dim`` (the paper's are unbounded): a limit on the work an input may
  cause and on the discrete log.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import secrets
import sys
import threading

import gmpy2 as gp
import numpy as np

from pyfe4ai._validation import int_vector, scale_to_int
from pyfe4ai.core.base import IPFEAbsCrypto, IPFEAbsKeyGenerator, ParameterCacheMixin, decoded_layer
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core import forksafe
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FEValidationError
from pyfe4ai.core.formats.ab_uipfe import (
    MCABUIPFECiphertext,
    MCABUIPFEClientKey,
    MCABUIPFEFunctionalKey,
    MCABUIPFEParameters,
    MCABUIPFERecord,
)
from pyfe4ai.core.ids import as_id, check_id_list, id_list, is_id, issued_id
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy import ATTR_HASH, DEFAULT_MAX_ROWS, POLICY_COMPILER, attribute_set_digest, attribute_to_zq
from pyfe4ai.policy import canonical_encoding, from_canonical, policy_digest
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, multi_pair, multi_pair_prepared, multiexp_many
from pyfe4ai.primitives.pairing.pairing_backend import pow_many, prepare_g2
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, PairingGroup, check_asymmetric
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.schemes.common.ab_uipfe import ATT_LEN, ATT_PRIV, ATT_PUB, FE_LEN, FE_PRIV, FE_PUB, SlotIPFE
from pyfe4ai.schemes.common.ab_uipfe import ab_ct_vectors, ab_key_vectors
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import MAX_DLOG_BOUND
from pyfe4ai.schemes.common.ac_codec import check_length as _check_length
from pyfe4ai.schemes.common.ac_codec import check_marker as _check_marker
from pyfe4ai.schemes.common.ac_codec import check_tags as _check_tags_of
from pyfe4ai.schemes.common.ac_codec import copy_parameters as _copy_parameters
from pyfe4ai.schemes.common.ac_codec import decimal as _decimal
from pyfe4ai.schemes.common.ac_codec import has_tags as _has_tags
from pyfe4ai.schemes.common.ac_codec import load_group as _load_group
from pyfe4ai.schemes.common.ac_codec import positive_int as _positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements as _elements
from pyfe4ai.schemes.common.ac_codec import read_record as _record
from pyfe4ai.schemes.common.ac_codec import require_fields as _require_fields
from pyfe4ai.schemes.common.ac_codec import scalar as _scalar
from pyfe4ai.schemes.common.ac_codec import serialize_vec as _serialize_vec
from pyfe4ai.schemes.common.ac_decoded import DecodedElementsMixin
from pyfe4ai.schemes.common.kp_ab import DEFAULT_MAX_ATTRIBUTES, check_policy_labels, check_policy_length
from pyfe4ai.schemes.common.kp_ab import compile_policy, held_attributes, policy_length_limit, read_attributes
from pyfe4ai.schemes.common.kp_ab import read_policy
from pyfe4ai.schemes.mcfe.labels import element_label, encode_label

logger = logging.getLogger(__name__)

_PP_DOMAIN = b"pyfe4ai/mcfe/ab-uipfe/pp-binding/v1|"
#: The version marker of the PRF that derives ``s_k`` from the seeds and the label.
MASK_PRF = "PYFE4AI-V10-MCFE-ABUIPFE-MASK-SHAKE256"
_MASK_DOMAIN = MASK_PRF.encode("ascii") + b"|"
#: The default ``max_dim``: the longest vector a client encrypts and the highest index a key weights.
DEFAULT_MAX_DIM = 4096
#: Decoded ``G1`` elements that :meth:`MCFEABUIPFEPairing.decrypt_lst_ndarray_ct` holds at a time (slices of
#: elements, at least one).
_SLICE_DECODED_ELEMENTS = 1 << 16
_SEED_BYTES = 32
#: Guards the sets of labels that the crypto objects of clients have encrypted under (one lock for all objects: a lock
#: of the object would not pickle).
_LABELS_LOCK = threading.Lock()
forksafe.renew_lock(sys.modules[__name__], "_LABELS_LOCK")  # a forked child: the parent's may be held
_INSTANCES = (("att", ATT_PUB, ATT_PRIV), ("fe", FE_PUB, FE_PRIV))


def _draw(order: int):
    """``draw(count)`` for :mod:`~pyfe4ai.schemes.common.ab_uipfe`: uniform values of ``[0, order)``."""
    return lambda count: [secrets.randbelow(order) for _ in range(count)]


def _length_prefixed(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def mask_prf(seed: bytes, pp_binding: str, encoded_label: str, order: int) -> int:
    """``PRF(seed, L)`` in ``Z_order``: SHAKE-256 of the domain, the seed, the ``pp_binding`` and the encoded label
    (each length-prefixed), read to 64 bytes as a big-endian integer modulo *order* (within ``2^-256`` of uniform for a
    255-bit order)."""
    xof = hashlib.shake_256(_MASK_DOMAIN)
    for part in (seed, pp_binding.encode("utf-8"), encoded_label.encode("utf-8")):
        xof.update(_length_prefixed(part))
    return int.from_bytes(xof.digest(64), "big") % int(order)


def mask_share(nid, lst_nid: list, seeds: dict, pp_binding: str, encoded_label: str, order: int) -> int:
    """``s_k = sum_{i != k} (-1)^(i < k) PRF(seed_{i,k}, L)`` for the client *nid* (``i < k`` in the order of
    *lst_nid*; *seeds* maps every other client to the seed shared with it, as bytes). The shares of all clients sum
    to 0."""
    position = lst_nid.index(nid)
    total = 0
    for index, other in enumerate(lst_nid):
        if other == nid:
            continue
        value = mask_prf(seeds[other], pp_binding, encoded_label, order)
        total += -value if index < position else value
    return total % int(order)


def _by_client(entries, what: str) -> dict:
    """The entries of the dict *entries*, keyed by the client ids they name."""
    if not isinstance(entries, dict):
        raise FEValidationError("{} must be a dict keyed by client, got {}".format(what, type(entries).__name__))
    out = {}
    for key, value in entries.items():
        nid = as_id(key)
        if not is_id(nid):
            raise FEValidationError("{} has the key {}, which is no client id".format(what, clip(repr(key))))
        out[nid] = value
    return out


def _check_clients(entries: dict, lst_nid: list, what: str) -> None:
    known = set(lst_nid)
    missing = [nid for nid in lst_nid if nid not in entries]
    unknown = id_list(nid for nid in entries if nid not in known)
    if missing or unknown:
        raise FEValidationError("{} must cover every client and no other: missing {}, not a client {}".format(
            what, clip(repr(missing), 120), clip(repr(unknown), 120)))


def _index(value, max_dim: int, what: str) -> int:
    """An index of a weight vector: an int (or its decimal string) in ``[1, max_dim]``."""
    if type(value) is str:
        value = _decimal(value, what)
    if type(value) is not int and isinstance(value, np.integer):
        value = int(value)
    if type(value) is not int or not 1 <= value <= max_dim:
        raise FEValidationError("{} must hold indices from 1 to max_dim = {}, got {}".format(
            what, max_dim, clip(repr(value))))
    return value


def read_weights(value, bound_y: int, max_dim: int, what: str) -> dict[int, int]:
    """The weights of one client as ``{index: weight}`` (indices from 1), for a caller's input: a list (the indices
    ``1..len``) or a dict from indices to weights, not empty, each weight an int with ``|w| <= bound_y``."""
    if isinstance(value, dict):
        if not value:
            raise FEValidationError("{} must weight at least one index".format(what))
        if len(value) > max_dim:
            raise FEValidationError("{} weights {} indices, more than max_dim = {}".format(what, len(value), max_dim))
        indices = [_index(key, max_dim, what) for key in value]
        if len(set(indices)) != len(indices):
            raise FEValidationError("{} names an index twice".format(what))
        weights = int_vector(list(value.values()), what, bound=bound_y)
        return dict(sorted(zip(indices, weights)))
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) == 0:
            raise FEValidationError("{} must weight at least one index".format(what))
        if len(value) > max_dim:
            raise FEValidationError("{} has {} weights, more than max_dim = {}".format(what, len(value), max_dim))
        weights = int_vector(list(value), what, bound=bound_y)
        return {i: w for i, w in enumerate(weights, start=1)}
    raise FEValidationError("{} must be a list of weights or a dict from indices to weights, got {}".format(
        what, type(value).__name__))


def _instance_record(instance: SlotIPFE) -> dict:
    return {"a": [gp.digits(gp.mpz(v)) for v in instance.a],
            "w": [[gp.digits(gp.mpz(v)) for v in row] for row in instance.w],
            "a_in": [gp.digits(gp.mpz(v)) for v in instance.a_in],
            "w_in": [[gp.digits(gp.mpz(v)) for v in row] for row in instance.w_in]}


def _read_instance(value, n_pub: int, n_priv: int, order: int, name: str) -> SlotIPFE:
    """A slotted-IPFE master key of a client key, which comes from outside."""
    if not isinstance(value, dict) or set(value) != {"a", "w", "a_in", "w_in"}:
        raise FEValidationError("{} must be a dict with the entries a, w, a_in and w_in".format(name))
    outer = n_pub + 2 + 2 * n_priv
    _check_length(value["a"], 2, name + ".a")
    _check_length(value["a_in"], 2, name + ".a_in")
    _check_length(value["w"], 2, name + ".w")
    _check_length(value["w_in"], 2, name + ".w_in")
    for row in value["w"]:
        _check_length(row, outer, name + ".w")
    for row in value["w_in"]:
        _check_length(row, 2 * n_priv, name + ".w_in")
    a = [_scalar(v, name + ".a", order) for v in value["a"]]
    w = [[_scalar(v, name + ".w", order) for v in row] for row in value["w"]]
    a_in = [_scalar(v, name + ".a_in", order) for v in value["a_in"]]
    w_in = [[_scalar(v, name + ".w_in", order) for v in row] for row in value["w_in"]]
    return SlotIPFE(n_pub, n_priv, order, a, w, a_in, w_in)


def _check_limits(n: int, bound_x: int, bound_y: int, max_dim: int) -> None:
    if n * max_dim * bound_x * bound_y > MAX_DLOG_BOUND:
        raise FEValidationError("n * max_dim * bound_x * bound_y must be at most 2**48, the limit of the discrete log")


class MCFEABUIPFEPairingKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the multi-client attribute-based unbounded IPFE (DMPT25 Sec. 6.1; experimental, see the module
    documentation)."""

    _scheme_type = CryptoCONST.TYPE_MCFE_AB_UIPFE
    _config_only_record = True
    #: What a variation of the scheme (``mife/ab_uipfe_pairing``) changes: the records, the ``pp_binding`` domain, the
    #: version markers, and the hooks ``_client_extras`` and ``_key_masks``.
    _pp_domain = _PP_DOMAIN
    _Record = MCABUIPFERecord
    _Parameters = MCABUIPFEParameters
    _ClientKey = MCABUIPFEClientKey
    _FunctionalKey = MCABUIPFEFunctionalKey
    _MARKERS = {"mask_prf": MASK_PRF}

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Needed: ``n``, the number of clients. Recognised keys: ``lst_nid`` (the
                client ids, default ``nid_0`` to ``nid_{n-1}``; their order fixes the signs of the masks),
                ``bound_x``, ``bound_y``, ``max_dim`` (the longest vector a client encrypts and the highest index a key
                weights, default 4096), ``max_rows`` (default 64), ``max_attributes`` (default 64) and
                ``pairing_group_param`` (asymmetric group, default ``"BLS12-381"``).

        Raises:
            FEConfigError: Without ``n``.
            FEValidationError: For a limit that is not a positive int, ``n * max_dim * bound_x * bound_y`` above the
                discrete-log limit, a symmetric pairing group, or client ids that are not a list of ``n`` distinct ids.
        """
        n = config.get("n", None)
        if n is None:
            raise FEConfigError("need n, the number of clients")
        _positive_int(n, "n")
        super().__init__(config, **kwargs)
        require_pairing_backend()
        self.lst_nid = list(self.lst_nid)
        self.bound_x = _positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = _positive_int(config.get("bound_y", 16), "bound_y")
        self.max_dim = _positive_int(config.get("max_dim", DEFAULT_MAX_DIM), "max_dim")
        self.max_rows = _positive_int(config.get("max_rows", DEFAULT_MAX_ROWS), "max_rows")
        self.max_attributes = _positive_int(config.get("max_attributes", DEFAULT_MAX_ATTRIBUTES), "max_attributes")
        _check_limits(self.n, self.bound_x, self.bound_y, self.max_dim)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        check_asymmetric(self.pairing_group_param)
        self.max_policy_length = policy_length_limit(self.max_rows)
        self.pp = None
        self.msk = None
        self._client_keys = None
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = int(self.group.order())

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, {
            "sec_param": self.sec_param, "n": self.n, "lst_nid": self.lst_nid, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "max_dim": self.max_dim, "max_rows": self.max_rows,
            "max_attributes": self.max_attributes, "pairing_group_param": self.pairing_group_param,
            "policy_compiler": POLICY_COMPILER, "attr_hash": ATTR_HASH, **self._MARKERS,
        })

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(self._Record.new(
                sec_param=self.sec_param, n=self.n, lst_nid=list(self.lst_nid), bound_x=str(self.bound_x),
                bound_y=str(self.bound_y), max_dim=self.max_dim, max_rows=self.max_rows,
                max_attributes=self.max_attributes, pairing_group_param=self.pairing_group_param,
                policy_compiler=POLICY_COMPILER, attr_hash=ATTR_HASH, **self._MARKERS,
            ).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        group, order = self.group, self.order
        draw = _draw(order)
        g1, g2 = group.random(G1), group.random(G2)
        body = self._Parameters.new(
            n=self.n, lst_nid=list(self.lst_nid), bound_x=str(self.bound_x), bound_y=str(self.bound_y),
            max_dim=self.max_dim, max_rows=self.max_rows, max_attributes=self.max_attributes,
            pairing_group_param=self.pairing_group_param, policy_compiler=POLICY_COMPILER, attr_hash=ATTR_HASH,
            **self._MARKERS, g1=group.serialize(g1).decode("utf-8"), g2=group.serialize(g2).decode("utf-8"),
        ).to_dict()
        self.pp = self._Parameters.extend(body, pp_binding=pp_digest(body, self._pp_domain)).to_dict()

        seeds = {}
        for a in range(self.n):
            for b in range(a + 1, self.n):
                seeds[(a, b)] = secrets.token_bytes(_SEED_BYTES)
        self.msk = {}
        client_keys = {}
        for position, nid in enumerate(self.lst_nid):
            instances = {name: SlotIPFE.generate(n_pub, n_priv, order, draw) for name, n_pub, n_priv in _INSTANCES}
            self.msk[nid] = instances
            client_keys[nid] = self._ClientKey.new(
                nid=nid, att=_instance_record(instances["att"]), fe=_instance_record(instances["fe"]),
                **self._client_extras(position, seeds), pp_binding=self.pp["pp_binding"],
            ).to_dict()
        self._client_keys = client_keys
        logger.info("%s setup successfully", type(self).__name__)

    def _client_extras(self, position: int, seeds: dict) -> dict:
        """The fields of the encryption key of the client at *position* besides its instances: the seeds it shares
        with the other clients, ``{other: hex}`` (*seeds*: ``{(a, b): bytes}`` for positions ``a < b``)."""
        return {"seeds": {other: seeds[(min(position, j), max(position, j))].hex()
                          for j, other in enumerate(self.lst_nid) if j != position}}

    def _key_masks(self, draw) -> dict:
        """The private-slot vector of the key component of each client, ``{nid: [value, 0]}``: one ``alpha`` for the
        key, shared by the components of all clients (DMPT25 Sec. 6.1 KeyGen)."""
        alpha = draw(1)[0]
        return {nid: [alpha, 0] for nid in self.lst_nid}

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str, **kwargs) -> dict | None:
        """The encryption key ``EK_k`` of client *nid*, or ``None`` for an id that is no client. Secret.

        Raises:
            FEKeyError: Before :meth:`setup`.
        """
        if self._client_keys is None:
            raise FEKeyError("no encryption keys: run setup() before asking for the key of a client")
        nid = issued_id(nid)
        if nid is None or nid not in self._client_keys:
            return None
        return copy.deepcopy(self._client_keys[nid])

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive a functional key for a policy and the weights of every client.

        Args:
            sid: Session identifier.
            **kwargs: Must include ``credentials`` with ``fusion_weight`` (a dict from every client to its weights: a
                list, for the indices ``1..len``, or a dict from indices to weights; at least one index per client)
                and ``policy`` (a :class:`~pyfe4ai.policy.formula.Formula` or its text). Other entries are ignored.

        Raises:
            FEKeyError: Before :meth:`setup`, or without credentials.
            FEValidationError: For credentials without both entries, weights that do not cover every client and no
                other, are out of bounds or weight an index above ``max_dim``, and a policy that does not parse, has
                more than ``max_rows`` rows, a label too long for any ciphertext or is too long to decrypt.
        """
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before deriving a functional key")
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials for the attribute-based unbounded IPFE decryption key generation")
        if not isinstance(credentials, dict):
            raise FEValidationError("credentials must be a dict with the entries fusion_weight and policy, got {}"
                                    .format(type(credentials).__name__))
        for entry in ("fusion_weight", "policy"):
            if entry not in credentials:
                raise FEValidationError("credentials need the entry {}".format(entry))
        given = _by_client(credentials["fusion_weight"], "fusion weights")
        _check_clients(given, self.lst_nid, "fusion weights")
        y = {nid: read_weights(given[nid], self.bound_y, self.max_dim, "the weights of {}".format(nid))
             for nid in self.lst_nid}
        formula = read_policy(credentials["policy"])
        msp = compile_policy(formula, self.order, self.max_rows)
        check_policy_labels(msp.row_labels)
        encoding = canonical_encoding(formula)
        check_policy_length(encoding, self.max_policy_length)

        group, order = self.group, self.order
        draw = _draw(order)
        row_attributes = [attribute_to_zq(label, order) for label in msp.row_labels]
        masks = self._key_masks(draw)
        exponents, layout = [], []
        for nid in self.lst_nid:
            rows, fe = ab_key_vectors(y[nid], masks[nid], msp, row_attributes, order, draw)
            att, fe_instance = self.msk[nid]["att"], self.msk[nid]["fe"]
            for pub, priv in rows:
                exponents.extend(att.key(pub, priv, draw(1)[0]))
            for index in y[nid]:
                exponents.extend(fe_instance.key(*fe[index], draw(1)[0]))
            layout.append((nid, len(rows), len(y[nid])))
        elements = _serialize_vec(group, pow_many(self._g2(), exponents))
        k_rows, k_fe, at = {}, {}, 0
        for nid, rows, indices in layout:
            k_rows[nid] = [elements[at + ATT_LEN * r:at + ATT_LEN * (r + 1)] for r in range(rows)]
            at += ATT_LEN * rows
            k_fe[nid] = [elements[at + FE_LEN * i:at + FE_LEN * (i + 1)] for i in range(indices)]
            at += FE_LEN * indices
        return self._FunctionalKey.new(
            policy=encoding, policy_digest=policy_digest(formula), policy_compiler=POLICY_COMPILER,
            y={nid: {str(i): str(w) for i, w in y[nid].items()} for nid in self.lst_nid},
            k_rows=k_rows, k_fe=k_fe, pp_binding=self.pp["pp_binding"],
        ).to_dict()

    def _g2(self):
        return self.group.deserialize(self.pp["g2"].encode("utf-8"))


class MCFEABUIPFEPairing(DecodedElementsMixin, IPFEAbsCrypto):
    """Crypto operations of the multi-client attribute-based unbounded IPFE (DMPT25 Sec. 6.1; experimental, see the
    module documentation)."""

    #: What a variation of the scheme changes (see the key generator), and the hooks ``_read_extras``, ``_mask``,
    #: ``_ciphertext_fields`` and ``_check_ciphertexts``.
    _pp_domain = _PP_DOMAIN
    _Parameters = MCABUIPFEParameters
    _ClientKey = MCABUIPFEClientKey
    _FunctionalKey = MCABUIPFEFunctionalKey
    _Ciphertext = MCABUIPFECiphertext
    _MARKERS = {"mask_prf": MASK_PRF}

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters), and for a client ``sk`` (its encryption
                key) and optionally ``id`` (the client, which must be the one of ``sk``). An aggregator needs ``pp``
                only. The object keeps copies of both.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters that do not agree with their ``pp_binding`` or whose fields do
                not agree with each other, and for an encryption key that is not one of these parameters or of the
                client ``id``.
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
        self._client_key = None
        self._nid = None
        self._instances = None
        self._seeds = None
        self._used_labels = set()
        if self._has_private_keys():
            self._check_private_key()
            self._read_client_key(_copy_parameters(self.keys["sk"], "the client key"))

    # ------------------------------------------------------------------ records
    def _read_parameters(self, pp: dict) -> None:
        parameters = _record(self._Parameters, pp, "public parameters")
        _require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, self._pp_domain) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        _check_marker(parameters.policy_compiler, POLICY_COMPILER, "the policy_compiler of the public parameters")
        _check_marker(parameters.attr_hash, ATTR_HASH, "the attr_hash of the public parameters")
        for name, marker in self._MARKERS.items():
            _check_marker(getattr(parameters, name), marker, "the {} of the public parameters".format(name))
        if type(parameters.pairing_group_param) is not str:
            raise FEValidationError("pairing_group_param must be a str, got {}".format(
                type(parameters.pairing_group_param).__name__))
        self.n = _positive_int(parameters.n, "n")
        check_id_list(parameters.lst_nid, "lst_nid")
        if len(parameters.lst_nid) != self.n:
            raise FEValidationError("lst_nid has {} clients but n = {}".format(len(parameters.lst_nid), self.n))
        self.lst_nid = list(parameters.lst_nid)
        self.bound_x = _positive_int(_decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = _positive_int(_decimal(parameters.bound_y, "bound_y"), "bound_y")
        self.max_dim = _positive_int(parameters.max_dim, "max_dim")
        self.max_rows = _positive_int(parameters.max_rows, "max_rows")
        self.max_attributes = _positive_int(parameters.max_attributes, "max_attributes")
        _check_limits(self.n, self.bound_x, self.bound_y, self.max_dim)
        self.max_policy_length = policy_length_limit(self.max_rows)

    def _read_client_key(self, sk: dict) -> None:
        ek = _record(self._ClientKey, sk, "client key")
        _require_fields(ek, "client key")
        check_binding(self.pp, ek, "client key")
        nid = as_id(ek.nid)
        if not is_id(nid) or nid not in self.lst_nid:
            raise FEValidationError("the client key is for {}, which is no client of the public parameters".format(
                clip(repr(ek.nid))))
        if self.id is not None and self.id != nid:
            raise FEValidationError("the client key is for {} but the id of the crypto object is {}".format(
                clip(repr(nid)), clip(repr(self.id))))
        instances = {name: _read_instance(getattr(ek, name), n_pub, n_priv, self.order, name)
                     for name, n_pub, n_priv in _INSTANCES}
        self._nid, self._instances, self._client_key = nid, instances, ek
        self._seeds = self._read_extras(ek, nid)

    def _read_extras(self, ek, nid):
        """The seeds of the client key *ek* of *nid*, ``{other: bytes}``, after their checks."""
        seeds = _by_client(ek.seeds, "seeds")
        _check_clients(seeds, [other for other in self.lst_nid if other != nid], "the seeds of the client key")
        read = {}
        for other, value in seeds.items():
            if type(value) is not str or len(value) != 2 * _SEED_BYTES:
                raise FEValidationError("the seed shared with {} must be {} hex digits".format(other, 2 * _SEED_BYTES))
            try:
                read[other] = bytes.fromhex(value)
            except ValueError as exc:
                raise FEValidationError("the seed shared with {} is not hex".format(other)) from exc
        return read

    def _mask(self, encoded_label: str) -> int:
        """The first coordinate of the private slot of a ciphertext: ``s_k`` of the label (Sec. 6.1 Enc)."""
        return mask_share(self._nid, self.lst_nid, self._seeds, self.pp["pp_binding"], encoded_label, self.order)

    def _ciphertext_fields(self, encoded_label: str) -> dict:
        """The fields a ciphertext record carries besides the common ones: its label."""
        return {"label": encoded_label}

    # ------------------------------------------------------------------ encryption
    def _ciphertext_exponents(self, x: list, encoded_label: str, attributes: list) -> tuple[list[int], int]:
        """The exponents of the ``G1`` elements of the ciphertext of *x* (c_attr, then c_fe) and their count."""
        order = self.order
        draw = _draw(order)
        s_k = self._mask(encoded_label)
        att_j = [attribute_to_zq(label, order) for label in attributes]
        rows, fe = ab_ct_vectors(x, [s_k, 0], att_j, order, draw)
        att, fe_instance = self._instances["att"], self._instances["fe"]
        out = []
        for pub, priv in rows:
            out.extend(att.ciphertext(pub, priv, draw(1)[0]))
        for pub, priv in fe:
            out.extend(fe_instance.ciphertext(pub, priv, draw(1)[0]))
        return out, len(out)

    def _encrypt_many(self, items: list, attributes: list) -> list[dict]:
        """Ciphertexts of the ``(vector, encoded label)`` pairs *items* for *attributes*, with one power of ``g1`` per
        element of all of them in one call."""
        exponents, counts = [], []
        for x, encoded in items:
            values, count = self._ciphertext_exponents(x, encoded, attributes)
            exponents.extend(values)
            counts.append(count)
        elements = _serialize_vec(self.group, pow_many(self._generator("g1", G1), exponents)) if exponents else []
        out, at = [], 0
        digest = attribute_set_digest(attributes)
        n_att = len(attributes)
        for (x, encoded), count in zip(items, counts):
            part = elements[at:at + count]
            at += count
            out.append(self._Ciphertext.new(
                nid=self._nid, **self._ciphertext_fields(encoded), attributes=list(attributes),
                attributes_digest=digest, policy_compiler=POLICY_COMPILER, attr_hash=ATTR_HASH, **self._MARKERS,
                c_attr=[part[ATT_LEN * a:ATT_LEN * (a + 1)] for a in range(n_att)],
                c_fe=[part[ATT_LEN * n_att + FE_LEN * i:ATT_LEN * n_att + FE_LEN * (i + 1)] for i in range(len(x))],
                pp_binding=self.pp["pp_binding"],
            ).to_dict())
        return out

    def _reserve(self, encoded: list) -> None:
        """Reserve the encoded labels *encoded* for this client, all or none: the rule of one ciphertext per client and
        label. The set of used labels belongs to this object: a copy, a pickle or a
        forked process has its own, and a new object of the same client starts empty.

        Raises:
            FEValidationError: If this object has encrypted under one of them, or *encoded* names one twice.
        """
        with _LABELS_LOCK:
            fresh = set(encoded)
            if len(fresh) != len(encoded):
                raise FEValidationError("one encryption names a label twice")
            used = fresh & self._used_labels
            if used:
                raise FEValidationError(
                    "client {} has encrypted under the label {} already: a client encrypts once under a label"
                    .format(clip(repr(self._nid)), clip(repr(sorted(used)[0]))))
            self._used_labels |= fresh

    def encrypt(self, lst_pt: list, label, attributes=None) -> dict:
        """Encrypt a vector for a label and a set of attributes.

        A client encrypts once under a label (see the module documentation): this object refuses a label it has
        encrypted under (a copy, a pickle or another object of the same client does not know of it).

        Args:
            lst_pt: The vector ``x_k``: at least one and at most ``max_dim`` ints with ``|x_i| <= bound_x`` (index
                ``i`` is the ``i``-th entry, from 1).
            label: The label: a ``str``, or an element label of :mod:`pyfe4ai.schemes.mcfe.labels`. All clients of a
                decryption use the same one.
            attributes: The labels the ciphertext is for: any collection of valid labels, at most ``max_attributes``
                distinct ones; listed sorted and each once. The empty collection satisfies no policy.

        Raises:
            FEKeyError: Without the encryption key ``sk``.
            FEValidationError: For a vector that is empty, too long or out of bounds, a label that is not valid or
                that this object has encrypted under, no attributes, or attributes that are not a collection of valid
                labels within the limits.
        """
        if self._instances is None:
            raise FEKeyError("no encryption key: keys needs the entry sk to encrypt")
        if not isinstance(lst_pt, (list, tuple, np.ndarray)) or not 1 <= len(lst_pt) <= self.max_dim:
            raise FEValidationError("the plaintext must be a list of 1 to max_dim = {} ints".format(self.max_dim))
        x = int_vector(list(lst_pt), "plaintext", bound=self.bound_x)
        encoded = encode_label(label)
        if attributes is None:
            raise FEValidationError("need the attributes the ciphertext is for")
        labels = held_attributes(attributes, self.max_attributes)
        self._reserve([encoded])
        return self._encrypt_many([(x, encoded)], labels)[0]

    def encrypt_lst_ndarray(self, lst_ndarray: list, label: str | None = None, attributes=None) -> list:
        """Encrypt arrays element by element: each element is a vector of length 1 under the label
        ``element_label(label, layer, index)`` (:mod:`pyfe4ai.schemes.mcfe.labels`), so that no two ciphertexts of a
        client share a label. A client calls this once under a label (a second call under it is refused by this
        object). All elements are for one set of attributes.

        Returns:
            One object array of ciphertexts for every array, of its shape.

        Raises:
            FEKeyError: Without the encryption key ``sk``.
            FEValidationError: For a label that is not a ``str``, attributes that are not a collection of valid labels
                within the limits, an array that is not made of numbers or is a scalar, and an element beyond
                ``bound_x``.
        """
        if self._instances is None:
            raise FEKeyError("no encryption key: keys needs the entry sk to encrypt")
        if not isinstance(label, str):
            raise FEValidationError("need a string label for encrypt_lst_ndarray, got {}".format(clip(repr(label))))
        if attributes is None:
            raise FEValidationError("need the attributes the ciphertexts are for")
        labels = held_attributes(attributes, self.max_attributes)
        layers, items = [], []
        for layer, source in enumerate(lst_ndarray):
            scaled = scale_to_int(source, self.precision)
            if scaled.ndim == 0:
                raise FEValidationError("layer {} of the arrays to encrypt is a scalar: it needs at least one "
                                        "dimension".format(layer))
            for index, value in np.ndenumerate(scaled):
                if abs(int(value)) > self.bound_x:     # the value stays out of the message: it is a client's input
                    raise FEValidationError("layer {}, element {}: the plaintext exceeds the bound bound_x = {}".format(
                        layer, index, self.bound_x))
                items.append(([int(value)], encode_label(element_label(label, layer, index))))
            layers.append(scaled.shape)
        self._reserve([encoded for _, encoded in items])
        cts = self._encrypt_many(items, labels)
        out, at = [], 0
        for shape in layers:
            array = np.empty(shape, dtype=object)
            for index in np.ndindex(shape):
                array[index] = cts[at]
                at += 1
            out.append(array)
        return out

    # ------------------------------------------------------------------ decryption checks
    def _check_records(self, key, cts: dict) -> None:
        if key is not None:
            check_binding(self.pp, key, "functional key")
        for whose, ct in cts.items():
            check_binding(self.pp, ct, "ciphertext of {}".format(whose))
        if key is not None:
            _require_fields(key, "functional key")
            _check_marker(key.policy_compiler, POLICY_COMPILER, "the policy_compiler of the functional key")
        for whose, ct in cts.items():
            owner = "the ciphertext of {}".format(whose)
            _require_fields(ct, owner)
            _check_marker(ct.policy_compiler, POLICY_COMPILER, "the policy_compiler of " + owner)
            _check_marker(ct.attr_hash, ATTR_HASH, "the attr_hash of " + owner)
            for name, marker in self._MARKERS.items():
                _check_marker(getattr(ct, name), marker, "the {} of {}".format(name, owner))

    def _check_ciphertexts(self, cts: dict, label) -> dict:
        """The ciphertexts of all clients and no other, each in its slot, under one label (and *label*, if given);
        return the attributes of each client, ``{nid: list}``."""
        _check_clients(cts, self.lst_nid, "the ciphertexts")
        for nid, ct in cts.items():
            named = as_id(ct.nid)
            if not is_id(named):
                raise FEValidationError("the ciphertext given for {} names the client {}, which is no client id".format(
                    clip(repr(nid)), clip(repr(ct.nid))))
            if named != nid:
                raise FEValidationError("the ciphertext given for {} is the one of {}".format(
                    clip(repr(nid)), clip(repr(named))))
        first_nid = self.lst_nid[0]
        first = cts[first_nid].label
        for nid in self.lst_nid:
            value = cts[nid].label
            if type(value) is not str:
                raise FEValidationError("the label of the ciphertext of {} must be a str".format(nid))
            if value != first:
                raise FEValidationError("the ciphertexts of {} and {} are for different labels: {} and {}".format(
                    first_nid, nid, clip(repr(first)), clip(repr(value))))
        if label is not None and encode_label(label) != first:
            raise FEValidationError("the ciphertexts claim the label {}, not {}".format(
                clip(repr(first)), clip(repr(encode_label(label)))))
        sets = {}
        for nid in self.lst_nid:
            sets[nid] = read_attributes(cts[nid].attributes, self.max_attributes)
            if cts[nid].attributes_digest != attribute_set_digest(sets[nid]):
                raise FEValidationError(
                    "the attributes_digest of the ciphertext of {} is not the digest of its attributes".format(nid))
        return sets

    def _read_key(self, key) -> tuple:
        """The span program of the policy of *key* and its weights ``{nid: {index: weight}}``, after the checks of the
        policy, its digest, the clients and the shape of the key."""
        if type(key.policy) is not str:
            raise FEValidationError("the policy of a functional key must be a str")
        check_policy_length(key.policy, self.max_policy_length)
        formula = from_canonical(key.policy)
        if type(key.policy_digest) is not str or policy_digest(formula) != key.policy_digest:
            raise FEValidationError("the policy_digest of the functional key is not the digest of its policy")
        msp = compile_policy(formula, self.order, self.max_rows)
        y = _by_client(key.y, "y of the functional key")
        k_rows = _by_client(key.k_rows, "k_rows of the functional key")
        k_fe = _by_client(key.k_fe, "k_fe of the functional key")
        for entries, what in ((y, "y"), (k_rows, "k_rows"), (k_fe, "k_fe")):
            _check_clients(entries, self.lst_nid, "{} of the functional key".format(what))
        weights = {}
        for nid in self.lst_nid:
            if not isinstance(y[nid], dict):
                raise FEValidationError("y of {} must be a dict from indices to weights".format(nid))
            weights[nid] = read_weights({_index(i, self.max_dim, "y of {}".format(nid)): _decimal(w, "y of {}".format(
                nid)) for i, w in y[nid].items()}, self.bound_y, self.max_dim, "y of {}".format(nid))
            _check_length(k_rows[nid], msp.num_rows, "k_rows of {}".format(nid))
            for row in k_rows[nid]:
                _check_length(row, ATT_LEN, "k_rows of {}".format(nid))
            _check_length(k_fe[nid], len(weights[nid]), "k_fe of {}".format(nid))
            for vector in k_fe[nid]:
                _check_length(vector, FE_LEN, "k_fe of {}".format(nid))
        return msp, weights, k_rows, k_fe

    def _check_shapes(self, cts: dict, attributes: dict, length: int | None = None) -> None:
        for nid in self.lst_nid:
            ct = cts[nid]
            _check_length(ct.c_attr, len(attributes[nid]), "c_attr of {}".format(nid))
            for row in ct.c_attr:
                _check_length(row, ATT_LEN, "c_attr of {}".format(nid))
            if type(ct.c_fe) is not list or not 1 <= len(ct.c_fe) <= self.max_dim:
                raise FEValidationError("c_fe of {} must be a list of 1 to max_dim = {} vectors".format(
                    nid, self.max_dim))
            if length is not None:
                _check_length(ct.c_fe, length, "c_fe of {}".format(nid))
            for vector in ct.c_fe:
                _check_length(vector, FE_LEN, "c_fe of {}".format(nid))

    def _check_fusion_weight(self, fusion_weight, y: dict) -> None:
        if fusion_weight is not None:
            given = _by_client(fusion_weight, "the fusion weight")
            _check_clients(given, self.lst_nid, "the fusion weight")
            for nid in self.lst_nid:
                if read_weights(given[nid], self.bound_y, self.max_dim, "fusion weight of {}".format(nid)) != y[nid]:
                    raise FEValidationError("the fusion weight of {} is not the y of the functional key".format(nid))

    def _satisfying_weights(self, msp, attributes: dict) -> dict:
        """The reconstruction coefficients of each client's attributes, ``{nid: {row: w}}``; FEKeyError for the first
        client (in the order of ``lst_nid``) whose attributes do not satisfy the policy."""
        found, out = {}, {}
        for nid in self.lst_nid:
            held = tuple(attributes[nid])
            if held not in found:
                found[held] = msp.reconstruction(attributes[nid])
            if found[held] is None:
                raise FEKeyError("the attributes {} of the ciphertext of {} do not satisfy the policy of the "
                                 "functional key".format(clip(repr(attributes[nid]), 120), nid))
            out[nid] = found[held]
        return out

    def _bound(self, y: dict) -> int:
        return max(1, self.bound_x * sum(abs(w) for weights in y.values() for w in weights.values()))

    # ------------------------------------------------------------------ decryption
    def _check_public_slots(self, kind: str, nid, vectors: list, claims: list) -> None:
        """Check that the key *vectors* of client *nid* carry what the key record claims. A key of the slotted IPFE
        shows its public slot in ``G2`` (entries 2, 3, 4 are ``[pi i]_2, [pi]_2`` and, for an index, ``[y_i]_2``), so
        *claims*, one ``(j, weight)`` per vector (``weight`` ``None`` for a row of the policy, ``j`` its attribute in
        ``Z_q``; ``j`` the index for an index vector), are checked: ``[pi j]_2 = j [pi]_2`` and ``[y_i]_2 = y_i g2``.
        A record that names other weights, indices or rows than its elements is refused."""
        if not vectors:
            return
        g2 = self._generator("g2", G2)
        order = self.order
        rows = [[vector[3], vector[2]] for vector in vectors]
        exponents = [[j % order, order - 1] for j, _ in claims]
        weighted = [(t, w) for t, (_, w) in enumerate(claims) if w is not None]
        rows += [[g2, vectors[t][4]] for t, _ in weighted]
        exponents += [[w % order, order - 1] for _, w in weighted]
        identity = self.group.init(G2)
        for t, value in enumerate(multiexp_many(rows, exponents, self.group)):
            if value != identity:
                what = "row" if t < len(claims) and claims[t][1] is None else "index"
                raise FEValidationError("the {} of the functional key for {} does not carry the {} its record names"
                                        .format("k_rows" if what == "row" else "k_fe", nid,
                                                "attribute" if what == "row" else "index and weight"))

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: dict | None = None, label=None):
        """Decrypt the ciphertexts of all clients and recover ``sum_k <x_k, y_k>``.

        The bindings, fields and version markers are checked first, then that the ciphertexts are those of all clients
        under one label (and *label*), then the policy and the shape of the key, before any group element is read.

        Raises:
            FEKeyError: If the attributes of a client do not satisfy the policy, or the key weights an index beyond
                the length of a client's vector.
            FEValidationError: For objects of other public parameters, ciphertexts that are not those of every client
                under one label, a label or weights that are not those of the key and ciphertexts, or a malformed
                object.
            ValueError: If the discrete log is not found: the key and the ciphertexts do not fit, whatever their fields
                say.
        """
        key = _record(self._FunctionalKey, dk, "functional key")
        cts = {nid: _record(self._Ciphertext, ct, "ciphertext of {}".format(nid))
               for nid, ct in _by_client(dct_ct, "the ciphertexts").items()}
        self._check_records(key, cts)
        attributes = self._check_ciphertexts(cts, label)
        msp, y, k_rows, k_fe = self._read_key(key)
        self._check_shapes(cts, attributes)
        self._check_fusion_weight(fusion_weight, y)
        for nid in self.lst_nid:
            top = max(y[nid])
            if top > len(cts[nid].c_fe):
                raise FEKeyError("the key weights index {} of {}, whose vector has {} entries".format(
                    top, nid, len(cts[nid].c_fe)))
        coefficients = self._satisfying_weights(msp, attributes)

        group, order = self.group, self.order
        att_g1, att_g2, scale, fe_g1, fe_g2 = [], [], [], [], []
        for nid in self.lst_nid:
            ct = cts[nid]
            rows_used, vectors = [], []
            for row, weight in coefficients[nid].items():
                position = attributes[nid].index(msp.row_labels[row])
                att_g1.extend(_elements(group, ct.c_attr[position], G1, "c_attr of {}".format(nid)))
                vector = _elements(group, k_rows[nid][row], G2, "k_rows of {}".format(nid))
                vectors.append(vector)
                rows_used.append((attribute_to_zq(msp.row_labels[row], order), None))
                att_g2.extend(vector)
                scale.extend([(-weight) % order] * ATT_LEN)
            for t, (index, weight) in enumerate(y[nid].items()):
                fe_g1.extend(_elements(group, ct.c_fe[index - 1], G1, "c_fe of {}".format(nid)))
                vector = _elements(group, k_fe[nid][t], G2, "k_fe of {}".format(nid))
                vectors.append(vector)
                rows_used.append((index, weight))
                fe_g2.extend(vector)
            self._check_public_slots("key", nid, vectors, rows_used)
        # e(c, k)^(-w) as e(c^(-w), k), in one call
        powers = multiexp_many([[c] for c in att_g1], [[e] for e in scale], group) if att_g1 else []
        lhs, rhs = powers + fe_g1, att_g2 + fe_g2
        target = multi_pair(lhs, rhs)
        return bounded_discrete_log_gt(group, self._generator_pair(), target, self._bound(y))

    # ------------------------------------------------------------------ arrays
    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list:
        """Aggregate the ciphertext arrays of all clients: :meth:`decrypt_lst_ndarray_ct`."""
        return self.decrypt_lst_ndarray_ct(dict_ndarray_ct, **kwargs)

    def _read_arrays(self, dict_ndarray_ct) -> dict:
        arrays = _by_client(dict_ndarray_ct, "the ciphertext arrays")
        _check_clients(arrays, self.lst_nid, "the ciphertext arrays")
        first = self.lst_nid[0]
        for nid in self.lst_nid:
            if type(arrays[nid]) not in (list, tuple):
                raise FEValidationError("the ciphertext arrays of {} must be a list of arrays, got {}".format(
                    nid, type(arrays[nid]).__name__))
        for nid in self.lst_nid:
            if len(arrays[nid]) != len(arrays[first]):
                raise FEValidationError("the ciphertext arrays of {} hold {} layers, those of {} hold {}".format(
                    nid, len(arrays[nid]), first, len(arrays[first])))
            for layer, array in enumerate(arrays[nid]):
                if not isinstance(array, np.ndarray):
                    raise FEValidationError("the ciphertext arrays of {}: layer {} must be an ndarray, got {}".format(
                        nid, layer, type(array).__name__))
                if array.ndim == 0:
                    raise FEValidationError("the ciphertext arrays of {}: layer {} is a scalar: it needs at least one "
                                            "dimension".format(nid, layer))
                if array.shape != arrays[first][layer].shape:
                    raise FEValidationError("the ciphertext arrays of {}: layer {} has the shape {}, that of {} has {}"
                                            .format(nid, layer, array.shape, first, arrays[first][layer].shape))
        return arrays

    def _check_arrays(self, dict_ndarray_ct, label: str, key=None) -> tuple:
        """The checks of a decryption of arrays that need no decoded point; returns ``(shapes, elements, cts,
        attributes, read_key)`` with ``read_key`` the result of :meth:`_read_key` (``None`` without *key*)."""
        arrays = self._read_arrays(dict_ndarray_ct)
        shapes = [array.shape for array in arrays[self.lst_nid[0]]]
        elements = [(layer, index) for layer, shape in enumerate(shapes) for index in np.ndindex(shape)]
        flat, cts = {}, []
        for layer, index in elements:
            by_client = {}
            for nid in self.lst_nid:
                where = "{}, layer {}, element {}".format(nid, layer, index)
                by_client[nid] = flat[where] = _record(self._Ciphertext, arrays[nid][layer][index],
                                                       "ciphertext of " + where)
            cts.append(by_client)
        self._check_records(key, flat)
        attributes, first = None, None
        for (layer, index), by_client in zip(elements, cts):
            try:
                held = self._check_ciphertexts(by_client, element_label(label, layer, index))
            except FEValidationError as exc:
                raise FEValidationError("layer {}, element {}: {}".format(layer, index, exc)) from exc
            if attributes is None:
                attributes, first = held, (layer, index)
            elif held != attributes:
                changed = next(nid for nid in self.lst_nid if held[nid] != attributes[nid])
                raise FEValidationError(
                    "layer {}, element {}: the attributes of {} are not those of its layer {}, element {}: a client "
                    "encrypts all elements of an array for one set of attributes".format(
                        layer, index, changed, first[0], first[1]))
        read_key = None if key is None else self._read_key(key)
        for (layer, index), by_client in zip(elements, cts):
            try:
                self._check_shapes(by_client, attributes, length=1)
            except FEValidationError as exc:
                raise FEValidationError("layer {}, element {}: {}".format(layer, index, exc)) from exc
        for (layer, index), by_client in zip(elements, cts):
            for nid in self.lst_nid:
                ct = by_client[nid]
                items = [item for row in ct.c_attr for item in row] + ct.c_fe[0]
                if not _has_tags(items, G1):
                    _check_tags_of(items, G1, "the ciphertext of {}, layer {}, element {}".format(nid, layer, index))
        return shapes, elements, cts, attributes, read_key

    def check_ndarray_ct(self, dict_ndarray_ct: dict, label: str | None = None) -> None:
        """Check the ciphertext arrays of all clients as far as :meth:`decrypt_lst_ndarray_ct` can without a key: the
        structure of the arrays, every record (bindings, fields, markers), each element under the label that
        :meth:`encrypt_lst_ndarray` gave it, the attributes and their digest (one set per client for all elements),
        the lengths and the type tags of the ``G1`` vectors.

        What this does not see: an item with the right tag that is no group element (found when decoded), and the
        claims of the clients. The ``label`` of a ciphertext is not what it is made of (``s_k`` is): whoever holds the
        ciphertexts of a whole round can write another label into all of them, and they decrypt, silently, to the value
        of their own round. A caller who must know that ciphertexts belong to a round has each client sign or MAC the
        label with the record. The attributes are in ``c_attr``: a client that lists others gets no value.

        Raises:
            FEValidationError: For a label that is not a ``str``, and for arrays that :meth:`decrypt_lst_ndarray_ct`
                refuses before it decodes a point.
        """
        if not isinstance(label, str):
            raise FEValidationError("need a string label for check_ndarray_ct, got {}".format(clip(repr(label))))
        self._check_arrays(dict_ndarray_ct, label)

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, dk: dict | None = None,
                               fusion_weight: dict | None = None, label: str | None = None) -> list:
        """Decrypt the ciphertext arrays of all clients: for every element ``sum_k y_k x_k``.

        The key must weight the index 1 alone for every client (one weight per client, as ``[w]``): an element is a
        vector of length 1. Its points (the rows the attributes of each client use, with the reconstruction
        coefficients folded in, and the index vector) are prepared once per call; every element is then one product of
        pairings over them, in slices of elements whose decoded ``G1`` elements stay below ``2**16``.

        Raises:
            FEKeyError: Without a key, if the attributes of a client do not satisfy the policy, or for a key that
                weights an index other than 1.
            FEValidationError: As :meth:`decrypt` and :meth:`check_ndarray_ct`.
            FESchemeError: For the first element whose discrete log is not found.
        """
        if dk is None:
            raise FEKeyError("need to provide the decryption key dk")
        if not isinstance(label, str):
            raise FEValidationError("need a string label for decrypt_lst_ndarray_ct, got {}".format(clip(repr(label))))
        key = _record(self._FunctionalKey, dk, "functional key")
        shapes, elements, cts, attributes, (msp, y, k_rows, k_fe) = self._check_arrays(dict_ndarray_ct, label, key)
        self._check_fusion_weight(fusion_weight, y)
        for nid in self.lst_nid:
            if list(y[nid]) != [1]:
                raise FEKeyError("the key weights the indices {} of {}: array elements are vectors of length 1, a key "
                                 "for them weights the index 1 alone".format(list(y[nid]), nid))
        values = [np.empty(shape, dtype=object) for shape in shapes]
        if not elements:
            return [decoded_layer(array, layer, 10 ** self.precision) for layer, array in enumerate(values)]
        coefficients = self._satisfying_weights(msp, attributes)
        group, order = self.group, self.order
        # the key points, in order: for each client its used rows (scaled by -w), then its index vector
        points, scales, used = [], [], {}
        for nid in self.lst_nid:
            used[nid], vectors, claims = [], [], []
            for row, weight in coefficients[nid].items():
                used[nid].append(attributes[nid].index(msp.row_labels[row]))
                vectors.append(_elements(group, k_rows[nid][row], G2, "k_rows of {}".format(nid)))
                claims.append((attribute_to_zq(msp.row_labels[row], order), None))
                points.extend(vectors[-1])
                scales.extend([(-weight) % order] * ATT_LEN)
            vectors.append(_elements(group, k_fe[nid][0], G2, "k_fe of {}".format(nid)))
            claims.append((1, y[nid][1]))
            self._check_public_slots("key", nid, vectors, claims)
            points.extend(vectors[-1])
            scales.extend([None] * FE_LEN)
        folded = [i for i, value in enumerate(scales) if value is not None]
        if folded:
            powers = multiexp_many([[points[i]] for i in folded], [[scales[i]] for i in folded], group)
            for i, power in zip(folded, powers):
                points[i] = power
        prepared = prepare_g2(points)
        per_element = sum(ATT_LEN * len(used[nid]) + FE_LEN for nid in self.lst_nid)
        step = max(1, _SLICE_DECODED_ELEMENTS // per_element)
        base, bound = self._generator_pair(), self._bound(y)
        for start in range(0, len(elements), step):
            part, part_cts = elements[start:start + step], cts[start:start + step]
            items = []
            for by_client in part_cts:
                for nid in self.lst_nid:
                    ct = by_client[nid]
                    for position in used[nid]:
                        items.extend(ct.c_attr[position])
                    items.extend(ct.c_fe[0])
            decoded = _elements(group, items, G1, "the ciphertexts")
            rows = [decoded[r * per_element:(r + 1) * per_element] for r in range(len(part))]
            products = multi_pair_prepared(rows, prepared)
            for (layer, index), product in zip(part, products):
                try:
                    values[layer][index] = bounded_discrete_log_gt(group, base, product, bound)
                except ValueError:
                    values[layer][index] = None
        return [decoded_layer(array, layer, 10 ** self.precision) for layer, array in enumerate(values)]
