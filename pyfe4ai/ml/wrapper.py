"""The scheme wrapper of the ML adapter: :class:`FESchemeWrapper` (its schemes:
:mod:`pyfe4ai.core.registry`) and the policies of the FL helpers, and
:class:`PreparedAggregation`.

**Single trust domain.** A :class:`FESchemeWrapper` runs the key generator
itself, so it holds the master secret key and plays every party (clients,
key authority, decryptor); see :mod:`pyfe4ai.ml`.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from pyfe4ai.core import forksafe
from pyfe4ai.core import registry
from pyfe4ai.core.ids import as_id, is_id
from pyfe4ai.core.status import get_scheme_status
from pyfe4ai.ml.quantization import QuantizationConfig

# Optional PyTorch support
try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# The schemes: those of the registry (pyfe4ai.core.registry), with their
# capabilities ``labels`` (the FL helpers' labels), ``ml_servers`` (the
# threshold and decentralized schemes whose parties the wrapper runs) and
# their group variants (the ``group`` entry of a key-generator config).
# ---------------------------------------------------------------------------


def _group_variant(key: tuple[str, str], group: str) -> tuple[str, str]:
    """The registered scheme that instantiates *key* in *group*: for
    ``group="ristretto255"`` the ``ddh_ristretto255`` variant of a ``ddh``
    scheme (a variant of that group itself is kept); ``"modp"`` (or no
    entry) keeps the 3072-bit ``Z_p^*`` subgroup of the ``ddh`` variants.

    Raises:
        ValueError: If *key* has no variant in *group*.
    """
    by_group = {(s.family, s.instance_of): s.variant for s in registry.SCHEMES if s.group == group}
    if key in by_group:
        return key[0], by_group[key]
    if key[1] not in by_group.values():
        raise ValueError("{}/{} has no instantiation in group {!r}".format(*key, group))
    return key


def _require_single_decryptor(wrapper: "FESchemeWrapper", api: str, served_multi_party: bool = False) -> None:
    """Reject variants whose decryption is a multi-party protocol.

    The high-level helpers derive one functional key from the key generator
    and decrypt in one shot. Decentralized variants have no central key
    derivation (each client contributes a key share) and threshold variants
    need partial decryptions from at least ``t`` servers, so neither fits --
    but for the helpers that run these parties in-process for the schemes
    with the capability ``ml_servers`` (*served_multi_party*).
    """
    if served_multi_party and _serves_multi_party(wrapper):
        return
    scheme = registry.get_scheme((wrapper.scheme_type, wrapper.variant))
    served = ", ".join(sorted(registry.list_schemes(capabilities=registry.ML_SERVERS)))
    if scheme.has(registry.DECENTRALIZED):
        raise NotImplementedError(
            "{}() does not support '{}/{}': decentralized schemes have no "
            "central decryption key, and the adapter derives one in-process (as the "
            "clients) for aggregate_gradients and prepare_aggregation of the schemes "
            "with the capability ml_servers only ({}). Derive the key with "
            "derive_function_decryption_key_share() on every client and "
            "combine_function_decryption_key_share() on the aggregator, then "
            "decrypt with the scheme class directly.".format(
                api, wrapper.scheme_type, wrapper.variant, served
            )
        )
    if scheme.has(registry.THRESHOLD):
        raise NotImplementedError(
            "{}() does not support '{}/{}': threshold schemes need partial "
            "decryptions from at least t servers, which the adapter runs in-process "
            "for aggregate_gradients and prepare_aggregation of the schemes with the "
            "capability ml_servers only ({}). Use compute_lst_ndarray_ct() on each "
            "server, then decrypt_lst_ndarray_ct() on the combiner, of the scheme "
            "classes.".format(
                api, wrapper.scheme_type, wrapper.variant, served
            )
        )


def _serves_multi_party(wrapper: "FESchemeWrapper") -> bool:
    """Whether the wrapper runs the parties of its multi-party scheme in-process
    (capability ``ml_servers``): the decryption servers of a threshold MCFE,
    the clients' key derivation of a decentralized one."""
    return "{}/{}".format(wrapper.scheme_type, wrapper.variant) in registry.list_schemes(
        capabilities=registry.ML_SERVERS)


def _serves_threshold(wrapper: "FESchemeWrapper") -> bool:
    """Whether the wrapper runs the decryption servers of its scheme
    (capabilities ``ml_servers`` and ``threshold``)."""
    return "{}/{}".format(wrapper.scheme_type, wrapper.variant) in registry.list_schemes(
        capabilities=(registry.ML_SERVERS, registry.THRESHOLD))


def _serves_decentralized(wrapper: "FESchemeWrapper") -> bool:
    """Whether the wrapper derives the functional keys of its scheme as its
    clients (capabilities ``ml_servers`` and ``decentralized``)."""
    return "{}/{}".format(wrapper.scheme_type, wrapper.variant) in registry.list_schemes(
        capabilities=(registry.ML_SERVERS, registry.DECENTRALIZED))


def _server_ids(wrapper: "FESchemeWrapper") -> list:
    """The decryption servers of a threshold MCFE: the public parameters'
    ``lst_sid``, or the key generator's where the public parameters have none
    (``mcfe/ddh_threshold``)."""
    return list(wrapper.pp.get("lst_sid") or getattr(wrapper.kg, "lst_sid", None) or [])


def _client_keyed(mapping: dict, what: str) -> dict:
    """*mapping* (weights or encrypted gradients, by client) keyed by client
    ids: numpy integer keys read as the ints they equal
    (:func:`~pyfe4ai.core.ids.as_id`); the same dict object when no key
    changes.

    Raises:
        ValueError: For a key that is no client id (``1.0`` and ``True`` equal
            client ``1`` but are no ids); the message holds no key.
    """
    keys = [as_id(nid) for nid in mapping]
    if not all(is_id(nid) for nid in keys):
        raise ValueError("{} must be keyed by client ids (str or int; numpy integers are read as int)".format(what))
    if all(new is old for new, old in zip(keys, mapping)):
        return mapping
    return dict(zip(keys, mapping.values()))


#: The ``ValueError`` of an encrypted gradient filed under another client's
#: id than its own ``nid`` (:func:`_check_gradient_owners`).
GRADIENT_UNDER_ANOTHER_CLIENT = "an encrypted gradient is filed under another client than the one it names (its nid)"


def _check_gradient_owners(encrypted: dict) -> None:
    """Raise unless every gradient of *encrypted* (``{nid: EncryptedGradient}``,
    keys already read by :func:`_client_keyed`) names the client it is filed
    under: the MCFE schemes decrypt each ciphertext as the client of its key,
    so two gradients under each other's client gave a wrong aggregate
    (silently in the lattice schemes).

    Raises:
        ValueError: :data:`GRADIENT_UNDER_ANOTHER_CLIENT` (no ids in it).
    """
    for nid, enc in encrypted.items():
        owner = as_id(getattr(enc, "nid", None))
        if not is_id(owner) or owner != nid:
            raise ValueError(GRADIENT_UNDER_ANOTHER_CLIENT)


#: The threshold MCFE of the separate steps (``partial_decrypt_gradients``,
#: ``combine_partial_decryptions``): its packed partial decryptions have a wire
#: form (``ThresholdPartial``). The wrapper runs the servers of the other
#: threshold MCFE with the capability ``ml_servers`` in
#: ``aggregate_gradients`` only, whose partial decryptions stay in the process.
_SEPARATE_STEPS = ("mcfe", "ring_lwe_threshold")


def _require_served_threshold(wrapper: "FESchemeWrapper", api: str) -> None:
    if (wrapper.scheme_type, wrapper.variant) != _SEPARATE_STEPS:
        others = sorted(set(registry.list_schemes(capabilities=(registry.ML_SERVERS, registry.THRESHOLD)))
                        - {"{}/{}".format(*_SEPARATE_STEPS)})
        raise NotImplementedError(
            "{}() is for {}/{}, whose partial decryptions have a wire form (ThresholdPartial), not '{}/{}'; "
            "aggregate_gradients runs the servers of {} in-process".format(
                api, *_SEPARATE_STEPS, wrapper.scheme_type, wrapper.variant, ", ".join(others) or "no other scheme"))


def _require_labelled_aggregation(wrapper: "FESchemeWrapper", api: str) -> None:
    """Reject multi-input FE for gradient aggregation.

    MIFE has no labels: the holder of one functional key may combine any
    ciphertext of each slot, so with element-wise (or per-round) encryption
    it learns the differences between a client's values -- the client's
    update up to one offset. Federated aggregation needs MCFE, whose
    ciphertexts are bound to labels.

    The per-client attribute-based MCFE is refused too: its clients may
    encrypt under one label for different sets of attributes, and the
    adapter aggregates the elements for one set.
    """
    if (wrapper.scheme_type, wrapper.variant) == ("mcfe", "kp_ab_pairing_per_client"):
        raise NotImplementedError(
            "{}() does not support '{}/{}': under one label its clients may encrypt for different sets of "
            "attributes, which the adapter does not aggregate. Use 'mcfe/kp_ab_pairing' (one set of attributes "
            "for all clients) or the scheme class directly.".format(api, wrapper.scheme_type, wrapper.variant)
        )
    if wrapper.scheme_type == "mife":
        raise NotImplementedError(
            "{}() does not support '{}/{}': multi-input FE has no labels, so a "
            "functional-key holder can combine a client's ciphertexts of different "
            "elements or rounds and learn the differences of its update. Use an "
            "MCFE scheme (e.g. 'mcfe/ddh') for gradient aggregation.".format(
                api, wrapper.scheme_type, wrapper.variant
            )
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_numpy(data: Any) -> np.ndarray:
    """Convert input to numpy array, handling torch.Tensor transparently."""
    if _HAS_TORCH and isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def tensor_to_ndarray(t: Any) -> np.ndarray:
    """Convert a PyTorch tensor to a numpy array (detach + cpu + numpy)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is not installed")
    return t.detach().cpu().numpy()


def ndarray_to_tensor(arr: np.ndarray) -> Any:
    """Convert a numpy array to a PyTorch tensor."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is not installed")
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# FESchemeWrapper
# ---------------------------------------------------------------------------


#: Schemes the ML adapter refuses, with the reason (single-input schemes whose sizes rule out gradients or features).
NOT_FOR_ML = {
    ("sife", "ib_lwe"): "toy parameters only, and at 128 bits a public key of 4.2 to 18 GB and ciphertexts of 3.8 to "
    "11 MB per vector; for identity-based access control use the identity directory of pyfe4ai.ac",
    ("sife", "ib_unbounded_lwe"): "toy parameters only and no security proof; with flooding at 2^-128 a "
    "public key of more than 1.2 TB and ciphertexts of more than 0.3 GB per coordinate; for identity-based access "
    "control use the identity directory of pyfe4ai.ac",
    ("sife", "kp_ab_lwe"): "toy parameters only; with flooding at 2^-128 a public key of more than 200 GB and "
    "ciphertexts of more than 60 MB per attribute label; for attribute-based access control use sife/kp_ab_pairing",
}

class FESchemeWrapper:
    """Unified wrapper around any PyFE4AI scheme.

    Manages the KeyGenerator lifecycle (setup + key distribution) and
    provides a consistent encrypt / decrypt surface regardless of the
    underlying scheme family. The wrapper runs the key generator itself and
    so forms a single trust domain (see :mod:`pyfe4ai.ml`).

    The wrapper accepts the registered ``(scheme_type, variant)`` pairs of
    :mod:`pyfe4ai.core.registry` (for example ``("sife", "ddh")``,
    ``("mcfe", "lwe_threshold")``), with their review status in
    :attr:`status`, except circuit FE (every ``bcfe/*`` scheme, see
    :mod:`pyfe4ai.ml.circuit_inference`) and the schemes of ``NOT_FOR_ML``.
    The FL helpers are narrower:
    :func:`encrypt_gradient` and :func:`aggregate_gradients` refuse MIFE (no
    labels, so a key holder could combine a client's ciphertexts across
    elements or rounds), and :func:`aggregate_gradients` and
    :func:`compute_linear` refuse the ``*_decentralized`` and ``*_threshold``
    variants, whose decryption is a multi-party protocol; use the scheme
    classes directly for those. The exceptions are the MCFE schemes with the
    capability ``ml_servers``, whose parties the wrapper runs in-process (see
    the module docstring): :func:`aggregate_gradients` and
    :func:`prepare_aggregation` take them, running the ``s`` decryption
    servers of a threshold scheme (with the enrolled ``servers``) and the
    clients' key derivation of a decentralized one. One process then holds
    every party's secrets: this shows the protocol's results and costs, not
    its threshold or decentralization guarantee. The single-input quadratic
    schemes ``quadratic/sgp`` and ``quadratic/quad`` serve quadratic inference
    (:func:`compute_quadratic`).

    ``mcfe/kp_ab_pairing`` and ``mcfe/ab_uipfe_pairing`` (capability
    ``access_control``) take the ``attributes`` of the round in
    :func:`encrypt_gradient` (one set for all clients with the first, a set of
    each client's own with the second) and the ``policy`` of the key in :func:`aggregate_gradients` and
    :func:`prepare_aggregation`; no other scheme takes either (see
    :mod:`pyfe4ai.ml`).

    A wrapper can be pickled and copied (``multiprocessing``, Ray): the copy
    carries the ``(nid, label)`` pairs used so far (and, for the MCFE whose
    decryption does not depend on the label, the label each encrypted gradient
    was aggregated under) and refuses them as the original does. Copies do not learn of labels used later by the original
    or by other copies, so encrypt each client's gradient for a label through
    one wrapper. A pickled wrapper carries everything it holds, the master
    secret key and every client's key included: do not ship it to workers
    that should only encrypt. Give such a worker its client's own crypto
    object instead -- the scheme class built from ``wrapper.pp`` and
    ``wrapper.kg.get_private_keys(nid)`` (e.g. ``MCFERingLWE({"id": nid,
    "precision": p, "keys": {"pp": pp, "sk": sk}})`` for ``mcfe/ring_lwe``),
    whose ``encrypt_lst_ndarray`` the worker calls. The wrapper of a pairing
    scheme cannot be pickled or copied at all (``TypeError``: its key generator
    holds a pairing-group object and group elements); build the crypto object
    of such a worker the same way, from ``wrapper.pp`` and
    ``wrapper.kg.get_private_keys(nid)``, which do pickle.

    Args:
        scheme_type: ``"sife"``, ``"mife"``, ``"mcfe"`` or ``"quadratic"``.
        variant: Variant name within the family, e.g. ``"ddh"``, ``"lwe"``,
            ``"damgard"``, ``"paillier"``, ``"ring_lwe"`` or
            ``"lwe_threshold"`` (see :func:`pyfe4ai.list_schemes <pyfe4ai.core.registry.list_schemes>`).
        keygen_config: Configuration dict for the KeyGenerator: the options
            of the scheme (``sec_param``, ``n``, ``security_profile`` and those
            of the variant, see the page *Configuration options*).
            ``group="ristretto255"`` selects the elliptic-curve instantiation
            of the ``ddh`` variants (``ddh_ristretto255``).
        precision: Quantization precision (0: no quantization).
        qmode: Quantization mode, ``"decimal"`` or ``"binary"``.
        crypto_options: Extra entries of the crypto objects' config, e.g.
            ``{"ct_format": "binary"}`` for the Ring-LWE MIFE / MCFE.

    Raises:
        ValueError: If ``(scheme_type, variant)`` is not registered.
        NotImplementedError: For a ``bcfe/*`` scheme or one of ``NOT_FOR_ML``.
    """

    def __init__(
        self,
        scheme_type: str,
        variant: str,
        keygen_config: dict,
        *,
        precision: int = 0,
        qmode: str = "decimal",
        crypto_options: dict | None = None,
    ) -> None:
        key = (scheme_type.lower(), variant.lower())
        registered = {s.key for s in registry.SCHEMES}
        group = keygen_config.get("group")
        if group not in (None, "modp") and key in registered:
            key = _group_variant(key, group)
        if key not in registered:
            supported = sorted(registry.list_schemes())
            raise ValueError(
                f"Unknown scheme '{scheme_type}/{variant}'. "
                f"Supported: {supported}"
            )
        scheme = registry.get_scheme(key)
        # 0.6: circuit FE (bcfe) computes circuits C(w, x) of one data owner's x, not the inner products of many
        # clients that the FL helpers aggregate. The inference path of the bounded-key schemes is
        # pyfe4ai.ml.circuit_inference; the bounded-collusion (GVW12) schemes have none
        if scheme.has(registry.BOUNDED_KEYS):
            raise NotImplementedError(
                "{}/{} is not for the FL helpers of FESchemeWrapper: it computes a circuit C(w, x) of one data "
                "owner's x, aggregates nothing across clients, and needs a key (a slot, at most max_keys) before "
                "the data it opens. For encrypted inference of a small model use pyfe4ai.ml.CircuitModel with "
                "issue_model_key, encrypt_model_input and predict (pyfe4ai.ml.circuit_inference)".format(*key))
        if scheme.has(registry.BOUNDED_COLLUSION):
            raise NotImplementedError(
                "{}/{} is not for the FL helpers of FESchemeWrapper, nor for federated learning: it computes a "
                "circuit C(w, x) of one data owner's x and aggregates nothing across clients (GVW12 bounded "
                "collusion: secure for coalitions of at most q keys). The encrypted inference of "
                "pyfe4ai.ml.circuit_inference (CircuitModel) runs bcfe/gc_ristretto255 and bcfe/gc_mlkem only, not "
                "this scheme; use its classes directly (pyfe4ai.create)".format(*key))
        if key in NOT_FOR_ML:
            raise NotImplementedError("the ML adapter refuses {}/{}: {}".format(*key, NOT_FOR_ML[key]))

        self.scheme_type, self.variant = key
        self.keygen_config = dict(keygen_config)
        self.crypto_options = dict(crypto_options or {})
        self.qconfig = QuantizationConfig(precision=precision, mode=qmode)
        self.has_label = scheme.has(registry.LABELS)
        #: Whether the scheme has the capability ``access_control``. The FL helpers take ``attributes=`` and
        #: ``policy=`` for the labelled one, ``mcfe/kp_ab_pairing`` (see :mod:`pyfe4ai.ml`).
        self.access_control = scheme.has(registry.ACCESS_CONTROL)
        #: Review status of the scheme (see :mod:`pyfe4ai.core.status`).
        self.status = get_scheme_status(*key)

        self._kg_cls = scheme.key_generator
        self._crypto_cls = scheme.crypto

        # KeyGenerator lifecycle
        self.kg = self._kg_cls(self.keygen_config)
        self.kg.setup()
        self.pp = self.kg.get_public_parameters()

        # Cache for crypto instances per nid, and the threshold servers per sid
        self._encryptors: dict[str, Any] = {}
        self._servers: dict[str, Any] = {}
        # Labels used for encryption, per client (reserved before encrypting,
        # under _label_lock), and weights aggregated, per label
        self._encrypted_labels: set[tuple[str, str]] = set()
        self._label_lock = threading.Lock()
        forksafe.track(self)  # a forked child: a new lock (_after_fork_in_child)
        self._aggregated: dict[str, dict] = {}
        # For the MCFE whose decryption does not depend on the label (pyfe4ai.ml.gradients._LABEL_FREE_DECRYPTION):
        # by a digest of each client gradient, the label of the first call that issued a key for it (under
        # _label_lock; one entry per client and aggregated round, never pruned)
        self._aggregated_ciphertexts: dict[bytes, str] = {}

    def __getstate__(self) -> dict:
        """Pickling and copying: the state without the lock and the cached
        crypto objects (rebuilt from the keys on use; they may hold native
        objects; threshold servers get their weight key shares again), with a
        snapshot of the used ``(nid, label)`` pairs (the copy refuses them
        too)."""
        state = self.__dict__.copy()
        del state["_label_lock"]
        state["_encryptors"] = {}
        state["_servers"] = {}
        with self._label_lock:
            state["_encrypted_labels"] = set(self._encrypted_labels)
            state["_aggregated_ciphertexts"] = dict(self._aggregated_ciphertexts)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.__dict__.setdefault("_servers", {})
        self.__dict__.setdefault("access_control", False)  # a wrapper pickled before the attribute existed
        self.__dict__.setdefault("_aggregated_ciphertexts", {})
        self._label_lock = threading.Lock()
        forksafe.track(self)

    def _after_fork_in_child(self) -> None:
        """In a forked child: a new lock (another thread of the parent may hold the old one)."""
        self._label_lock = threading.Lock()

    # -- crypto instance management ----------------------------------------

    def _get_encryptor(self, nid: str) -> Any:
        """Get or create a crypto instance for the given node id."""
        if nid not in self._encryptors:
            sk = self.kg.get_private_keys(nid)
            keys: dict[str, Any] = {"pp": self.pp}
            if sk is not None:
                keys["sk"] = sk
            config = dict(self.crypto_options, id=nid, precision=self.qconfig.precision, keys=keys)
            mode = getattr(self.kg, "matrix_mode", None)  # LWE schemes with a seeded matrix
            if mode is not None:
                config["matrix_mode"] = mode
            self._encryptors[nid] = self._crypto_cls(config)
        return self._encryptors[nid]

    def _get_decryptor(self, sid: str) -> Any:
        """Create a crypto instance for decryption (no sk needed)."""
        return self._crypto_cls(
            dict(self.crypto_options, id=sid, precision=self.qconfig.precision, keys={"pp": self.pp})
        )

    def _get_server(self, sid: str) -> Any:
        """Decryption server *sid* of the threshold scheme, made on first use
        (it keeps the weight key shares it is given).

        Raises:
            ValueError: If *sid* is not a server of the public parameters.
        """
        if sid not in _server_ids(self):
            raise ValueError("{!r} is not one of the servers {}".format(sid, _server_ids(self)))
        with self._label_lock:  # one object per server: the one given its weight key shares
            server = self._servers.get(sid)
            if server is None:
                server = self._servers[sid] = self._crypto_cls(
                    dict(self.crypto_options, id=sid, precision=self.qconfig.precision, keys={"pp": self.pp})
                )
        return server

    def get_decryption_keys(self, sid: str, **credentials) -> dict:
        """Derive functional decryption keys.

            Args:
                sid: Session / decryption-key identifier.
        """
        return self.kg.get_decryption_keys(sid, credentials=credentials)


@dataclass
class PreparedAggregation:
    """A functional key derived before the round (:func:`prepare_aggregation`);
    for a threshold MCFE the key shares of the enrolled ``servers``
    (``dk = {sid: key share}``) and ``sid`` the combiner.

    ``dk`` is key material (a functional key, or the servers' label key shares
    with their MAC and noise keys): keep it where the wrapper is, and do not
    send, log or store it elsewhere.

    For ``mcfe/kp_ab_pairing`` ``policy`` is the canonical encoding
    (:func:`~pyfe4ai.policy.encoding.canonical_encoding`) of the policy the
    key is for; the attributes of the ciphertexts are judged against it when
    the round is aggregated. It is ``None`` for the other schemes."""

    label: str | None
    sid: str
    fusion_weight: dict
    weight_scale: int
    n_chunks: int | None
    dk: dict
    allow_partial: bool
    servers: list | None = None
    policy: str | None = None


def _aggregated(result_arrays: list, weight_scale: int) -> np.ndarray:
    """The decrypted layers, scaled back from integer weights; one layer as is."""
    if weight_scale != 1:
        result_arrays = [np.asarray(ary, dtype=np.float64) / weight_scale for ary in result_arrays]
    if result_arrays and len(result_arrays) == 1:
        return result_arrays[0]
    return np.array(result_arrays)
