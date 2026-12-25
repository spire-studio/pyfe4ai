"""Vertical (feature-partitioned) federated inference with the ML adapter.

Several parties hold disjoint slices of the features of the same samples (a
bank the income features of a person, a hospital the clinical ones). Each
party encrypts its slice of each sample under the label of that sample
(:func:`encrypt_features_vertical`, one ciphertext per row); the key of a
weight vector split into per-party slices ``w_i`` opens, per label, the
score ``sum_i <x_i, w_i>`` (:func:`compute_linear_vertical`), and by the MCFE
guarantee nothing else about the slices. The parties are the clients of an
MCFE scheme (its ``lst_nid``), and each label names a sample. The schemes,
the refusals and what leaks to whom: *Vertical inference* in
``docs/api/ml.rst``.

One vector per ciphertext, always: a party's slice of one sample is one
ciphertext under that sample's label (for ``mcfe/ring_lwe`` one column of
its ``eta x k`` plaintext, ``k = 1``). Where the scheme has ``eta`` slots per
client, a shorter slice is padded with zeros, and its weights too.

A party encrypts at most once under a label: the wrapper refuses a label it
has used for the party (the pairs ``(nid, label)`` it also keeps for
:func:`~pyfe4ai.ml.encrypt_gradient`), and a batch with a label twice.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyfe4ai.core import registry
from pyfe4ai.core.exceptions import FESchemeError, FEValidationError
from pyfe4ai.core.ids import as_id, id_list, is_id
from pyfe4ai.core.status import get_scheme_status
from pyfe4ai.ml.inference import _finite, _real_floats
from pyfe4ai.ml.serialization import EncryptedFeatureSlice
from pyfe4ai.ml.wrapper import FESchemeWrapper, _client_keyed
from pyfe4ai.policy.attributes import clip
from pyfe4ai.schemes.mcfe.labels import encode_label

#: Schemes whose ``encrypt`` takes an ``eta x k`` matrix (``k`` vectors in the ring's coefficients; a slice is one
#: column of it) and whose functional keys are bound to a label (one key per row).
_RING_LWE = frozenset({("mcfe", "ring_lwe")})


def _refusal(scheme: registry.Scheme) -> str | None:
    """Why vertical inference does not run on *scheme* (a registered scheme), or ``None`` if it does.

    It runs on the MCFE schemes of one decryptor that are not known to be insecure.
    """
    family = scheme.family
    if family == "sife":
        return ("a single-input scheme scores the features of one party; vertical inference needs a multi-client "
                "scheme (mcfe/*), one client per party (encrypt_features and compute_linear serve one party)")
    if family == "mife":
        return ("no labels: one functional key combines a party's slice of one sample with another party's slice of "
                "another, so vertical inference needs a multi-client scheme with labels (mcfe/*)")
    if family == "quadratic":
        return ("quadratic FE computes a bilinear score x^T F y, not a sum of the parties' inner products; vertical "
                "inference needs a multi-client scheme with labels (mcfe/*)")
    if family != "mcfe":
        return "vertical inference needs a multi-client scheme with labels (mcfe/*)"
    status = get_scheme_status(*scheme.key)
    if status.status == registry.KNOWN_INSECURE:
        return ("the scheme is known-insecure ({}); see docs/security.rst".format(status.issue or status.note))
    if scheme.has(registry.ML_SERVERS, registry.THRESHOLD) and scheme.kind == registry.RING_LWE:
        return ("the wrapper runs the servers of this threshold scheme for aggregate_gradients only; vertical "
                "inference would need a label key share of every server for every sample; use mcfe/ring_lwe (one "
                "decryptor) or the scheme classes")
    if scheme.has(registry.ML_SERVERS):  # the other threshold and decentralized MCFE that the wrapper runs
        return ("its functional keys or its decryptions come from a protocol between parties (threshold or "
                "decentralized), which the wrapper runs in one process for aggregate_gradients and "
                "prepare_aggregation only (capability ml_servers); vertical inference is for the multi-client "
                "schemes of one decryptor: use mcfe/ring_lwe or the scheme classes")
    if scheme.has(registry.THRESHOLD) or scheme.has(registry.DECENTRALIZED):
        return ("its functional keys or its decryptions come from a protocol between parties (threshold or "
                "decentralized), which the wrapper does not run; use the scheme classes")
    return None


def _require_vertical(wrapper: FESchemeWrapper, api: str) -> None:
    """Raise unless vertical inference runs on the scheme of *wrapper*.

    Raises:
        NotImplementedError: With the reason of :func:`_refusal`.
    """
    reason = _refusal(registry.get_scheme((wrapper.scheme_type, wrapper.variant)))
    if reason is not None:
        raise NotImplementedError("{}() does not support '{}/{}': {}".format(
            api, wrapper.scheme_type, wrapper.variant, reason))


def _gated() -> list:
    """The schemes of vertical inference that take ``attributes=`` and ``policy=``."""
    return sorted(s.id for s in registry.SCHEMES
                  if s.has(registry.ACCESS_CONTROL) and _refusal(s) is None)


def _gate_argument(wrapper: FESchemeWrapper, api: str, name: str, value) -> None:
    """Check ``attributes=`` (*name*, at encryption) or ``policy=`` (for the key): required for an attribute-based
    scheme (``mcfe/ab_uipfe_pairing``), refused for the others.

    Raises:
        ValueError: If it is missing where it is required or given where it is not taken.
    """
    scheme = "{}/{}".format(wrapper.scheme_type, wrapper.variant)
    if wrapper.access_control:
        if value is None:
            raise ValueError("{}() for '{}' needs {}: pass {}=".format(
                api, scheme, {"attributes": "the attributes the slice is encrypted for",
                              "policy": "the policy of the key"}[name], name))
    elif value is not None:
        raise ValueError("{}= is not taken by {}() for '{}' (policy-gated vertical inference: {})".format(
            name, api, scheme, ", ".join(_gated())))


def _party(wrapper: FESchemeWrapper, nid, api: str):
    """*nid* as a client id of *wrapper* (numpy integers read as ints).

    Raises:
        ValueError: If it is missing or not an enrolled client.
    """
    if nid is None:
        raise ValueError("{}() needs nid=, the party (an enrolled client) whose slice this is".format(api))
    nid = as_id(nid)
    if not is_id(nid) or nid not in list(wrapper.kg.lst_nid):
        raise ValueError("{}(): nid {} is not an enrolled client of the wrapper (lst_nid)".format(
            api, clip(repr(nid))))
    return nid


def _slots(wrapper: FESchemeWrapper, nid) -> int | None:
    """The number of slots of party *nid* (the scheme's ``eta``, an int or one per client); ``None`` for a scheme
    whose vectors have any length up to ``max_dim`` (``mcfe/ab_uipfe_pairing``)."""
    eta = wrapper.pp.get("eta")
    if eta is None:
        return None
    return int(eta[nid]) if isinstance(eta, dict) else int(eta)


def _capacity(wrapper: FESchemeWrapper, nid) -> int:
    """The longest slice party *nid* can encrypt: its slots, or the scheme's ``max_dim``."""
    slots = _slots(wrapper, nid)
    return slots if slots is not None else int(wrapper.pp["max_dim"])


def _padded(wrapper: FESchemeWrapper, nid, values: list) -> list:
    """*values* (a slice or its weights, as ints) with zeros up to the slots of party *nid*."""
    slots = _slots(wrapper, nid)
    return values if slots is None else values + [0] * (slots - len(values))


def _numbers(value, what: str, api: str) -> np.ndarray:
    """*value* (a numpy array, a ``torch.Tensor``, a list or a tuple of real numbers) as a float64 array, by the
    one conversion of the inference functions (:func:`~pyfe4ai.ml.inference._real_floats`), after a stricter check
    of its own: ``None``, a dict, a str or bytes as a whole are refused too (numpy would read a numeric string as a
    number).

    Raises:
        FEValidationError: (a ``ValueError``) For ``None``, a dict, a str, bytes, or values that are not real numbers
            within the range of a float (complex, strings that are no number, other objects, ragged lists), naming
            *api* and no value, raised ``from None``.
    """
    message = "{}(): {} must be real numbers (a numpy array, a torch.Tensor, a list or a tuple)".format(api, what)
    if value is None or isinstance(value, (dict, str, bytes)):
        raise FEValidationError("{}, got {}".format(message, type(value).__name__))
    return _real_floats(value, message)


def _plaintext_bound(wrapper: FESchemeWrapper) -> int | None:
    """The bound of the scheme on a quantized entry of a slice (``bound_x``, or ``bound`` for ``mcfe/damgard``);
    ``None`` for the DDH schemes, which bound only the result."""
    for name in ("bound_x", "bound"):
        if wrapper.pp.get(name) is not None:
            return int(wrapper.pp[name])
    return None


def _row_labels(labels, rows: int, api: str) -> list:
    """*labels* as a list of *rows* distinct strings.

    Raises:
        ValueError: If they are missing, are not one ``str`` per row, or repeat a label.
    """
    if labels is None:
        raise ValueError("{}() needs labels=, one str per row: the labels of the samples".format(api))
    if isinstance(labels, (str, bytes)) or not hasattr(labels, "__iter__"):
        raise ValueError("{}(): labels must be a list of str, one per row".format(api))
    labels = list(labels)
    if len(labels) != rows:
        raise ValueError("{}(): {} labels for {} rows; one label per row".format(api, len(labels), rows))
    if any(not isinstance(label, str) for label in labels):
        raise ValueError("{}(): every label must be a str".format(api))
    labels = [str(label) for label in labels]          # numpy.str_ as str
    if len(set(labels)) != len(labels):
        raise ValueError("{}(): the labels must be distinct: a party encrypts at most once under a label".format(api))
    for label in labels:
        encode_label(label)                            # FEValidationError for a label that is not valid text
    return labels


def encrypt_features_vertical(
    features: np.ndarray | Any,
    wrapper: FESchemeWrapper,
    *,
    nid: str | None = None,
    labels: list | None = None,
    attributes: Any = None,
) -> list[EncryptedFeatureSlice]:
    """Encrypt one party's slice of the features of each sample, for vertical inference.

    Row ``r`` of *features* is the party's slice of sample ``r``; it is
    quantized with the wrapper's precision and encrypted on its own under
    ``labels[r]``, one ciphertext per row (one vector per ciphertext, also for
    ``mcfe/ring_lwe``). Where the scheme has ``eta`` slots per client
    (``eta`` an int, or one per client for ``mcfe/ddh`` and
    ``mcfe/ddh_ristretto255``), a slice may be shorter than the party's
    slots and is padded with zeros.

    Every party of a sample encrypts under the same label, and a party at
    most once under a label: the wrapper refuses a label it has used for
    *nid* (here or in :func:`~pyfe4ai.ml.encrypt_gradient`) and labels that
    repeat. It checks every row (its length, its quantized entries against
    the scheme's bound, its label) before it reserves the labels or encrypts
    any row, so a batch it refuses reserves nothing. A copy of the wrapper
    does not know the labels used after the copy, and another wrapper or the
    scheme class knows none: a party in a process of its own keeps its own
    record of them.

    Args:
        features: Matrix of shape ``(rows, dim)`` (numpy array,
            ``torch.Tensor`` or nested list): the party's ``dim`` features of
            each sample.
        wrapper: FE scheme wrapper instance of an MCFE scheme, the parties its
            clients.
        nid: The party: an enrolled client (``lst_nid``). Required.
        labels: One ``str`` per row, the label of its sample, the same at
            every party. Required.
        attributes: For ``mcfe/ab_uipfe_pairing`` only, and required there:
            the attribute labels the party's slices are encrypted for; the
            key's policy must be satisfied by every party's attributes.

    Returns:
        One :class:`~pyfe4ai.ml.EncryptedFeatureSlice` per row, in the order
        of the rows.

    Raises:
        ValueError: For *nid* or *labels* missing or wrongly given, a label
            used before for *nid*, *attributes* missing where it is required
            or given where it is not taken, *features* that is not a matrix
            of at least one row and one column, or a slice longer than the
            party's slots (or ``max_dim``).
        FEValidationError: (a ``ValueError``) For *features* that are not
            real numbers within the range of a float (``None``, a dict, a
            str, bytes, complex values, strings that are no number, other
            objects, ragged lists; the message names no value), an entry that
            is not finite, a quantized entry beyond the scheme's bound
            (``bound_x``, ``bound``) or an int64, or a label that is not
            valid text.
        NotImplementedError: For a scheme that vertical inference does not
            serve: not MCFE, known-insecure, threshold or decentralized.
    """
    api = "encrypt_features_vertical"
    _require_vertical(wrapper, api)
    nid = _party(wrapper, nid, api)
    _gate_argument(wrapper, api, "attributes", attributes)
    arr = _numbers(features, "features", api)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("{}(): features must be a matrix of at least one row (sample) and one column, got shape {}"
                         .format(api, arr.shape))
    labels = _row_labels(labels, arr.shape[0], api)
    capacity = _capacity(wrapper, nid)
    if arr.shape[1] > capacity:
        raise ValueError("{}(): the slice of party {} has {} features, more than its {} slots".format(
            api, clip(repr(nid)), arr.shape[1], capacity))
    _finite(arr, "features")
    qcfg = wrapper.qconfig
    quantized = qcfg.quantize_array(arr)
    bound = _plaintext_bound(wrapper)
    if bound is not None and quantized.size and int(np.max(np.abs(quantized))) > bound:
        row = int(np.argmax(np.max(np.abs(quantized), axis=1) > bound))
        raise FEValidationError("{}(): row {} has a quantized entry beyond the bound {} of the scheme (its features "
                                "times {})".format(api, row, bound, qcfg.scale_factor))
    quantized = quantized.tolist()
    encryptor = wrapper._get_encryptor(nid)
    matrix = (wrapper.scheme_type, wrapper.variant) in _RING_LWE

    pairs = [(nid, label) for label in labels]
    with wrapper._label_lock:      # reserve every label of the batch before encrypting, as encrypt_gradient does
        used = [label for _, label in pairs if (nid, label) in wrapper._encrypted_labels]
        if used:
            raise ValueError("{}(): party {} already encrypted under the label {}; use a fresh label for every "
                             "sample".format(api, clip(repr(nid)), clip(repr(used[0]))))
        wrapper._encrypted_labels.update(pairs)
    out = []
    try:
        for row, label in zip(quantized, labels):
            values = _padded(wrapper, nid, [int(v) for v in row])
            if matrix:
                ct = encryptor.encrypt([[v] for v in values], label)     # one column: one vector
            elif attributes is not None:
                ct = encryptor.encrypt(values, label, attributes=attributes)
            else:
                ct = encryptor.encrypt(values, label)
            out.append(EncryptedFeatureSlice(ciphertext=ct, nid=nid, label=label, dim=arr.shape[1],
                                             precision=qcfg.precision, mode=qcfg.mode))
    except BaseException:          # interrupted: no ciphertext of the batch leaves, its labels are free again
        with wrapper._label_lock:
            wrapper._encrypted_labels.difference_update(pairs)
        raise
    return out


def _party_rows(encrypted: dict, parties: list, api: str, matrix: bool = False) -> dict:
    """``{nid: [EncryptedFeatureSlice, ...]}`` of *encrypted*, after the checks of the rows.

    Raises:
        ValueError: For a value that is not a slice or a list of slices, parties with different numbers of rows or
            none, a slice filed under another party than its ``nid``, a party whose slices differ in length, a slice
            of several vectors (*matrix*: ``mcfe/ring_lwe``, ``k > 1``), rows whose labels differ between parties,
            and a label on two rows.
    """
    rows = {}
    for nid in parties:
        value = encrypted[nid]
        batch = [value] if isinstance(value, EncryptedFeatureSlice) else value
        if not isinstance(batch, (list, tuple)) or not all(isinstance(s, EncryptedFeatureSlice) for s in batch):
            raise ValueError("{}(): the slices of party {} must be an EncryptedFeatureSlice or a list of them".format(
                api, clip(repr(nid))))
        rows[nid] = list(batch)
    counts = {len(batch) for batch in rows.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("{}(): every party needs one slice per row, and at least one row: the parties have {} "
                         "slices".format(api, clip(repr({nid: len(b) for nid, b in rows.items()}), 120)))
    for nid, batch in rows.items():
        if any(as_id(s.nid) != nid for s in batch):
            raise ValueError("{}(): a slice is filed under another party than the one it names (its nid)".format(api))
        if len({s.dim for s in batch}) != 1:
            raise ValueError("{}(): the slices of party {} differ in length".format(api, clip(repr(nid))))
        if matrix and any(s.ciphertext.get("k", 1) != 1 for s in batch):
            raise ValueError("{}(): a slice of party {} holds several vectors (k > 1); the adapter puts one in each "
                             "ciphertext".format(api, clip(repr(nid))))
    first = rows[parties[0]]
    seen = {}
    for r, ref in enumerate(first):
        if any(rows[nid][r].label != ref.label for nid in parties):
            raise ValueError("{}(): the slices of row {} are not all under one label (the rows of the parties must be "
                             "in one order)".format(api, r))
        if ref.label in seen:
            raise ValueError("{}(): rows {} and {} have the same label; a party encrypts at most once under a label"
                             .format(api, seen[ref.label], r))
        seen[ref.label] = r
    return rows


def compute_linear_vertical(
    encrypted: dict,
    wrapper: FESchemeWrapper,
    weights: dict,
    *,
    sid: str = "sid_infer",
    policy: Any = None,
) -> np.ndarray:
    """Compute the score ``sum_i <x_i, w_i>`` of every sample from the parties' encrypted slices.

    *encrypted* holds, for every party, its slices of the samples in one
    order (the lists of :func:`encrypt_features_vertical`; one slice for one
    sample); row ``r`` of every party must be under one label. *weights*
    holds each party's slice ``w_i`` of the weight vector, of the length of
    its feature slices, quantized with the wrapper's precision (and padded
    with zeros to its slots). The functional key of the weights is derived
    once and opens every row, except for ``mcfe/ring_lwe``, whose keys are
    bound to a label: there one key per row. Entry ``r`` of the result is the
    score of row ``r``.

    The wrapper applies a default policy: every enrolled party takes part,
    with slices and a weight slice that is not all zero (a party with zero
    weights would leave the score of the others alone). That refusal guards
    against accidents in one call, not against a key holder: the per-party
    terms are not protected from a decryptor that holds keys for two weight
    vectors that differ in one party's slice. ``(w_A, w_B)`` and
    ``(w_A, 2 w_B)``, both accepted, give ``<x_B, w_B>`` by their difference,
    and so ``<x_A, w_A>``. A weight vector with one non-zero entry reads that
    feature of every sample, and keys for as many independent weight vectors
    as there are features read every sample's features. The key authority
    must vet the set of weight vectors it issues keys for, not each one alone
    (see :ref:`vertical-inference`).

    Args:
        encrypted: ``{nid: [EncryptedFeatureSlice, ...]}`` (or one slice per
            party), for every enrolled party and no other.
        wrapper: FE scheme wrapper instance of an MCFE scheme.
        weights: ``{nid: weight slice}``, each a vector of numbers (a numpy
            array, a ``torch.Tensor``, a list or a tuple), for every enrolled
            party and no other.
        sid: Session / decryption-key identifier.
        policy: For ``mcfe/ab_uipfe_pairing`` only, and required there: the
            policy of the key (a :class:`~pyfe4ai.policy.formula.Formula` or
            its text), which the attributes of every party's slices must
            satisfy.

    Returns:
        The scores, as a float array of one entry per row.

    Raises:
        ValueError: For an argument missing or wrongly given (*encrypted* or
            *weights* that is not a dict by party, misses a party or names
            one that is not enrolled; slices that are not of one order of
            rows under common labels, are filed under another party, differ
            in length within a party or in quantization from the wrapper, or
            hold several vectors; a weight slice of another length than its
            party's slices, or all zero), and *policy* missing where it is
            required or given where it is not taken.
        FEValidationError: (a ``ValueError``) For a weight slice that is not
            real numbers (as *features* of
            :func:`encrypt_features_vertical`), a weight that is not finite,
            or one beyond an int64 once quantized.
        NotImplementedError: For a scheme that vertical inference does not
            serve.
        FEKeyError: If the attributes of a party's slice do not satisfy the
            policy (``mcfe/ab_uipfe_pairing``).
        FESchemeError: If a score lies outside the decryption bound. A
            lattice scheme may not tell a slice of another setup or label: it
            can decrypt to a wrong value inside the bound.
    """
    api = "compute_linear_vertical"
    _require_vertical(wrapper, api)
    _gate_argument(wrapper, api, "policy", policy)
    if not isinstance(encrypted, dict) or not isinstance(weights, dict):
        raise ValueError("{}() needs the encrypted slices and the weights as dicts by party".format(api))
    encrypted = _client_keyed(encrypted, "the encrypted slices")
    weights = _client_keyed(weights, "the weights")
    parties = list(wrapper.kg.lst_nid)
    for what, given in (("encrypted slices", encrypted), ("weights", weights)):
        missing = [nid for nid in parties if nid not in given]
        unknown = id_list(nid for nid in given if nid not in parties)
        if missing or unknown:
            raise ValueError("{}() needs the {} of every party (enrolled client) and no other: missing {}, not a "
                             "party {}".format(api, what, clip(repr(missing), 120), clip(repr(unknown), 120)))
    rows = _party_rows(encrypted, parties, api, matrix=(wrapper.scheme_type, wrapper.variant) in _RING_LWE)
    qcfg = wrapper.qconfig
    for nid, batch in rows.items():
        if batch[0].precision != qcfg.precision or batch[0].mode != qcfg.mode or any(
                (s.precision, s.mode) != (batch[0].precision, batch[0].mode) for s in batch):
            raise ValueError("{}(): the slices of party {} are not quantized as the wrapper ({}, precision {})".format(
                api, clip(repr(nid)), qcfg.mode, qcfg.precision))

    fusion_weight = {}
    for nid in parties:
        w = _finite(np.ravel(_numbers(weights[nid], "the weights of party {}".format(clip(repr(nid))), api)),
                    "weights")
        dim = rows[nid][0].dim
        if w.size != dim:
            raise ValueError("{}(): the weights of party {} have {} entries, its slices {}".format(
                api, clip(repr(nid)), w.size, dim))
        q = [int(v) for v in qcfg.quantize_array(w).tolist()]
        if not any(q):
            raise ValueError("{}(): the weights of party {} are all zero (at precision {}): the score would leave the "
                             "party out".format(api, clip(repr(nid)), qcfg.precision))
        fusion_weight[nid] = _padded(wrapper, nid, q)

    credentials: dict[str, Any] = {"fusion_weight": fusion_weight}
    if policy is not None:
        credentials["policy"] = policy
    per_label = (wrapper.scheme_type, wrapper.variant) in _RING_LWE
    dk = None if per_label else wrapper.get_decryption_keys(sid, **credentials)
    decryptor = wrapper._get_decryptor(sid)

    values = []
    for r in range(len(rows[parties[0]])):
        label = rows[parties[0]][r].label
        key = wrapper.get_decryption_keys(sid, label=label, **credentials) if per_label else dk
        raw = decryptor.decrypt({nid: rows[nid][r].ciphertext for nid in parties}, key, fusion_weight, label)
        if isinstance(raw, list):            # a matrix ciphertext: one column, one score
            if len(raw) != 1:
                raise ValueError("{}(): the slices of row {} hold {} vectors; the adapter puts one in each "
                                 "ciphertext".format(api, r, len(raw)))
            raw = raw[0]
        if raw is None:
            raise FESchemeError("the score of row {} does not decrypt (result outside the decryption bound, or key and "
                                "ciphertexts do not match)".format(r))
        values.append(qcfg.dequantize(int(raw), order=2))
    return np.array(values, dtype=np.float64)
