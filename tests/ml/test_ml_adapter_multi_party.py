"""The ML adapter with the decentralized and threshold MCFE whose parties it runs in-process (capability
``ml_servers``), besides ``mcfe/ring_lwe_threshold`` (test_ml_adapter_threshold.py): the decryption servers of
``mcfe/ddh_threshold``, ``mcfe/lwe_threshold`` and ``mcfe/fh_multi_ipe_pairing_threshold``, and the clients' key
derivation of ``mcfe/ddh_decentralized``, ``mcfe/lwe_decentralized``, ``mcfe/ring_lwe_decentralized``,
``mcfe/paillier_decentralized`` and ``mcfe/fh_multi_ipe_pairing_decentralized``.

Each aggregate is the plaintext weighted sum (plain, prepared and, where the scheme has an offline phase, offline
rounds, with the gradients sent as JSON); the servers, the clients that derive the key, the refusals, and the one
decentralized scheme the adapter does not run (``mcfe/uipfe_pairing_decentralized``).
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pyfe4ai
from pyfe4ai.core import registry, stability, status
from pyfe4ai.core.exceptions import FESchemeError
from pyfe4ai.ml import (
    EncryptedGradient,
    FESchemeWrapper,
    aggregate_gradients,
    combine_partial_decryptions,
    compute_linear_vertical,
    encrypt_features_vertical,
    encrypt_gradient,
    partial_decrypt_gradients,
    precompute_gradient,
    prepare_aggregation,
)
from pyfe4ai.ml.gradients import _KEY_SHARE_ARGUMENTS
from pyfe4ai.ml.threshold import _LABEL_ARGUMENT
from pyfe4ai.ml.vertical import _refusal as vertical_refusal
from pyfe4ai.primitives.pairing.pairing_backend import pairing_available

ROOT = Path(__file__).resolve().parents[2]
NIDS = ["nid_0", "nid_1", "nid_2"]
SIDS = ["sid_0", "sid_1", "sid_2"]
WEIGHTS = {"nid_0": 1, "nid_1": 2, "nid_2": 1}
SHAPE = (3, 7)
SMALL = (2, 3)
_CLIENTS = {"n": 3, "lst_nid": NIDS, "eta": 1}
_SERVERS = {"s": 3, "t": 2, "lst_sid": SIDS}
_LWE = {"sec_param": 64, "lwe_n": 16, "bound_x": 50, "bound_y": 2}

#: Small configurations; the gradients are in [-2, 2] with one decimal (precision 1), the weights at most 2.
THRESHOLD = {
    "ddh_threshold": {"sec_param": 128, **_SERVERS},
    "lwe_threshold": {**_LWE, **_SERVERS},
    "fh_multi_ipe_pairing_threshold": {"sec_param": 64, "bound_x": 50, "bound_y": 2, **_SERVERS},
}
DECENTRALIZED = {
    "ddh_decentralized": {"sec_param": 128},
    "lwe_decentralized": dict(_LWE),
    "ring_lwe_decentralized": {"sec_param": 64, "ring_n": 16, "bound_x": 50, "bound_y": 2},
    "paillier_decentralized": {"sec_param": 64, "bit_length": 64, "bound_x": 50, "bound_y": 2},
    "fh_multi_ipe_pairing_decentralized": {"sec_param": 64, "bound_x": 50, "bound_y": 2},
}
SERVED = sorted(THRESHOLD) + sorted(DECENTRALIZED)
#: The schemes that need a weight of every enrolled client (a weight 0 with the client's ciphertext is accepted).
EVERY_CLIENT = {"fh_multi_ipe_pairing_threshold", "ring_lwe_decentralized", "fh_multi_ipe_pairing_decentralized"}


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", os.path.join(tmp_path, "config"))


def _wrapper(variant: str, **extra) -> FESchemeWrapper:
    if "pairing" in variant and not pairing_available():
        pytest.skip("no pairing backend for the default group")
    config = dict(THRESHOLD.get(variant) or DECENTRALIZED[variant], **_CLIENTS)
    return FESchemeWrapper("mcfe", variant, dict(config, **extra), precision=1)


def _grads(seed: int, shape=SHAPE) -> dict:
    rng = np.random.default_rng(seed)
    return {nid: np.round(rng.uniform(-2, 2, shape), 1) for nid in NIDS}


def _expected(grads: dict, weights=WEIGHTS):
    return sum(weights[nid] * grads[nid] for nid in weights)


def _encrypt(wrapper, grads: dict, label: str, precomputed=None) -> dict:
    precomputed = precomputed or {}
    return {nid: encrypt_gradient(grads[nid], wrapper, nid=nid, label=label, precomputed=precomputed.get(nid))
            for nid in grads}


def _sent(enc: dict) -> dict:
    """Encrypted gradients as received over JSON: the same records (JSON names an integer server id of a tag as a
    string, which the servers read back)."""
    out = {}
    for nid, gradient in enc.items():
        wire = json.loads(json.dumps(gradient.to_dict()))
        out[nid] = EncryptedGradient.from_dict(wire)
        assert json.loads(json.dumps(out[nid].to_dict())) == wire
        assert (out[nid].shape, out[nid].nid, out[nid].precision) == (gradient.shape, gradient.nid, gradient.precision)
    return out


def test_the_schemes_whose_parties_the_adapter_runs():
    served = set(pyfe4ai.list_schemes(capabilities=registry.ML_SERVERS))
    assert served == {"mcfe/" + variant for variant in SERVED} | {"mcfe/ring_lwe_threshold"}
    assert "mcfe/uipfe_pairing_decentralized" not in served
    # an experimental path: an experimental scheme, or a stable one whose capability ml_servers is marked experimental
    assert "experimental" in registry.CAPABILITIES[registry.ML_SERVERS]
    for scheme_id in served:
        tier = stability.tier(scheme_id)
        assert tier == stability.EXPERIMENTAL_TIER or (
            tier == stability.STABLE
            and registry.ML_SERVERS in stability.EXPERIMENTAL_CAPABILITIES.get(scheme_id, frozenset())), scheme_id
        assert status.tier_text(*scheme_id.split("/")) in ("experimental", "stable; experimental: ml_servers")
    assert status.tier_text("mcfe", "ring_lwe_threshold") == "experimental"
    # the call form of every threshold MCFE whose servers the wrapper runs: the label an argument of the servers and
    # the combiner, or not
    threshold = {tuple(s.split("/")) for s in pyfe4ai.list_schemes(capabilities=[registry.ML_SERVERS,
                                                                                registry.THRESHOLD])}
    assert set(_LABEL_ARGUMENT) == threshold
    for key, label_argument in _LABEL_ARGUMENT.items():
        crypto = registry.get_scheme(key).crypto
        for method in (crypto.compute_lst_ndarray_ct, crypto.decrypt_lst_ndarray_ct):
            assert ("label" in inspect.signature(method).parameters) == label_argument, (key, method)
    # and of every decentralized one: the arguments of the key share after the weights
    expected = {"ring_lwe_decentralized": ["label", "n_chunks"], "fh_multi_ipe_pairing_decentralized": ["tag_f"]}
    for scheme_id in pyfe4ai.list_schemes(capabilities=[registry.ML_SERVERS, registry.DECENTRALIZED]):
        scheme = registry.get_scheme(scheme_id)
        names = list(inspect.signature(scheme.crypto.derive_function_decryption_key_share).parameters)
        assert names[:2] == ["self", "fusion_weight"] and names[2:] == expected.get(scheme.variant, []), scheme_id
        assert (len(_KEY_SHARE_ARGUMENTS[scheme.key]({"label": "l", "n_chunks": 1}))
                if scheme.key in _KEY_SHARE_ARGUMENTS else 0) == len(names) - 2, scheme_id


@pytest.mark.parametrize("variant", SERVED)
def test_rounds_aggregate_to_the_weighted_sum(variant):
    w = _wrapper(variant)
    offline = hasattr(w._crypto_cls, "precompute")
    for r, phase in enumerate(["plain", "prepared", "offline"]):
        if phase == "offline" and not offline:
            continue
        label, grads = "r%d" % r, _grads(r)
        prepared = prepare_aggregation(w, WEIGHTS, shape=SHAPE, label=label) if phase != "plain" else None
        pre = {nid: precompute_gradient(SHAPE, w, nid=nid, label=label) for nid in NIDS} if phase == "offline" else None
        received = _sent(_encrypt(w, grads, label, pre))
        if prepared is None:
            out = aggregate_gradients(received, w, WEIGHTS, label=label)
        else:
            out = aggregate_gradients(received, w, label=label, prepared=prepared)
        assert out.shape == SHAPE and out.dtype == np.float64
        np.testing.assert_allclose(out, _expected(grads), atol=1e-9)


@pytest.mark.parametrize("variant", sorted(THRESHOLD))
def test_the_wrapper_runs_the_enrolled_servers(variant):
    sids = [1, 2, 3]  # integer server ids, through the JSON of the gradients
    w = _wrapper(variant, lst_sid=sids)
    grads = _grads(4, SMALL)
    prepared = prepare_aggregation(w, WEIGHTS, shape=SMALL, label="a")
    assert prepared.servers == [1, 2] and set(prepared.dk) == {1, 2}  # the first t servers by default
    out = aggregate_gradients(_sent(_encrypt(w, grads, "a")), w, label="a", prepared=prepared)
    np.testing.assert_allclose(out, _expected(grads), atol=1e-9)
    for r, servers in enumerate(([3, 1], sids)):
        label = "b%d" % r
        prepared = prepare_aggregation(w, WEIGHTS, shape=SMALL, label=label, servers=servers)
        assert prepared.servers == servers and set(prepared.dk) == set(servers)
        received = _sent(_encrypt(w, grads, label))
        np.testing.assert_allclose(aggregate_gradients(received, w, label=label, prepared=prepared),
                                   _expected(grads), atol=1e-9)
        with pytest.raises(ValueError, match="servers"):  # the prepared key shares are for other servers
            aggregate_gradients(received, w, label=label, prepared=prepared, servers=[1, 2])
    received = _sent(_encrypt(w, grads, "c"))
    np.testing.assert_allclose(aggregate_gradients(received, w, WEIGHTS, label="c", servers=[2, 3]),
                               _expected(grads), atol=1e-9)
    assert sorted(w._servers) == sids  # one object per server, kept
    for servers in ([1], [1, 1], [1, 9], ["sid_0", "sid_1"]):
        with pytest.raises(ValueError, match="servers"):
            aggregate_gradients(received, w, WEIGHTS, label="c", servers=servers)


@pytest.mark.parametrize("variant", sorted(THRESHOLD))
def test_the_partial_decryptions_stay_in_the_process(variant):
    w = _wrapper(variant)
    prepared = prepare_aggregation(w, WEIGHTS, shape=SHAPE, label="r")
    enc = _encrypt(w, _grads(5), "r")
    with pytest.raises(NotImplementedError, match="ring_lwe_threshold.*ThresholdPartial"):
        partial_decrypt_gradients(enc, w, prepared, server="sid_0")
    with pytest.raises(NotImplementedError, match="ring_lwe_threshold"):
        combine_partial_decryptions({}, w, prepared)


@pytest.mark.parametrize("variant", sorted(DECENTRALIZED))
def test_every_enrolled_client_derives_its_key_share(variant, monkeypatch):
    w = _wrapper(variant)
    calls = []
    real = w._crypto_cls.derive_function_decryption_key_share

    def spy(self, *args):
        calls.append((self.id, args))
        return real(self, *args)

    monkeypatch.setattr(w._crypto_cls, "derive_function_decryption_key_share", spy)
    grads = _grads(6)
    prepared = prepare_aggregation(w, WEIGHTS, shape=SHAPE, label="r")
    assert prepared.servers is None
    assert sorted(nid for nid, _ in calls) == NIDS and all(args[0] == {n: [v] for n, v in WEIGHTS.items()}
                                                          for _, args in calls)
    if variant == "ring_lwe_decentralized":  # bound to the label and the two chunks of 21 elements (ring_n 16)
        assert {args[1:] for _, args in calls} == {("r", 2)}
    if variant == "fh_multi_ipe_pairing_decentralized":  # one function tag for the clients of one key
        assert len({args[1] for _, args in calls}) == 1
    np.testing.assert_allclose(aggregate_gradients(_encrypt(w, grads, "r"), w, label="r", prepared=prepared),
                               _expected(grads), atol=1e-9)
    # zero weights: the client left out still gives its (zero) share
    calls.clear()
    weights = dict(WEIGHTS, nid_1=0)
    out = aggregate_gradients(_encrypt(w, grads, "z"), w, weights, label="z", allow_partial=True)
    np.testing.assert_allclose(out, _expected(grads, weights), atol=1e-9)
    assert sorted(nid for nid, _ in calls) == NIDS
    with pytest.raises(ValueError, match="threshold"):
        aggregate_gradients(_encrypt(w, grads, "s"), w, WEIGHTS, label="s", servers=["sid_0", "sid_1"])
    with pytest.raises(ValueError, match="threshold"):
        prepare_aggregation(w, WEIGHTS, shape=SHAPE, label="s", servers=["sid_0", "sid_1"])
    with pytest.raises(NotImplementedError, match="derive_function_decryption_key_share"):
        w.get_decryption_keys("sid_agg", fusion_weight={nid: [1] for nid in NIDS})


def test_the_function_hiding_clients_derive_each_key_under_a_fresh_tag(monkeypatch):
    w = _wrapper("fh_multi_ipe_pairing_decentralized")
    tags = []
    real = w._crypto_cls.derive_function_decryption_key_share

    def spy(self, fusion_weight, tag_f):
        tags.append(tag_f)
        return real(self, fusion_weight, tag_f)

    monkeypatch.setattr(w._crypto_cls, "derive_function_decryption_key_share", spy)
    grads = _grads(7, SMALL)
    prepared = prepare_aggregation(w, WEIGHTS, shape=SMALL, label="a")
    enc = _encrypt(w, grads, "a")
    np.testing.assert_allclose(aggregate_gradients(enc, w, label="a", prepared=prepared), _expected(grads), atol=1e-9)
    # a second key for the same label and weights: a tag of its own too (not one derived from the label)
    np.testing.assert_allclose(aggregate_gradients(enc, w, WEIGHTS, label="a"), _expected(grads), atol=1e-9)
    assert len(tags) == 6 and len(set(tags)) == 2
    aggregate_gradients(_encrypt(w, grads, "b"), w, WEIGHTS, label="b")
    # three keys (one prepared, two issued for a round), each for all three clients under a tag of its own
    assert len(tags) == 9 and len(set(tags)) == 3 and all(tags.count(tag) == 3 for tag in tags)


LABEL_FREE = ["fh_multi_ipe_pairing", "fh_multi_ipe_pairing_decentralized"]


def _label_free_wrapper(variant):
    if variant == "fh_multi_ipe_pairing":
        if not pairing_available():
            pytest.skip("no pairing backend for the default group")
        return FESchemeWrapper("mcfe", variant, dict(_CLIENTS, sec_param=64, bound_x=50, bound_y=2), precision=1)
    return _wrapper(variant)


@pytest.mark.parametrize("variant", LABEL_FREE)
def test_a_gradient_whose_decryption_ignores_the_label_keeps_its_label(variant):
    # the ciphertexts of round a decrypt under any label: under a fresh label with other weights, the two results
    # would isolate the gradient of nid_1 (W2 - W1 = (0, 1, 0)); the wrapper refuses the second label
    w = _label_free_wrapper(variant)
    grads, w1 = _grads(9, SMALL), {nid: 1 for nid in NIDS}
    enc = _encrypt(w, grads, "a")
    np.testing.assert_allclose(aggregate_gradients(enc, w, w1, label="a"), _expected(grads, w1), atol=1e-9)
    with pytest.raises(ValueError, match="aggregate_gradients\\(\\): the encrypted gradient of 'nid_0' was "
                                         "aggregated under label 'a'"):
        aggregate_gradients(enc, w, WEIGHTS, label="b")
    assert "b" not in w._aggregated  # refused before a key was issued: label b is not tied to WEIGHTS
    with pytest.raises(ValueError, match="under label 'a'"):  # the same gradients through JSON
        aggregate_gradients(_sent(enc), w, WEIGHTS, label="b")
    prepared = prepare_aggregation(w, WEIGHTS, shape=SMALL, label="b")
    with pytest.raises(ValueError, match="under label 'a'"):
        aggregate_gradients(enc, w, label="b", prepared=prepared)
    with pytest.raises(ValueError, match="gradient of 'nid_2' was aggregated under label 'a'"):  # one client's is enough
        aggregate_gradients(dict(_encrypt(w, grads, "b"), nid_2=enc["nid_2"]), w, WEIGHTS, label="b")
    # a new round, with its own ciphertexts (encrypted again: nid_0 and nid_1 did under b above)
    fresh = {nid: encrypt_gradient(grads[nid], w, nid=nid, label="c") for nid in NIDS}
    np.testing.assert_allclose(aggregate_gradients(fresh, w, WEIGHTS, label="c"), _expected(grads), atol=1e-9)
    np.testing.assert_allclose(aggregate_gradients(enc, w, w1, label="a"), _expected(grads, w1), atol=1e-9)
    # the record is kept per wrapper and carried by its copies (pickled state)
    state = w.__getstate__()
    assert state["_aggregated_ciphertexts"] == w._aggregated_ciphertexts
    assert state["_aggregated_ciphertexts"] is not w._aggregated_ciphertexts
    # one entry per client gradient and aggregated round (a and c); the refused calls recorded nothing: the
    # gradients of nid_0 and nid_1 under b are not tied to it
    assert sorted(w._aggregated_ciphertexts.values()) == ["a"] * 3 + ["c"] * 3


@pytest.mark.parametrize("variant", LABEL_FREE)
def test_a_call_refused_before_its_key_does_not_tie_the_gradients(variant):
    # a mistaken call refused before a key is issued (or with a prepared key of another label) records nothing: the
    # round then aggregates under its own label
    w = _label_free_wrapper(variant)
    w1 = {nid: 1 for nid in NIDS}
    zero = dict(w1, nid_1=0)
    aggregate_gradients(_encrypt(w, _grads(11, SMALL), "d"), w, WEIGHTS, label="d")  # ties label d to WEIGHTS
    prepared = prepare_aggregation(w, w1, shape=SMALL, label="p")
    mistakes = [
        (lambda enc: aggregate_gradients(enc, w, w1, label="d"), "already aggregated with other weights"),
        (lambda enc: aggregate_gradients(enc, w, label="typo"), "need the weights"),
        (lambda enc: aggregate_gradients(enc, w, zero, label="typo"), "non-zero weights"),
        (lambda enc: aggregate_gradients(enc, w, {nid: 3 for nid in NIDS}, label="typo"), "bound"),
        (lambda enc: aggregate_gradients(enc, w, label="typo", prepared=prepared), "prepared key is for label 'p'"),
    ]
    for r, (mistake, match) in enumerate(mistakes):
        label, grads = "r%d" % r, _grads(20 + r, SMALL)
        enc = _encrypt(w, grads, label)
        before = dict(w._aggregated_ciphertexts)
        with pytest.raises(ValueError, match=match):
            mistake(enc)
        assert w._aggregated_ciphertexts == before
        np.testing.assert_allclose(aggregate_gradients(enc, w, w1, label=label), _expected(grads, w1), atol=1e-9)
    # a prepared key of the gradients' own label records them under it
    enc = _encrypt(w, _grads(30, SMALL), "p")
    aggregate_gradients(enc, w, label="p", prepared=prepared)
    with pytest.raises(ValueError, match="under label 'p'"):
        aggregate_gradients(enc, w, WEIGHTS, label="q")


@pytest.mark.parametrize("variant", ["ddh_threshold", "lwe_decentralized"])
def test_the_other_schemes_keep_no_ciphertext_record(variant):
    w = _wrapper(variant)
    grads = _grads(10, SMALL)
    enc = _encrypt(w, grads, "a")
    aggregate_gradients(enc, w, WEIGHTS, label="a")
    try:  # the scheme's own outcome: ddh_threshold refuses at its servers, lwe_decentralized gives a wrong value
        aggregate_gradients(enc, w, {nid: 1 for nid in NIDS}, label="b")
    except FESchemeError:
        assert variant == "ddh_threshold"
    else:
        assert variant == "lwe_decentralized"
    assert w._aggregated_ciphertexts == {}


@pytest.mark.parametrize("variant", SERVED)
def test_the_policy_of_the_wrapper_applies(variant):
    w = _wrapper(variant)
    grads = _grads(8)
    enc = _encrypt(w, grads, "p")
    with pytest.raises(ValueError, match="enrolled client"):
        aggregate_gradients({nid: enc[nid] for nid in NIDS[:2]}, w, {nid: 1 for nid in NIDS[:2]}, label="p")
    with pytest.raises(ValueError, match="non-zero"):
        aggregate_gradients(enc, w, dict(WEIGHTS, nid_2=0), label="p")
    with pytest.raises(ValueError, match="another client"):
        aggregate_gradients(dict(enc, nid_0=enc["nid_1"], nid_1=enc["nid_0"]), w, WEIGHTS, label="p")
    subset = {nid: 1 for nid in NIDS[:2]}
    if variant in EVERY_CLIENT:  # refused before a key is derived (the threshold one: by its key generator)
        match = "must cover every client" if "threshold" in variant else "subset of the clients is not supported"
        with pytest.raises(ValueError, match=match):
            aggregate_gradients({nid: enc[nid] for nid in NIDS[:2]}, w, subset, label="p", allow_partial=True)
        np.testing.assert_allclose(aggregate_gradients(enc, w, WEIGHTS, label="p"), _expected(grads), atol=1e-9)
    else:
        out = aggregate_gradients({nid: enc[nid] for nid in NIDS[:2]}, w, subset, label="p", allow_partial=True)
        np.testing.assert_allclose(out, grads["nid_0"] + grads["nid_1"], atol=1e-9)
        with pytest.raises(ValueError, match="other weights"):  # a label is aggregated with one weight vector
            aggregate_gradients(enc, w, WEIGHTS, label="p")


def test_vertical_inference_refuses_the_schemes_run_in_one_process():
    # ml_servers serves aggregation only: vertical inference keeps refusing every threshold and decentralized MCFE,
    # with the reason of its kind, before it reserves a label
    for scheme_id in pyfe4ai.list_schemes(capabilities=registry.ML_SERVERS):
        scheme = registry.get_scheme(scheme_id)
        reason = vertical_refusal(scheme)
        assert reason is not None and "aggregate_gradients" in reason and " only" in reason, scheme_id
        assert ("label key share of every server" in reason) == (scheme_id == "mcfe/ring_lwe_threshold"), scheme_id
        assert ("capability ml_servers" in reason) == (scheme_id != "mcfe/ring_lwe_threshold"), scheme_id
    # and the one decentralized MCFE that the wrapper does not run
    assert "which the wrapper does not run" in vertical_refusal(registry.get_scheme("mcfe/uipfe_pairing_decentralized"))
    for variant in ("ddh_threshold", "ddh_decentralized"):
        w = _wrapper(variant)
        with pytest.raises(NotImplementedError, match="does not support 'mcfe/{}'".format(variant)):
            encrypt_features_vertical(np.array([[0.5]]), w, nid="nid_0", labels=["s-1"])
        with pytest.raises(NotImplementedError, match="does not support 'mcfe/{}'".format(variant)):
            compute_linear_vertical({}, w, {nid: np.array([1.0]) for nid in NIDS})
        assert w._encrypted_labels == set()
        encrypt_gradient(np.ones(2), w, nid="nid_0", label="s-1")  # the label is still free for the gradient


def test_vertical_inference_and_the_label_record_of_aggregation_stay_apart():
    # mcfe/fh_multi_ipe_pairing serves both: they share the (party, label) reservations, and only aggregate_gradients
    # writes the record of the labels of the gradients
    if not pairing_available():
        pytest.skip("no pairing backend for the default group")
    w = FESchemeWrapper("mcfe", "fh_multi_ipe_pairing", dict(_CLIENTS, sec_param=64, bound_x=50, bound_y=20),
                        precision=1)
    rows = np.array([[0.5], [1.0]])
    enc = {nid: encrypt_features_vertical(rows, w, nid=nid, labels=["s-1", "s-2"]) for nid in NIDS}
    np.testing.assert_allclose(compute_linear_vertical(enc, w, {nid: np.array([1.0]) for nid in NIDS}), [1.5, 3.0])
    assert w._aggregated_ciphertexts == {}
    with pytest.raises(ValueError, match="already encrypted under label 's-1'"):
        encrypt_gradient(np.ones(2), w, nid="nid_0", label="s-1")
    grads = {nid: encrypt_gradient(np.ones(2), w, nid=nid, label="r") for nid in NIDS}
    np.testing.assert_allclose(aggregate_gradients(grads, w, {nid: 1 for nid in NIDS}, label="r"), [3.0, 3.0])
    assert len(w._aggregated_ciphertexts) == len(NIDS)
    with pytest.raises(ValueError, match="already encrypted under the label 'r'"):
        encrypt_features_vertical(rows[:1], w, nid="nid_0", labels=["r"])
    np.testing.assert_allclose(compute_linear_vertical(enc, w, {nid: np.array([2.0]) for nid in NIDS}), [3.0, 6.0])
    assert len(w._aggregated_ciphertexts) == len(NIDS)


def test_the_dynamic_decentralized_scheme_is_not_run():
    if not pairing_available():
        pytest.skip("no pairing backend for the default group")
    w = FESchemeWrapper("mcfe", "uipfe_pairing_decentralized", dict(_CLIENTS, bound_x=4, bound_y=4))
    with pytest.raises(NotImplementedError, match="no ndarray helpers"):
        encrypt_gradient(np.ones(2), w, nid="nid_0", label="r")
    for call in (lambda: aggregate_gradients({}, w, WEIGHTS, label="r"),
                 lambda: prepare_aggregation(w, WEIGHTS, shape=(2,), label="r")):
        with pytest.raises(NotImplementedError, match="ml_servers only \\(.*mcfe/ddh_decentralized"):
            call()


def test_a_threshold_result_out_of_the_discrete_log_range_is_refused():
    # mcfe/ddh_threshold decrypts by a discrete log within dlog_bound (default 10^(precision + 2) = 1000 here): the
    # combiner refuses an element beyond it, as the scheme class does, rather than give a value
    w = _wrapper("ddh_threshold")
    grads = {nid: np.array([1.0, 90.0]) for nid in NIDS}
    with pytest.warns(Warning), pytest.raises(FESchemeError, match="element \\(1,\\) of layer 0 does not decrypt"):
        aggregate_gradients(_encrypt(w, grads, "r"), w, WEIGHTS, label="r")
    big = FESchemeWrapper("mcfe", "ddh_threshold", dict(THRESHOLD["ddh_threshold"], **_CLIENTS), precision=1,
                          crypto_options={"dlog_bound": 10 ** 4})
    np.testing.assert_allclose(aggregate_gradients(_encrypt(big, grads, "r"), big, WEIGHTS, label="r"),
                               [4.0, 360.0], atol=1e-9)


def test_the_multi_party_block_of_the_ml_page_runs_as_written(tmp_path):
    page = ROOT / "docs" / "api" / "ml.rst"
    if not page.exists():
        pytest.skip("the sources of the documentation are not in this tree")
    section = "Multi-party MCFE in one process\n-------------------------------\n"
    lines = page.read_text("utf-8").split(section, 1)[1].splitlines()
    start = lines.index(".. code-block:: python") + 2
    block = []
    for line in lines[start:]:
        if line and not line.startswith("   "):
            break
        block.append(line[3:])
    check = ("\nexpected = sum(weights[nid] * grads[nid] for nid in nids)"
             "\nassert np.allclose(total, expected), total\nassert np.allclose(total_d, expected), total_d\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, "-c", "\n".join(block) + check], capture_output=True, text=True, env=env,
                         cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
