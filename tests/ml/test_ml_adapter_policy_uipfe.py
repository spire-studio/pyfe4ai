"""The ML adapter with ``mcfe/ab_uipfe_pairing`` (DMPT25 Sec. 6.1): policy-gated aggregation with a set of attributes
per client, each of which must satisfy the policy; one ciphertext per client and label."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError, FEWarning
from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient
from pyfe4ai.ml import gradients as ml_gradients

LABEL = "round-1"
POLICY = "and(purpose:research, or(region:EU, region:CH))"
ATTRS = {"nid_0": ["purpose:research", "region:EU"], "nid_1": ["purpose:research", "region:CH", "org:A"],
         "nid_2": ["purpose:research", "region:EU", "org:B"]}
GRADS = {"nid_0": np.array([1.0, 2.0, 0.5]), "nid_1": np.array([3.0, 4.0, -1.5]),
         "nid_2": np.array([5.0, 6.0, 2.0])}
WEIGHTS = {"nid_0": 1, "nid_1": 2, "nid_2": 3}


@pytest.fixture
def wrapper(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))
    return FESchemeWrapper("mcfe", "ab_uipfe_pairing", keygen_config={
        "n": 3, "lst_nid": list(GRADS), "bound_x": 1000, "bound_y": 10, "pairing_group_param": GROUP}, precision=1)


def encrypt(wrapper, attrs=ATTRS, label=LABEL):
    return {nid: encrypt_gradient(g, wrapper, nid=nid, label=label, attributes=attrs[nid]) for nid, g in GRADS.items()}


def test_aggregates_with_a_set_of_attributes_per_client(wrapper):
    result = aggregate_gradients(encrypt(wrapper), wrapper, WEIGHTS, label=LABEL, policy=POLICY)
    assert np.allclose(np.asarray(result, dtype=float), sum(w * GRADS[nid] for nid, w in WEIGHTS.items()))


def test_one_client_failing_the_policy_is_refused_before_a_key(wrapper, monkeypatch):
    def no_key(*args, **kwargs):
        raise AssertionError("a key was issued")
    monkeypatch.setattr(wrapper.kg, "get_decryption_keys", no_key)
    with pytest.raises(FEKeyError, match="nid_1"):
        aggregate_gradients(encrypt(wrapper), wrapper, WEIGHTS, label=LABEL, policy="and(purpose:research, region:EU)")


def test_a_second_encryption_under_a_label_is_refused(wrapper):
    encrypt_gradient(GRADS["nid_0"], wrapper, nid="nid_0", label=LABEL, attributes=ATTRS["nid_0"])
    with pytest.raises(ValueError):
        encrypt_gradient(GRADS["nid_0"] + 1, wrapper, nid="nid_0", label=LABEL, attributes=ATTRS["nid_0"])


def test_attributes_and_policy_are_required(wrapper):
    with pytest.raises(ValueError, match="attributes"):
        encrypt_gradient(GRADS["nid_0"], wrapper, nid="nid_0", label=LABEL)
    enc = encrypt(wrapper)
    with pytest.raises(ValueError, match="policy"):
        aggregate_gradients(enc, wrapper, WEIGHTS, label=LABEL)


def test_partial_aggregation_is_refused(wrapper):
    enc = encrypt(wrapper)
    with pytest.raises(ValueError, match="s_1 \\+ ... \\+ s_n"):
        aggregate_gradients(enc, wrapper, WEIGHTS, label=LABEL, policy=POLICY, allow_partial=True)


def test_a_client_whose_elements_carry_two_sets_is_refused(wrapper):
    enc = encrypt(wrapper)
    other = encrypt_gradient(GRADS["nid_0"], wrapper, nid="nid_0", label="round-2", attributes=["purpose:research",
                                                                                               "region:CH"])
    record = enc["nid_0"].ciphertexts[0]
    record[1] = other.ciphertexts[0][1]
    with pytest.raises(FEValidationError):
        ml_gradients._check_policy_aggregation(enc, POLICY, LABEL, per_client=True)


def test_the_cost_warning_counts_this_scheme(wrapper):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ml_gradients._warn_policy_cost(2000, 3, 2, 10, None, work=(3 * 71, 3 * 71))
    text = " ".join(str(w.message) for w in caught if issubclass(w.category, FEWarning))
    assert "mcfe/ab_uipfe_pairing" in text and str(2000 * 3 * 71) in text
