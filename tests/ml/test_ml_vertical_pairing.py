"""Vertical inference of the ML adapter with the pairing MCFE schemes: ``mcfe/fh_multi_ipe_pairing``, the
policy-gated ``mcfe/ab_uipfe_pairing`` (``attributes=`` per party, ``policy=`` for the key), and the refusal of the
known-insecure ``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client``."""

import json
import warnings

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError  # noqa: E402
from pyfe4ai.ml import (  # noqa: E402
    EncryptedFeatureSlice, FESchemeWrapper, compute_linear_vertical, encrypt_features_vertical,
)

PARTIES = ["bank", "clinic"]
LABELS = ["s-1", "s-2"]
POLICY = "and(purpose:scoring, or(region:EU, region:CH))"
ATTRIBUTES = {"bank": ["purpose:scoring", "region:EU"], "clinic": ["purpose:scoring", "region:CH", "org:clinic"]}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _data(dims, seed=0):
    rng = np.random.default_rng(seed)
    features = {nid: np.round(rng.uniform(-3, 3, (len(LABELS), d)), 1) for nid, d in dims.items()}
    weights = {nid: np.round(rng.uniform(-2, 2, d), 1) + 0.1 for nid, d in dims.items()}
    return features, weights


def _plain(features, weights):
    return sum(features[nid] @ weights[nid] for nid in features)


@pytest.fixture
def fh():
    return FESchemeWrapper("mcfe", "fh_multi_ipe_pairing", {"n": 2, "lst_nid": PARTIES, "eta": 2, "bound_x": 100,
                                                            "bound_y": 100, "pairing_group_param": GROUP}, precision=1)


def test_fh_multi_ipe_gives_the_scores_and_each_party_its_weights(fh):
    features, weights = _data({"bank": 2, "clinic": 2})
    enc = {nid: encrypt_features_vertical(features[nid], fh, nid=nid, labels=LABELS) for nid in PARTIES}
    assert compute_linear_vertical(enc, fh, weights) == pytest.approx(_plain(features, weights), abs=1e-9)
    swapped = {"clinic": weights["bank"], "bank": weights["clinic"]}
    assert not np.allclose(_plain(features, swapped), _plain(features, weights))
    assert compute_linear_vertical(enc, fh, swapped) == pytest.approx(_plain(features, swapped), abs=1e-9)


def test_fh_multi_ipe_pads_a_short_slice(fh):
    features, weights = _data({"bank": 2, "clinic": 1}, seed=1)
    enc = {nid: encrypt_features_vertical(features[nid], fh, nid=nid, labels=LABELS) for nid in PARTIES}
    wire = json.loads(json.dumps({nid: [s.to_dict() for s in rows] for nid, rows in enc.items()}))
    back = {nid: [EncryptedFeatureSlice.from_dict(d) for d in rows] for nid, rows in wire.items()}
    assert compute_linear_vertical(back, fh, weights) == pytest.approx(_plain(features, weights), abs=1e-9)


@pytest.fixture
def uipfe():
    return FESchemeWrapper("mcfe", "ab_uipfe_pairing", {"n": 2, "lst_nid": PARTIES, "bound_x": 100, "bound_y": 100,
                                                        "pairing_group_param": GROUP}, precision=1)


def _encrypt_uipfe(wrapper, features, attributes=ATTRIBUTES, labels=LABELS):
    return {nid: encrypt_features_vertical(features[nid], wrapper, nid=nid, labels=labels,
                                           attributes=attributes[nid]) for nid in PARTIES}


def test_ab_uipfe_gives_the_scores_when_every_party_satisfies_the_policy(uipfe):
    features, weights = _data({"bank": 3, "clinic": 2}, seed=2)
    enc = _encrypt_uipfe(uipfe, features)
    assert len(enc["bank"][0].ciphertext["c_fe"]) == 3         # no eta, no padding: the slice as it is
    wire = json.loads(json.dumps({nid: [s.to_dict() for s in rows] for nid, rows in enc.items()}))
    back = {nid: [EncryptedFeatureSlice.from_dict(d) for d in rows] for nid, rows in wire.items()}
    scores = compute_linear_vertical(back, uipfe, weights, policy=POLICY)
    assert scores == pytest.approx(_plain(features, weights), abs=1e-9)


def test_ab_uipfe_refuses_a_party_that_fails_the_policy(uipfe):
    features, weights = _data({"bank": 2, "clinic": 2}, seed=3)
    enc = _encrypt_uipfe(uipfe, features, dict(ATTRIBUTES, clinic=["purpose:scoring", "region:US"]))
    with pytest.raises(FEKeyError):
        compute_linear_vertical(enc, uipfe, weights, policy=POLICY)


def test_ab_uipfe_needs_the_attributes_and_the_policy(uipfe):
    features, weights = _data({"bank": 2, "clinic": 2}, seed=4)
    with pytest.raises(ValueError, match="needs the attributes the slice is encrypted for"):
        encrypt_features_vertical(features["bank"], uipfe, nid="bank", labels=LABELS)
    enc = _encrypt_uipfe(uipfe, features)
    with pytest.raises(ValueError, match="needs the policy of the key"):
        compute_linear_vertical(enc, uipfe, weights)


def test_ab_uipfe_refuses_a_label_twice(uipfe):
    features, _ = _data({"bank": 2, "clinic": 2}, seed=5)
    _encrypt_uipfe(uipfe, features)
    with pytest.raises(ValueError, match="already encrypted under the label"):
        encrypt_features_vertical(features["bank"] + 1, uipfe, nid="bank", labels=LABELS[1:] + ["s-9"],
                                  attributes=ATTRIBUTES["bank"])


def test_ab_uipfe_a_refused_batch_leaves_no_label_in_the_client_object(uipfe):
    """The client object of mcfe/ab_uipfe_pairing keeps the labels it encrypted under, apart from the wrapper's: a row
    beyond bound_x is refused before any row is encrypted, so the batch can be made again under its labels."""
    with pytest.raises(ValueError, match="row 1 has a quantized entry beyond the bound 100"):
        encrypt_features_vertical(np.array([[1.0, 1.0], [50.0, 1.0]]), uipfe, nid="bank", labels=LABELS,
                                  attributes=ATTRIBUTES["bank"])
    assert not uipfe._encrypted_labels
    retry = encrypt_features_vertical(np.array([[1.0, 1.0], [2.0, 1.0]]), uipfe, nid="bank", labels=LABELS,
                                      attributes=ATTRIBUTES["bank"])
    assert [s.label for s in retry] == LABELS


@pytest.mark.parametrize("variant", ["kp_ab_pairing", "kp_ab_pairing_per_client"])
def test_the_known_insecure_attribute_based_mcfe_are_refused(variant):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")             # the FESecurityWarning of a known-insecure scheme
        wrapper = FESchemeWrapper("mcfe", variant, {"n": 2, "lst_nid": PARTIES, "bound_x": 10, "bound_y": 10,
                                                    "pairing_group_param": GROUP})
    with pytest.raises(NotImplementedError, match="does not support 'mcfe/{}': the scheme is known-insecure"
                       .format(variant)):
        encrypt_features_vertical(np.ones((1, 1)), wrapper, nid="bank", labels=["a"], attributes=["org:x"])
    with pytest.raises(NotImplementedError, match="known-insecure"):
        compute_linear_vertical({}, wrapper, {}, policy="org:x")


def test_ab_uipfe_takes_slices_up_to_max_dim():
    wrapper = FESchemeWrapper("mcfe", "ab_uipfe_pairing", {"n": 2, "lst_nid": PARTIES, "bound_x": 100, "bound_y": 100,
                                                           "max_dim": 2, "pairing_group_param": GROUP}, precision=1)
    with pytest.raises(ValueError, match="3 features, more than its 2 slots"):
        encrypt_features_vertical(np.ones((1, 3)), wrapper, nid="bank", labels=["a"], attributes=["org:x"])
