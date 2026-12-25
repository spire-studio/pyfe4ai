"""Policy-gated inference of the ML adapter: ``encrypt_features(..., policy=)`` / ``compute_linear(..., attributes=)``
for ``sife/cp_ab_pairing`` and ``sife/cp_ab_pairing_adaptive``, ``encrypt_features(..., attributes=)`` /
``compute_linear(..., policy=)`` for ``sife/kp_ab_pairing`` and ``sife/kp_ab_pairing_adaptive``; every other scheme
refuses both arguments. The batch helpers take the same arguments."""

import json

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

import pyfe4ai  # noqa: E402
from pyfe4ai.ml import (  # noqa: E402
    EncryptedFeatures, FESchemeWrapper, compute_linear, compute_linear_batch, encrypt_features, encrypt_features_batch,
)
from pyfe4ai.ml import inference  # noqa: E402
from pyfe4ai.policy import canonical_encoding, parse  # noqa: E402

UNIVERSE = ["purpose:diagnosis", "purpose:marketing", "org:hospital", "org:lab"]
POLICY = "and(purpose:diagnosis, or(org:hospital, org:lab))"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture(params=["cp_ab_pairing", "cp_ab_pairing_adaptive"])
def wrapper(request):
    return FESchemeWrapper("sife", request.param, {
        "eta": 3, "bound_x": 100, "bound_y": 100, "universe": UNIVERSE, "max_columns": 4, "max_copies": 1,
        "pairing_group_param": GROUP}, precision=1)


def test_a_key_whose_attributes_satisfy_the_policy_gets_the_score(wrapper):
    x, w = np.array([3.5, 1.2, 0.8]), np.array([0.5, -1.0, 2.0])
    enc = encrypt_features(x, wrapper, policy=POLICY)
    assert enc.ciphertext["policy"] == canonical_encoding(parse(POLICY))
    score = compute_linear(enc, wrapper, w, attributes=["purpose:diagnosis", "org:lab"])
    assert score == pytest.approx(float(np.dot(x, w)), abs=1e-9)


def test_a_key_whose_attributes_fail_the_policy_is_refused(wrapper):
    enc = encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper, policy=POLICY)
    with pytest.raises(pyfe4ai.FEKeyError):
        compute_linear(enc, wrapper, np.array([1.0, 1.0, 1.0]), attributes=["purpose:marketing", "org:lab"])


def test_the_arguments_are_required_for_the_scheme(wrapper):
    with pytest.raises(ValueError, match="policy="):
        encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper)
    enc = encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper, policy=POLICY)
    with pytest.raises(ValueError, match="attributes="):
        compute_linear(enc, wrapper, np.array([1.0, 1.0, 1.0]))


def test_other_schemes_refuse_the_arguments(tmp_path):
    wrapper = FESchemeWrapper("sife", "ddh", {"sec_param": 128, "eta": 3}, precision=1)
    with pytest.raises(ValueError, match="cp_ab_pairing_adaptive"):
        encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper, policy=POLICY)
    with pytest.raises(ValueError, match="kp_ab_pairing_adaptive"):
        encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper, attributes=["org:lab"])
    enc = encrypt_features(np.array([1.0, 2.0, 3.0]), wrapper)
    with pytest.raises(ValueError, match="cp_ab_pairing_adaptive"):
        compute_linear(enc, wrapper, np.array([1.0, 1.0, 1.0]), attributes=["org:lab"])
    with pytest.raises(ValueError, match="kp_ab_pairing_adaptive"):
        compute_linear(enc, wrapper, np.array([1.0, 1.0, 1.0]), policy=POLICY)
    assert compute_linear(enc, wrapper, np.array([1.0, 1.0, 1.0])) == pytest.approx(6.0)


def test_the_served_schemes_are_the_single_authority_attribute_based_ones():
    """The path serves the ciphertext-policy and key-policy schemes of one key authority, the stable ones and the
    adaptive ones; extending it to another attribute-based scheme is a decision (docs/api/ml.rst says which
    are not served; sife/ma_ab_pairing, which has no master key, is served by MultiAuthorityInference instead)."""
    assert inference.POLICY_SIFE == {("sife", "cp_ab_pairing"), ("sife", "cp_ab_pairing_adaptive")}
    assert inference.ATTRIBUTE_SIFE == {("sife", "kp_ab_pairing"), ("sife", "kp_ab_pairing_adaptive")}
    for key in inference.POLICY_SIFE | inference.ATTRIBUTE_SIFE:
        assert pyfe4ai.get_scheme(key).has("access_control")


@pytest.fixture(params=["kp_ab_pairing", "kp_ab_pairing_adaptive"])
def kp_wrapper(request):
    return FESchemeWrapper("sife", request.param, {
        "eta": 3, "bound_x": 100, "bound_y": 100, "pairing_group_param": GROUP}, precision=1)


def test_key_policy_inference(kp_wrapper):
    x, w = np.array([3.5, 1.2, 0.8]), np.array([0.5, -1.0, 2.0])
    enc = encrypt_features(x, kp_wrapper, attributes=["purpose:diagnosis", "org:lab"])
    assert enc.ciphertext["attributes"] == ["org:lab", "purpose:diagnosis"]
    assert compute_linear(enc, kp_wrapper, w, policy=POLICY) == pytest.approx(float(np.dot(x, w)), abs=1e-9)
    with pytest.raises(pyfe4ai.FEKeyError):
        compute_linear(enc, kp_wrapper, w, policy="and(purpose:marketing, org:lab)")


def test_key_policy_inference_takes_the_arguments_the_other_way_round(kp_wrapper):
    with pytest.raises(ValueError, match="attributes="):
        encrypt_features(np.array([1.0, 2.0, 3.0]), kp_wrapper)
    with pytest.raises(ValueError, match="policy= is not taken"):
        encrypt_features(np.array([1.0, 2.0, 3.0]), kp_wrapper, policy=POLICY)
    enc = encrypt_features(np.array([1.0, 2.0, 3.0]), kp_wrapper, attributes=["org:lab"])
    with pytest.raises(ValueError, match="policy="):
        compute_linear(enc, kp_wrapper, np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="attributes= is not taken"):
        compute_linear(enc, kp_wrapper, np.array([1.0, 1.0, 1.0]), attributes=["org:lab"])


def test_encrypted_features_round_trip(wrapper):
    enc = encrypt_features(np.array([1.0, -2.0, 3.0]), wrapper, policy=POLICY)
    again = EncryptedFeatures.from_dict(json.loads(json.dumps(enc.to_dict())))
    assert compute_linear(again, wrapper, np.array([1.0, 1.0, 1.0]),
                          attributes=["purpose:diagnosis", "org:hospital"]) == pytest.approx(2.0)


def test_the_inference_block_of_the_ml_page_runs_as_written(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from tests.examples.test_v05_examples import ml_page_block

    root = Path(__file__).resolve().parents[2]
    if not (root / "docs" / "api" / "ml.rst").exists():
        pytest.skip("the sources of the documentation are not in this tree")
    block = ml_page_block("Policy-gated inference")
    check = "\nassert abs(score - 2.15) < 1e-9, score\n"
    env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, "-c", block + check], capture_output=True, text=True, env=env,
                         cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr


def test_batches_take_the_policy_and_the_attributes(wrapper, kp_wrapper):
    rows, w = np.array([[3.5, 1.2, 0.8], [-1.0, 2.0, 0.5]]), np.array([0.5, -1.0, 2.0])
    batch = encrypt_features_batch(rows, wrapper, policy=POLICY)
    assert len(batch) == 2
    scores = compute_linear_batch(batch, wrapper, w, attributes=["purpose:diagnosis", "org:lab"])
    assert scores == pytest.approx(rows @ w, abs=1e-9)
    with pytest.raises(pyfe4ai.FEKeyError):
        compute_linear_batch(batch, wrapper, w, attributes=["purpose:marketing", "org:lab"])
    with pytest.raises(ValueError, match="policy="):
        encrypt_features_batch(rows, wrapper)
    batch = encrypt_features_batch(rows, kp_wrapper, attributes=["purpose:diagnosis", "org:lab"])
    assert compute_linear_batch(batch, kp_wrapper, w, policy=POLICY) == pytest.approx(rows @ w, abs=1e-9)


def test_only_the_stable_key_policy_scheme_takes_a_label_on_several_rows(kp_wrapper):
    """docs/api/ml.rst: sife/kp_ab_pairing takes a policy with a label on several rows; the adaptive version refuses
    it beyond its max_copies (1 by default)."""
    x, w = np.array([3.5, 1.2, 0.8]), np.array([0.5, -1.0, 2.0])
    enc = encrypt_features(x, kp_wrapper, attributes=["purpose:diagnosis", "org:lab"])
    repeated = "or(and(purpose:diagnosis, org:lab), and(org:lab, org:hospital))"
    if kp_wrapper.variant == "kp_ab_pairing":
        assert compute_linear(enc, kp_wrapper, w, policy=repeated) == pytest.approx(float(np.dot(x, w)), abs=1e-9)
    else:
        with pytest.raises(pyfe4ai.FEValidationError):
            compute_linear(enc, kp_wrapper, w, policy=repeated)
