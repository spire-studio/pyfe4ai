"""Identity-gated inference of the ML adapter: ``encrypt_features(..., identity=)`` / ``compute_linear(...,
identity=)`` for ``sife/ib_pairing`` and ``sife/ib_pairing_rom``; every other scheme refuses the argument, and the two
schemes refuse ``policy=`` and ``attributes=``."""

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

import pyfe4ai  # noqa: E402
from pyfe4ai.ml import (  # noqa: E402
    FESchemeWrapper, compute_linear, compute_linear_batch, encrypt_features, encrypt_features_batch, encrypt_gradient,
)
from pyfe4ai.ml import inference  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import pairing_available  # noqa: E402

X, W = np.array([3.5, 1.2, 0.8]), np.array([0.5, -1.0, 2.0])
SCHEMES = ["ib_pairing", pytest.param("ib_pairing_rom", marks=pytest.mark.native)]


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _wrapper(variant):
    config = {"eta": 3, "bound_x": 100, "bound_y": 100}
    if variant == "ib_pairing":
        config["pairing_group_param"] = GROUP
    elif not pairing_available("BLS12-381"):
        pytest.skip("sife/ib_pairing_rom runs on BLS12-381 only")
    return FESchemeWrapper("sife", variant, config, precision=1)


@pytest.mark.parametrize("variant", SCHEMES)
def test_a_key_of_the_identity_gets_the_score(variant):
    wrapper = _wrapper(variant)
    enc = encrypt_features(X, wrapper, identity="hospital-a")
    assert enc.ciphertext["identity"] == "hospital-a"
    assert compute_linear(enc, wrapper, W, identity="hospital-a") == pytest.approx(float(np.dot(X, W)), abs=1e-9)


@pytest.mark.parametrize("variant", SCHEMES)
def test_a_key_of_another_identity_is_refused(variant):
    wrapper = _wrapper(variant)
    enc = encrypt_features(X, wrapper, identity="hospital-a")
    with pytest.raises(pyfe4ai.FEKeyError, match="another identity"):
        compute_linear(enc, wrapper, W, identity="hospital-b")


@pytest.mark.parametrize("variant", SCHEMES)
def test_the_identity_is_required_and_the_other_arguments_refused(variant):
    wrapper = _wrapper(variant)
    with pytest.raises(ValueError, match="identity="):
        encrypt_features(X, wrapper)
    with pytest.raises(ValueError, match="policy="):
        encrypt_features(X, wrapper, identity="a", policy="org:lab")
    with pytest.raises(ValueError, match="attributes="):
        encrypt_features(X, wrapper, identity="a", attributes=["org:lab"])
    enc = encrypt_features(X, wrapper, identity="a")
    with pytest.raises(ValueError, match="identity="):
        compute_linear(enc, wrapper, W)
    with pytest.raises(ValueError, match="attributes="):
        compute_linear(enc, wrapper, W, identity="a", attributes=["org:lab"])


@pytest.mark.parametrize("variant", SCHEMES)
def test_no_gradient_aggregation(variant):
    """Single-input: no ndarray helpers, so encrypt_gradient fails (the scheme is not for aggregation)."""
    wrapper = _wrapper(variant)
    with pytest.raises((NotImplementedError, ValueError)):
        encrypt_gradient(np.ones(3), wrapper, nid="hospital-a")


def test_other_schemes_refuse_the_identity():
    wrapper = FESchemeWrapper("sife", "ddh", {"sec_param": 128, "eta": 3}, precision=1)
    with pytest.raises(ValueError, match="identity-gated inference: sife/ib_pairing, sife/ib_pairing_rom"):
        encrypt_features(X, wrapper, identity="a")
    enc = encrypt_features(X, wrapper)
    with pytest.raises(ValueError, match="identity="):
        compute_linear(enc, wrapper, W, identity="a")
    assert compute_linear(enc, wrapper, W) == pytest.approx(float(np.dot(X, W)))


def test_the_served_schemes_are_the_two_identity_based_ones():
    assert inference.IDENTITY_SIFE == {("sife", "ib_pairing"), ("sife", "ib_pairing_rom")}
    assert {pyfe4ai.get_scheme(key).id for key in inference.IDENTITY_SIFE} == set(
        pyfe4ai.list_schemes(capabilities="identity"))


@pytest.mark.parametrize("variant", SCHEMES)
def test_a_batch_for_one_identity(variant):
    """The batch functions take identity= as the single-vector ones: every row for the identity, one key for it."""
    wrapper = _wrapper(variant)
    rows = np.array([X, -X, [0.0, 0.3, -2.1]])
    batch = encrypt_features_batch(rows, wrapper, identity="hospital-a")
    assert [enc.ciphertext["identity"] for enc in batch] == ["hospital-a"] * 3
    assert compute_linear_batch(batch, wrapper, W, identity="hospital-a") == pytest.approx(rows @ W, abs=1e-9)
    with pytest.raises(pyfe4ai.FEKeyError, match="another identity"):
        compute_linear_batch(batch, wrapper, W, identity="hospital-b")
    with pytest.raises(ValueError, match="pass identity="):
        encrypt_features_batch(rows, wrapper)
    with pytest.raises(ValueError, match="identity="):
        compute_linear_batch(batch, wrapper, W)


def test_other_schemes_refuse_the_identity_in_a_batch():
    wrapper = FESchemeWrapper("sife", "ddh", {"sec_param": 128, "eta": 3}, precision=1)
    with pytest.raises(ValueError, match=r"identity= is not taken by encrypt_features_batch\(\)"):
        encrypt_features_batch(np.array([X]), wrapper, identity="a")
    batch = encrypt_features_batch(np.array([X]), wrapper)
    with pytest.raises(ValueError, match=r"identity= is not taken by compute_linear_batch\(\)"):
        compute_linear_batch(batch, wrapper, W, identity="a")
