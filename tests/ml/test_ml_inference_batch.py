"""Batch inference of the ML adapter: ``encrypt_features_batch`` encrypts each row of a matrix on its own (one feature
vector per ciphertext, also for ``sife/ring_lwe``, whose parameters are derived for one vector per ciphertext);
``compute_linear_batch`` derives the key of the weights once and gives the inner product of each container, in order.
The policy-gated schemes are in test_ml_inference_policy.py."""

import json
import os
import subprocess
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import pyfe4ai
from pyfe4ai.ml import (
    EncryptedFeatures, FESchemeWrapper, compute_linear, compute_linear_batch, encrypt_features, encrypt_features_batch,
)

ROOT = Path(__file__).resolve().parents[2]
RING = {"sec_param": 64, "ring_n": 16, "eta": 4, "bound_x": 1000, "bound_y": 1000}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture
def ring():
    return FESchemeWrapper("sife", "ring_lwe", RING, precision=1)


def _rows(n, seed=0, size=5.0, decimals=1):
    rng = np.random.default_rng(seed)
    return (np.round(rng.uniform(-size, size, size=(n, 4)), decimals),
            np.round(rng.uniform(-size, size, size=4), decimals))


@pytest.mark.parametrize("n", [1, 3, 17])
def test_ring_lwe_gets_one_row_per_ciphertext(ring, n):
    rows, w = _rows(n)
    batch = encrypt_features_batch(rows, ring)
    assert len(batch) == n
    assert all(enc.ciphertext["k"] == 1 and enc.dim == 4 for enc in batch)
    assert compute_linear_batch(batch, ring, w) == pytest.approx(rows @ w, abs=1e-9)


@pytest.mark.parametrize("variant, config, size", [
    ("ddh", {"sec_param": 128}, 1.5),           # inner products within the default discrete-log bound 10^3
    ("lwe", {"sec_param": 64, "lwe_n": 16, "bound_x": 100, "bound_y": 100}, 5.0),
])
def test_other_schemes_get_one_row_per_ciphertext(variant, config, size):
    wrapper = FESchemeWrapper("sife", variant, dict(config, eta=4), precision=1)
    rows, w = _rows(5, seed=1, size=size)
    batch = encrypt_features_batch(rows, wrapper)
    assert len(batch) == 5
    assert compute_linear_batch(batch, wrapper, w) == pytest.approx(rows @ w, abs=1e-9)
    # the containers are those of encrypt_features: each opens with compute_linear too
    assert compute_linear(batch[2], wrapper, w) == pytest.approx(rows[2] @ w, abs=1e-9)


@pytest.mark.parametrize("precision, mode, decimals", [(0, "decimal", 0), (2, "decimal", 2), (3, "binary", 2)])
def test_the_quantization_of_the_wrapper_is_used(precision, mode, decimals):
    """Other scales and the binary mode: a helper that assumed precision 1 would give other numbers."""
    wrapper = FESchemeWrapper("sife", "ring_lwe", RING, precision=precision, qmode=mode)
    rows, w = _rows(4, seed=2, size=3.0, decimals=decimals)
    scale = wrapper.qconfig.scale_factor
    expected = (np.round(rows * scale) @ np.round(w * scale)) / scale ** 2
    got = compute_linear_batch(encrypt_features_batch(rows, wrapper), wrapper, w)
    assert got == pytest.approx(expected, abs=1e-9)


def test_the_rows_keep_their_order(ring):
    rows = np.diag([1.0, 2.0, 3.0, 4.0])
    assert list(compute_linear_batch(encrypt_features_batch(rows, ring), ring, np.ones(4))) == [1.0, 2.0, 3.0, 4.0]


def test_the_key_of_the_weights_is_derived_once(ring, monkeypatch):
    rows, w = _rows(6)
    batch = encrypt_features_batch(rows, ring)
    calls = []
    derive = ring.get_decryption_keys
    monkeypatch.setattr(ring, "get_decryption_keys", lambda sid, **c: calls.append(sid) or derive(sid, **c))
    compute_linear_batch(batch, ring, w)
    assert len(calls) == 1


def test_a_list_of_single_containers_and_one_container_are_batches(ring):
    rows, w = _rows(3)
    singles = [encrypt_features(row, ring) for row in rows]
    assert compute_linear_batch(singles, ring, w) == pytest.approx(rows @ w, abs=1e-9)
    assert compute_linear_batch(singles[1], ring, w) == pytest.approx([rows[1] @ w], abs=1e-9)


def test_a_ciphertext_of_several_vectors_is_refused(ring):
    """The scheme class can put several vectors in one ciphertext; the adapter takes one per ciphertext."""
    rows, w = _rows(3)
    encryptor = ring._get_encryptor("nid_default")
    q = ring.qconfig.quantize_array(rows)
    packed = EncryptedFeatures(ciphertext=encryptor.encrypt(q.T.tolist()), dim=4, precision=ring.qconfig.precision,
                               mode=ring.qconfig.mode)
    assert packed.ciphertext["k"] == 3
    with pytest.raises(ValueError, match="one in each ciphertext"):
        compute_linear(packed, ring, w)
    with pytest.raises(ValueError, match="container 1 holds 3"):
        compute_linear_batch([encrypt_features(rows[0], ring), packed], ring, w)


def test_containers_survive_their_wire_form(ring):
    rows, w = _rows(3)
    batch = [EncryptedFeatures.from_dict(json.loads(json.dumps(enc.to_dict())))
             for enc in encrypt_features_batch(rows, ring)]
    assert compute_linear_batch(batch, ring, w) == pytest.approx(rows @ w, abs=1e-9)


@pytest.mark.parametrize("features", [np.zeros(4), np.zeros((0, 4)), np.zeros((2, 0)), np.zeros((2, 2, 2))])
def test_the_features_must_be_a_matrix(ring, features):
    with pytest.raises(ValueError, match="matrix"):
        encrypt_features_batch(features, ring)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_values_that_are_not_finite_are_refused(ring, bad):
    """FEValidationError (a ValueError), the class an infinite value got before from the bound check."""
    rows = np.ones((2, 4))
    rows[1, 2] = bad
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        encrypt_features_batch(rows, ring)
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        encrypt_features(rows[1], ring)
    batch = encrypt_features_batch(np.ones((2, 4)), ring)
    w = np.ones(4)
    w[0] = bad
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        compute_linear_batch(batch, ring, w)
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        compute_linear(batch[0], ring, w)


@pytest.mark.parametrize("entry", [10 ** 400, "4242.4242x"], ids=["10**400", "string"])
def test_entries_that_are_no_float_are_refused_without_the_value(ring, entry):
    """A Python int beyond the range of a float (numpy's OverflowError) and a string that is no number (numpy's
    ValueError quotes it) give FEValidationError (a ValueError) without the value, from None."""
    for call in (lambda: encrypt_features([1, entry, 0, 0], ring),
                 lambda: encrypt_features_batch([[1, entry, 0, 0]], ring)):
        with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
            call()
        assert "4242" not in str(err.value) and "1000000000" not in str(err.value)
        assert err.value.__cause__ is None and err.value.__suppress_context__


def _object_array(entries):
    """An object array holding *entries* as they are (``np.array`` would unpack a 0-d array among them)."""
    arr = np.empty(len(entries), dtype=object)
    for i, entry in enumerate(entries):
        arr[i] = entry
    return arr


#: Vectors of four entries that are no real numbers.
NOT_REAL = {
    "python complex": lambda: [1.0, 1 + 2j, 0.0, 0.0],
    "complex dtype": lambda: np.array([1.0, 2.0, 0.0, 0.0]) * (1 + 1j),
    "numpy complex in an object array": lambda: np.array([1.0, np.complex128(2j), 0.0, 0.0], dtype=object),
    "0-d complex array in an object array": lambda: _object_array([1.0, np.array(1 + 2j), 0.0, 0.0]),
    "dict entry": lambda: [1.0, {"a": 1}, 0.0, 0.0],
    "set entry": lambda: [1.0, {1}, 0.0, 0.0],
    "object entry": lambda: [1.0, object(), 0.0, 0.0],
    "a dict": lambda: {"a": 1.0},
    "huge int": lambda: [1, 10 ** 400, 0, 0],
    "string": lambda: [1, "4242.4242x", 0, 0],
}


@pytest.mark.parametrize("name", sorted(NOT_REAL))
def test_features_and_weights_that_are_no_real_numbers_are_refused(ring, name):
    """One conversion for the features and the weights: complex values (numpy would drop the imaginary part with a
    mere ComplexWarning), dicts, sets, objects, strings that are no number and ints beyond a float give
    FEValidationError naming no value, from None."""
    enc = encrypt_features(np.ones(4), ring)
    calls = {"encrypt_features": lambda: encrypt_features(NOT_REAL[name](), ring),
             "encrypt_features_batch": lambda: encrypt_features_batch([NOT_REAL[name](), [0, 0, 0, 0]], ring),
             "compute_linear": lambda: compute_linear(enc, ring, NOT_REAL[name]()),
             "compute_linear_batch": lambda: compute_linear_batch([enc], ring, NOT_REAL[name]())}
    for api, call in calls.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(pyfe4ai.FEValidationError, match=api + "\\(\\): the .* must be real numbers") as err:
                call()
        assert "4242" not in str(err.value) and "1000000000" not in str(err.value)
        assert err.value.__cause__ is None and err.value.__suppress_context__


@pytest.mark.parametrize("values", [
    ["1.5", "-2", "0.7", "3"], [True, False, True, True], [Decimal("1.5"), Decimal("2"), Decimal("0"), 1],
    [Fraction(1, 2), 1, 0, 2], np.array([1.5, -2, 0.5, 1], dtype=np.float16), np.array([3, 1, 0, 2], dtype=np.uint8),
    np.array([1.5, "2", 3, 0], dtype=object),
], ids=["numeric strings", "bools", "Decimal", "Fraction", "float16", "uint8", "object array"])
def test_real_inputs_of_other_types_are_read_as_before(ring, values):
    """What numpy reads as real numbers is accepted as before, as features and as weights, with the same value."""
    floats = np.array([float(v) for v in values])
    assert compute_linear(encrypt_features(values, ring), ring, np.ones(4)) == pytest.approx(floats.sum(), abs=1e-9)
    assert compute_linear_batch(encrypt_features_batch([values], ring), ring, values) == pytest.approx(
        [floats @ floats], abs=1e-9)


def test_an_empty_batch_is_refused(ring):
    with pytest.raises(ValueError, match="empty"):
        compute_linear_batch([], ring, np.ones(4))


def test_a_value_out_of_bounds_is_refused(ring):
    with pytest.raises(pyfe4ai.FEValidationError):
        encrypt_features_batch(np.full((2, 4), 500.0), ring)       # 5000 > bound_x = 1000 after quantization


def test_the_errors_name_the_batch_functions(ring):
    with pytest.raises(ValueError, match="encrypt_features_batch"):
        encrypt_features_batch(np.ones((1, 4)), ring, policy="org:a")
    with pytest.raises(ValueError, match="compute_linear_batch"):
        compute_linear_batch(encrypt_features_batch(np.ones((1, 4)), ring), ring, np.ones(4), attributes=["org:a"])


@pytest.mark.parametrize("family, variant, config", [
    ("mcfe", "ddh", {"sec_param": 128, "n": 2, "lst_nid": ["a", "b"]}),
    ("mife", "ddh", {"sec_param": 128, "n": 2, "lst_nid": ["a", "b"]}),
])
def test_only_single_input_schemes_are_served(family, variant, config):
    wrapper = FESchemeWrapper(family, variant, dict(config, eta=4), precision=1)
    with pytest.raises(NotImplementedError, match="single-input"):
        encrypt_features_batch(np.ones((2, 4)), wrapper, nid="a")
    with pytest.raises(NotImplementedError, match="single-input"):
        compute_linear_batch([], wrapper, np.ones(4))


def test_torch_tensors_are_taken(ring):
    torch = pytest.importorskip("torch")
    rows, w = _rows(3)
    batch = encrypt_features_batch(torch.tensor(rows), ring)
    assert compute_linear_batch(batch, ring, torch.tensor(w)) == pytest.approx(rows @ w, abs=1e-9)


def test_the_batch_block_of_the_ml_page_runs_as_written(tmp_path):
    page = ROOT / "docs" / "api" / "ml.rst"
    if not page.exists():
        pytest.skip("the sources of the documentation are not in this tree")
    section = "Batch inference\n---------------\n"
    lines = page.read_text("utf-8").split(section, 1)[1].splitlines()
    start = lines.index(".. code-block:: python") + 2
    block = []
    for line in lines[start:]:
        if line and not line.startswith("   "):
            break
        block.append(line[3:])
    check = "\nassert len(batch) == 3\nassert np.allclose(scores, [2.15, -1.5, -4.5]), scores\n"
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, "-c", "\n".join(block) + check], capture_output=True, text=True, env=env,
                         cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
