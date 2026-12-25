"""Quadratic inference of the ML adapter: ``encrypt_features`` and ``encrypt_features_batch`` encrypt the feature vector
``x`` as both inputs of the schemes' ``x^T F y`` (``quadratic/sgp``, ``quadratic/quad``), and ``compute_quadratic`` and
``compute_quadratic_batch`` derive the key of a matrix ``F`` and decrypt ``x^T F x``, dequantized by the cube of the
wrapper's scale. Lengths, quantized entries beyond the scheme's bound and parameters beyond the decryption bound
``n^2 B^3 <= 2^48`` are refused before any group operation."""

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

import pyfe4ai  # noqa: E402
from pyfe4ai.ml import (  # noqa: E402
    EncryptedFeatures, FESchemeWrapper, compute_linear, compute_linear_batch, compute_quadratic,
    compute_quadratic_batch, encrypt_features, encrypt_features_batch,
)
from pyfe4ai.ml.inference import QUADRATIC_WARN_BOUND, SINGLE_INPUT_QUADRATIC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ["sgp", "quad"]
#: A matrix that is not symmetric: x^T F y and x^T F^T y differ for x != y.
F_ASYM = np.array([[1.0, 2.0, 0.0], [-3.0, 1.0, 4.0], [0.0, 0.5, 2.0]])


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _wrapper(variant, n=3, bound=100, precision=1, mode="decimal", **extra):
    config = dict({"n": n, "bound": bound, "pairing_group_param": GROUP}, **extra)
    return FESchemeWrapper("quadratic", variant, config, precision=precision, qmode=mode)


def _quantized_value(x, f, wrapper):
    """x^T F x of the quantized x and F, in integers, divided by s^3."""
    s = wrapper.qconfig.scale_factor
    xq = [int(v) for v in np.round(np.asarray(x, dtype=float) * s)]
    fq = [[int(v) for v in row] for row in np.round(np.asarray(f, dtype=float) * s)]
    total = sum(xq[i] * fq[i][j] * xq[j] for i in range(len(xq)) for j in range(len(xq)))
    return total / s ** 3


def _no_group_work(wrapper, monkeypatch):
    """Make every way to a group operation fail: the encryptor, the key derivation and the decryptor."""
    def fail(*args, **kwargs):
        raise AssertionError("reached a group operation")
    monkeypatch.setattr(wrapper, "_get_encryptor", fail)
    monkeypatch.setattr(wrapper, "get_decryption_keys", fail)
    monkeypatch.setattr(wrapper, "_get_decryptor", fail)


# -- values ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("precision, mode, step", [
    (0, "decimal", 1.0), (1, "decimal", 0.1), (2, "decimal", 0.01), (3, "binary", 0.125),
])
def test_the_value_is_the_plaintext_quadratic_form(variant, precision, mode, step):
    """Values on the grid of the scale quantize exactly: the decrypted value divided by s^3 is x^T F x itself. A
    dequantization by s^2 (as for an inner product) or s would be off by the factor s (none at precision 0, where
    the binary and decimal grids also check that the scale is the wrapper's)."""
    rng = np.random.default_rng(precision)
    x = rng.integers(-30, 31, size=3) * step
    f = rng.integers(-20, 21, size=(3, 3)) * step
    wrapper = _wrapper(variant, bound=40 if precision else 30, precision=precision, mode=mode)
    enc = encrypt_features(x, wrapper)
    assert (enc.dim, enc.precision, enc.mode) == (3, precision, mode)
    got = compute_quadratic(enc, wrapper, f)
    assert isinstance(got, float)
    assert got == pytest.approx(float(x @ f @ x), abs=1e-9)


@pytest.mark.parametrize("variant", VARIANTS)
def test_values_off_the_grid_are_those_of_the_quantized_inputs(variant):
    """x and F are rounded to the scale (precision 1) before encryption and key derivation."""
    x, f = np.array([0.123, -1.26, 2.04]), np.array([[0.37, -0.11, 1.0], [0.0, 2.55, -0.04], [1.11, 0.0, -0.66]])
    wrapper = _wrapper(variant)
    got = compute_quadratic(encrypt_features(x, wrapper), wrapper, f)
    assert got == pytest.approx(_quantized_value(x, f, wrapper), abs=1e-12)
    assert got == pytest.approx(float(x @ f @ x), abs=0.2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_key_is_for_F_not_its_transpose(variant, monkeypatch):
    """x^T F x = x^T F^T x, so the value of the adapter alone cannot tell F from F^T: the key it derives is checked
    on the scheme's x^T F y with x != y, where F^T gives another value, and the key carries F row by row."""
    wrapper = _wrapper(variant)
    x = np.array([1.5, -0.5, 2.0])
    keys = []
    derive = wrapper.get_decryption_keys
    monkeypatch.setattr(wrapper, "get_decryption_keys", lambda sid, **c: keys.append(derive(sid, **c)) or keys[-1])
    assert compute_quadratic(encrypt_features(x, wrapper), wrapper, F_ASYM) == pytest.approx(float(x @ F_ASYM @ x))
    (dk,) = keys
    fq = (F_ASYM * 10).astype(int)
    assert [[int(v) for v in row] for row in dk["f"]] == fq.tolist()
    xq, yq = [15, -5, 20], [-7, 3, 11]
    expected, transposed = int(np.array(xq) @ fq @ np.array(yq)), int(np.array(xq) @ fq.T @ np.array(yq))
    assert expected != transposed
    ct = wrapper._get_encryptor("probe").encrypt({"x": xq, "y": yq})
    assert wrapper._get_decryptor("probe").decrypt(ct, dk) == expected


def test_the_two_schemes_agree():
    x, f = np.array([2.5, -1.0, 0.5]), np.array([[1.0, 0.0, -2.0], [0.0, 3.0, 1.5], [0.5, 0.0, -1.0]])
    values = [compute_quadratic(encrypt_features(x, w), w, f) for w in (_wrapper("sgp"), _wrapper("quad"))]
    assert values[0] == values[1] == pytest.approx(float(x @ f @ x))


# -- batches ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_batch_keeps_its_order_and_derives_the_key_once(variant, monkeypatch):
    wrapper = _wrapper(variant)
    rows = np.round(np.random.default_rng(5).uniform(-3, 3, size=(5, 3)), 1)
    batch = encrypt_features_batch(rows, wrapper)
    assert len(batch) == 5 and all(enc.dim == 3 for enc in batch)
    calls = []
    derive = wrapper.get_decryption_keys
    monkeypatch.setattr(wrapper, "get_decryption_keys", lambda sid, **c: calls.append(sid) or derive(sid, **c))
    got = compute_quadratic_batch(batch, wrapper, F_ASYM)
    assert len(calls) == 1
    assert got.dtype == np.float64
    assert got == pytest.approx([float(r @ F_ASYM @ r) for r in rows], abs=1e-9)


def test_single_containers_and_one_container_are_batches():
    wrapper = _wrapper("sgp")
    rows = np.array([[1.0, 2.0, -1.0], [0.5, 0.0, 3.0]])
    singles = [encrypt_features(r, wrapper) for r in rows]
    assert compute_quadratic_batch(singles, wrapper, np.eye(3)) == pytest.approx((rows ** 2).sum(axis=1))
    assert compute_quadratic_batch(singles[1], wrapper, np.eye(3)) == pytest.approx([9.25])


def test_nearest_centroid_agrees_with_the_plaintext_classifier():
    """One key per class: ||x - c||^2 = (x, 1)^T F_c (x, 1). The model is the class means of a training set at one
    decimal; the test rows have one decimal, so only c^T c is rounded (by at most 0.05 at precision 1), less than half
    the smallest margin of the plaintext classifier on these rows."""
    rng = np.random.default_rng(7)
    true_centres = np.array([[1.0, 1.0], [-1.0, 0.5], [0.3, -1.2]])
    train = [rng.normal(c, 0.5, size=(10, 2)) for c in true_centres]
    centroids = np.round(np.array([t.mean(axis=0) for t in train]), 1)
    labels = np.repeat(np.arange(3), 6)
    rows = np.round(np.vstack([rng.normal(c, 0.5, size=(6, 2)) for c in true_centres]), 1)

    plain = ((rows[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    ordered = np.sort(plain, axis=1)
    assert (ordered[:, 1] - ordered[:, 0]).min() > 0.1                   # the agreement below is not luck

    def centroid_matrix(c):
        d = len(c)
        f = np.zeros((d + 1, d + 1))
        f[:d, :d] = np.eye(d)
        f[:d, d] = f[d, :d] = -c
        f[d, d] = c @ c
        return f

    wrapper = _wrapper("sgp", bound=60)
    batch = encrypt_features_batch(np.hstack([rows, np.ones((len(rows), 1))]), wrapper)
    encrypted = np.column_stack([compute_quadratic_batch(batch, wrapper, centroid_matrix(c)) for c in centroids])
    assert encrypted == pytest.approx(plain, abs=0.05 + 1e-9)
    assert (encrypted.argmin(axis=1) == plain.argmin(axis=1)).all()
    assert (plain.argmin(axis=1) == labels).mean() > 0.8                 # the classifier classifies


# -- wire form -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_containers_survive_their_wire_form(variant):
    wrapper = _wrapper(variant)
    rows = np.array([[1.0, -2.0, 0.5], [3.0, 0.0, -1.5]])
    batch = [EncryptedFeatures.from_dict(json.loads(json.dumps(enc.to_dict())))
             for enc in encrypt_features_batch(rows, wrapper)]
    assert compute_quadratic_batch(batch, wrapper, F_ASYM) == pytest.approx([r @ F_ASYM @ r for r in rows])
    assert compute_quadratic(batch[1], wrapper, F_ASYM) == pytest.approx(rows[1] @ F_ASYM @ rows[1])


# -- refusals --------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_values_that_are_not_finite_are_refused(bad, monkeypatch):
    wrapper = _wrapper("sgp")
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    x = np.array([1.0, bad, 0.0])
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        encrypt_features(x, wrapper)
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        encrypt_features_batch(np.vstack([np.ones(3), x]), wrapper)
    f = np.eye(3)
    f[2, 0] = bad
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        compute_quadratic(enc, wrapper, f)
    with pytest.raises(pyfe4ai.FEValidationError, match="finite"):
        compute_quadratic_batch([enc], wrapper, f)


@pytest.mark.parametrize("variant", VARIANTS)
def test_entries_beyond_the_bound_are_refused_before_any_group_operation(variant, monkeypatch):
    """bound 100 at precision 1: 10.0 and 10.04 quantize to 100 and pass, 10.06 to 101 and is refused, -10.06 to
    -101 likewise (a check without the absolute value would let it through); a huge value is refused before the
    integer cast."""
    wrapper = _wrapper(variant)
    assert compute_quadratic(encrypt_features([10.0, -10.04, 0.0], wrapper), wrapper, np.eye(3)) == pytest.approx(200.0)
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    for x in ([10.06, 0.0, 0.0], [0.0, -10.06, 0.0], [0.0, -1e300, 0.0]):
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            encrypt_features(x, wrapper)
    for value in (10.06, -10.06):
        rows = np.zeros((4, 3))
        rows[3, 1] = value                                                # the last row: checked before the first
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            encrypt_features_batch(rows, wrapper)
    for f in (np.diag([1.0, 10.06, 1.0]), np.diag([1.0, -10.06, 1.0]), np.diag([1.0, 1.0, 1e300])):
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            compute_quadratic(enc, wrapper, f)
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            compute_quadratic_batch([enc, enc], wrapper, f)


def test_entries_are_checked_before_the_integer_cast(monkeypatch):
    """At precision 18 a value of 1e10 quantizes to 1e28, beyond int64: the cast gives the smallest int64 for -1e10,
    whose absolute value is negative again, so only the check on the floats refuses it."""
    wrapper = _wrapper("sgp", precision=18)
    enc = EncryptedFeatures({}, 3, 18, "decimal")
    _no_group_work(wrapper, monkeypatch)
    for value in (-1e10, 1e10):
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            encrypt_features([0.0, value, 0.0], wrapper)
        with pytest.raises(pyfe4ai.FEValidationError, match="bound 100"):
            compute_quadratic(enc, wrapper, np.diag([0.0, value, 0.0]))


def _clean(err, *values):
    """The refusal names no value, and its traceback holds no other exception (numpy's message quotes values)."""
    text = str(err.value)
    assert not any(v in text for v in values), text
    assert err.value.__cause__ is None and err.value.__suppress_context__


def test_the_messages_hold_no_value(monkeypatch):
    """The bound, the length and the conversion refusals of x and F give no entry of either."""
    wrapper = _wrapper("sgp")
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    secret = ("12.3", "123")
    for x in ([12.3456, 0.0, 0.0], [12.3456, 0.0, 0.0, 1.0]):                 # beyond the bound; of another length
        with pytest.raises(pyfe4ai.FEValidationError) as err:
            encrypt_features(x, wrapper)
        assert not any(v in str(err.value) for v in secret), str(err.value)
        with pytest.raises(pyfe4ai.FEValidationError) as err:
            encrypt_features_batch([x], wrapper)
        assert not any(v in str(err.value) for v in secret), str(err.value)
    for f in (np.diag([12.3456, 0.0, 0.0]), np.full((3, 4), 12.3456)):       # beyond the bound; of another shape
        with pytest.raises(pyfe4ai.FEValidationError) as err:
            compute_quadratic(enc, wrapper, f)
        assert not any(v in str(err.value) for v in secret), str(err.value)


@pytest.mark.parametrize("entry", [10 ** 400, -(10 ** 400), "4242.4242x"], ids=["10**400", "-10**400", "string"])
def test_entries_that_are_no_float_are_refused_without_the_value(entry, monkeypatch):
    """A Python int beyond the range of a float (OverflowError in numpy) and a string that is no number (numpy's
    ValueError quotes it) give FEValidationError, from None."""
    wrapper = _wrapper("sgp")
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    values = ("4242", "1000000000")
    with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
        encrypt_features([0, entry, 0], wrapper)
    _clean(err, *values)
    with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
        encrypt_features_batch([[0, 0, 0], [0, entry, 0]], wrapper)
    _clean(err, *values)
    f = [[1, 0, 0], [0, entry, 0], [0, 0, 1]]
    with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
        compute_quadratic(enc, wrapper, f)
    _clean(err, *values)
    with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
        compute_quadratic_batch([enc], wrapper, f)
    _clean(err, *values)


def _object_array(entries):
    """An object array holding *entries* as they are (``np.array`` would unpack a 0-d array among them)."""
    arr = np.empty(len(entries), dtype=object)
    for i, entry in enumerate(entries):
        arr[i] = entry
    return arr


#: Feature vectors of three entries that are no real numbers, each refused before any group operation.
NOT_REAL_VECTORS = {
    "python complex": lambda: [0.0, 1 + 2j, 0.0],
    "complex dtype": lambda: np.array([0.0, 1.0, 2.0]) * (1 + 1j),
    "numpy complex in an object array": lambda: np.array([0.0, np.complex128(1 + 2j), 0.0], dtype=object),
    "0-d complex array in an object array": lambda: _object_array([0.0, np.array(1 + 2j), 0.0]),
    "dict entry": lambda: [0.0, {"a": 1}, 0.0],
    "set entry": lambda: [0.0, {1}, 0.0],
    "object entry": lambda: [0.0, object(), 0.0],
    "a dict": lambda: {"a": 1.0, "b": 2.0, "c": 3.0},
}
#: Matrices of 3 x 3 with an entry that is no real number.
NOT_REAL_MATRICES = {
    "python complex": lambda: [[1, 0, 0], [0, 1 + 2j, 0], [0, 0, 1]],
    "complex dtype": lambda: np.eye(3) * (1 + 1j),
    "numpy complex in an object array": lambda: np.array([[1, 0, 0], [0, np.complex128(2j), 0], [0, 0, 1]],
                                                         dtype=object),
    "0-d complex array in an object array": lambda: _object_array([1, 0, 0, 0, np.array(2j), 0, 0, 0, 1]).reshape(3, 3),
    "dict entry": lambda: [[1, 0, 0], [0, {"a": 1}, 0], [0, 0, 1]],
    "object entry": lambda: [[1, 0, 0], [0, object(), 0], [0, 0, 1]],
}


@pytest.mark.parametrize("name", sorted(NOT_REAL_VECTORS))
def test_features_that_are_no_real_numbers_are_refused(name, monkeypatch):
    """Complex values (whose imaginary part numpy would drop with a mere ComplexWarning), dicts, sets and objects:
    FEValidationError naming no value, from None, before any group operation; never a ComplexWarning."""
    wrapper = _wrapper("sgp")
    _no_group_work(wrapper, monkeypatch)
    for call in (lambda: encrypt_features(NOT_REAL_VECTORS[name](), wrapper),
                 lambda: encrypt_features_batch([NOT_REAL_VECTORS[name](), [0.0, 0.0, 0.0]], wrapper)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(pyfe4ai.FEValidationError, match="real numbers") as err:
                call()
        _clean(err)


@pytest.mark.parametrize("name", sorted(NOT_REAL_MATRICES))
def test_matrices_that_are_no_real_numbers_are_refused(name, monkeypatch):
    wrapper = _wrapper("quad")
    enc = EncryptedFeatures({}, 3, 1, "decimal")
    _no_group_work(wrapper, monkeypatch)
    for call in (lambda: compute_quadratic(enc, wrapper, NOT_REAL_MATRICES[name]()),
                 lambda: compute_quadratic_batch([enc], wrapper, NOT_REAL_MATRICES[name]())):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(pyfe4ai.FEValidationError, match="3 x 3 matrix of real numbers") as err:
                call()
        _clean(err)


def test_a_scale_beyond_a_float_is_refused(monkeypatch):
    wrapper = _wrapper("sgp", precision=400)
    _no_group_work(wrapper, monkeypatch)
    with pytest.raises(pyfe4ai.FEValidationError, match="scale 10\\^400"):
        encrypt_features(np.zeros(3), wrapper)


@pytest.mark.filterwarnings("ignore::pyfe4ai.core.exceptions.FEWarning")      # the cost warning: tested below
@pytest.mark.parametrize("variant, n, bound, ok", [
    ("sgp", 3, 2 ** 15, False),                       # 9 * 2^45 > 2^48
    ("quad", 3, 2 ** 15, False),
    ("sgp", 2, 2 ** 15, True),                        # 4 * 2^45 = 2^47
    ("sgp", 1, 2 ** 16, True),                        # 2^48 exactly
    ("sgp", 1, 2 ** 16 + 1, False),
])
def test_the_decryption_bound_is_at_most_2_to_the_48(variant, n, bound, ok, monkeypatch):
    wrapper = _wrapper(variant, n=n, bound=bound)
    container = EncryptedFeatures(ciphertext={}, dim=n, precision=1, mode="decimal")
    _no_group_work(wrapper, monkeypatch)
    calls = [lambda: encrypt_features(np.ones(n), wrapper), lambda: encrypt_features_batch(np.ones((2, n)), wrapper),
             lambda: compute_quadratic(container, wrapper, np.eye(n)),
             lambda: compute_quadratic_batch([container], wrapper, np.eye(n))]
    for call in calls:
        if ok:
            with pytest.raises(AssertionError, match="group operation"):     # past every check
                call()
        else:
            with pytest.raises(pyfe4ai.FEValidationError, match="2\\^48"):
                call()


@pytest.mark.parametrize("variant, n, bound, warns", [
    ("sgp", 1, 2 ** 12, False),                       # n^2 B^3 = 2^36 exactly: silent
    ("sgp", 1, 2 ** 12 + 1, True),
    ("quad", 3, 2 ** 11, True),                       # 9 * 2^33 > 2^36
    ("sgp", 3, 1940, False),                          # 9 * 1940^3 = 6.57e10 < 2^36 = 6.87e10
])
def test_a_costly_decryption_bound_warns_before_the_key(variant, n, bound, warns, monkeypatch):
    """An FEWarning above n^2 B^3 = 2^36, attributed to the caller, before the key is derived (the patched key
    derivation then stops the call); none at or below. Encryption does not warn."""
    assert QUADRATIC_WARN_BOUND == 2 ** 36
    wrapper = _wrapper(variant, n=n, bound=bound)
    container = EncryptedFeatures(ciphertext={}, dim=n, precision=1, mode="decimal")
    _no_group_work(wrapper, monkeypatch)
    for call in (lambda: compute_quadratic(container, wrapper, np.eye(n)),
                 lambda: compute_quadratic_batch([container, container], wrapper, np.eye(n))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(AssertionError, match="group operation"):
                call()
        costly = [w for w in caught if issubclass(w.category, pyfe4ai.FEWarning)]
        if warns:
            assert len(costly) == 1, [str(w.message) for w in caught]
            assert "above 2^36" in str(costly[0].message)
            assert costly[0].filename == __file__
        else:
            assert not costly, [str(w.message) for w in costly]
    with warnings.catch_warnings():
        warnings.simplefilter("error", pyfe4ai.FEWarning)
        with pytest.raises(AssertionError, match="group operation"):
            encrypt_features(np.ones(n), wrapper)


def test_quad_needs_y_of_the_length_of_x(monkeypatch):
    wrapper = _wrapper("quad", n=3, m=2)
    _no_group_work(wrapper, monkeypatch)
    with pytest.raises(pyfe4ai.FEValidationError, match="m = n"):
        encrypt_features(np.ones(3), wrapper)
    with pytest.raises(pyfe4ai.FEValidationError, match="m = n"):
        compute_quadratic(EncryptedFeatures({}, 3, 1, "decimal"), wrapper, np.ones((3, 2)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_shapes_are_checked(variant, monkeypatch):
    wrapper = _wrapper(variant)
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    for x in (np.ones(2), np.ones(4)):
        with pytest.raises(pyfe4ai.FEValidationError, match="length 3"):
            encrypt_features(x, wrapper)
        with pytest.raises(pyfe4ai.FEValidationError, match="length 3"):
            encrypt_features_batch(x.reshape(1, -1), wrapper)
    for f in (np.eye(2), np.ones((3, 4)), np.ones(9), [[1, 2, 3], [1, 2], [1, 2, 3]], [["a"] * 3] * 3):
        with pytest.raises(pyfe4ai.FEValidationError, match="3 x 3"):
            compute_quadratic(enc, wrapper, f)
        with pytest.raises(pyfe4ai.FEValidationError, match="3 x 3"):
            compute_quadratic_batch([enc], wrapper, f)


def test_containers_of_another_length_or_quantization_are_refused(monkeypatch):
    wrapper = _wrapper("sgp")
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    for other, match in ((EncryptedFeatures(enc.ciphertext, 2, 1, "decimal"), "length 2"),
                         (EncryptedFeatures(enc.ciphertext, 3, 2, "decimal"), "precision 2"),
                         (EncryptedFeatures(enc.ciphertext, 3, 1, "binary"), "binary")):
        with pytest.raises(pyfe4ai.FEValidationError, match=match):
            compute_quadratic(other, wrapper, np.eye(3))
        with pytest.raises(pyfe4ai.FEValidationError, match="container 1 .*" + match):
            compute_quadratic_batch([enc, other], wrapper, np.eye(3))


def test_missing_and_wrongly_given_arguments_are_refused(monkeypatch):
    wrapper = _wrapper("sgp")
    enc = encrypt_features(np.ones(3), wrapper)
    _no_group_work(wrapper, monkeypatch)
    with pytest.raises(ValueError, match="compute_quadratic\\(\\) needs the matrix"):
        compute_quadratic(enc, wrapper, None)
    with pytest.raises(ValueError, match="compute_quadratic_batch\\(\\) needs the matrix"):
        compute_quadratic_batch([enc], wrapper, None)
    with pytest.raises(ValueError, match="compute_quadratic_batch\\(\\): the batch is empty"):
        compute_quadratic_batch([], wrapper, np.eye(3))
    with pytest.raises(ValueError, match="compute_quadratic_batch\\(\\) needs the containers"):
        compute_quadratic_batch(None, wrapper, np.eye(3))
    with pytest.raises(ValueError, match="compute_quadratic\\(\\): the container is no EncryptedFeatures"):
        compute_quadratic(enc.to_dict(), wrapper, np.eye(3))
    with pytest.raises(ValueError, match="container 1 is no EncryptedFeatures"):
        compute_quadratic_batch([enc, enc.to_dict()], wrapper, np.eye(3))
    for kwargs, name in (({"policy": "org:a"}, "policy="), ({"attributes": ["org:a"]}, "attributes="),
                         ({"identity": "a"}, "identity=")):
        with pytest.raises(ValueError, match=name):
            encrypt_features(np.ones(3), wrapper, **kwargs)
        with pytest.raises(ValueError, match=name + ".*encrypt_features_batch"):
            encrypt_features_batch(np.ones((1, 3)), wrapper, **kwargs)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_container_of_another_setup_does_not_decrypt(variant):
    enc = encrypt_features(np.ones(3), _wrapper(variant))
    other = _wrapper(variant)
    with pytest.warns(pyfe4ai.FEWarning, match="out of bound"):
        with pytest.raises(pyfe4ai.FESchemeError, match="does not decrypt"):
            compute_quadratic(enc, other, np.eye(3))


@pytest.mark.parametrize("family, variant, config", [
    ("sife", "lwe", {"sec_param": 64, "lwe_n": 16, "eta": 3, "bound_x": 100, "bound_y": 100}),
    ("quadratic", "miqfe", {"n": 2, "m": 1, "lst_nid": ["a", "b"], "pairing_group_param": GROUP}),
])
def test_only_the_single_input_quadratic_schemes_are_served(family, variant, config):
    """The quadratic functions refuse every other scheme and name the linear one to use."""
    wrapper = FESchemeWrapper(family, variant, config, precision=1)
    enc = EncryptedFeatures({}, 3, 1, "decimal")
    with pytest.raises(NotImplementedError, match="compute_quadratic\\(\\) does not support.*compute_linear\\(\\)"):
        compute_quadratic(enc, wrapper, np.eye(3))
    with pytest.raises(NotImplementedError,
                       match="compute_quadratic_batch\\(\\) does not support.*compute_linear_batch\\(\\)"):
        compute_quadratic_batch([], wrapper, np.eye(3))
    if family == "quadratic":
        with pytest.raises(NotImplementedError, match="single-input"):
            encrypt_features_batch(np.ones((1, 2)), wrapper, nid="a")


def test_the_quadratic_functions_refuse_the_multi_authority_scheme_first():
    """As the linear functions: the multi-authority refusal comes before every other check."""
    wrapper = FESchemeWrapper("sife", "ma_ab_pairing", {"eta": 3, "bound_x": 100, "bound_y": 100}, precision=1)
    enc = EncryptedFeatures({}, 3, 1, "decimal")
    for call, name in ((lambda: compute_quadratic(enc, wrapper, None), "compute_quadratic"),
                       (lambda: compute_quadratic_batch([], wrapper, [[np.nan]]), "compute_quadratic_batch")):
        with pytest.raises(NotImplementedError, match="MultiAuthorityInference") as err:
            call()
        assert str(err.value).startswith("{}() does not serve 'sife/ma_ab_pairing'".format(name))


@pytest.mark.parametrize("variant", VARIANTS)
def test_linear_inference_refuses_the_quadratic_schemes(variant, monkeypatch):
    """compute_linear and compute_linear_batch refuse them (NotImplementedError naming the function and pointing to
    its quadratic counterpart), before any key is derived."""
    wrapper = _wrapper(variant)
    assert (wrapper.scheme_type, wrapper.variant) in SINGLE_INPUT_QUADRATIC
    batch = encrypt_features_batch(np.ones((1, 3)), wrapper)
    _no_group_work(wrapper, monkeypatch)
    with pytest.raises(NotImplementedError,
                       match="compute_linear\\(\\) does not support 'quadratic/{}'.*compute_quadratic\\(\\)"
                       .format(variant)) as err:
        compute_linear(batch[0], wrapper, np.ones(3))
    assert "for sife/*" in str(err.value) and "single-input" not in str(err.value)    # they are single-input
    with pytest.raises(NotImplementedError,
                       match="compute_linear_batch\\(\\) does not support .*compute_quadratic_batch\\(\\)") as err:
        compute_linear_batch(batch, wrapper, np.ones(3))
    assert "single-input" not in str(err.value)


def test_linear_inference_refuses_the_multi_input_quadratic_scheme():
    wrapper = FESchemeWrapper("quadratic", "miqfe", {"n": 2, "m": 1, "lst_nid": ["a", "b"],
                                                     "pairing_group_param": GROUP}, precision=1)
    enc = EncryptedFeatures({}, 2, 1, "decimal")
    for call, name in ((compute_linear, "compute_linear"), (compute_linear_batch, "compute_linear_batch")):
        with pytest.raises(NotImplementedError, match=name + "\\(\\) does not support 'quadratic/miqfe'") as err:
            call(enc, wrapper, np.ones(2))
        assert "compute_quadratic" not in str(err.value)               # it serves miqfe neither


def test_torch_tensors_are_taken():
    torch = pytest.importorskip("torch")
    wrapper = _wrapper("sgp")
    rows = np.array([[1.0, -2.0, 0.5], [3.0, 0.0, -1.5]])
    batch = encrypt_features_batch(torch.tensor(rows), wrapper)
    assert compute_quadratic_batch(batch, wrapper, torch.tensor(F_ASYM)) == pytest.approx(
        [r @ F_ASYM @ r for r in rows])


# -- the documentation -----------------------------------------------------------------------------------------------


def test_the_centroid_block_of_the_ml_page_runs_as_written(tmp_path):
    page = ROOT / "docs" / "api" / "ml.rst"
    if not page.exists():
        pytest.skip("the sources of the documentation are not in this tree")
    section = "Quadratic inference\n-------------------\n"
    lines = page.read_text("utf-8").split(section, 1)[1].splitlines()
    start = lines.index(".. code-block:: python") + 2
    block = []
    for line in lines[start:]:
        if line and not line.startswith("   "):
            break
        block.append(line[3:])
    check = ("\nassert list(labels) == [0, 1, 2], labels\n"
             "plain = ((rows[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)\n"
             "assert np.allclose(distances, plain, atol=1e-9), distances\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, "-c", "\n".join(block) + check], capture_output=True, text=True, env=env,
                         cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
