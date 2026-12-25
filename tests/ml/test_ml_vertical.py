"""Vertical (feature-partitioned) inference of the ML adapter: each party encrypts its slice of the features of every
sample under the sample's label (``encrypt_features_vertical``), and ``compute_linear_vertical`` gives the score
``sum_i <x_i, w_i>`` of every sample. The MCFE schemes without pairings are here; ``mcfe/fh_multi_ipe_pairing``,
``mcfe/ab_uipfe_pairing`` and the refusal of ``mcfe/kp_ab_pairing`` are in test_ml_vertical_pairing.py."""

import dataclasses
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

from pyfe4ai.core import registry
from pyfe4ai.core.exceptions import FESchemeError, FEValidationError
from pyfe4ai.ml import (
    EncryptedFeatureSlice, FESchemeWrapper, compute_linear_vertical, encrypt_features_vertical, encrypt_gradient,
)
from pyfe4ai.ml import vertical as ml_vertical

ROOT = Path(__file__).resolve().parents[2]
PARTIES = ["bank", "clinic", "shop"]
DIMS = {"bank": 3, "clinic": 2, "shop": 1}          # shorter slices than eta = 3 are padded with zeros
LABELS = ["s-1", "s-2", "s-3", "s-4"]
MULTI = {"n": 3, "lst_nid": PARTIES, "eta": 3}
#: The served schemes without pairings: their key-generator options and crypto options (a discrete-log bound for the
#: DDH schemes, whose default 10^(precision + 2) is for one product of small numbers).
CONFIGS = {
    "ddh": ({"sec_param": 128}, {"dlog_bound": 10 ** 6}),
    "ddh_ristretto255": ({}, {"dlog_bound": 10 ** 6}),
    "lwe": ({"sec_param": 64, "lwe_n": 16, "bound_x": 100, "bound_y": 100}, {}),
    "paillier": ({"sec_param": 64, "bit_length": 256, "bound_x": 100, "bound_y": 100}, {}),
    "damgard": ({"sec_param": 64, "modulus_length": 256, "bound": 100}, {}),
    "ring_lwe": ({"sec_param": 64, "ring_n": 16, "bound_x": 100, "bound_y": 100}, {}),
    "fullysec_lwe": ({"sec_param": 64, "lwe_n": 24, "bound_x": 100, "bound_y": 100}, {}),
}
LWE = dict(CONFIGS["lwe"][0], **MULTI)


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _wrapper(variant="lwe", precision=1, qmode="decimal", **extra):
    config, options = CONFIGS[variant]
    return FESchemeWrapper("mcfe", variant, dict(config, **MULTI, **extra), precision=precision, qmode=qmode,
                           crypto_options=options)


def _data(seed=0, rows=4, size=3.0, decimals=1, dims=DIMS):
    rng = np.random.default_rng(seed)
    features = {nid: np.round(rng.uniform(-size, size, (rows, d)), decimals) for nid, d in dims.items()}
    weights = {nid: np.round(rng.uniform(-2.0, 2.0, d), decimals) for nid, d in dims.items()}
    for w in weights.values():
        w[0] = 1.5 if w[0] == 0 else w[0]          # no all-zero slice (refused)
    return features, weights


def _encrypt(wrapper, features, labels=LABELS):
    return {nid: encrypt_features_vertical(x, wrapper, nid=nid, labels=labels[:len(x)]) for nid, x in features.items()}


def _plain(features, weights):
    return sum(features[nid] @ weights[nid] for nid in features)


@pytest.mark.parametrize("variant", sorted(CONFIGS))
def test_the_scores_are_those_of_the_plaintext(variant):
    wrapper = _wrapper(variant)
    features, weights = _data()
    enc = _encrypt(wrapper, features)
    assert [s.label for s in enc["bank"]] == LABELS and all(s.dim == DIMS[nid] for nid in enc for s in enc[nid])
    scores = compute_linear_vertical(enc, wrapper, weights)
    assert scores.shape == (4,)
    assert scores == pytest.approx(_plain(features, weights), abs=1e-9)


def test_ddh_takes_one_eta_per_party():
    wrapper = FESchemeWrapper("mcfe", "ddh", {"sec_param": 128, "n": 3, "lst_nid": PARTIES, "eta": dict(DIMS)},
                              precision=1, crypto_options={"dlog_bound": 10 ** 6})
    features, weights = _data(seed=1)
    enc = _encrypt(wrapper, features)
    assert [len(enc[nid][0].ciphertext["c"]) for nid in PARTIES] == [3, 2, 1]      # no padding needed
    assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(_plain(features, weights), abs=1e-9)
    with pytest.raises(ValueError, match="more than its 2 slots"):
        encrypt_features_vertical(np.ones((1, 3)), wrapper, nid="clinic", labels=["x"])


@pytest.mark.parametrize("precision, mode, decimals", [(0, "decimal", 0), (2, "decimal", 2), (3, "binary", 2)])
def test_the_quantization_of_the_wrapper_is_used(precision, mode, decimals):
    """Other scales and the binary mode: a helper that assumed precision 1 would give other numbers."""
    wrapper = FESchemeWrapper("mcfe", "lwe", dict(LWE, bound_x=1000, bound_y=1000), precision=precision, qmode=mode)
    features, weights = _data(seed=2, decimals=decimals)
    scale = wrapper.qconfig.scale_factor
    expected = sum(np.round(features[nid] * scale) @ np.round(weights[nid] * scale) for nid in PARTIES) / scale ** 2
    enc = _encrypt(wrapper, features)
    assert all(s.precision == precision and s.mode == mode for s in enc["bank"])
    assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("variant", ["lwe", "ring_lwe", "ddh"])
def test_each_party_gets_its_own_weight_slice(variant):
    """Slices of one length at every party, so that a weight slice given to another party passes every length check:
    only the scores tell. The weights are passed in another order than the parties (and the ciphertexts)."""
    wrapper = _wrapper(variant)
    dims = {nid: 2 for nid in PARTIES}
    features, weights = _data(seed=3, dims=dims)
    enc = _encrypt(wrapper, features)
    reordered = {nid: weights[nid] for nid in reversed(PARTIES)}
    scores = compute_linear_vertical(enc, wrapper, reordered)
    assert scores == pytest.approx(_plain(features, weights), abs=1e-9)
    swapped = dict(weights, bank=weights["clinic"], clinic=weights["bank"])
    assert not np.allclose(_plain(features, swapped), _plain(features, weights))       # the test can tell a swap
    assert compute_linear_vertical(enc, wrapper, swapped) == pytest.approx(_plain(features, swapped), abs=1e-9)


def test_one_slice_per_party_is_one_row():
    wrapper = _wrapper()
    features, weights = _data(rows=1)
    enc = {nid: encrypt_features_vertical(x, wrapper, nid=nid, labels=["only"])[0] for nid, x in features.items()}
    assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(_plain(features, weights), abs=1e-9)


def test_ring_lwe_gets_one_vector_per_ciphertext_and_a_key_per_row(monkeypatch):
    """``mcfe/ring_lwe``: each slice is one column (k = 1), and its keys are bound to a label: one key per row; the
    other schemes derive one key for all the rows."""
    for variant, keys in (("ring_lwe", 4), ("lwe", 1)):
        wrapper = _wrapper(variant)
        features, weights = _data(seed=4)
        enc = _encrypt(wrapper, features)
        if variant == "ring_lwe":
            assert all(s.ciphertext["k"] == 1 for nid in enc for s in enc[nid])
        calls = []
        issue = wrapper.kg.get_decryption_keys
        monkeypatch.setattr(wrapper.kg, "get_decryption_keys",
                            lambda sid, **kw: calls.append(kw["credentials"].get("label")) or issue(sid, **kw))
        assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(_plain(features, weights), abs=1e-9)
        assert calls == (LABELS if keys == 4 else [None])


def test_a_slot_beyond_the_slice_does_not_count():
    """The weights are padded with zeros to eta for the key: what a party put in a slot beyond the length it states
    (``dim``) gets weight 0."""
    wrapper = _wrapper("lwe")
    features, weights = _data(seed=5, rows=2)
    labels = ["t-1", "t-2"]
    enc = {nid: encrypt_features_vertical(features[nid], wrapper, nid=nid, labels=labels) for nid in ("bank", "clinic")}
    full = encrypt_features_vertical(np.array([[4.0, 9.0, 9.0], [-2.0, 9.0, 9.0]]), wrapper, nid="shop",
                                     labels=labels)
    enc["shop"] = [dataclasses.replace(s, dim=1) for s in full]
    expected = (features["bank"] @ weights["bank"] + features["clinic"] @ weights["clinic"]
                + np.array([4.0, -2.0]) * weights["shop"][0])
    assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(expected, abs=1e-9)


# -- labels ------------------------------------------------------------------------------------------------------------


def test_a_label_is_used_once_per_party():
    wrapper = _wrapper()
    encrypt_features_vertical(np.ones((2, 2)), wrapper, nid="clinic", labels=["a", "b"])
    with pytest.raises(ValueError, match="already encrypted under the label 'b'"):
        encrypt_features_vertical(np.zeros((2, 2)), wrapper, nid="clinic", labels=["c", "b"])
    # the refused batch reserved nothing: "c" is free; another party may use "a"
    encrypt_features_vertical(np.zeros((1, 2)), wrapper, nid="clinic", labels=["c"])
    encrypt_features_vertical(np.zeros((1, 3)), wrapper, nid="bank", labels=["a"])
    # the reservations are those of encrypt_gradient too
    with pytest.raises(ValueError, match="already encrypted under label 'a'"):
        encrypt_gradient(np.zeros(2), wrapper, nid="clinic", label="a")


def test_a_batch_with_a_label_twice_is_refused_and_reserves_nothing():
    wrapper = _wrapper()
    with pytest.raises(ValueError, match="labels must be distinct"):
        encrypt_features_vertical(np.ones((3, 2)), wrapper, nid="clinic", labels=["a", "b", "a"])
    assert not wrapper._encrypted_labels


@pytest.mark.parametrize("variant, rows, labels, match", [
    ("lwe", [[1.0, 1.0], [20.0, 1.0]], ["a", "b"], "row 1 has a quantized entry beyond the bound 100"),
    ("damgard", [[1.0, 1.0], [1.0, -10.1]], ["a", "b"], "row 1 has a quantized entry beyond the bound 100"),
    ("ring_lwe", [[1.0, 1.0], [1.0, 1.0]], ["a", "b\ud800"], "lone surrogate"),
])
def test_every_row_is_checked_before_a_label_is_reserved_or_a_row_encrypted(variant, rows, labels, match,
                                                                            monkeypatch):
    """The checks the schemes would make on a row (its bound, its label) come first, for every row: a batch refused
    by them leaves no reservation behind, in the wrapper or in a client object that keeps its own."""
    wrapper = _wrapper(variant)        # bound 100 at precision 1: 20.0 and -10.1 are beyond it
    encryptor = wrapper._get_encryptor("clinic")
    monkeypatch.setattr(encryptor, "encrypt", lambda *a, **k: pytest.fail("a row was encrypted"))
    with pytest.raises(FEValidationError, match=match):
        encrypt_features_vertical(np.array(rows), wrapper, nid="clinic", labels=labels)
    assert not wrapper._encrypted_labels


@pytest.mark.parametrize("variant", ["lwe", "damgard", "ring_lwe"])
def test_an_entry_at_the_bound_is_encrypted(variant):
    """The bound of the scheme is inclusive (bound_x, or bound for mcfe/damgard: 100 at precision 1 is 10.0)."""
    wrapper = _wrapper(variant)
    features = {"bank": np.array([[10.0, -10.0, 1.0]]), "clinic": np.array([[-10.0, 10.0]]), "shop": np.array([[10.0]])}
    weights = {"bank": np.array([1.0, 2.0, 3.0]), "clinic": np.array([-1.0, 1.0]), "shop": np.array([0.5])}
    enc = _encrypt(wrapper, features)
    assert compute_linear_vertical(enc, wrapper, weights) == pytest.approx(_plain(features, weights), abs=1e-9)


def test_an_interrupted_batch_frees_the_wrapper_s_labels(monkeypatch):
    wrapper = _wrapper()
    encryptor = wrapper._get_encryptor("clinic")
    encrypt, calls = encryptor.encrypt, []

    def interrupted(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return encrypt(*args, **kwargs)

    monkeypatch.setattr(encryptor, "encrypt", interrupted)
    with pytest.raises(KeyboardInterrupt):
        encrypt_features_vertical(np.ones((3, 2)), wrapper, nid="clinic", labels=["a", "b", "c"])
    assert calls == ["a", "b"] and not wrapper._encrypted_labels
    monkeypatch.setattr(encryptor, "encrypt", encrypt)
    assert len(encrypt_features_vertical(np.ones((3, 2)), wrapper, nid="clinic", labels=["a", "b", "c"])) == 3


def test_threads_sharing_labels_get_one_batch_through():
    """The labels of a batch are reserved, under the wrapper's lock, before any row is encrypted: of 8 threads that
    encrypt batches under the same 40 labels one gets through. Reserving after encrypting lets all 8 through (the
    threads switch every microsecond here, so they all pass the check before any reserves)."""
    import threading

    interval = sys.getswitchinterval()
    wrapper = _wrapper()
    wrapper._get_encryptor("clinic")
    done, barrier = [], threading.Barrier(8)

    def worker(i):
        barrier.wait()
        try:
            encrypt_features_vertical(np.full((40, 2), float(i % 5)), wrapper, nid="clinic",
                                      labels=["L{}".format(j) for j in range(40)])
            done.append(i)
        except ValueError:
            pass

    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert len(done) == 1, done


@pytest.mark.parametrize("labels, match", [
    (None, "needs labels="), ("s-1", "labels must be a list of str"), (["a"], "1 labels for 2 rows"),
    (["a", 3], "every label must be a str"),
])
def test_the_labels_are_one_str_per_row(labels, match):
    with pytest.raises(ValueError, match=match):
        encrypt_features_vertical(np.ones((2, 2)), _wrapper(), nid="clinic", labels=labels)


# -- refusals of encrypt_features_vertical -----------------------------------------------------------------------------


def test_the_party_must_be_an_enrolled_client():
    wrapper = _wrapper()
    with pytest.raises(ValueError, match=r"encrypt_features_vertical\(\) needs nid="):
        encrypt_features_vertical(np.ones((1, 2)), wrapper, labels=["a"])
    with pytest.raises(ValueError, match="not an enrolled client"):
        encrypt_features_vertical(np.ones((1, 2)), wrapper, nid="nobody", labels=["a"])


def test_the_features_are_a_matrix_no_wider_than_the_slots():
    wrapper = _wrapper()
    with pytest.raises(ValueError, match="must be a matrix"):
        encrypt_features_vertical(np.ones(3), wrapper, nid="bank", labels=["a"])
    with pytest.raises(ValueError, match="must be a matrix"):
        encrypt_features_vertical(np.ones((0, 3)), wrapper, nid="bank", labels=[])
    with pytest.raises(ValueError, match="4 features, more than its 3 slots"):
        encrypt_features_vertical(np.ones((1, 4)), wrapper, nid="bank", labels=["a"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_features_and_weights_must_be_finite(bad):
    wrapper = _wrapper()
    with pytest.raises(FEValidationError, match="features must be finite"):
        encrypt_features_vertical(np.array([[1.0, bad]]), wrapper, nid="clinic", labels=["a"])
    features, weights = _data(rows=1)
    enc = _encrypt(wrapper, features)
    with pytest.raises(FEValidationError, match="weights must be finite"):
        compute_linear_vertical(enc, wrapper, dict(weights, clinic=np.array([1.0, bad])))


@pytest.mark.parametrize("bad", [
    {"0": 1.0, "1": 2.0}, "1.5", b"12", [1.0, "x"], [[1.0], [2.0, 3.0]], None, [1.0, 2 + 1j],
    np.array([1.0, 2.0]) * (1 + 1j), np.array([1.0, np.complex128(2j)], dtype=object), "0-d complex",
    [1.0, {"a": 1}], [1.0, object()], [1, 10 ** 400],
], ids=["dict", "str", "bytes", "non-numeric string", "ragged", "None", "python complex", "complex dtype",
        "numpy complex in an object array", "0-d complex array in an object array", "dict entry", "object entry",
        "huge int"])
def test_weights_and_features_must_be_numbers(bad):
    """The one conversion of the inference functions (complex values refused, never cast to their real part with a
    ComplexWarning), after vertical's stricter check (None, a dict, a str or bytes as a whole): FEValidationError, a
    ValueError, naming the function and no value, from None."""
    if isinstance(bad, str) and bad == "0-d complex":
        bad = np.empty(2, dtype=object)                    # np.array([...]) would unpack the 0-d array
        bad[0], bad[1] = 1.0, np.array(2j)
    wrapper = _wrapper()
    features, weights = _data(rows=1)
    enc = _encrypt(wrapper, features)
    weights_message = r"compute_linear_vertical\(\): the weights of party 'clinic' must be real numbers"
    features = [bad] if isinstance(bad, list) and not isinstance(bad[0], list) else bad
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FEValidationError, match=weights_message) as err:
            compute_linear_vertical(enc, wrapper, dict(weights, clinic=bad))
        _no_value_and_no_chain(err.value)
        with pytest.raises(FEValidationError,
                           match=r"encrypt_features_vertical\(\): features must be real numbers") as err:
            encrypt_features_vertical(features, wrapper, nid="clinic", labels=["x"])
        _no_value_and_no_chain(err.value)


@pytest.mark.parametrize("convert", [
    lambda v: str(v), lambda v: Decimal(str(v)), lambda v: Fraction(str(v)), lambda v: v,
], ids=["numeric strings", "Decimal", "Fraction", "object array"])
def test_real_inputs_of_other_types_give_the_same_scores(convert):
    """What numpy reads as real numbers is accepted as before (entries of lists, or an object array), as features
    and as weights, with the same scores."""
    features, weights = _data(rows=2)
    plain_wrapper = _wrapper()
    want = compute_linear_vertical(_encrypt(plain_wrapper, features), plain_wrapper, weights)
    converted = {nid: np.array([[convert(float(v)) for v in row] for row in x], dtype=object)
                 for nid, x in features.items()}
    converted_weights = {nid: np.array([convert(float(v)) for v in w], dtype=object) for nid, w in weights.items()}
    wrapper = _wrapper()
    got = compute_linear_vertical(_encrypt(wrapper, converted), wrapper, converted_weights)
    assert got == pytest.approx(want, abs=1e-12)
    assert got == pytest.approx(_plain(features, weights), abs=1e-9)


def _no_value_and_no_chain(error):
    """The message names no entry, and the traceback shows no numpy error (which may quote one)."""
    assert "1000000000" not in str(error) and "'x'" not in str(error), str(error)
    assert error.__cause__ is None and (error.__context__ is None or error.__suppress_context__)


def test_attributes_and_policy_are_only_for_the_attribute_based_scheme():
    wrapper = _wrapper()
    with pytest.raises(ValueError, match="attributes= is not taken by encrypt_features_vertical.*ab_uipfe_pairing"):
        encrypt_features_vertical(np.ones((1, 2)), wrapper, nid="clinic", labels=["a"], attributes=["org:x"])
    features, weights = _data(rows=1)
    with pytest.raises(ValueError, match="policy= is not taken by compute_linear_vertical"):
        compute_linear_vertical(_encrypt(wrapper, features), wrapper, weights, policy="org:x")


# -- refusals of compute_linear_vertical -------------------------------------------------------------------------------


@pytest.fixture
def encrypted():
    wrapper = _wrapper()
    features, weights = _data(rows=3)
    return wrapper, features, weights, _encrypt(wrapper, features)


def test_every_party_takes_part(encrypted):
    wrapper, _, weights, enc = encrypted
    without = {nid: enc[nid] for nid in ("bank", "clinic")}
    with pytest.raises(ValueError, match=r"encrypted slices of every party .* missing \['shop'\]"):
        compute_linear_vertical(without, wrapper, weights)
    with pytest.raises(ValueError, match=r"weights of every party .* missing \['clinic'\]"):
        compute_linear_vertical(enc, wrapper, {nid: weights[nid] for nid in ("bank", "shop")})
    with pytest.raises(ValueError, match=r"not a party \['mallory'\]"):
        compute_linear_vertical(enc, wrapper, dict(weights, mallory=np.ones(2)))
    with pytest.raises(ValueError, match="dicts by party"):
        compute_linear_vertical(list(enc.values()), wrapper, weights)


def test_a_party_with_zero_weights_is_refused(encrypted):
    wrapper, _, weights, enc = encrypted
    with pytest.raises(ValueError, match="weights of party 'clinic' are all zero"):
        compute_linear_vertical(enc, wrapper, dict(weights, clinic=np.zeros(2)))
    with pytest.raises(ValueError, match="all zero"):                   # zero once quantized at precision 1
        compute_linear_vertical(enc, wrapper, dict(weights, clinic=np.array([0.01, -0.02])))


def test_a_weight_slice_has_the_length_of_its_party_s_slices(encrypted):
    wrapper, _, weights, enc = encrypted
    with pytest.raises(ValueError, match="weights of party 'clinic' have 3 entries, its slices 2"):
        compute_linear_vertical(enc, wrapper, dict(weights, clinic=np.ones(3)))
    with pytest.raises(ValueError, match="weights of party 'bank' have 2 entries, its slices 3"):
        compute_linear_vertical(enc, wrapper, dict(weights, bank=weights["clinic"], clinic=weights["bank"]))


def test_the_rows_of_the_parties_must_match(encrypted):
    wrapper, features, weights, enc = encrypted
    with pytest.raises(ValueError, match="row 0 are not all under one label"):
        compute_linear_vertical(dict(enc, shop=enc["shop"][::-1]), wrapper, weights)
    with pytest.raises(ValueError, match="one slice per row"):
        compute_linear_vertical(dict(enc, shop=enc["shop"][:2]), wrapper, weights)
    with pytest.raises(ValueError, match="one slice per row"):
        compute_linear_vertical({nid: [] for nid in enc}, wrapper, weights)
    twice = {nid: [rows[0], rows[0]] for nid, rows in enc.items()}
    with pytest.raises(ValueError, match="rows 0 and 1 have the same label"):
        compute_linear_vertical(twice, wrapper, weights)


def test_a_slice_filed_under_another_party_is_refused(encrypted):
    wrapper, _, weights, enc = encrypted
    with pytest.raises(ValueError, match="filed under another party"):
        compute_linear_vertical(dict(enc, bank=enc["clinic"], clinic=enc["bank"]), wrapper,
                                dict(weights, bank=weights["clinic"], clinic=weights["bank"]))
    with pytest.raises(ValueError, match="must be an EncryptedFeatureSlice"):
        compute_linear_vertical(dict(enc, shop=[s.to_dict() for s in enc["shop"]]), wrapper, weights)


def test_slices_of_one_party_of_two_lengths_are_refused():
    wrapper = _wrapper()
    features, weights = _data(rows=2)
    enc = _encrypt(wrapper, features)
    enc["bank"][1] = encrypt_features_vertical(np.ones((1, 2)), wrapper, nid="bank", labels=["other"])[0]
    with pytest.raises(ValueError, match="slices of party 'bank' differ in length"):
        compute_linear_vertical(enc, wrapper, weights)


def test_slices_quantized_otherwise_than_the_wrapper_are_refused(encrypted):
    wrapper, _, weights, enc = encrypted
    for change in ({"precision": 2}, {"mode": "binary"}):
        other = dict(enc, clinic=[dataclasses.replace(s, **change) for s in enc["clinic"]])
        with pytest.raises(ValueError, match="slices of party 'clinic' are not quantized as the wrapper"):
            compute_linear_vertical(other, wrapper, weights)


def test_a_ring_lwe_slice_of_two_vectors_is_refused_before_a_key(monkeypatch):
    """A ciphertext made with the scheme class may hold k > 1 vectors (eta >= 2 is outside what the parameters are
    derived for): refused before a key is issued or anything is decrypted."""
    wrapper = _wrapper("ring_lwe")
    features, weights = _data(rows=1)
    enc = _encrypt(wrapper, features)
    two = wrapper._get_encryptor("bank").encrypt([[1, 2], [3, 4], [5, 6]], "two")
    assert two["k"] == 2
    enc["bank"] = [dataclasses.replace(enc["bank"][0], ciphertext=two)]
    monkeypatch.setattr(wrapper.kg, "get_decryption_keys", lambda *a, **k: pytest.fail("a key was issued"))
    with pytest.raises(ValueError, match="slice of party 'bank' holds several vectors"):
        compute_linear_vertical(enc, wrapper, weights)


def test_two_weight_vectors_that_differ_in_one_slice_give_that_party_s_term():
    """What the zero-weight refusal does not stop (documented): two accepted calls whose weights differ in the
    clinic's slice give the clinic's term by their difference, and so the bank's; here a feature of the bank."""
    wrapper = _wrapper()
    features, _ = _data(seed=7, dims={"bank": 2, "clinic": 2, "shop": 1})
    enc = _encrypt(wrapper, features)
    w1 = {"bank": np.array([1.0, 0.0]), "clinic": np.array([0.5, 1.0]), "shop": np.array([1.0])}
    w2 = dict(w1, clinic=2 * w1["clinic"])
    s1, s2 = compute_linear_vertical(enc, wrapper, w1), compute_linear_vertical(enc, wrapper, w2)
    clinic = s2 - s1
    shop = compute_linear_vertical(enc, wrapper, dict(w1, shop=np.array([2.0]))) - s1
    assert s1 - clinic - shop == pytest.approx(features["bank"][:, 0], abs=1e-9)


def test_a_score_beyond_the_decryption_bound_is_refused():
    wrapper = _wrapper("ddh")
    wrapper.crypto_options["dlog_bound"] = 10        # the decryptor's bound: 10 / 10^2 = 0.1
    features, weights = _data(rows=1)
    enc = _encrypt(wrapper, features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # the scheme's warning that the inner product is out of bound
        with pytest.raises(FESchemeError, match="score of row 0 does not decrypt"):
            compute_linear_vertical(enc, wrapper, weights)


# -- schemes -----------------------------------------------------------------------------------------------------------


def _served() -> set:
    return {s.id for s in registry.SCHEMES if ml_vertical._refusal(s) is None}


def test_the_served_schemes_are_the_mcfe_of_one_decryptor_not_known_insecure():
    assert _served() == {"mcfe/ddh", "mcfe/ddh_ristretto255", "mcfe/lwe", "mcfe/paillier", "mcfe/damgard",
                         "mcfe/ring_lwe", "mcfe/fullysec_lwe", "mcfe/fh_multi_ipe_pairing", "mcfe/ab_uipfe_pairing"}
    assert "known-insecure" in ml_vertical._refusal(registry.get_scheme("mcfe/kp_ab_pairing"))
    assert "known-insecure" in ml_vertical._refusal(registry.get_scheme("mcfe/kp_ab_pairing_per_client"))
    assert "label key share of every server" in ml_vertical._refusal(registry.get_scheme("mcfe/ring_lwe_threshold"))
    assert "bilinear score" in ml_vertical._refusal(registry.get_scheme("quadratic/quad"))
    assert "no labels" in ml_vertical._refusal(registry.get_scheme("mife/ring_lwe"))
    assert "single-input" in ml_vertical._refusal(registry.get_scheme("sife/ring_lwe"))


@pytest.mark.parametrize("family, variant, config, match", [
    ("sife", "lwe", {"sec_param": 64, "lwe_n": 16, "eta": 2, "bound_x": 10, "bound_y": 10},
     "single-input scheme"),
    ("mife", "ddh", {"sec_param": 128, "n": 3, "lst_nid": PARTIES, "eta": 3}, "no labels"),
    ("mcfe", "ddh_threshold", {"sec_param": 128, "n": 3, "lst_nid": PARTIES, "eta": 3, "s": 2, "t": 2,
                               "lst_sid": ["s0", "s1"]}, "threshold or decentralized"),
    ("mcfe", "ddh_decentralized", {"sec_param": 128, "n": 3, "lst_nid": PARTIES, "eta": 3},
     "threshold or decentralized"),
    ("mcfe", "ring_lwe_threshold", {"sec_param": 64, "ring_n": 16, "bound_x": 4, "bound_y": 3, "n": 3,
                                    "lst_nid": PARTIES, "eta": 3, "s": 2, "t": 2, "lst_sid": ["s0", "s1"]},
     "for aggregate_gradients only"),
])
def test_other_schemes_are_refused_by_both_functions(family, variant, config, match):
    wrapper = FESchemeWrapper(family, variant, config)
    with pytest.raises(NotImplementedError, match=r"encrypt_features_vertical\(\) does not support .*" + match):
        encrypt_features_vertical(np.ones((1, 1)), wrapper, nid="bank", labels=["a"])
    with pytest.raises(NotImplementedError, match=r"compute_linear_vertical\(\) does not support .*" + match):
        compute_linear_vertical({}, wrapper, {})


# -- wire form ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("variant, options", [("lwe", {}), ("ring_lwe", {}), ("ring_lwe", {"ct_format": "binary"}),
                                              ("paillier", {})])
def test_the_slices_go_through_json(variant, options):
    config, _ = CONFIGS[variant]
    wrapper = FESchemeWrapper("mcfe", variant, dict(config, **MULTI), precision=1, crypto_options=options)
    features, weights = _data(seed=6)
    enc = _encrypt(wrapper, features)
    wire = json.loads(json.dumps({nid: [s.to_dict() for s in rows] for nid, rows in enc.items()}))
    back = {nid: [EncryptedFeatureSlice.from_dict(d) for d in rows] for nid, rows in wire.items()}
    assert back == enc
    binary = "base64" in wire["bank"][0]
    assert binary == (options.get("ct_format") == "binary")
    if binary:
        assert isinstance(enc["bank"][0].ciphertext["ct"], bytes) and wire["bank"][0]["base64"] == ["ct"]
    assert compute_linear_vertical(back, wrapper, weights) == pytest.approx(_plain(features, weights), abs=1e-9)


def test_from_dict_checks_the_fields():
    wrapper = _wrapper()
    good = encrypt_features_vertical(np.ones((1, 2)), wrapper, nid="clinic", labels=["a"])[0].to_dict()
    assert list(good) == ["nid", "label", "ciphertext", "dim", "precision", "mode"]
    assert EncryptedFeatureSlice.from_dict(dict(good, nid=np.int64(3))).nid == 3
    bad = [
        {k: v for k, v in good.items() if k != "label"}, dict(good, extra=1), dict(good, nid=1.5),
        dict(good, label=7), dict(good, ciphertext=[1]), dict(good, dim=0), dict(good, dim=True),
        dict(good, precision=-1), dict(good, mode="hex"), dict(good, base64=[]), dict(good, base64=["missing"]),
        dict(good, base64="c"), dict(good, base64=["c", "c"]), dict(good, base64=["c"]), "not a dict",
    ]
    for d in bad:
        with pytest.raises(ValueError):
            EncryptedFeatureSlice.from_dict(d)
    binary = dict(good, ciphertext=dict(good["ciphertext"], ct="AAE="), base64=["ct"])
    assert EncryptedFeatureSlice.from_dict(binary).ciphertext["ct"] == b"\x00\x01"
    with pytest.raises(ValueError, match="not base64"):
        EncryptedFeatureSlice.from_dict(dict(binary, ciphertext=dict(good["ciphertext"], ct="A A=")))


# -- documentation -----------------------------------------------------------------------------------------------------


def test_the_vertical_block_of_the_ml_page_runs_as_written(tmp_path):
    page = ROOT / "docs" / "api" / "ml.rst"
    if not page.exists():
        pytest.skip("the sources of the documentation are not in this tree")
    section = "Vertical inference\n------------------\n"
    lines = page.read_text("utf-8").split(section, 1)[1].splitlines()
    start = lines.index(".. code-block:: python") + 2
    block = []
    for line in lines[start:]:
        if line and not line.startswith("   "):
            break
        block.append(line[3:])
    check = ("\nassert np.allclose(scores, bank @ weights['bank'] + clinic @ weights['clinic'])"
             "\nassert np.allclose(scores, [1.4, 0.0]), scores\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, "-c", "\n".join(block) + check], capture_output=True, text=True, env=env,
                         cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
