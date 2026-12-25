"""The circuit-FE inference adapter (:mod:`pyfe4ai.ml.circuit_inference`, ``bcfe/gc_ristretto255``): the key is the
model, the data owner encrypts its features, the model owner decrypts the predicted class.

Checks: every model kind decrypts the prediction of the same fixed-point model in the clear, in both backends and
both issuance modes, and agrees with the float model where the values are on the fixed-point grid; the
quantization refuses what does not fit (naming the element, never the value) or saturates with ``clip=True``;
public parameters, key generators and key holders of another circuit are refused; the data owner's encryption
follows the scheme's signed slot list rules (pinned key, ``standard``); a key issued after a ciphertext does not
open it; ``slots=`` keeps other models out; the sizes the model reports are the bytes of a ciphertext component;
the FL wrapper refuses ``bcfe`` and points here; the records serialize.
"""

from __future__ import annotations

import copy
import json
import pickle
import warnings

import numpy as np
import pytest

import pyfe4ai
from pyfe4ai import backend as native_backend
from pyfe4ai import circuits
from pyfe4ai.core import registry
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESecurityWarning, FEValidationError
from pyfe4ai.core.formats import garbled
from pyfe4ai.ml import (
    CircuitModel,
    EncryptedModelInput,
    FESchemeWrapper,
    encrypt_model_input,
    issue_model_key,
    predict,
    request_model_key,
)

SCHEME = "bcfe/gc_ristretto255"


@pytest.fixture(params=["python", "native"])
def backend_name(request):
    try:
        with native_backend.backend(request.param):
            yield request.param
    except ImportError:
        pytest.skip("the native extension is not built")


def _models(rng):
    return [
        (CircuitModel.logistic_regression(3), {"weights": rng.normal(0, 1, 3), "bias": 0.25}),
        (CircuitModel.linear_classifier(3, 3), {"weights": rng.normal(0, 1, (3, 3)), "bias": rng.normal(0, .5, 3)}),
        (CircuitModel.mlp(2, 2), {"w1": rng.normal(0, 1, (2, 2)), "b1": rng.normal(0, .5, 2),
                                  "w2": rng.normal(0, 1, 2), "b2": 0.125}),
        (CircuitModel.mlp(2, 2, n_classes=3), {"w1": rng.normal(0, 1, (2, 2)), "b1": rng.normal(0, .5, 2),
                                               "w2": rng.normal(0, 1, (3, 2)), "b2": rng.normal(0, .5, 3)}),
    ]


def _authority(tmp_path, model, **options):
    kg, _ = pyfe4ai.create(SCHEME, circuit=model.circuit, cache_dir=str(tmp_path), **options)
    kg.setup()
    return kg


@pytest.mark.parametrize("index", range(4), ids=["logistic_regression", "linear_classifier", "mlp", "mlp_classifier"])
def test_the_prediction_is_the_fixed_point_model(tmp_path, backend_name, index):
    rng = np.random.default_rng(index)
    model, params = _models(rng)[index]
    kg = _authority(tmp_path, model)
    key = issue_model_key(kg, model, params, requester="owner")
    pp, vk = kg.get_public_parameters(), kg.verification_key
    for _ in range(4):
        x = rng.normal(0, 1, model.n_features)
        enc = encrypt_model_input(x, model, pp, authority_vk=vk, security_profile="standard")
        assert predict(enc, model, key, pp) == model.predict_plain(params, x)


def test_h2_the_model_owner_makes_its_key_pairs(tmp_path):
    rng = np.random.default_rng(7)
    model, params = _models(rng)[1]
    kg = _authority(tmp_path, model, key_mode="h2")
    _, BCFE = pyfe4ai.create(SCHEME, circuit=model.circuit)
    holder = BCFE.key_holder(kg.get_public_parameters())
    grant = kg.authorize(request_model_key(holder, model, params), requester="owner")
    key = holder.finish(grant)
    pp = kg.get_public_parameters()
    x = rng.normal(0, 1, 3)
    enc = encrypt_model_input(x, model, pp, authority_vk=kg.verification_key)
    assert predict(enc, model, key, pp) == model.predict_plain(params, x)
    with pytest.raises(FEKeyError, match="h2"):
        issue_model_key(kg, model, params, requester="other")


def test_on_the_grid_the_float_model_agrees(tmp_path):
    """Weights and features that are multiples of 2^-4 quantize exactly: the encrypted prediction is the float
    model's (away from the decision boundary)."""
    rng = np.random.default_rng(3)
    model = CircuitModel.linear_classifier(4, 3)
    w = rng.integers(-60, 60, (3, 4)) / 16
    b = rng.integers(-60, 60, 3) / 16
    kg = _authority(tmp_path, model)
    key = issue_model_key(kg, model, {"weights": w, "bias": b}, requester="owner")
    pp = kg.get_public_parameters()
    seen = 0
    for _ in range(40):
        x = rng.integers(-40, 40, 4) / 16
        scores = w @ x + b
        if np.sort(scores)[-1] - np.sort(scores)[-2] < 1e-9:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FESecurityWarning)
            enc = encrypt_model_input(x, model, pp)
        assert predict(enc, model, key, pp) == int(np.argmax(scores))
        seen += 1
        if seen == 6:
            break
    assert seen == 6


def test_the_quantization_refuses_what_does_not_fit_without_naming_the_value():
    model = CircuitModel.logistic_regression(3, weight_bits=6, weight_frac_bits=3)
    secret = 97.0625                                                   # 776 at 2^3: beyond 6 signed bits
    with pytest.raises(FEValidationError) as info:
        model.key_values({"weights": [0.5, secret, 0.0], "bias": 0.0})
    assert "weights[1]" in str(info.value) and "97" not in str(info.value) and "776" not in str(info.value)
    assert model.key_values({"weights": [0.5, secret, -secret], "bias": 0.0}, clip=True)["weights"] == [4, 31, -32]
    with pytest.raises(FEValidationError, match="x\\[0\\]"):
        model.data_values([1e6, 0, 0])
    for bad in ({"weights": [0, 0], "bias": 0}, {"weights": [0, 0, 0]}, {"weights": [0, 0, 0], "bias": 0, "x": 1},
                {"weights": [0, float("nan"), 0], "bias": 0}, {"weights": ["a", 0, 0], "bias": 0}, [1, 2]):
        with pytest.raises(FEValidationError):
            model.key_values(bad)
    with pytest.raises(FEValidationError):
        model.data_values([[1, 2, 3]])


def test_the_architectures_check_their_arguments():
    for make in (lambda: CircuitModel.logistic_regression(0), lambda: CircuitModel.linear_classifier(3, 1),
                 lambda: CircuitModel.logistic_regression(3, weight_bits=0),
                 lambda: CircuitModel.logistic_regression(3, weight_frac_bits=-1),
                 lambda: CircuitModel.mlp(3, 2, hidden_frac_bits=9),          # above 4 + 4: a negative shift
                 lambda: CircuitModel.mlp(3, 0), lambda: CircuitModel.mlp(3, 2, n_classes=1),
                 lambda: CircuitModel.logistic_regression(True)):
        with pytest.raises(FEValidationError):
            make()
    model = CircuitModel.mlp(3, 2, n_classes=4, hidden_bits=6, hidden_frac_bits=2)
    assert model.circuit.name == "mlp_argmax" and model.circuit.params["shift"] == 6 and model.n_classes == 4
    assert model.frac_bits == {"weights": 4, "features": 4, "hidden": 2}
    assert pickle.loads(pickle.dumps(model)).circuit.describe() == model.circuit.describe()
    with pytest.raises(AttributeError):
        model._kind = "x"


def test_another_circuit_is_refused(tmp_path):
    model = CircuitModel.logistic_regression(3)
    other = CircuitModel.logistic_regression(3, weight_frac_bits=3, weight_bits=7)
    kg = _authority(tmp_path, model)
    params = {"weights": [0.5, -0.25, 1.0], "bias": 0.0}
    with pytest.raises(FEValidationError, match="key generator"):
        issue_model_key(kg, other, params, requester="owner")
    key = issue_model_key(kg, model, params, requester="owner")
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError, match="another circuit"):
        encrypt_model_input([0, 0, 0], other, pp, authority_vk=kg.verification_key)
    enc = encrypt_model_input([0, 0, 0], model, pp, authority_vk=kg.verification_key)
    with pytest.raises(FEValidationError, match="another circuit"):
        predict(enc, other, key, pp)
    _, BCFE = pyfe4ai.create(SCHEME, circuit=model.circuit)
    with pytest.raises(FEValidationError, match="key holder"):
        request_model_key(BCFE.key_holder(pp), other, params)


def test_the_data_owner_follows_the_signed_slot_list_rules(tmp_path):
    model = CircuitModel.logistic_regression(3)
    kg = _authority(tmp_path, model)
    issue_model_key(kg, model, {"weights": [1, 1, 1], "bias": 0}, requester="owner")
    pp = kg.get_public_parameters()
    with pytest.raises(FEConfigError):
        encrypt_model_input([0, 0, 0], model, pp, security_profile="standard")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        encrypt_model_input([0, 0, 0], model, pp)
    assert any(issubclass(w.category, FESecurityWarning) for w in caught)
    forged = copy.deepcopy(pp)
    forged["slot_list_signature"] = pp["slot_list_signature"][:-2] + ("00" if pp["slot_list_signature"][-2:] != "00"
                                                                      else "11")
    with pytest.raises(FEValidationError, match="signature"):
        encrypt_model_input([0, 0, 0], model, forged, authority_vk=kg.verification_key)
    other_kg = _authority(tmp_path / "other", model)
    with pytest.raises(FEValidationError, match="another key"):
        encrypt_model_input([0, 0, 0], model, pp, authority_vk=other_kg.verification_key)


def test_keys_before_data_and_slots_keep_other_models_out(tmp_path):
    model = CircuitModel.logistic_regression(3)
    kg = _authority(tmp_path, model, max_keys=4)
    vk = kg.verification_key
    first = issue_model_key(kg, model, {"weights": [1, 0, 0], "bias": 0}, requester="owner-a", label="a")
    pp1 = kg.get_public_parameters()
    enc = encrypt_model_input([1, 0, 0], model, pp1, authority_vk=vk)
    later = issue_model_key(kg, model, {"weights": [0, 1, 0], "bias": 0}, requester="owner-b", label="b")
    pp2 = kg.get_public_parameters()
    assert predict(enc, model, first, pp2) == 1
    with pytest.raises(FEKeyError, match="older than the key"):
        predict(enc, model, later, pp2)
    only_a = encrypt_model_input([1, 0, 0], model, pp2, authority_vk=vk, slots=[pp2["slots"][0]["slot_id"]])
    assert len(only_a.ciphertext["components"]) == 1
    with pytest.raises(FEKeyError, match="no component"):
        predict(only_a, model, later, pp2)
    with pytest.raises(FEValidationError, match="min_slot_list_version"):
        encrypt_model_input([1, 0, 0], model, pp1, authority_vk=vk, min_slot_list_version=2)


@pytest.mark.parametrize("data_wires", ["hardwired", "labels"])
def test_the_reported_sizes_are_the_bytes(tmp_path, data_wires):
    model = CircuitModel.mlp(3, 2)
    kg = _authority(tmp_path, model, data_wires=data_wires)
    params = {"w1": np.zeros((2, 3)), "b1": np.zeros(2), "w2": np.zeros(2), "b2": 0.0}
    key = issue_model_key(kg, model, params, requester="owner")
    pp = kg.get_public_parameters()
    enc = encrypt_model_input([0.5, 0, -0.5], model, pp, authority_vk=kg.verification_key)
    comp = enc.ciphertext["components"][0]
    raw = 32 + sum(len(garbled.from_b64(comp[f], f)) for f in ("label_cts", "tables", "decode", "data_active"))
    sizes = model.sizes(data_wires)
    assert raw == sizes["ciphertext_component"]
    assert len(garbled.from_b64(pp["slots"][0]["pks"], "pks")) == sizes["slot_public_keys"]
    assert len(garbled.from_b64(key["scalars"], "scalars")) == sizes["key"]


def test_the_records_serialize(tmp_path):
    model = CircuitModel.logistic_regression(2)
    kg = _authority(tmp_path, model)
    key = issue_model_key(kg, model, {"weights": [1, -1], "bias": 0}, requester="owner")
    pp = kg.get_public_parameters()
    enc = encrypt_model_input([1, 0], model, pp, authority_vk=kg.verification_key)
    back = EncryptedModelInput.from_dict(json.loads(json.dumps(enc.to_dict())))
    assert back == enc and predict(back, model, key, pp) == 1
    for bad in ({"ciphertext": {}}, {"ciphertext": [], "n_features": 2}, {"ciphertext": {}, "n_features": 0},
                {"ciphertext": {}, "n_features": True}, []):
        with pytest.raises(ValueError):
            EncryptedModelInput.from_dict(bad)
    with pytest.raises(FEValidationError, match="features"):
        predict(EncryptedModelInput(enc.ciphertext, 3), model, key, pp)


def test_torch_tensors_are_accepted(tmp_path):
    torch = pytest.importorskip("torch")
    model = CircuitModel.linear_classifier(3, 2)
    layer = torch.nn.Linear(3, 2)
    params = {"weights": layer.weight, "bias": layer.bias}
    x = torch.tensor([0.5, -0.25, 1.0])
    assert model.predict_plain(params, x) in (0, 1)
    assert model.key_values(params) == model.key_values({k: v.detach().numpy() for k, v in params.items()})


def test_the_fl_wrapper_refuses_bcfe_and_points_here():
    with pytest.raises(NotImplementedError, match="CircuitModel"):
        FESchemeWrapper("bcfe", "gc_ristretto255", {"circuit": circuits.linear_threshold(n=2, bw=2, bx=2)})


@pytest.mark.parametrize("variant", ["gvw12_ristretto255", "gvw12_ristretto255_adaptive"])
def test_the_fl_wrapper_refuses_the_bounded_collusion_schemes(variant):
    """The GVW12 schemes serve neither the FL helpers nor the inference adapter, whose schemes the message names.
    The circuit is one that GVW12 takes (data degree at most 16), so that without the check the wrapper is built."""
    from pyfe4ai.ml import circuit_inference

    config = {"circuit": circuits.linear_threshold(1, 1, 1), "q": 1}
    pyfe4ai.create("bcfe/" + variant, **config)  # the scheme itself takes the configuration
    with pytest.raises(NotImplementedError) as refused:
        FESchemeWrapper("bcfe", variant, config)
    message = str(refused.value)
    assert message.startswith("bcfe/{} is not for the FL helpers".format(variant))
    for text in ("nor for federated learning", "pyfe4ai.ml.circuit_inference", "not this scheme",
                 *circuit_inference.SCHEME_IDS):
        assert text in message, text
    assert "bcfe/" + variant not in circuit_inference.SCHEME_IDS


def test_the_fl_wrapper_refuses_every_bcfe_scheme_and_no_other_for_its_family():
    """Every circuit-FE scheme is refused by one of the two capability checks, and no scheme of another family
    has either capability (so the checks refuse nothing else)."""
    bounded = set(registry.list_schemes(capabilities=registry.BOUNDED_KEYS)) | set(
        registry.list_schemes(capabilities=registry.BOUNDED_COLLUSION))
    assert bounded == set(registry.list_schemes("bcfe")) and len(bounded) == 4
    for scheme_id in sorted(bounded):
        with pytest.raises(NotImplementedError, match="is not for the FL helpers of FESchemeWrapper"):
            FESchemeWrapper(*scheme_id.split("/"), {"circuit": circuits.linear_threshold(1, 1, 1), "q": 1})


# ---------------------------------------------------------------------------
# the adapter's checks of its inputs and records


def test_a_long_lived_encryptor_refuses_rolled_back_and_forked_lists(tmp_path):
    import os
    import shutil

    from pyfe4ai.ml import ModelInputEncryptor
    from pyfe4ai.schemes.bcfe import BCFEGCRistretto255KeyGenerator

    model = CircuitModel.logistic_regression(3)
    kg = _authority(tmp_path, model, max_keys=4)
    vk = kg.verification_key
    issue_model_key(kg, model, {"weights": [1, 0, 0], "bias": 0}, requester="a")
    pp1 = kg.get_public_parameters()
    copy_dir = tmp_path / "copy" / "authority" / "bcfe" / os.path.basename(kg.directory)
    shutil.copytree(kg.directory, copy_dir)
    twin = BCFEGCRistretto255KeyGenerator.open(copy_dir)
    issue_model_key(kg, model, {"weights": [0, 1, 0], "bias": 0}, requester="b")
    issue_model_key(twin, model, {"weights": [0, 0, 1], "bias": 0}, requester="d")
    pp2, forked = kg.get_public_parameters(), twin.get_public_parameters()
    enc = ModelInputEncryptor(model, authority_vk=vk, security_profile="standard")
    enc.encrypt([1, 0, 0], pp1)
    enc.encrypt([1, 0, 0], pp2)
    with pytest.raises(FEValidationError, match="rolled back"):
        enc.encrypt([1, 0, 0], pp1)
    with pytest.raises(FEValidationError, match="forked"):
        enc.encrypt([1, 0, 0], forked)
    again = pickle.loads(pickle.dumps(enc))
    with pytest.raises(FEValidationError, match="rolled back"):
        again.encrypt([1, 0, 0], pp1)
    with pytest.raises(FEValidationError, match="another circuit"):
        enc.encrypt([1, 0, 0], _authority(tmp_path / "o", CircuitModel.logistic_regression(2)).get_public_parameters())


def test_the_scales_are_bound_to_the_public_parameters(tmp_path):
    owner = CircuitModel.logistic_regression(3, feature_frac_bits=4)
    data_side = CircuitModel.logistic_regression(3, feature_frac_bits=2)
    assert owner.circuit.circuit == data_side.circuit.circuit                # one circuit ...
    assert owner.circuit.describe() != data_side.circuit.describe()          # ... two descriptions
    assert owner.circuit.params["ml_model"] == {"kind": "logistic_regression", "weight_frac_bits": 4,
                                                "feature_frac_bits": 4, "hidden_frac_bits": 0}
    kg = _authority(tmp_path, owner)
    issue_model_key(kg, owner, {"weights": [1, 0, 0], "bias": -2}, requester="owner")
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError, match="another circuit"):
        encrypt_model_input([3, 0, 0], data_side, pp, authority_vk=kg.verification_key)
    with pytest.raises(FEValidationError, match="key generator"):
        issue_model_key(kg, data_side, {"weights": [1, 0, 0], "bias": -2}, requester="other")
    assert pickle.loads(pickle.dumps(owner)).circuit.describe() == owner.circuit.describe()


@pytest.mark.parametrize("clip", [False, True])
def test_wide_fields_are_checked_exactly(clip):
    model = CircuitModel.logistic_regression(2, weight_bits=60, weight_frac_bits=0)
    hi = (1 << 59) - 1
    if clip:
        assert model.key_values({"weights": [2.0 ** 59, -2.0 ** 70], "bias": 0.0}, clip=True)["weights"] == [hi, -hi - 1]
    else:
        with pytest.raises(FEValidationError, match=r"weights\[0\]"):
            model.key_values({"weights": [2.0 ** 59, 0.0], "bias": 0.0})
        assert model.key_values({"weights": [-2.0 ** 59, 2.0 ** 58], "bias": 0.0})["weights"] == [-hi - 1, 1 << 58]


def test_only_real_numbers_are_quantized():
    model = CircuitModel.logistic_regression(2)
    for bad in (["1.5", "2"], [1 + 2j, 0], [True, False], np.array([object(), 1], dtype=object)):
        with pytest.raises(FEValidationError, match="real numbers"):
            model.key_values({"weights": bad, "bias": 0.0})
    assert model.key_values({"weights": [0.03125, 0.09375], "bias": 0})["weights"] == [0, 2]  # half to even


def test_a_value_that_overflows_when_scaled_is_out_of_range():
    model = CircuitModel.logistic_regression(2)
    with pytest.raises(FEValidationError, match=r"weights\[1\]"):
        model.key_values({"weights": [0.0, 1e308], "bias": 0.0})
    assert model.key_values({"weights": [-1e308, 1e308], "bias": 0.0}, clip=True)["weights"] == [-128, 127]


def test_a_copied_encryptor_owns_its_crypto_object(tmp_path):
    import copy as copy_module

    from pyfe4ai.ml import ModelInputEncryptor

    model = CircuitModel.logistic_regression(2)
    kg = _authority(tmp_path, model)
    issue_model_key(kg, model, {"weights": [1, -1], "bias": 0}, requester="owner")
    pp = kg.get_public_parameters()
    enc = ModelInputEncryptor(model, authority_vk=kg.verification_key)
    enc.encrypt([1, 0], pp)
    for twin in (copy_module.copy(enc), copy_module.deepcopy(enc)):
        assert twin._crypto is not enc._crypto and twin._lock is not enc._lock
        assert twin._crypto._latest == enc._crypto._latest
        twin.encrypt([0, 1], pp)


def test_the_adapter_runs_on_the_post_quantum_scheme(tmp_path):
    from pyfe4ai.ml import ModelInputEncryptor

    rng = np.random.default_rng(11)
    model, params = _models(rng)[1]
    kg, _ = pyfe4ai.create("bcfe/gc_mlkem", circuit=model.circuit, cache_dir=str(tmp_path), max_keys=2)
    kg.setup()
    key = issue_model_key(kg, model, params, requester="owner")
    pp = kg.get_public_parameters()
    enc = ModelInputEncryptor(model, authority_vk=kg.verification_key, security_profile="standard")
    for _ in range(3):
        x = rng.normal(0, 1, 3)
        assert predict(enc.encrypt(x, pp), model, key, pp) == model.predict_plain(params, x)
    assert enc.encrypt(x, pp).ciphertext["scheme"] == "bcfe/gc_mlkem"
