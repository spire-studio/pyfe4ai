"""The weak multi-input attribute-based unbounded IPFE (DMPT25 App. A.1): what it computes, that it has no labels (a key
holder combines any ciphertexts of a slot: the reason it is not for federated learning), what it refuses."""

import json

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.ab_uipfe import MIABUIPFECiphertext, MIABUIPFEClientKey
from pyfe4ai.schemes.mife.ab_uipfe_pairing import MIFEABUIPFEPairing, MIFEABUIPFEPairingKeyGenerator

POLICY = "and(purpose:research, region:EU)"
ATTRS = ["purpose:research", "region:EU"]


@pytest.fixture
def make_mi(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))

    def build(n=3, **overrides):
        config = {"n": n, "bound_x": 100, "bound_y": 10, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = MIFEABUIPFEPairingKeyGenerator(config)
        kg.setup()
        pp = kg.get_public_parameters()
        slots = {nid: MIFEABUIPFEPairing({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}})
                 for nid in kg.lst_nid}
        return kg, slots, MIFEABUIPFEPairing({"keys": {"pp": pp}})
    return build


def key(kg, y, policy=POLICY):
    return kg.get_decryption_keys("agg", credentials={"fusion_weight": y, "policy": policy})


def test_registry_entry():
    entry = pyfe4ai.get_scheme("mife/ab_uipfe_pairing")
    assert entry.status.status == "experimental" and entry.has("access_control") and not entry.has("labels")


def test_any_combination_of_ciphertexts_decrypts(make_mi):
    kg, slots, agg = make_mi()
    ys = {"nid_0": [1, 2], "nid_1": {2: 3}, "nid_2": [4]}
    dk = key(kg, ys)
    r1 = {nid: slots[nid].encrypt(x, attributes=ATTRS) for nid, x in {"nid_0": [1, 2], "nid_1": [5, 6],
                                                                    "nid_2": [7]}.items()}
    r2 = {nid: slots[nid].encrypt(x, attributes=ATTRS) for nid, x in {"nid_0": [2, 2], "nid_1": [5, 9],
                                                                    "nid_2": [1]}.items()}
    assert agg.decrypt(r1, dk) == 1 + 4 + 18 + 28
    # no labels: the round-2 ciphertext of nid_1 with the round-1 ones of the others, so the key holder reads the
    # change of nid_1's input, 3 * (9 - 6): why the scheme is not for federated learning
    assert agg.decrypt(dict(r1, nid_1=r2["nid_1"]), dk) - agg.decrypt(r1, dk) == 3 * (9 - 6)
    assert agg.decrypt(json.loads(json.dumps(r2)), json.loads(json.dumps(dk))) == 2 + 4 + 27 + 4


def test_keys_have_their_own_masks(make_mi):
    kg, slots, agg = make_mi()
    ys = {nid: [1] for nid in kg.lst_nid}
    k1, k2 = key(kg, ys), key(kg, ys)
    cts = {nid: slots[nid].encrypt([i + 1], attributes=ATTRS) for i, nid in enumerate(kg.lst_nid)}
    assert agg.decrypt(cts, k1) == agg.decrypt(cts, k2) == 6
    spliced = dict(k1, k_rows=dict(k1["k_rows"], nid_1=k2["k_rows"]["nid_1"]),
                   k_fe=dict(k1["k_fe"], nid_1=k2["k_fe"]["nid_1"]))
    with pytest.raises(ValueError):
        agg.decrypt(cts, spliced)


def test_refusals(make_mi):
    kg, slots, agg = make_mi()
    dk = key(kg, {nid: [1, 1] for nid in kg.lst_nid})
    cts = {nid: slots[nid].encrypt([1, 2], attributes=ATTRS) for nid in kg.lst_nid}
    with pytest.raises(FEKeyError, match="nid_2"):
        agg.decrypt(dict(cts, nid_2=slots["nid_2"].encrypt([1, 2], attributes=["region:EU"])), dk)
    with pytest.raises(FEKeyError, match="index 2"):
        agg.decrypt(dict(cts, nid_1=slots["nid_1"].encrypt([1], attributes=ATTRS)), dk)
    with pytest.raises(TypeError):
        agg.decrypt(cts, dk, label="L")
    with pytest.raises(NotImplementedError, match="not for federated"):
        slots["nid_0"].encrypt_lst_ndarray([[1.0]], "L", attributes=ATTRS)
    with pytest.raises(FEValidationError, match="attributes"):
        slots["nid_0"].encrypt([1])
    assert set(kg.get_private_keys("nid_0")) == set(MIABUIPFEClientKey.FIELDS)
    assert set(cts["nid_0"]) == set(MIABUIPFECiphertext.FIELDS)


def test_the_ml_adapter_refuses_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))
    from pyfe4ai.ml import FESchemeWrapper, encrypt_gradient
    import numpy as np
    wrapper = FESchemeWrapper("mife", "ab_uipfe_pairing", keygen_config={"n": 2, "bound_x": 100, "bound_y": 10,
                                                                         "pairing_group_param": GROUP})
    with pytest.raises(NotImplementedError, match="no labels"):
        encrypt_gradient(np.array([1.0]), wrapper, nid="nid_0", label="r", attributes=ATTRS)
