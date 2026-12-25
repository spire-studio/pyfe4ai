"""The dynamic decentralized unbounded IPFE (DMPT25 Sec. 7.1 with the AoNE of CDSGPP20 Sec. 5.2): user sets, key shares
from the parties, the all-or-nothing layer, the rule of one ciphertext per party and (U, L), known answers."""

import hashlib
import json

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.schemes.mcfe import uipfe_pairing_decentralized as dd
from pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized import DecentralizedMCFEUIPFEPairing
from pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized import DecentralizedMCFEUIPFEPairingKeyGenerator

Q = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001


@pytest.fixture
def make_dd(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))

    def build(n=3, **overrides):
        config = {"n": n, "bound_x": 100, "bound_y": 10, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = DecentralizedMCFEUIPFEPairingKeyGenerator(config)
        kg.setup()
        pp = kg.get_public_parameters()
        parties = {nid: DecentralizedMCFEUIPFEPairing({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}})
                   for nid in kg.lst_nid}
        return kg, parties, DecentralizedMCFEUIPFEPairing({"keys": {"pp": pp}})
    return build


def key_for(parties, agg, fw):
    return agg.combine_function_decryption_key_share({nid: parties[nid].derive_function_decryption_key_share(fw)
                                                      for nid in fw})


def test_registry_entry():
    entry = pyfe4ai.get_scheme("mcfe/uipfe_pairing_decentralized")
    assert entry.status.status == "experimental" and entry.has("decentralized") and entry.has("labels")
    assert dd.DD_LEN == 20


def test_user_sets_keys_and_labels(make_dd):
    kg, parties, agg = make_dd(n=4)
    fw = {"nid_0": [1, 2], "nid_1": {3: 5}, "nid_3": [4]}
    dk = key_for(parties, agg, fw)
    users = list(fw)
    xs = {"nid_0": [3, -4], "nid_1": [1, 2, 3], "nid_3": [7]}
    for label in ("r1", "r2"):
        cts = {nid: parties[nid].encrypt(xs[nid], label, users=users) for nid in users}
        assert agg.decrypt(json.loads(json.dumps(cts)), json.loads(json.dumps(dk)), label=label) == 3 - 8 + 15 + 28
    with pytest.raises(FEKeyError):
        kg.get_decryption_keys("s", credentials={"fusion_weight": fw})


def test_the_all_or_nothing_layer(make_dd):
    kg, parties, agg = make_dd()
    fw = {nid: [1] for nid in kg.lst_nid}
    shares = {nid: parties[nid].derive_function_decryption_key_share(fw) for nid in fw}
    with pytest.raises(FEValidationError, match="every party"):
        agg.combine_function_decryption_key_share({k: v for k, v in shares.items() if k != "nid_1"})
    other = {"nid_0": [1], "nid_1": [2], "nid_2": [1]}
    with pytest.raises(FEValidationError, match="different"):
        agg.combine_function_decryption_key_share(dict(shares, nid_1=parties["nid_1"]
                                                       .derive_function_decryption_key_share(other)))
    dk = agg.combine_function_decryption_key_share(shares)
    a = {nid: parties[nid].encrypt([1], "L1") for nid in kg.lst_nid}
    b = {nid: parties[nid].encrypt([2], "L2") for nid in kg.lst_nid}
    with pytest.raises(FEValidationError, match="different labels"):
        agg.decrypt(dict(a, nid_1=b["nid_1"]), dk)
    forged = dict(a, nid_1=dict(b["nid_1"], label=a["nid_1"]["label"]))   # the claim fits, the AoNE tag does not
    with pytest.raises((FEValidationError, ValueError)):
        agg.decrypt(forged, dk)
    assert agg.decrypt(a, dk) == 3 and agg.decrypt(b, dk) == 6


def test_one_ciphertext_per_party_and_pair(make_dd):
    kg, parties, agg = make_dd()
    parties["nid_0"].encrypt([1], "L")
    with pytest.raises(FEValidationError, match="once under a"):
        parties["nid_0"].encrypt([2], "L")
    parties["nid_0"].encrypt([2], "L", users=["nid_0", "nid_1"])       # another user set: another pair


def test_refusals(make_dd):
    kg, parties, agg = make_dd()
    fw = {nid: [1, 1] for nid in kg.lst_nid}
    dk = key_for(parties, agg, fw)
    cts = {nid: parties[nid].encrypt([1, 2], "L") for nid in kg.lst_nid}
    short = DecentralizedMCFEUIPFEPairing({"id": "nid_2", "keys": parties["nid_2"].keys}).encrypt([1], "L")
    with pytest.raises(FEKeyError, match="index 2"):
        agg.decrypt(dict(cts, nid_2=short), dk)
    with pytest.raises(FEValidationError, match="hold the party"):
        parties["nid_0"].encrypt([1], "M", users=["nid_1", "nid_2"])
    with pytest.raises(FEValidationError, match="index and weight"):
        agg.decrypt(cts, dict(dk, y=dict(dk["y"], nid_0={"1": "1", "2": "2"})))
    with pytest.raises(FEValidationError, match="does not match"):
        DecentralizedMCFEUIPFEPairing({"id": "nid_0", "keys": {"pp": kg.get_public_parameters(), "sk": dict(
            kg.get_private_keys("nid_0"), aone_sk=kg.get_private_keys("nid_1")["aone_sk"])}})
    with pytest.raises(NotImplementedError):
        agg.encrypt_lst_ndarray([[1.0]])


def kat_values() -> dict:
    """Known answers of the deterministic parts (``python -m tests.mcfe.test_uipfe_pairing_decentralized``)."""
    seed = bytes(range(32))
    inst = dd.instance_for(seed, "binding", b'["a","b"]', Q)
    digest = hashlib.sha256(json.dumps([inst.a, inst.w, inst.a_in, inst.w_in]).encode()).hexdigest()
    prfs = [hex(dd.prf1(seed, "binding", b'["a","b"]', "L{}".format(i), Q)) for i in range(3)]
    return {"dd_hashes": dd.DD_HASHES, "instance_sha256": digest, "prf1": prfs}


def test_known_answers():
    import os
    with open(os.path.join(os.path.dirname(__file__), "kat", "uipfe_dd_v1.json"), encoding="utf-8") as f:
        assert kat_values() == json.load(f)["values"]


if __name__ == "__main__":
    import os
    with open(os.path.join(os.path.dirname(__file__), "kat", "uipfe_dd_v1.json"), "w", encoding="utf-8") as f:
        json.dump({"kat": "pyfe4ai mcfe/uipfe_pairing_decentralized hashes, known answers",
                   "generator": "python -m tests.mcfe.test_uipfe_pairing_decentralized", "values": kat_values()},
                  f, indent=1)
        f.write("\n")
