"""Tests of ``mife/cp_ab_pairing`` (ACGU20 Sec. 6 Fig. 13 over Sec. 3.1 Fig. 1)."""

import copy
import json
import random

import numpy as np
import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available  # noqa: E402

skip_unless_available()

from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESecurityWarning, FEValidationError  # noqa: E402
from pyfe4ai.core.formats.pairing import MIFECPABCiphertext, MIFECPABFunctionalKey, MIFECPABParameters  # noqa: E402
from pyfe4ai.core.stability import tier  # noqa: E402
from pyfe4ai.schemes.common.ac_binding import pp_digest  # noqa: E402
from pyfe4ai.schemes.mife.cp_ab_pairing import (  # noqa: E402
    CONSTRUCTION,
    MIFECPABPairing,
    MIFECPABPairingKeyGenerator,
)

PP_DOMAIN = b"pyfe4ai/mife/cp-ab/pp-binding/v1|"
UNIVERSE = ["org:A", "org:B", "org:C", "role:auditor"]
NIDS = ["nid_0", "nid_1", "nid_2"]
POLICIES = {"nid_0": "org:A", "nid_1": "and(org:A, role:auditor)", "nid_2": "2of(org:A, org:B, role:auditor)"}
ATTRIBUTES = {"nid_0": ["org:A"], "nid_1": ["org:A", "role:auditor"], "nid_2": ["org:B", "role:auditor"]}
ETA = 3


@pytest.fixture(autouse=True)
def own_parameter_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture
def make():
    """``make(**overrides)``: a key generator after ``setup()``, a decryptor and one client per slot."""
    def build(**overrides):
        config = {"n": 3, "eta": ETA, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE, "policies": POLICIES,
                  "pairing_group_param": GROUP}
        config.update(overrides)
        kg = MIFECPABPairingKeyGenerator(config)
        kg.setup()
        pp = kg.get_public_parameters()
        clients = {nid: MIFECPABPairing({"keys": {"pp": pp, "sk": kg.get_private_keys(nid)}}) for nid in kg.lst_nid}
        return kg, MIFECPABPairing({"keys": {"pp": pp}}), clients
    return build


def rand_vectors(rng, nids, bound=10):
    return {nid: [rng.randint(-bound, bound) for _ in range(ETA)] for nid in nids}


def expected(xs, ys):
    return sum(sum(a * b for a, b in zip(xs[nid], ys[nid])) for nid in ys)


@pytest.fixture
def fixed(make):
    rng = random.Random(3)
    kg, dec, clients = make()
    xs, ys = rand_vectors(rng, NIDS), rand_vectors(rng, NIDS)
    cts = {nid: clients[nid].encrypt(xs[nid]) for nid in NIDS}
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": ATTRIBUTES})
    return kg, dec, clients, xs, ys, cts, dk


# ---------------------------------------------------------------------------
# registry and configuration


def test_registered_as_experimental():
    entry = pyfe4ai.get_scheme("mife/cp_ab_pairing")
    assert entry.status.status == "experimental" and tier("mife/cp_ab_pairing") == "experimental"
    assert entry.has("access_control") and not entry.has("labels")


@pytest.mark.parametrize("missing,error", [("n", FEConfigError), ("universe", FEConfigError),
                                           ("policies", FEConfigError)])
def test_required_options(missing, error):
    config = {"n": 3, "universe": UNIVERSE, "policies": POLICIES, "pairing_group_param": GROUP}
    del config[missing]
    with pytest.raises(error, match=missing):
        MIFECPABPairingKeyGenerator(config)


def test_one_policy_for_every_slot(make):
    kg, dec, clients = make(policies="org:A")
    pp = kg.get_public_parameters()
    assert len(set(pp["policies"])) == 1
    ys = {nid: [1, 1, 1] for nid in NIDS}
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": {nid: ["org:A"] for nid in NIDS}})
    cts = {nid: clients[nid].encrypt([1, 2, 3]) for nid in NIDS}
    assert dec.decrypt(cts, dk) == 18


@pytest.mark.parametrize("policies", [{"nid_0": "org:A", "nid_1": "org:A"},
                                      {"nid_0": "org:A", "nid_1": "org:A", "nid_2": "org:A", "nid_3": "org:A"},
                                      {"nid_0": "org:A", "nid_1": "org:A", "nid_9": "org:A"}])
def test_policies_must_name_every_slot(policies):
    with pytest.raises(FEValidationError, match="every id"):
        MIFECPABPairingKeyGenerator({"n": 3, "universe": UNIVERSE, "policies": policies,
                                     "pairing_group_param": GROUP})


@pytest.mark.parametrize("policy,limits,match", [
    ("org:Z", {}, "universe"),
    ("and(org:A, org:B, org:C)", {"max_columns": 2}, "columns"),
    ("or(and(org:A, org:B), and(org:A, org:C), and(org:A, role:auditor))", {"max_copies": 2}, "cop"),
    ("or(org:A, org:B, org:C)", {"max_rows": 2}, "rows|leaves"),
])
def test_policies_outside_the_limits_are_refused(policy, limits, match):
    with pytest.raises(FEValidationError, match=match):
        MIFECPABPairingKeyGenerator({"n": 2, "universe": UNIVERSE, "policies": policy, "pairing_group_param": GROUP,
                                     **limits})


def test_the_discrete_log_bound_counts_the_slots():
    MIFECPABPairingKeyGenerator({"n": 4, "eta": 1, "bound_x": 2 ** 23, "bound_y": 2 ** 23, "universe": UNIVERSE,
                                 "policies": "org:A", "pairing_group_param": GROUP})
    with pytest.raises(FEValidationError, match="2\\*\\*48"):
        MIFECPABPairingKeyGenerator({"n": 5, "eta": 1, "bound_x": 2 ** 23, "bound_y": 2 ** 23,
                                     "universe": UNIVERSE, "policies": "org:A", "pairing_group_param": GROUP})


def test_standard_profile_builds_with_the_bls12_381_warning():
    if GROUP != "BLS12-381":
        pytest.skip("the standard profile uses BLS12-381")
    with pytest.warns(FESecurityWarning, match="BLS12-381"):
        kg = MIFECPABPairingKeyGenerator({"n": 2, "eta": 2, "universe": UNIVERSE, "policies": "org:A",
                                          "security_profile": "standard"})
    kg.setup()


# ---------------------------------------------------------------------------
# correctness


def test_decrypts_every_slot(fixed):
    kg, dec, clients, xs, ys, cts, dk = fixed
    assert dec.decrypt(cts, dk) == expected(xs, ys)
    assert dec.decrypt(cts, dk, ys) == expected(xs, ys)


@pytest.mark.parametrize("subset", [["nid_1"], ["nid_0", "nid_2"], ["nid_2", "nid_0"]])
def test_a_key_for_some_slots(subset, fixed):
    kg, dec, clients, xs, ys, cts, _ = fixed
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": {n: ys[n] for n in subset},
                                                  "attributes": {n: ATTRIBUTES[n] for n in subset}})
    assert dk["nids"] == [n for n in NIDS if n in subset]
    assert dec.decrypt({n: cts[n] for n in subset}, dk) == expected(xs, {n: ys[n] for n in subset})


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_sums(sign, make):
    kg, dec, clients = make()
    cts = {nid: clients[nid].encrypt([10] * ETA) for nid in NIDS}
    ys = {nid: [sign * 10] * ETA for nid in NIDS}
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": ATTRIBUTES})
    assert dec.decrypt(cts, dk) == sign * 3 * ETA * 100


def test_int_ids(make):
    kg, dec, clients = make(lst_nid=[0, 1, 2], policies="org:A")
    cts = {nid: clients[nid].encrypt([1, 0, 2]) for nid in (0, 1, 2)}
    ys = {np.int64(nid): [1, 1, 1] for nid in (0, 1, 2)}
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": {n: ["org:A"] for n in (0, 1, 2)}})
    assert dec.decrypt(cts, dk) == 9


def test_records_round_trip_through_json(fixed):
    kg, dec, clients, xs, ys, cts, dk = fixed
    pp = json.loads(json.dumps(kg.get_public_parameters()))
    dec2 = MIFECPABPairing({"keys": {"pp": pp}})
    assert dec2.decrypt(json.loads(json.dumps(cts)), json.loads(json.dumps(dk))) == expected(xs, ys)
    assert list(kg.get_public_parameters()) == list(MIFECPABParameters.FIELDS)
    assert list(dk) == list(MIFECPABFunctionalKey.FIELDS)
    assert all(list(ct) == list(MIFECPABCiphertext.FIELDS) for ct in cts.values())
    sk = json.loads(json.dumps(kg.get_private_keys("nid_1")))
    client = MIFECPABPairing({"keys": {"pp": pp, "sk": sk}})
    assert dec2.decrypt({"nid_1": client.encrypt([1, 2, 3])}, kg.get_decryption_keys(
        "s", credentials={"fusion_weight": {"nid_1": [1, 1, 1]}, "attributes": {"nid_1": ATTRIBUTES["nid_1"]}})) == 6


def test_slots_share_the_generators(fixed):
    kg = fixed[0]
    slots = kg.get_public_parameters()["slots"]
    assert len({(s["g1"], s["g2"]) for s in slots}) == 1
    assert len({s["pp_binding"] for s in slots}) == 3        # each slot an instance of its own


# ---------------------------------------------------------------------------
# Fig. 13: KeyGen refuses attributes that fail a slot's policy


@pytest.mark.parametrize("nid,held", [("nid_1", ["org:A"]), ("nid_2", ["org:C", "role:auditor"]),
                                      ("nid_0", ["role:auditor"])])
def test_keygen_refuses_attributes_that_fail_a_slot_policy(nid, held, fixed):
    kg, _, _, _, ys, _, _ = fixed
    attributes = dict(ATTRIBUTES, **{nid: held})
    with pytest.raises(FEKeyError, match="Fig. 13"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": attributes})


def test_keygen_checks_its_credentials(fixed):
    kg, _, _, _, ys, _, _ = fixed
    with pytest.raises(FEKeyError):
        kg.get_decryption_keys("s")
    with pytest.raises(FEValidationError, match="same slots"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": {"nid_0": ["org:A"]}})
    with pytest.raises(FEValidationError, match="no slot"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": {"nid_9": [1, 1, 1]},
                                                 "attributes": {"nid_9": ["org:A"]}})
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("s", credentials={"fusion_weight": {"nid_0": [11, 0, 0]},
                                                 "attributes": {"nid_0": ["org:A"]}})
    with pytest.raises(FEValidationError, match="universe"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": {"nid_0": [1, 1, 1]},
                                                 "attributes": {"nid_0": ["org:Z"]}})


def test_a_decryptor_cannot_change_a_slot_key_attributes(fixed):
    """The slot keys are sife/cp_ab_pairing keys: their attributes are what the key generator checked."""
    kg, dec, _, _, _, cts, dk = fixed
    bad = copy.deepcopy(dk)
    bad["keys"][2]["attributes"] = ["org:A", "org:B"]       # nid_2's key was issued for org:B, role:auditor
    with pytest.raises(FEValidationError, match="k_attr"):
        dec.decrypt(cts, bad)


# ---------------------------------------------------------------------------
# encryption keys and ciphertexts


def test_encryption_needs_the_slot_key(fixed):
    kg, dec, clients, *_ = fixed
    with pytest.raises(FEKeyError, match="encryption key"):
        dec.encrypt([1, 2, 3])
    with pytest.raises(FEValidationError):
        clients["nid_0"].encrypt([11, 0, 0])
    with pytest.warns(Warning):
        assert kg.get_private_keys("nid_9") is None


def test_an_encryption_key_of_another_setup_is_refused(fixed, make):
    kg, *_ = fixed
    kg2, *_ = make()
    with pytest.raises(FEValidationError, match="pp_binding"):
        MIFECPABPairing({"keys": {"pp": kg.get_public_parameters(), "sk": kg2.get_private_keys("nid_0")}})
    sk = dict(kg.get_private_keys("nid_0"), nid="nid_9")
    with pytest.raises(FEValidationError, match="no slot"):
        MIFECPABPairing({"keys": {"pp": kg.get_public_parameters(), "sk": sk}})


def test_ciphertexts_must_be_those_of_the_key_slots(fixed):
    kg, dec, clients, xs, ys, cts, dk = fixed
    with pytest.raises(FEValidationError, match="one ciphertext for each slot"):
        dec.decrypt({n: cts[n] for n in ("nid_0", "nid_1")}, dk)
    swapped = dict(cts, nid_0=cts["nid_1"])
    with pytest.raises(FEValidationError, match="is of slot"):
        dec.decrypt(swapped, dk)
    renamed = dict(cts, nid_0=dict(cts["nid_1"], nid="nid_0"))
    with pytest.raises(FEValidationError, match="policy"):
        dec.decrypt(renamed, dk)


def test_objects_of_another_setup_are_refused(fixed, make):
    kg, dec, clients, xs, ys, cts, dk = fixed
    kg2, dec2, clients2 = make()
    with pytest.raises(FEValidationError, match="pp_binding"):
        dec2.decrypt(cts, dk)
    dk2 = kg2.get_decryption_keys("s", credentials={"fusion_weight": ys, "attributes": ATTRIBUTES})
    with pytest.raises(FEValidationError, match="pp_binding"):
        dec.decrypt(cts, dk2)


def test_public_parameters_are_checked(fixed):
    kg = fixed[0]
    pp = kg.get_public_parameters()

    def rebound(changed):
        return dict(changed, pp_binding=pp_digest(changed, PP_DOMAIN))

    with pytest.raises(FEValidationError, match="pp_binding"):
        MIFECPABPairing({"keys": {"pp": dict(pp, eta=4)}})
    with pytest.raises(FEValidationError, match="construction"):
        MIFECPABPairing({"keys": {"pp": rebound(dict(pp, construction="other"))}})
    other = copy.deepcopy(pp)
    other["slots"][1] = MIFECPABPairingKeyGenerator(
        {"n": 3, "eta": ETA, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE, "policies": POLICIES,
         "pairing_group_param": GROUP})
    other["slots"][1].setup()
    other["slots"][1] = other["slots"][1].get_public_parameters()["slots"][1]
    with pytest.raises(FEValidationError, match="share g1"):
        MIFECPABPairing({"keys": {"pp": rebound(other)}})
    with pytest.raises(FEValidationError, match="lst_nid"):
        MIFECPABPairing({"keys": {"pp": rebound(dict(pp, lst_nid=["a", "a", "b"]))}})


def test_a_tampered_z_gives_no_result(fixed):
    kg, dec, clients, xs, ys, cts, dk = fixed
    with pytest.raises(ValueError):
        dec.decrypt(cts, dict(dk, z=str((int(dk["z"]) + 12345678901234567) % int(dec.order))))


# ---------------------------------------------------------------------------
# no labels: a key opens every combination of its slots' ciphertexts (documented, not prevented)


def test_ciphertexts_of_two_rounds_combine(fixed):
    """The limitation stated in the module docstring and docs/security.rst: rounds mix, and the difference of two
    ciphertexts of one slot is read with one key. The ML adapter refuses MIFE for gradient aggregation."""
    kg, dec, clients, xs, ys, cts, dk = fixed
    rng = random.Random(4)
    xs2 = rand_vectors(rng, NIDS)
    later = clients["nid_0"].encrypt(xs2["nid_0"])
    mixed = dict(cts, nid_0=later)
    difference = dec.decrypt(mixed, dk) - dec.decrypt(cts, dk)
    assert difference == sum(a * b for a, b in zip(xs2["nid_0"], ys["nid_0"])) - sum(
        a * b for a, b in zip(xs["nid_0"], ys["nid_0"]))


def test_the_ml_adapter_refuses_it_for_gradient_aggregation():
    from pyfe4ai.ml import FESchemeWrapper, encrypt_gradient

    wrapper = FESchemeWrapper("mife", "cp_ab_pairing", {"n": 2, "eta": 1, "universe": UNIVERSE,
                                                         "policies": "org:A", "pairing_group_param": GROUP})
    with pytest.raises(NotImplementedError, match="no labels"):
        encrypt_gradient(np.array([1.0]), wrapper, nid="nid_0", label=None)


def test_the_ndarray_helpers_are_not_implemented(fixed):
    dec = fixed[1]
    for method in (dec.encrypt_lst_ndarray, dec.compute_lst_ndarray_ct, dec.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError):
            method([])


def test_the_construction_marker(fixed):
    assert fixed[0].get_public_parameters()["construction"] == CONSTRUCTION == "acgu20-fig13-over-fig1/v1"


# ---------------------------------------------------------------------------
# known answers (tests/sife/kat/acgu20_kat.py)


def _kat():
    from tests.sife.kat import acgu20_kat

    if not acgu20_kat.MIFE.exists():
        pytest.skip("no fixture in this tree")
    return acgu20_kat, json.loads(acgu20_kat.MIFE.read_text("utf-8"))


def test_known_answers():
    kat, data = _kat()
    assert data["format"] == kat.FORMAT and data["scheme"] == "mife/cp_ab_pairing"
    if not pyfe4ai.primitives.pairing.pairing_backend.pairing_available(data["group"]):
        pytest.skip("the fixture is on {}".format(data["group"]))
    for case in data["cases"]:
        decryptor = MIFECPABPairing({"keys": {"pp": case["pp"]}})
        for dk, expected in zip(case["dks"], case["results"]):
            assert decryptor.decrypt({nid: case["cts"][nid] for nid in dk["nids"]}, dk) == expected


def test_known_answers_are_reproduced_from_their_seeds():
    kat, data = _kat()
    if GROUP != data["group"]:
        pytest.skip("the fixture is on {}".format(data["group"]))
    assert kat.mife_fixture() == data
