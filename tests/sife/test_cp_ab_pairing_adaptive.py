"""Tests of ``sife/cp_ab_pairing_adaptive`` (ACGU20 Sec. 3.2 Fig. 7 with App. C.4)."""

import copy
import json
import random

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available  # noqa: E402

skip_unless_available()

from tests.sife.conftest import UNIVERSE  # noqa: E402
from pyfe4ai import backend as native_backend
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESecurityWarning, FEValidationError
from pyfe4ai.core.formats.pairing import CPABAdaptiveCiphertext, CPABAdaptiveFunctionalKey, CPABAdaptiveParameters
from pyfe4ai.core.stability import tier
from pyfe4ai.policy import And, Leaf, Or, Threshold, compile_formula, parse
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2
from pyfe4ai.schemes.common.ac_binding import pp_digest
from pyfe4ai.schemes.common.ac_codec import read_elements
from pyfe4ai.schemes.sife import cp_ab_pairing_adaptive as adaptive
from pyfe4ai.schemes.sife.cp_ab_pairing_adaptive import (
    FUNCTION_ENCODING,
    SIFECPABPairingAdaptive,
    SIFECPABPairingAdaptiveKeyGenerator,
)

PP_DOMAIN = b"pyfe4ai/sife/cp-ab-adaptive/pp-binding/v1|"
ETA = 4
X, Y = [3, -1, 0, 7], [1, 2, -4, 5]

pytestmark = pytest.mark.usefixtures("own_parameter_cache")

SATISFIED = [
    ("org:A", ["org:A"]),
    ("and(org:A, role:auditor)", ["org:A", "role:auditor"]),
    ("or(org:A, role:auditor)", ["role:auditor"]),
    ("2of(org:A, org:B, role:auditor)", ["org:B", "role:auditor"]),
    ("and(org:A, 2of(org:B, org:C, role:auditor))", ["org:A", "org:C", "role:auditor"]),
    ("or(and(org:A, org:B), and(org:A, org:C))", ["org:A", "org:C"]),          # a repeated attribute takes copies
    ("2of(org:A, or(org:A, org:B))", ["org:A"]),
]
UNSATISFIED = [
    ("and(org:A, role:auditor)", ["org:A"]),
    ("2of(org:A, org:B, role:auditor)", ["org:C", "role:auditor"]),
    ("org:B", ["org:A", "org:C", "role:auditor"]),
]


@pytest.fixture
def make():
    """``make(**overrides)``: a key generator after ``setup()`` and a crypto object on its public parameters."""
    def build(**overrides):
        config = {"eta": ETA, "bound_x": 10, "bound_y": 10, "universe": UNIVERSE, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = SIFECPABPairingAdaptiveKeyGenerator(config)
        kg.setup()
        return kg, SIFECPABPairingAdaptive({"keys": {"pp": kg.get_public_parameters()}})
    return build


@pytest.fixture
def fixed(make):
    kg, crypto = make()
    ct = crypto.encrypt(X, policy="and(org:A, role:auditor)")
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": ["org:A", "role:auditor"]})
    return kg, crypto, ct, dk, sum(a * b for a, b in zip(X, Y))


def rebound(pp):
    """*pp* with its ``pp_binding`` recomputed: consistent, but not honest."""
    return dict(pp, pp_binding=pp_digest(pp, PP_DOMAIN))


# ---------------------------------------------------------------------------
# registry and configuration


def test_registered_as_experimental():
    entry = pyfe4ai.get_scheme("sife/cp_ab_pairing_adaptive")
    assert entry.status.status == "experimental" and tier("sife/cp_ab_pairing_adaptive") == "experimental"
    assert entry.has("access_control") and not entry.has("distributed_keygen")
    kg, crypto = pyfe4ai.create("sife/cp_ab_pairing_adaptive", universe=UNIVERSE, pairing_group_param=GROUP)
    assert (type(kg), crypto) == (SIFECPABPairingAdaptiveKeyGenerator, SIFECPABPairingAdaptive)


def test_standard_profile_builds_with_the_bls12_381_warning():
    if GROUP != "BLS12-381":
        pytest.skip("the standard profile uses BLS12-381")
    with pytest.warns(FESecurityWarning, match="BLS12-381"):
        kg = SIFECPABPairingAdaptiveKeyGenerator({"universe": UNIVERSE, "eta": 2, "security_profile": "standard"})
    kg.setup()
    assert kg.get_public_parameters()["pairing_group_param"] == "BLS12-381"


def test_config_needs_a_universe():
    with pytest.raises(FEConfigError, match="universe"):
        SIFECPABPairingAdaptiveKeyGenerator({"eta": 2, "pairing_group_param": GROUP})


def test_the_discrete_log_bound_is_2_to_the_36():
    SIFECPABPairingAdaptiveKeyGenerator({"universe": UNIVERSE, "eta": 1, "bound_x": 2 ** 18, "bound_y": 2 ** 18,
                                         "pairing_group_param": GROUP})
    with pytest.raises(FEValidationError, match="2\\*\\*36"):
        SIFECPABPairingAdaptiveKeyGenerator({"universe": UNIVERSE, "eta": 2, "bound_x": 2 ** 18, "bound_y": 2 ** 18,
                                             "pairing_group_param": GROUP})


@pytest.mark.parametrize("name", ["eta", "bound_x", "bound_y", "max_copies", "max_columns", "max_rows"])
@pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
def test_limits_must_be_positive_ints(name, value):
    with pytest.raises(FEValidationError, match=name):
        SIFECPABPairingAdaptiveKeyGenerator({"universe": UNIVERSE, name: value, "pairing_group_param": GROUP})


# ---------------------------------------------------------------------------
# correctness


@pytest.mark.parametrize("policy,held", SATISFIED)
def test_decrypts(policy, held, make):
    kg, crypto = make()
    ct = crypto.encrypt(X, policy=policy)
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": held})
    assert crypto.decrypt(ct, dk) == sum(a * b for a, b in zip(X, Y))


@pytest.mark.parametrize("policy,held", UNSATISFIED)
def test_attributes_that_fail_the_policy_get_no_result(policy, held, make):
    kg, crypto = make()
    ct = crypto.encrypt(X, policy=policy)
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": held})
    with pytest.raises(FEKeyError, match="do not satisfy"):
        crypto.decrypt(ct, dk)


def test_formula_objects_are_accepted_as_policies(make):
    kg, crypto = make()
    policy = And(Leaf("org:A"), Or(Leaf("org:B"), Threshold(2, Leaf("org:C"), Leaf("role:auditor"), Leaf("org:B"))))
    ct = crypto.encrypt([1, 2, 3, 4], policy=policy)
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1, 1, 1], "attributes": ["org:A", "org:B"]})
    assert crypto.decrypt(ct, dk) == 10


@pytest.mark.parametrize("x,y", [([0] * ETA, Y), (X, [0] * ETA), ([0] * ETA, [0] * ETA)])
def test_zero_vectors(x, y, make):
    kg, crypto = make()
    ct = crypto.encrypt(x, policy="org:A")
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": y, "attributes": ["org:A"]})
    assert crypto.decrypt(ct, dk) == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_inner_products(sign, make):
    kg, crypto = make()
    ct = crypto.encrypt([10] * ETA, policy="org:A")
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [sign * 10] * ETA, "attributes": ["org:A"]})
    assert crypto.decrypt(ct, dk) == sign * ETA * 100


def test_random_formulas(make):
    rng = random.Random(11)
    labels = ["a:{}".format(i) for i in range(5)]
    kg, crypto = make(universe=labels, max_rows=10, max_columns=12, eta=2)

    def formula(depth):
        if depth == 0 or rng.random() < 0.3:
            return Leaf(rng.choice(labels))
        children = [formula(depth - 1) for _ in range(rng.randint(2, 3))]
        kind = rng.randrange(3)
        if kind == 0:
            return And(*children)
        if kind == 1:
            return Or(*children)
        return Threshold(rng.randint(1, len(children)), *children)

    tested = 0
    while tested < 12:
        f = formula(3)
        try:
            ct = crypto.encrypt([2, -3], policy=f)
        except FEValidationError:
            continue        # beyond the copies or the limits of this setup
        held = [label for label in labels if rng.random() < 0.6]
        dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [4, 5], "attributes": held})
        msp = compile_formula(f, int(crypto.order))
        if msp.is_qualified(held):
            assert crypto.decrypt(ct, dk) == -7
        else:
            with pytest.raises(FEKeyError):
                crypto.decrypt(ct, dk)
        tested += 1


@pytest.mark.parametrize("threads", [1, 4])
def test_threads_do_not_change_the_result(threads, make):
    native_backend.set_threads(threads)
    try:
        kg, crypto = make(eta=24)
        x, y = [(-1) ** i * (i % 7) for i in range(24)], [i % 5 for i in range(24)]
        ct = crypto.encrypt(x, policy="and(org:A, role:auditor)")
        dk = kg.get_decryption_keys("s", credentials={"fusion_weight": y, "attributes": ["org:A", "role:auditor"]})
        assert crypto.decrypt(ct, dk) == sum(a * b for a, b in zip(x, y))
    finally:
        native_backend.set_threads(1)


def test_a_reencrypted_ciphertext_and_the_fusion_weight(fixed):
    _, crypto, ct, dk, expected = fixed
    assert crypto.decrypt(ct, dk, Y) == expected
    with pytest.raises(FEValidationError, match="fusion weight"):
        crypto.decrypt(ct, dk, [1, 1, 1, 1])


# ---------------------------------------------------------------------------
# sizes and shapes


def test_shapes_and_sizes(make):
    kg, crypto = make(max_copies=2, max_columns=5)
    pp = kg.get_public_parameters()
    size = len(UNIVERSE) * 2
    assert len(pp["w_a"]) == 1 + ETA * 5 + size * ETA and all(len(entry) == 3 for entry in pp["w_a"])
    ct = crypto.encrypt(X, policy="and(org:A, 2of(org:B, org:C, role:auditor))")
    assert len(ct["c1"]) == 2 and len(ct["c_rows"]) == 4
    assert all(len(row) == ETA and all(len(entry) == 3 for entry in row) for row in ct["c_rows"])
    assert len(ct["c_x"]) == ETA
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": ["org:A", "org:B"]})
    # two labels, two copies each: two elements of G2 per slot, whatever eta
    assert len(dk["k1"]) == 3 and len(dk["k3"]) == 2
    assert sorted(dk["k_attr"]) == ["org:A#1", "org:A#2", "org:B#1", "org:B#2"]
    assert all(len(entry) == 2 for entry in dk["k_attr"].values())
    assert "g2" not in pp and "g1" not in pp      # the generator of G2 stays with the key generator


def test_the_master_key_is_scalars_and_not_published(make):
    kg, _ = make()
    assert set(kg.msk) == {"g2", "b", "w_b"}
    assert len(kg.msk["w_b"]) == adaptive.Layout(ETA, 16, kg.universe.size).count
    text = json.dumps(kg.get_public_parameters())
    assert not any(value in text for pair in kg.msk["w_b"][:5] for value in pair)


def test_records_round_trip_through_json(fixed):
    kg, crypto, ct, dk, expected = fixed
    pp2 = json.loads(json.dumps(kg.get_public_parameters()))
    crypto2 = SIFECPABPairingAdaptive({"keys": {"pp": pp2}})
    assert crypto2.decrypt(json.loads(json.dumps(ct)), json.loads(json.dumps(dk))) == expected
    assert list(ct) == list(CPABAdaptiveCiphertext.FIELDS)
    assert list(dk) == list(CPABAdaptiveFunctionalKey.FIELDS)
    assert list(kg.get_public_parameters()) == list(CPABAdaptiveParameters.FIELDS)


def test_a_power_of_a_ciphertext_is_another_ciphertext_of_the_same_plaintext(fixed):
    """Re-randomisation, as the module docstring says: x is multiplied by s, so the result does not change."""
    kg, crypto, ct, dk, expected = fixed
    group = crypto.group
    t = 12345

    def power(items):
        return [group.serialize(e ** t).decode("utf-8") for e in read_elements(group, items, G1, "ct")]

    other = dict(ct, c1=power(ct["c1"]), c_x=[power(e) for e in ct["c_x"]],
                 c_rows=[[power(e) for e in row] for row in ct["c_rows"]])
    assert other["c_x"] != ct["c_x"]
    assert crypto.decrypt(other, dk) == expected


# ---------------------------------------------------------------------------
# the restrictions of the construction: read-once (copies), universe, columns, rows, policy


def test_a_label_on_more_rows_than_its_copies_is_refused(make):
    _, crypto = make(max_copies=2)
    crypto.encrypt(X, policy="or(and(org:A, org:B), and(org:A, org:C))")
    with pytest.raises(FEValidationError, match="copies|max_copies"):
        crypto.encrypt(X, policy="or(and(org:A, org:B), and(org:A, org:C), and(org:A, role:auditor))")


def test_labels_outside_the_universe_are_refused(make):
    kg, crypto = make()
    with pytest.raises(FEValidationError, match="universe"):
        crypto.encrypt(X, policy="and(org:A, org:Z)")
    with pytest.raises(FEValidationError, match="universe"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": ["org:Z"]})


def test_a_policy_with_more_columns_than_the_setup_is_refused(make):
    _, crypto = make(max_columns=2)
    crypto.encrypt(X, policy="and(org:A, org:B)")
    with pytest.raises(FEValidationError, match="columns"):
        crypto.encrypt(X, policy="and(org:A, org:B, org:C)")


def test_a_policy_with_more_rows_than_the_setup_is_refused(make):
    _, crypto = make(max_rows=2)
    with pytest.raises(FEValidationError):
        crypto.encrypt(X, policy="or(org:A, org:B, org:C)")


@pytest.mark.parametrize("bad", [[11, 0, 0, 0], [0, 0, 0], [0, 0, 0, 0, 0], [0.5, 0, 0, 0]])
def test_plaintexts_out_of_bounds_are_refused(bad, make):
    _, crypto = make()
    with pytest.raises(FEValidationError):
        crypto.encrypt(bad, policy="org:A")


@pytest.mark.parametrize("bad", [[11, 0, 0, 0], [0, 0, 0]])
def test_weights_out_of_bounds_are_refused(bad, make):
    kg, _ = make()
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("s", credentials={"fusion_weight": bad, "attributes": ["org:A"]})


def test_a_changed_policy_is_refused(fixed):
    _, crypto, ct, dk, _ = fixed
    with pytest.raises(FEValidationError, match="policy_digest"):
        crypto.decrypt(dict(ct, policy='["or",["leaf","org:A"],["leaf","role:auditor"]]'), dk)
    # the digest of the new policy makes it consistent, but the rows do not fit
    from pyfe4ai.policy import from_canonical, policy_digest

    text = '["leaf","org:A"]'
    forged = dict(ct, policy=text, policy_digest=policy_digest(from_canonical(text)))
    with pytest.raises(FEValidationError, match="c_rows"):
        crypto.decrypt(forged, dk)


def test_rows_moved_between_policies_do_not_decrypt(make):
    """A key that satisfies a one-row policy does not open the rows of another ciphertext."""
    kg, crypto = make()
    ct_and = crypto.encrypt(X, policy="and(org:A, role:auditor)")
    ct_one = crypto.encrypt(X, policy="role:auditor")
    from pyfe4ai.policy import policy_digest

    forged = dict(ct_and, policy=ct_one["policy"], policy_digest=policy_digest(parse("role:auditor")),
                  c_rows=[ct_and["c_rows"][1]])
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": ["role:auditor"]})
    with pytest.raises(ValueError):
        crypto.decrypt(forged, dk)


# ---------------------------------------------------------------------------
# bindings and malformed input


def test_objects_of_another_setup_are_refused(fixed, make):
    kg, crypto, ct, dk, _ = fixed
    kg2, crypto2 = make()
    with pytest.raises(FEValidationError, match="pp_binding"):
        crypto2.decrypt(ct, dk)
    dk2 = kg2.get_decryption_keys("s", credentials={"fusion_weight": Y, "attributes": ["org:A", "role:auditor"]})
    with pytest.raises(FEValidationError, match="pp_binding"):
        crypto.decrypt(ct, dk2)


def test_public_parameters_are_checked(fixed):
    kg, _, _, _, _ = fixed
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError, match="pp_binding"):
        SIFECPABPairingAdaptive({"keys": {"pp": dict(pp, eta=5)}})
    with pytest.raises(FEValidationError, match="function_encoding"):
        SIFECPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, function_encoding="acgu20-c4-other/v0"))}})
    with pytest.raises(FEValidationError, match="w_a"):
        SIFECPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, w_a=pp["w_a"][:-1]))}})
    with pytest.raises(FEValidationError, match="2\\*\\*36"):
        SIFECPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, bound_x=str(2 ** 34)))}})
    with pytest.raises(FEKeyError):
        SIFECPABPairingAdaptive({"keys": {}})


def test_an_element_of_the_wrong_group_is_refused(fixed):
    kg, crypto, ct, dk, _ = fixed
    bad = copy.deepcopy(ct)
    bad["c_x"][0][0] = dk["k1"][0]
    with pytest.raises(FEValidationError, match="c_x"):
        crypto.decrypt(bad, dk)
    badk = copy.deepcopy(dk)
    badk["k3"][0] = ct["c1"][0]
    with pytest.raises(FEValidationError, match="k3"):
        crypto.decrypt(ct, badk)


@pytest.mark.parametrize("field", list(CPABAdaptiveCiphertext.FIELDS))
def test_a_ciphertext_without_a_field_is_refused(field, fixed):
    _, crypto, ct, dk, _ = fixed
    bad = {k: v for k, v in ct.items() if k != field}
    with pytest.raises(FEValidationError):
        crypto.decrypt(bad, dk)


@pytest.mark.parametrize("field", list(CPABAdaptiveFunctionalKey.FIELDS))
def test_a_key_without_a_field_is_refused(field, fixed):
    _, crypto, ct, dk, _ = fixed
    bad = {k: v for k, v in dk.items() if k != field}
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, bad)


def test_a_key_whose_attributes_and_k_attr_disagree_is_refused(fixed):
    _, crypto, ct, dk, _ = fixed
    bad = copy.deepcopy(dk)
    del bad["k_attr"]["role:auditor#1"]
    with pytest.raises(FEValidationError, match="k_attr"):
        crypto.decrypt(ct, bad)


def test_an_identity_base_is_refused(fixed):
    _, crypto, ct, dk, _ = fixed
    group = crypto.group
    identity = group.serialize(read_elements(group, dk["k3"], G2, "k3")[0] ** 0).decode("utf-8")
    with pytest.raises(FEValidationError, match="identity"):
        crypto.decrypt(ct, dict(dk, k3=[identity, identity]))


def test_keys_need_setup_and_credentials():
    kg = SIFECPABPairingAdaptiveKeyGenerator({"universe": UNIVERSE, "eta": 2, "pairing_group_param": GROUP})
    with pytest.raises(FEKeyError, match="setup"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1], "attributes": ["org:A"]})
    kg.setup()
    with pytest.raises(FEKeyError):
        kg.get_decryption_keys("s")
    with pytest.raises(FEValidationError, match="collection"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1], "attributes": "org:A"})
    assert kg.get_private_keys("nid") is None


def test_the_ndarray_helpers_are_not_implemented(fixed):
    _, crypto, _, _, _ = fixed
    for method in (crypto.encrypt_lst_ndarray, crypto.compute_lst_ndarray_ct, crypto.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError):
            method([])


def test_the_function_encoding_marker_is_published(fixed):
    kg, _, _, _, _ = fixed
    assert kg.get_public_parameters()["function_encoding"] == FUNCTION_ENCODING == "acgu20-c4-y/v1"


# ---------------------------------------------------------------------------
# known answers (tests/sife/kat/acgu20_kat.py)


def _kat():
    from tests.sife.kat import acgu20_kat

    if not acgu20_kat.ADAPTIVE.exists():
        pytest.skip("no fixture in this tree")
    return acgu20_kat, json.loads(acgu20_kat.ADAPTIVE.read_text("utf-8"))


def test_known_answers():
    kat, data = _kat()
    assert data["format"] == kat.FORMAT and data["scheme"] == "sife/cp_ab_pairing_adaptive"
    if not pyfe4ai.primitives.pairing.pairing_backend.pairing_available(data["group"]):
        pytest.skip("the fixture is on {}".format(data["group"]))
    for case in data["cases"]:
        crypto = SIFECPABPairingAdaptive({"keys": {"pp": case["pp"]}})
        for dk, expected in zip(case["dks"], case["results"]):
            if expected == kat.REFUSED:
                with pytest.raises(FEKeyError):
                    crypto.decrypt(case["ct"], dk)
            else:
                assert crypto.decrypt(case["ct"], dk) == expected


def test_known_answers_are_reproduced_from_their_seeds():
    kat, data = _kat()
    if GROUP != data["group"]:
        pytest.skip("the fixture is on {}".format(data["group"]))
    assert kat.adaptive_fixture() == data
