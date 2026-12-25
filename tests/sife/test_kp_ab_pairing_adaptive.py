"""Tests of ``sife/kp_ab_pairing_adaptive`` (NPP22 Sec. 4 Fig. 1 with the boxed components, Thm. 7)."""

import copy
import json
import random

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available  # noqa: E402

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FESecurityWarning, FEValidationError  # noqa: E402
from pyfe4ai.core.formats.pairing import (  # noqa: E402
    KPABAdaptiveCiphertext,
    KPABAdaptiveFunctionalKey,
    KPABAdaptiveParameters,
)
from pyfe4ai.core.stability import tier  # noqa: E402
from pyfe4ai.policy import And, Leaf, Or, Threshold, compile_formula  # noqa: E402
from pyfe4ai.schemes.common.ac_binding import pp_digest  # noqa: E402
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import (  # noqa: E402
    CONSTRUCTION,
    SIFEKPABPairingAdaptive,
    SIFEKPABPairingAdaptiveKeyGenerator,
)

PP_DOMAIN = b"pyfe4ai/sife/kp-ab-adaptive/pp-binding/v1|"
ETA = 4
X, Y = [3, -1, 0, 7], [1, 2, -4, 5]

SATISFIED = [
    ("org:A", ["org:A"]),
    ("and(org:A, role:auditor)", ["org:A", "role:auditor", "region:EU"]),
    ("or(org:A, role:auditor)", ["role:auditor"]),
    ("2of(org:A, org:B, role:auditor)", ["org:B", "role:auditor"]),
    ("or(and(org:A, org:B), and(org:A, org:C))", ["org:A", "org:C"]),        # a label on two rows of the policy
    ("2of(org:A, or(org:A, org:B), org:C)", ["org:A"]),                       # one label meets two children
]
UNSATISFIED = [
    ("and(org:A, role:auditor)", ["org:A"]),
    ("2of(org:A, org:B, role:auditor)", ["org:C", "role:auditor"]),
    ("org:B", []),
]


@pytest.fixture(autouse=True)
def own_parameter_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture
def make():
    def build(**overrides):
        config = {"eta": ETA, "bound_x": 10, "bound_y": 10, "max_copies": 2, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = SIFEKPABPairingAdaptiveKeyGenerator(config)
        kg.setup()
        return kg, SIFEKPABPairingAdaptive({"keys": {"pp": kg.get_public_parameters()}})
    return build


@pytest.fixture
def fixed(make):
    kg, crypto = make()
    ct = crypto.encrypt(X, attributes=["org:A", "role:auditor"])
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "and(org:A, role:auditor)"})
    return kg, crypto, ct, dk, sum(a * b for a, b in zip(X, Y))


def rebound(pp):
    return dict(pp, pp_binding=pp_digest(pp, PP_DOMAIN))


# ---------------------------------------------------------------------------
# registry and configuration


def test_registered_as_experimental():
    entry = pyfe4ai.get_scheme("sife/kp_ab_pairing_adaptive")
    assert entry.status.status == "experimental" and tier("sife/kp_ab_pairing_adaptive") == "experimental"
    assert entry.status.fidelity == "faithful" and "Thm. 7" in entry.status.note
    assert entry.has("access_control") and entry.has("distributed_keygen")  # 2 tau + 1 of s key servers
    # the selective sibling stays as it is
    assert pyfe4ai.get_scheme("sife/kp_ab_pairing").status.status == "reviewed"


def test_standard_profile_builds_with_the_bls12_381_warning():
    if GROUP != "BLS12-381":
        pytest.skip("the standard profile uses BLS12-381")
    with pytest.warns(FESecurityWarning, match="BLS12-381"):
        kg = SIFEKPABPairingAdaptiveKeyGenerator({"eta": 2, "security_profile": "standard"})
    kg.setup()


@pytest.mark.parametrize("name", ["eta", "bound_x", "bound_y", "max_rows", "max_attributes", "max_copies"])
@pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
def test_limits_must_be_positive_ints(name, value):
    with pytest.raises(FEValidationError, match=name):
        SIFEKPABPairingAdaptiveKeyGenerator({name: value, "pairing_group_param": GROUP})


def test_the_discrete_log_bound():
    with pytest.raises(FEValidationError, match="2\\*\\*48"):
        SIFEKPABPairingAdaptiveKeyGenerator({"eta": 2, "bound_x": 2 ** 24, "bound_y": 2 ** 24,
                                             "pairing_group_param": GROUP})


# ---------------------------------------------------------------------------
# correctness


@pytest.mark.parametrize("policy,attributes", SATISFIED)
def test_decrypts(policy, attributes, make):
    kg, crypto = make()
    ct = crypto.encrypt(X, attributes=attributes)
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": policy})
    assert crypto.decrypt(ct, dk) == sum(a * b for a, b in zip(X, Y))


@pytest.mark.parametrize("policy,attributes", UNSATISFIED)
def test_attributes_that_fail_the_policy_are_refused(policy, attributes, make):
    kg, crypto = make()
    ct = crypto.encrypt(X, attributes=attributes)
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": policy})
    with pytest.raises(FEKeyError, match="do not satisfy"):
        crypto.decrypt(ct, dk)


@pytest.mark.parametrize("x,y", [([0] * ETA, Y), (X, [0] * ETA)])
def test_zero_vectors(x, y, make):
    kg, crypto = make()
    ct = crypto.encrypt(x, attributes=["org:A"])
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": y, "policy": "org:A"})
    assert crypto.decrypt(ct, dk) == 0


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_inner_products(sign, make):
    kg, crypto = make()
    ct = crypto.encrypt([10] * ETA, attributes=["org:A"])
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [sign * 10] * ETA, "policy": "org:A"})
    assert crypto.decrypt(ct, dk) == sign * ETA * 100


def test_random_formulas(make):
    rng = random.Random(5)
    labels = ["a:{}".format(i) for i in range(5)]
    kg, crypto = make(eta=2, max_rows=10)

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
            dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [4, 5], "policy": f})
        except FEValidationError:
            continue
        held = [label for label in labels if rng.random() < 0.6]
        ct = crypto.encrypt([2, -3], attributes=held)
        if compile_formula(f, int(crypto.order)).is_qualified(held):
            assert crypto.decrypt(ct, dk) == -7
        else:
            with pytest.raises(FEKeyError):
                crypto.decrypt(ct, dk)
        tested += 1


def test_the_fusion_weight(fixed):
    _, crypto, ct, dk, expected = fixed
    assert crypto.decrypt(ct, dk, Y) == expected
    with pytest.raises(FEValidationError, match="fusion weight"):
        crypto.decrypt(ct, dk, [1, 1, 1, 1])


# ---------------------------------------------------------------------------
# sizes: the boxed components


def test_the_dimensions_of_the_boxed_components(make):
    kg, crypto = make(max_copies=1)
    pp = kg.get_public_parameters()
    assert len(pp["h_mask"]) == len(pp["h3"]) == ETA + 3
    assert len(pp["f"]) == 3 and all(len(row) == ETA + 7 for row in pp["f"])
    ct = crypto.encrypt(X, attributes=["org:A", "org:B", "role:auditor"])
    assert len(ct["c_attr"]) == 3 and all(len(row) == ETA + 7 for row in ct["c_attr"])
    assert len(ct["t"]) == ETA and len(ct["c_ipfe"]) == ETA + 3
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "or(and(org:A, org:B), org:C)"})
    assert len(dk["k_rows"]) == 3 and all(len(row) == ETA + 7 for row in dk["k_rows"])
    assert len(dk["k_ipfe"]) == ETA + 3
    assert pp["construction"] == CONSTRUCTION == "npp22-fig1-boxed-copies/v1"


def test_a_repeated_label_needs_copies(make):
    """A label on two rows takes two copies, which the default
    (max_copies = 1) does not have: the policy is refused at key generation and at decryption."""
    kg, crypto = make(max_copies=1)
    with pytest.raises(FEValidationError, match="copies"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "or(and(org:A, org:B), and(org:C, org:B))"})
    kg2, crypto2 = make(max_copies=2)
    dk = kg2.get_decryption_keys("s", credentials={"fusion_weight": Y,
                                                   "policy": "or(and(org:A, org:B), and(org:C, org:B))"})
    ct = crypto2.encrypt(X, attributes=["org:B", "org:C"])
    assert len(ct["c_attr"]) == 4               # two labels, two copies each
    assert crypto2.decrypt(ct, dk) == sum(a * b for a, b in zip(X, Y))
    # the key of a two-copy setup is refused under one copy only if its policy needs two: here the setups differ anyway
    with pytest.raises(FEValidationError, match="pp_binding"):
        crypto.decrypt(ct, dk)


def test_max_copies_is_at_most_max_rows(fixed):
    """No policy uses more copies than it has rows; a larger max_copies would multiply every ciphertext."""
    with pytest.raises(FEValidationError, match="max_copies"):
        SIFEKPABPairingAdaptiveKeyGenerator({"max_rows": 3, "max_copies": 4, "pairing_group_param": GROUP})
    pp = fixed[0].get_public_parameters()
    with pytest.raises(FEValidationError, match="max_copies"):
        SIFEKPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, max_copies=2 ** 32))}})


def test_copies_are_distinct_attributes():
    from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import copy_to_zq

    q = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
    values = {copy_to_zq(label, c, q) for label in ("org:A", "org:B") for c in (1, 2, 3)}
    assert len(values) == 6
    with pytest.raises(FEValidationError):
        copy_to_zq("not a label", 1, q)


def test_the_master_key_keeps_three_rows_of_each_dual_basis(make):
    kg, _ = make()
    assert len(kg.msk["f_star"]) == 3 and all(len(row) == ETA + 7 for row in kg.msk["f_star"])
    assert len(kg.msk["h_star"]) == 3 and all(len(row) == ETA + 3 for row in kg.msk["h_star"])
    text = json.dumps(kg.get_public_parameters())
    assert kg.msk["z"] not in text and not any(v in text for v in kg.msk["s"])


def test_records_round_trip_through_json(fixed):
    kg, crypto, ct, dk, expected = fixed
    pp = json.loads(json.dumps(kg.get_public_parameters()))
    assert SIFEKPABPairingAdaptive({"keys": {"pp": pp}}).decrypt(json.loads(json.dumps(ct)),
                                                                 json.loads(json.dumps(dk))) == expected
    assert list(ct) == list(KPABAdaptiveCiphertext.FIELDS)
    assert list(dk) == list(KPABAdaptiveFunctionalKey.FIELDS)
    assert list(kg.get_public_parameters()) == list(KPABAdaptiveParameters.FIELDS)


# ---------------------------------------------------------------------------
# the restrictions: attribute and row limits, policy and binding checks


def test_limits_of_policies_and_attribute_sets(make):
    kg, crypto = make(max_rows=2, max_attributes=2)
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "or(org:A, org:B, org:C)"})
    with pytest.raises(FEValidationError, match="max_attributes"):
        crypto.encrypt(X, attributes=["org:A", "org:B", "org:C"])
    with pytest.raises(FEValidationError):
        crypto.encrypt(X, attributes="org:A")


def test_a_changed_policy_or_attribute_list_is_refused(fixed):
    kg, crypto, ct, dk, _ = fixed
    with pytest.raises(FEValidationError, match="policy_digest"):
        crypto.decrypt(ct, dict(dk, policy='["leaf","org:A"]'))
    with pytest.raises(FEValidationError, match="c_attr"):
        crypto.decrypt(dict(ct, attributes=["org:A"]), dk)
    with pytest.raises(FEValidationError, match="c_attr"):
        crypto.decrypt(dict(ct, c_attr=ct["c_attr"][:-1]), dk)
    with pytest.raises(FEValidationError, match="sorted"):
        crypto.decrypt(dict(ct, attributes=["role:auditor", "org:A"]), dk)


def test_vectors_of_the_selective_dimension_are_refused(fixed):
    """A key or ciphertext of sife/kp_ab_pairing has vectors of 8 and 4 elements: refused before any pairing."""
    kg, crypto, ct, dk, _ = fixed
    short = copy.deepcopy(dk)
    short["k_rows"] = [row[:8] for row in short["k_rows"]]
    with pytest.raises(FEValidationError, match="k_rows"):
        crypto.decrypt(ct, short)
    with pytest.raises(FEValidationError, match="c_ipfe"):
        crypto.decrypt(dict(ct, c_ipfe=ct["c_ipfe"][:4]), dk)


def test_objects_of_another_setup_are_refused(fixed, make):
    kg, crypto, ct, dk, _ = fixed
    kg2, crypto2 = make()
    with pytest.raises(FEValidationError, match="pp_binding"):
        crypto2.decrypt(ct, dk)


def test_public_parameters_are_checked(fixed):
    kg = fixed[0]
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError, match="pp_binding"):
        SIFEKPABPairingAdaptive({"keys": {"pp": dict(pp, eta=5)}})
    with pytest.raises(FEValidationError, match="construction"):
        SIFEKPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, construction="npp22-fig1/v1"))}})
    with pytest.raises(FEValidationError, match="h3"):
        SIFEKPABPairingAdaptive({"keys": {"pp": rebound(dict(pp, h3=pp["h3"][:-1]))}})
    bad = copy.deepcopy(pp)
    bad["f"][1] = bad["f"][1][:-1]
    with pytest.raises(FEValidationError, match="f"):
        SIFEKPABPairingAdaptive({"keys": {"pp": rebound(bad)}})
    with pytest.raises(FEKeyError):
        SIFEKPABPairingAdaptive({"keys": {}})


@pytest.mark.parametrize("field", list(KPABAdaptiveCiphertext.FIELDS))
def test_a_ciphertext_without_a_field_is_refused(field, fixed):
    _, crypto, ct, dk, _ = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt({k: v for k, v in ct.items() if k != field}, dk)


@pytest.mark.parametrize("field", list(KPABAdaptiveFunctionalKey.FIELDS))
def test_a_key_without_a_field_is_refused(field, fixed):
    _, crypto, ct, dk, _ = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, {k: v for k, v in dk.items() if k != field})


def test_an_element_of_the_wrong_group_is_refused(fixed):
    _, crypto, ct, dk, _ = fixed
    bad = copy.deepcopy(ct)
    bad["c_attr"][0][0] = dk["k_ipfe"][0]
    with pytest.raises(FEValidationError, match="c_attr"):
        crypto.decrypt(bad, dk)


def test_keys_need_setup_and_credentials():
    kg = SIFEKPABPairingAdaptiveKeyGenerator({"eta": 2, "pairing_group_param": GROUP})
    with pytest.raises(FEKeyError, match="setup"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1], "policy": "org:A"})
    kg.setup()
    with pytest.raises(FEKeyError):
        kg.get_decryption_keys("s")
    with pytest.raises(FEValidationError, match="policy"):
        kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1]})
    assert kg.get_private_keys("nid") is None


def test_ciphertexts_are_malleable_as_documented(fixed):
    """Multiplying t_0 by g1 adds y_0 to the result (module docstring): the scheme is CPA only."""
    kg, crypto, ct, dk, expected = fixed
    from pyfe4ai.primitives.pairing.pairing_backend import G1
    from pyfe4ai.schemes.common.ac_codec import read_elements

    group = crypto.group
    t0 = read_elements(group, [ct["t"][0]], G1, "t")[0] * read_elements(group, [kg.get_public_parameters()["g1"]],
                                                                         G1, "g1")[0]
    tampered = dict(ct, t=[group.serialize(t0).decode("utf-8")] + ct["t"][1:])
    assert crypto.decrypt(tampered, dk) == expected + Y[0]


# ---------------------------------------------------------------------------
# known answers (tests/sife/kat/acgu20_kat.py)


def _kat():
    from tests.sife.kat import acgu20_kat

    if not acgu20_kat.KP.exists():
        pytest.skip("no fixture in this tree")
    return acgu20_kat, json.loads(acgu20_kat.KP.read_text("utf-8"))


def test_known_answers():
    kat, data = _kat()
    assert data["format"] == kat.FORMAT and data["scheme"] == "sife/kp_ab_pairing_adaptive"
    if not pyfe4ai.primitives.pairing.pairing_backend.pairing_available(data["group"]):
        pytest.skip("the fixture is on {}".format(data["group"]))
    for case in data["cases"]:
        crypto = SIFEKPABPairingAdaptive({"keys": {"pp": case["pp"]}})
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
    assert kat.kp_fixture() == data
