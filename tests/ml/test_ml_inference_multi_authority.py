"""Multi-authority inference of the ML adapter with ``sife/ma_ab_pairing``: :class:`pyfe4ai.ml.MultiAuthorityInference`.

The parties are apart: each authority keeps the secret of its attribute in its own scheme object and issues key parts
(``issue_key_part``), the data owner encrypts with public material only (``encrypt_features``), and the model owner
combines the key parts it holds (``compute_linear``), which open only a ciphertext whose policy their attributes
satisfy. The adapter objects hold no secret. The scheme runs on BLS12-381 only, which the Rust extension provides.
"""

import copy
import json
import pickle
import warnings
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, pairing_available

if not pairing_available(DEFAULT_PAIRING_GROUP):
    pytest.skip("no backend for pairing group {}".format(DEFAULT_PAIRING_GROUP), allow_module_level=True)

import pyfe4ai  # noqa: E402
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError  # noqa: E402
from pyfe4ai.ml import EncryptedFeatures, FESchemeWrapper, MultiAuthorityInference  # noqa: E402
from pyfe4ai.ml import inference  # noqa: E402
from pyfe4ai.ml.quantization import QuantizationConfig  # noqa: E402
from pyfe4ai.schemes.sife.ma_ab_pairing import SIFEMAABPairingAuthority, collect_keys  # noqa: E402

pytestmark = [pytest.mark.native]

LABELS = ("org:hospital", "org:lab", "purpose:diagnosis")
POLICY = "and(purpose:diagnosis, or(org:hospital, org:lab))"
X, W = np.array([3.5, 1.2, 0.8]), np.array([0.5, -1.0, 2.0])


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def global_parameters(**options) -> dict:
    config = dict({"eta": 3, "bound_x": 100, "bound_y": 100, "max_columns": 3}, **options)
    kg, _ = pyfe4ai.create("sife/ma_ab_pairing", **config)
    kg.setup()
    return kg.get_public_parameters()


@pytest.fixture
def world():
    """The global parameters, one authority per label (all in this process: a test may), and their public keys."""
    pp = global_parameters()
    authorities = {label: SIFEMAABPairingAuthority(pp, label) for label in LABELS}
    return pp, authorities, [authority.public_key() for authority in authorities.values()]


def parts_for(pp, authorities, labels, weights=W, gid="model-owner-7", precision=1):
    issuing = MultiAuthorityInference(pp, precision=precision)
    return [issuing.issue_key_part(authorities[label], weights, gid=gid) for label in labels]


# ---------------------------------------------------------------------------
# the path


@pytest.mark.parametrize("policy, holders", [
    (POLICY, ("purpose:diagnosis", "org:lab")),
    (POLICY, ("purpose:diagnosis", "org:hospital")),
    (POLICY, LABELS),                                      # a part the policy does not need is not used
    ("2of(org:hospital, org:lab, purpose:diagnosis)", ("org:hospital", "purpose:diagnosis")),
    ("org:lab", ("org:lab",)),
])
def test_key_parts_whose_attributes_satisfy_the_policy_give_the_score(world, policy, holders):
    pp, authorities, public_keys = world
    data_owner = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    enc = data_owner.encrypt_features(X, policy=policy)
    assert isinstance(enc, EncryptedFeatures) and (enc.dim, enc.precision, enc.mode) == (3, 1, "decimal")
    model_owner = MultiAuthorityInference(pp, precision=1)
    score = model_owner.compute_linear(enc, W, key_parts=parts_for(pp, authorities, holders))
    assert score == pytest.approx(float(np.dot(X, W)), abs=1e-9)        # 2.15


@pytest.mark.parametrize("precision, mode", [(0, "decimal"), (2, "decimal"), (3, "binary")])
def test_random_vectors_against_the_plaintext(world, precision, mode):
    pp, authorities, public_keys = world
    rng = np.random.default_rng(precision)
    scale = QuantizationConfig(precision=precision, mode=mode).scale_factor
    data_owner = MultiAuthorityInference(pp, authority_keys=public_keys, precision=precision, qmode=mode)
    issuing = MultiAuthorityInference(pp, precision=precision, qmode=mode)
    model_owner = MultiAuthorityInference(pp, precision=precision, qmode=mode)
    for _ in range(3):
        x = rng.uniform(-99, 99, 3) / scale
        w = rng.uniform(-99, 99, 3) / scale
        if not np.any(np.round(w * scale)):
            continue
        enc = data_owner.encrypt_features(x, policy=POLICY)
        parts = [issuing.issue_key_part(authorities[label], w, gid="bob")
                 for label in ("purpose:diagnosis", "org:hospital")]
        q = QuantizationConfig(precision=precision, mode=mode)
        want = float(np.dot(q.quantize_array(x), q.quantize_array(w))) / scale ** 2
        assert model_owner.compute_linear(enc, w, key_parts=parts) == pytest.approx(want, abs=1e-12)


def test_the_scheme_is_the_one_the_module_serves():
    assert inference.MULTI_AUTHORITY_SIFE == {("sife", "ma_ab_pairing")}
    assert inference.MULTI_AUTHORITY_SIFE.isdisjoint(inference.POLICY_SIFE | inference.ATTRIBUTE_SIFE
                                                     | inference.IDENTITY_SIFE)
    assert pyfe4ai.get_scheme("sife/ma_ab_pairing").has("access_control")
    assert "MultiAuthorityInference" in pyfe4ai.ml.__all__


# ---------------------------------------------------------------------------
# what a key part is bound to: the gid, the attribute and the weights


def test_a_key_part_names_the_gid_the_attribute_and_the_quantized_weights(world):
    pp, authorities, public_keys = world
    part = parts_for(pp, authorities, ("org:lab",), gid="alice")[0]
    assert (part["gid"], part["attribute"], part["y"]) == ("alice", "org:lab", ["5", "-10", "20"])
    assert part == parts_for(pp, authorities, ("org:lab",), gid="alice")[0]        # deterministic
    assert part["k"] != parts_for(pp, authorities, ("org:lab",), gid="bob")[0]["k"]


def test_key_parts_of_two_gids_do_not_combine(world):
    """A part for another requester's gid: whoever holds parts of two gids holds two identities, which never combine.
    Would fail if the parts were issued for one fixed gid whatever the gid= given."""
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    model_owner = MultiAuthorityInference(pp, precision=1)
    mixed = parts_for(pp, authorities, ("purpose:diagnosis",), gid="alice") + parts_for(
        pp, authorities, ("org:lab",), gid="bob")
    with pytest.raises(FEKeyError, match="gid"):
        model_owner.compute_linear(enc, W, key_parts=mixed)
    for gid in ("alice", "bob"):                          # each alone holds one attribute: not enough
        with pytest.raises(FEKeyError, match="do not satisfy"):
            model_owner.compute_linear(enc, W, key_parts=[p for p in mixed if p["gid"] == gid])


def test_key_parts_open_only_with_the_weights_they_were_issued_for(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    model_owner = MultiAuthorityInference(pp, precision=1)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    with pytest.raises(FEValidationError, match="fusion weight"):
        model_owner.compute_linear(enc, np.array([0.5, -1.0, 2.1]), key_parts=parts)
    other = parts_for(pp, authorities, ("org:lab",), weights=np.array([0.5, -1.0, 2.1]))
    with pytest.raises(FEKeyError, match="differ in their y"):
        model_owner.compute_linear(enc, W, key_parts=parts[:1] + other)


def test_a_key_part_is_of_its_authority_s_attribute(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(
        X, policy="org:hospital")
    model_owner = MultiAuthorityInference(pp, precision=1)
    with pytest.raises(FEKeyError, match="do not satisfy"):
        model_owner.compute_linear(enc, W, key_parts=parts_for(pp, authorities, ("org:lab", "purpose:diagnosis")))
    assert model_owner.compute_linear(enc, W, key_parts=parts_for(pp, authorities, ("org:hospital",))) == \
        pytest.approx(2.15, abs=1e-9)


def test_two_key_parts_of_one_attribute_are_refused(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    with pytest.raises(FEKeyError, match="two keys of the attribute"):
        MultiAuthorityInference(pp, precision=1).compute_linear(enc, W, key_parts=parts + parts[:1])


def test_the_key_parts_are_a_list_a_tuple_or_their_collected_key(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    model_owner = MultiAuthorityInference(pp, precision=1)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    for given in (parts, tuple(parts), collect_keys(parts)):
        assert model_owner.compute_linear(enc, W, key_parts=given) == pytest.approx(2.15, abs=1e-9)
    for given in ((part for part in parts), {"x"}, "parts", iter(parts)):
        with pytest.raises(ValueError, match=r"MultiAuthorityInference\.compute_linear\(\) takes the key parts as a "
                                             r"list or a tuple"):
            model_owner.compute_linear(enc, W, key_parts=given)


def test_a_key_part_carries_the_quantized_weights_the_authority_vets(world):
    """docs/api/ml.rst: the authority vets part["y"], not the floats it was sent; rounding (ties to even) can make a
    unit vector of weights that are not one."""
    pp, authorities, public_keys = world
    issuing = MultiAuthorityInference(pp, precision=0)
    part = issuing.issue_key_part(authorities["org:lab"], np.array([0.4, 0.45, 0.6]), gid="erin")
    assert part["y"] == ["0", "0", "1"]
    part = issuing.issue_key_part(authorities["org:lab"], np.array([0.5, 1.5, 2.5]), gid="erin")
    assert part["y"] == ["0", "2", "2"]


def test_a_key_part_changed_to_claim_other_weights_or_another_gid_does_not_decrypt(world):
    """The fields of a key part are bound by the hash H3: rewriting them in every part gives no value."""
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    model_owner = MultiAuthorityInference(pp, precision=1)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    claimed = np.array([0.5, -1.0, 2.1])
    for change, weights in (({"y": ["5", "-10", "21"]}, claimed), ({"gid": "model-owner-8"}, W)):
        with pytest.raises(ValueError, match="discrete log"):
            model_owner.compute_linear(enc, weights, key_parts=[dict(part, **change) for part in parts])


# ---------------------------------------------------------------------------
# refusals


def test_a_missing_authority_part_is_refused(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    model_owner = MultiAuthorityInference(pp, precision=1)
    for holders in (("org:hospital", "org:lab"), ("purpose:diagnosis",)):
        with pytest.raises(FEKeyError, match="do not satisfy"):
            model_owner.compute_linear(enc, W, key_parts=parts_for(pp, authorities, holders))
    with pytest.raises(FEValidationError, match="empty"):
        model_owner.compute_linear(enc, W, key_parts=[])


def test_a_policy_naming_an_authority_without_a_public_key_is_refused(world):
    pp, authorities, public_keys = world
    for keys in (public_keys[:1], ()):
        data_owner = MultiAuthorityInference(pp, authority_keys=keys, precision=1)
        with pytest.raises(FEValidationError, match="no authority public key for the attribute"):
            data_owner.encrypt_features(X, policy=POLICY)
    with pytest.raises(FEValidationError, match="names an attribute twice"):
        MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(
            X, policy="or(and(org:lab, purpose:diagnosis), and(org:lab, org:hospital))")


def test_missing_arguments_are_refused_naming_the_method(world):
    pp, authorities, public_keys = world
    data_owner = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    with pytest.raises(ValueError, match=r"MultiAuthorityInference\.encrypt_features\(\) needs the policy"):
        data_owner.encrypt_features(X)
    with pytest.raises(ValueError, match=r"MultiAuthorityInference\.issue_key_part\(\) needs the gid"):
        data_owner.issue_key_part(authorities["org:lab"], W)
    enc = data_owner.encrypt_features(X, policy=POLICY)
    with pytest.raises(ValueError, match=r"MultiAuthorityInference\.compute_linear\(\) needs the key parts"):
        data_owner.compute_linear(enc, W)


def test_wrongly_given_arguments_are_refused(world):
    pp, authorities, public_keys = world
    ma = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    enc = ma.encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    kg, _ = pyfe4ai.create("sife/ma_ab_pairing", eta=3, bound_x=100, bound_y=100, max_columns=3)
    for not_an_authority in (kg, public_keys[0], "org:lab", None):
        with pytest.raises(ValueError, match=r"issue_key_part\(\) takes an authority of sife/ma_ab_pairing"):
            ma.issue_key_part(not_an_authority, W, gid="alice")
    with pytest.raises(ValueError, match=r"compute_linear\(\) takes an EncryptedFeatures"):
        ma.compute_linear(enc.to_dict(), W, key_parts=parts)
    # the arguments of the wrapper's gated paths are not taken: the gate is the key parts and the policy
    with pytest.raises(TypeError):
        ma.compute_linear(enc, W, key_parts=parts, attributes=["org:lab"])
    with pytest.raises(TypeError):
        ma.encrypt_features(X, policy=POLICY, nid="c0")
    with pytest.raises(FEValidationError):
        ma.encrypt_features(X, policy=42)
    with pytest.raises(FEValidationError, match="gid"):
        ma.issue_key_part(authorities["org:lab"], W, gid=7)


#: Vectors of three entries that are no real numbers.
NOT_REAL = {
    "python complex": [1.0, 2 + 1j, 0.0],
    "complex dtype": np.array([1.0, 2.0, 0.5]) * (1 + 1j),
    "numpy complex in an object array": np.array([1.0, np.complex128(2j), 0.5], dtype=object),
    "0-d complex array in an object array": np.array([1.0, None, 0.5], dtype=object),
    "dict entry": [1.0, {"a": 1}, 0.0],
    "object entry": [1.0, object(), 0.0],
    "non-numeric string": [1.0, "4242.4242x", 0.0],
    "huge int": [1, 10 ** 400, 0],
}


@pytest.mark.parametrize("name", sorted(NOT_REAL))
def test_values_that_are_no_real_numbers_are_refused(world, name):
    """The one conversion of the inference functions: complex values are refused, never cast to their real part
    with a ComplexWarning, and nothing that is no real number reaches the scheme; FEValidationError naming the
    method and no value."""
    pp, authorities, public_keys = world
    ma = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    enc = ma.encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    bad = NOT_REAL[name]
    if name == "0-d complex array in an object array":
        bad = bad.copy()
        bad[1] = np.array(2j)                              # np.array([...]) would unpack the 0-d array
    calls = {"encrypt_features": lambda: ma.encrypt_features(bad, policy=POLICY),
             "issue_key_part": lambda: ma.issue_key_part(authorities["org:lab"], bad, gid="alice"),
             "compute_linear": lambda: ma.compute_linear(enc, bad, key_parts=parts)}
    for method, call in calls.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(FEValidationError, match=r"MultiAuthorityInference\.{}\(\): the (features|weights) "
                               r"must be real numbers".format(method)) as err:
                call()
        assert "4242" not in str(err.value) and "1000000000" not in str(err.value)
        assert err.value.__cause__ is None and err.value.__suppress_context__


@pytest.mark.parametrize("convert", [
    lambda v: [str(e) for e in v], lambda v: [Decimal(str(e)) for e in v], lambda v: [Fraction(str(e)) for e in v],
    lambda v: np.array(list(v), dtype=object), tuple,
], ids=["numeric strings", "Decimal", "Fraction", "object array", "tuple"])
def test_real_inputs_of_other_types_give_the_same_score(world, convert):
    """What numpy reads as real numbers is accepted as before, as features and as weights, with the same value."""
    pp, authorities, public_keys = world
    ma = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    holders = ("purpose:diagnosis", "org:lab")
    parts = [ma.issue_key_part(authorities[label], convert(W), gid="bob") for label in holders]
    assert parts == [ma.issue_key_part(authorities[label], W, gid="bob") for label in holders]    # deterministic
    enc = ma.encrypt_features(convert(X), policy=POLICY)
    assert ma.compute_linear(enc, convert(W), key_parts=parts) == pytest.approx(float(np.dot(X, W)), abs=1e-9)


def test_bad_values_are_refused(world):
    pp, authorities, public_keys = world
    ma = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    enc = ma.encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    for bad in (np.array([1.0, np.nan, 0.0]), np.array([np.inf, 1.0, 0.0])):
        with pytest.raises(FEValidationError, match="finite"):
            ma.encrypt_features(bad, policy=POLICY)
        with pytest.raises(FEValidationError, match="finite"):
            ma.issue_key_part(authorities["org:lab"], bad, gid="alice")
        with pytest.raises(FEValidationError, match="finite"):
            ma.compute_linear(enc, bad, key_parts=parts)
    with pytest.raises(FEValidationError):
        ma.encrypt_features(np.array([10.1, 0.0, 0.0]), policy=POLICY)               # 101 > bound_x
    with pytest.raises(FEValidationError):
        ma.encrypt_features(np.array([1.0, 2.0]), policy=POLICY)                      # not eta
    with pytest.raises(FEValidationError):
        ma.issue_key_part(authorities["org:lab"], np.array([0.0, 10.1, 0.0]), gid="alice")    # beyond bound_y
    with pytest.raises(FEValidationError, match="all zero"):
        ma.issue_key_part(authorities["org:lab"], np.array([0.01, 0.0, -0.02]), gid="alice")  # rounds to zero


def test_the_parties_must_agree_on_the_quantization(world):
    """Features of precision 1 scored by a model owner of precision 2 (whose parts are of precision 2) would give a
    number ten times too small; it is refused."""
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    w = np.array([0.25, -0.5, 0.75])                     # within bound_y at each of these precisions
    for precision, mode in ((2, "decimal"), (1, "binary")):
        model_owner = MultiAuthorityInference(pp, precision=precision, qmode=mode)
        issuing = MultiAuthorityInference(pp, precision=precision, qmode=mode)
        parts = [issuing.issue_key_part(authorities[label], w, gid="carol")
                 for label in ("purpose:diagnosis", "org:lab")]
        with pytest.raises(FEValidationError, match="must agree on precision and qmode"):
            model_owner.compute_linear(enc, w, key_parts=parts)


def test_a_container_of_another_length_or_a_strange_precision_is_refused(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    model_owner = MultiAuthorityInference(pp, precision=1)
    with pytest.raises(FEValidationError, match="holds 4 features, the global parameters eta = 3"):
        model_owner.compute_linear(EncryptedFeatures(enc.ciphertext, 4, 1, "decimal"), W, key_parts=parts)
    with pytest.raises(FEValidationError, match="must agree") as info:
        model_owner.compute_linear(EncryptedFeatures(enc.ciphertext, 3, "9" * 5000, "decimal"), W, key_parts=parts)
    assert len(str(info.value)) < 400


def test_objects_of_other_global_parameters_are_refused(world):
    pp, authorities, public_keys = world
    other_pp = global_parameters(max_rows=8)
    other = SIFEMAABPairingAuthority(other_pp, "org:lab")
    with pytest.raises(FEValidationError, match="other global parameters"):
        MultiAuthorityInference(pp, precision=1).issue_key_part(other, W, gid="alice")
    with pytest.raises(FEValidationError, match="other public parameters"):
        MultiAuthorityInference(pp, authority_keys=[other.public_key()])
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    with pytest.raises(FEValidationError, match="other public parameters"):
        MultiAuthorityInference(other_pp, precision=1).compute_linear(
            enc, W, key_parts=parts_for(other_pp, {"org:lab": other}, ("org:lab",)))
    with pytest.raises(pyfe4ai.FEKeyError):
        MultiAuthorityInference(None)
    with pytest.raises(FEValidationError, match="pp_binding"):
        MultiAuthorityInference(dict(pp, eta=4))
    with pytest.raises(FEValidationError, match="authorities must be a list"):
        MultiAuthorityInference(pp, authority_keys=public_keys[0])
    with pytest.raises(ValueError, match="mode"):
        MultiAuthorityInference(pp, qmode="ternary")


# ---------------------------------------------------------------------------
# wire forms and copies


def test_the_container_and_the_key_parts_survive_the_wire(world):
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:hospital"))
    enc_wire = json.dumps(enc.to_dict())
    parts_wire = json.dumps(parts)
    pp_wire = json.dumps(pp)
    model_owner = MultiAuthorityInference(json.loads(pp_wire), precision=1)
    received = EncryptedFeatures.from_dict(json.loads(enc_wire))
    assert received == enc
    assert model_owner.compute_linear(received, W, key_parts=json.loads(parts_wire)) == pytest.approx(2.15, abs=1e-9)
    # the key parts may also be kept combined, as one key of the scheme
    assert model_owner.compute_linear(received, W, key_parts=collect_keys(json.loads(parts_wire))) == \
        pytest.approx(2.15, abs=1e-9)


def test_a_tampered_container_is_refused(world):
    """A field of GT elements holding an element of another group is refused by name (it raised KeyError in the
    record reader)."""
    pp, authorities, public_keys = world
    enc = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1).encrypt_features(X, policy=POLICY)
    parts = parts_for(pp, authorities, ("purpose:diagnosis", "org:lab"))
    model_owner = MultiAuthorityInference(pp, precision=1)
    wire = enc.to_dict()
    wire["ciphertext"]["c0"][0] = wire["ciphertext"]["c2"][0]
    with pytest.raises(FEValidationError, match="c0 must be a list of serialised elements of GT"):
        model_owner.compute_linear(EncryptedFeatures.from_dict(wire), W, key_parts=parts)
    wire = copy.deepcopy(enc.to_dict())
    wire["ciphertext"]["policy_digest"] = "0" * 64
    with pytest.raises(FEValidationError, match="policy_digest"):
        model_owner.compute_linear(EncryptedFeatures.from_dict(wire), W, key_parts=parts)


def _secrets(authorities) -> list:
    """The secret scalars of the authorities (read here only, to look for them)."""
    out = []
    for authority in authorities.values():
        out += [authority._alpha, *authority._y]
    return out


def _reachable_secrets(obj, secrets, seen=None) -> list:
    """The authorities and the secret scalars reachable from *obj* through dicts, sequences and object attributes."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, SIFEMAABPairingAuthority):
        return [obj]
    if isinstance(obj, int) and not isinstance(obj, bool):
        return [obj] if obj in secrets else []
    if isinstance(obj, dict):
        children = list(obj.keys()) + list(obj.values())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        children = list(obj)
    elif hasattr(obj, "__dict__"):
        children = list(vars(obj).values())
    else:
        children = []
    return [found for child in children for found in _reachable_secrets(child, secrets, seen)]


def test_no_authority_secret_is_reachable_from_the_adapter_objects(world):
    """Neither an authority nor any of its secret scalars is reachable from an adapter object, a container or the key
    parts, nor in their pickles (as a decimal or as 32 bytes)."""
    pp, authorities, public_keys = world
    secrets = _secrets(authorities)
    ma = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
    parts = [ma.issue_key_part(authority, W, gid="mo") for authority in authorities.values()]
    enc = ma.encrypt_features(X, policy=POLICY)
    assert ma.compute_linear(enc, W, key_parts=parts) == pytest.approx(2.15, abs=1e-9)
    for obj in (ma, enc, parts):
        assert not _reachable_secrets(obj, secrets)
        blob = pickle.dumps(obj)
        assert not any(str(value).encode() in blob or value.to_bytes(32, "big") in blob for value in secrets)


def test_the_object_keeps_only_the_fields_of_each_public_key(world):
    """Extra fields of a public key are dropped, so a careless caller's note does not travel in a pickle of the object;
    one that cannot be copied is refused as not JSON data."""
    pp, authorities, public_keys = world
    secret = str(authorities["org:lab"]._alpha)
    noted = [dict(key, note={"alpha": secret}) for key in public_keys]
    ma = MultiAuthorityInference(pp, authority_keys=noted, precision=1)
    assert secret.encode() not in pickle.dumps(ma)
    assert all(set(key) == {"attribute", "p", "y", "pp_binding"} for key in ma.__getstate__()["authority_keys"])
    assert ma.encrypt_features(X, policy=POLICY).dim == 3
    with pytest.raises(FEValidationError, match="JSON data"):
        MultiAuthorityInference(pp, authority_keys=[dict(public_keys[0], obj=authorities["org:lab"])])


def test_the_adapter_objects_pickle_and_copy(world):
    """An authority refuses pickle; the adapter objects pickle and copy (public material only), and the copies work."""
    pp, authorities, public_keys = world
    data_owner = MultiAuthorityInference(pp, authority_keys=iter(public_keys), precision=1)   # an iterator, read once
    issuing = MultiAuthorityInference(pp, precision=1)
    parts = [issuing.issue_key_part(authorities[label], W, gid="dave") for label in ("purpose:diagnosis", "org:lab")]
    with pytest.raises(TypeError, match="authority"):
        pickle.dumps(authorities["org:lab"])
    twin = pickle.loads(pickle.dumps(data_owner))
    enc = copy.copy(twin).encrypt_features(X, policy=POLICY)
    assert pickle.loads(pickle.dumps(issuing)).compute_linear(enc, W, key_parts=parts) == pytest.approx(2.15, abs=1e-9)
    assert repr(twin) == "MultiAuthorityInference(eta=3, authorities=3, precision=1, qmode='decimal')"


# ---------------------------------------------------------------------------
# the wrapper does not serve the scheme


def _wrapper_calls(wrapper):
    """For each inference function of the wrapper, calls with arguments right, wrong, missing or nonsensical: the
    refusal comes first, so they all give one message."""
    x, rows = np.array([1.0, 2.0, 3.0]), np.array([[1.0, 2.0, 3.0]])
    enc = EncryptedFeatures(ciphertext={}, dim=3, precision=1, mode="decimal")
    return {
        "encrypt_features": [
            lambda: pyfe4ai.ml.encrypt_features(x, wrapper),
            lambda: pyfe4ai.ml.encrypt_features(x, wrapper, policy=POLICY),
            lambda: pyfe4ai.ml.encrypt_features(x, wrapper, attributes=["org:lab"], identity="alice"),
            lambda: pyfe4ai.ml.encrypt_features([np.nan, "x"], wrapper, policy=42),
        ],
        "encrypt_features_batch": [
            lambda: pyfe4ai.ml.encrypt_features_batch(rows, wrapper),
            lambda: pyfe4ai.ml.encrypt_features_batch(rows, wrapper, policy=POLICY),
            lambda: pyfe4ai.ml.encrypt_features_batch(x, wrapper, identity="alice"),
        ],
        "compute_linear": [
            lambda: pyfe4ai.ml.compute_linear(enc, wrapper, W),
            lambda: pyfe4ai.ml.compute_linear(enc, wrapper, W, attributes=list(LABELS)),
            lambda: pyfe4ai.ml.compute_linear(None, wrapper, [np.inf], policy=POLICY, identity="alice"),
        ],
        "compute_linear_batch": [
            lambda: pyfe4ai.ml.compute_linear_batch([enc], wrapper, W),
            lambda: pyfe4ai.ml.compute_linear_batch([], wrapper, W, attributes=list(LABELS)),
            lambda: pyfe4ai.ml.compute_linear_batch(enc, wrapper, None, policy=POLICY),
        ],
    }


@pytest.mark.parametrize("api", ["encrypt_features", "encrypt_features_batch", "compute_linear",
                                 "compute_linear_batch"])
def test_the_wrapper_functions_refuse_the_scheme_whatever_is_passed(api):
    """A wrapper of the scheme is still built (its key generator has no master key: no key to issue), and the
    inference functions refuse it before any other check, naming themselves and MultiAuthorityInference."""
    wrapper = FESchemeWrapper("sife", "ma_ab_pairing", {"eta": 3, "bound_x": 100, "bound_y": 100}, precision=1)
    messages = set()
    for call in _wrapper_calls(wrapper)[api]:
        with pytest.raises(NotImplementedError) as info:
            call()
        messages.add(str(info.value))
    assert len(messages) == 1, messages
    (message,) = messages
    assert message.startswith("{}() does not serve 'sife/ma_ab_pairing'".format(api))
    assert "pyfe4ai.ml.MultiAuthorityInference" in message and "no master key" in message
    with pytest.raises(FEKeyError, match="no master key"):
        wrapper.get_decryption_keys("sid", fusion_weight=[1, 1, 1])


# ---------------------------------------------------------------------------
# the documentation


def test_the_multi_authority_block_of_the_ml_page_runs_as_written(tmp_path):
    from pathlib import Path

    from tests.examples.test_v05_examples import ml_page_block, run_block

    root = Path(__file__).resolve().parents[2]
    if not (root / "docs" / "api" / "ml.rst").exists():
        pytest.skip("the sources of the documentation are not in this tree")
    block = ml_page_block("Multi-authority inference")
    check = ("\nassert abs(score - 2.15) < 1e-9, score\n"
             "assert sorted(p['attribute'] for p in parts) == ['org:hospital', 'purpose:diagnosis']\n")
    res = run_block(block, check, tmp_path)
    assert res.returncode == 0, res.stderr
