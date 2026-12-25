"""sife/ma_ab_pairing: the multi-authority attribute-based IPFE of DP23 Sec. 5 with the repair of Wan26 App. A.3.

Besides correctness and the refusals, the collusion of Wan26 App. A.2 (DP23 as published: two users of different
GIDs and one corrupted authority whose attribute is in the policy) is run twice with the same attack code: against
a test-only encryptor of the original scheme, where it must recover ``gT^<v, u>`` (so the attack code is right), and
against the library's encryptor, where it must not. The structural tests check that each mask of ``C3`` and ``C4``
is a zero sharing over the whole row, also in the padded columns, which the original's column masks are not.
"""

import base64
import copy
import json
import pickle
import random
import struct

import pytest

from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, pairing_available

if not pairing_available(DEFAULT_PAIRING_GROUP):
    pytest.skip("no backend for pairing group {}".format(DEFAULT_PAIRING_GROUP), allow_module_level=True)

import pyfe4ai  # noqa: E402
from pyfe4ai.core import registry  # noqa: E402
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError  # noqa: E402
from pyfe4ai.core.formats.pairing import MAABAuthorityKey, MAABCiphertext, MAABFunctionalKey  # noqa: E402
from pyfe4ai.core.formats.pairing import MAABKeySet, MAABParameters  # noqa: E402
from pyfe4ai.policy import compile_formula, parse  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, GT, ZR, multi_pair, multiexp, pair  # noqa: E402
from pyfe4ai.schemes.sife import ma_ab_pairing as ma  # noqa: E402
from pyfe4ai.schemes.sife.ma_ab_pairing import SIFEMAABPairing, SIFEMAABPairingAuthority  # noqa: E402
from pyfe4ai.schemes.sife.ma_ab_pairing import SIFEMAABPairingKeyGenerator, collect_keys  # noqa: E402

pytestmark = [pytest.mark.native]

R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
#: The base field of BLS12-381.
P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB


def g1_outside_the_subgroup() -> str:
    """A compressed point of ``y^2 = x^3 + 4`` over the base field, outside the subgroup of order r (the cofactor of
    G1 is about 2^126, so a point of the curve is in it with probability 2^-126)."""
    x = 5
    while pow((x ** 3 + 4) % P, (P - 1) // 2, P) != 1:
        x += 1
    raw = bytearray(x.to_bytes(48, "big"))
    raw[0] |= 0x80
    return "1:" + base64.b64encode(bytes(raw)).decode()


def gt_outside_the_subgroup() -> str:
    """The element 2 of Fq12: a field element, not of order r."""
    return "3:" + base64.b64encode((2).to_bytes(48, "little") + bytes(576 - 48)).decode()


def setup(eta=2, width=3, labels=("org:a", "org:b", "org:c"), **options):
    kg = SIFEMAABPairingKeyGenerator(dict({"eta": eta, "max_columns": width, "bound_x": 10, "bound_y": 10},
                                          **options))
    kg.setup()
    pp = kg.get_public_parameters()
    authorities = {label: SIFEMAABPairingAuthority(pp, label) for label in labels}
    crypto = SIFEMAABPairing({"keys": {"pp": pp, "authorities": [a.public_key() for a in authorities.values()]}})
    return pp, authorities, crypto


def inner(v, u):
    return sum(a * b for a, b in zip(v, u))


# ---------------------------------------------------------------------------
# correctness


def test_registry_entry_and_create():
    scheme = registry.get_scheme("sife/ma_ab_pairing")
    assert scheme.status.status == registry.EXPERIMENTAL
    assert registry.ACCESS_CONTROL in scheme.capabilities
    kg, crypto = pyfe4ai.create("sife/ma_ab_pairing", eta=3)
    assert isinstance(kg, SIFEMAABPairingKeyGenerator) and crypto is SIFEMAABPairing
    kg.setup()
    pp = kg.get_public_parameters()
    assert list(pp) == list(MAABParameters.FIELDS)
    assert pp["ma_ab_hash"] == ma.MA_AB_HASH and pp["max_columns"] == 4 and pp["eta"] == 3
    assert kg.get_private_keys("nid") is None
    with pytest.raises(FEKeyError, match="no master key"):
        kg.get_decryption_keys("sid", credentials={"fusion_weight": [1, 1, 1]})


def test_setup_is_deterministic():
    """The global parameters hold no secret: two setups of one configuration are equal."""
    one, two = SIFEMAABPairingKeyGenerator({"eta": 2}), SIFEMAABPairingKeyGenerator({"eta": 2})
    one.setup()
    two.setup()
    assert one.get_public_parameters() == two.get_public_parameters()


@pytest.mark.parametrize("policy, holders, ok", [
    ("and(org:a, org:b, org:c)", ["org:a", "org:b", "org:c"], True),
    ("and(org:a, org:b, org:c)", ["org:a", "org:c"], False),
    ("or(org:a, and(org:b, org:c))", ["org:a"], True),
    ("or(org:a, and(org:b, org:c))", ["org:b", "org:c"], True),
    ("or(org:a, and(org:b, org:c))", ["org:b"], False),
    ("2of(org:a, org:b, org:c)", ["org:a", "org:c"], True),
    ("2of(org:a, org:b, org:c)", ["org:b"], False),
    ("org:b", ["org:b"], True),
])
def test_decrypts_exactly_when_the_attributes_satisfy_the_policy(policy, holders, ok):
    pp, authorities, crypto = setup(eta=3, width=3)
    v, u = [4, -7, 2], [-3, 1, 9]
    ct = crypto.encrypt(v, policy)
    keys = [authorities[label].issue("alice", u) for label in holders]
    reader = SIFEMAABPairing({"keys": {"pp": pp}})        # decryption needs no authority public key
    if ok:
        assert reader.decrypt(ct, keys) == inner(v, u)
        assert reader.decrypt(ct, collect_keys(keys), fusion_weight=u) == inner(v, u)
    else:
        with pytest.raises(FEKeyError, match="do not satisfy"):
            reader.decrypt(ct, keys)


def test_padded_width_and_every_row_subset():
    """Width 5, a policy of 2 columns: the padded j decrypt, and both satisfying subsets of an OR read the same."""
    pp, authorities, crypto = setup(eta=2, width=5, labels=("org:a", "org:b", "org:c", "org:d"))
    v, u = [10, -10], [10, 3]
    ct = crypto.encrypt(v, "or(and(org:a, org:b), and(org:c, org:d))")
    assert len(ct["c3"][0]) == 4 and len(ct["c4"][0]) == 4
    for pair_ in (("org:a", "org:b"), ("org:c", "org:d")):
        keys = [authorities[label].issue("gid-1", u) for label in pair_]
        assert crypto.decrypt(ct, keys) == inner(v, u)


def test_wire_records_and_sizes():
    pp, authorities, crypto = setup(eta=2, width=3)
    ct = crypto.encrypt([1, 2], "and(org:a, org:b)")
    assert list(ct) == list(MAABCiphertext.FIELDS)
    assert len(ct["c0"]) == 2 and len(ct["c1"]) == 2 and len(ct["c2"]) == 2
    assert all(len(row) == 2 and all(len(part) == 2 for part in row) for row in ct["c3"])
    # n (1 + l d) GT and l d G1 elements: 2 * (1 + 2 * 3) = 14 GT, 6 G1
    tags = [item[:2] for item in json.dumps(ct).split('"') if item[:2] in ("1:", "3:")]
    assert tags.count("3:") == 14 and tags.count("1:") == 6
    pk = authorities["org:a"].public_key()
    assert list(pk) == list(MAABAuthorityKey.FIELDS) and len(pk["y"]) == 2
    key = authorities["org:a"].issue("bob", [1, 1])
    assert list(key) == list(MAABFunctionalKey.FIELDS)
    assert list(collect_keys([key])) == list(MAABKeySet.FIELDS)
    assert json.loads(json.dumps(ct)) == ct


def test_keys_are_deterministic_and_bound_to_gid_and_u():
    pp, authorities, crypto = setup(eta=2, width=3)
    a = authorities["org:a"]
    assert a.issue("alice", [1, 2]) == a.issue("alice", [1, 2])
    assert a.issue("alice", [1, 2])["k"] != a.issue("alice", [1, 3])["k"]
    assert a.issue("alice", [1, 2])["k"] != a.issue("alicf", [1, 2])["k"]


def test_keys_of_one_gid_for_two_weights_do_not_combine():
    """(gid, u) is the identity: a key of org:a for u and one of org:b for u' are two identities."""
    pp, authorities, crypto = setup(eta=2, width=3)
    ct = crypto.encrypt([1, 1], "and(org:a, org:b)")
    with pytest.raises(FEKeyError, match="differ in their y"):
        crypto.decrypt(ct, [authorities["org:a"].issue("alice", [1, 0]), authorities["org:b"].issue("alice", [0, 1])])
    # a hand-made key set of the two keys under one u does not decrypt either
    forged = collect_keys([authorities["org:a"].issue("alice", [1, 0])])
    forged["k"]["org:b"] = authorities["org:b"].issue("alice", [0, 1])["k"]
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(ct, forged)


# ---------------------------------------------------------------------------
# refusals


def test_refused_configurations():
    for options, message in (({"max_columns": 1}, "at least 2"), ({"max_columns": 65}, "at most 64"),
                             ({"pairing_group_param": "BN254"}, "only"), ({"max_rows": 65}, "at most 64"),
                             ({"eta": 0}, "positive"), ({"eta": 4097}, "at most 4096")):
        with pytest.raises(FEValidationError, match=message):
            SIFEMAABPairingKeyGenerator(options)


def test_refused_policies_and_plaintexts():
    pp, authorities, crypto = setup(eta=2, width=2)
    with pytest.raises(FEValidationError, match="names an attribute twice"):
        crypto.encrypt([1, 1], "or(org:a, and(org:a, org:b))")
    with pytest.raises(FEValidationError, match="more than the width"):
        crypto.encrypt([1, 1], "and(org:a, org:b, org:c)")
    with pytest.raises(FEValidationError, match="no authority public key"):
        crypto.encrypt([1, 1], "and(org:a, org:z)")
    with pytest.raises(FEValidationError, match="entries"):
        crypto.encrypt([1, 1, 1], "org:a")
    with pytest.raises(FEValidationError, match="bound"):
        crypto.encrypt([11, 1], "org:a")
    with pytest.raises(FEValidationError, match="Formula"):
        crypto.encrypt([1, 1], None)


@pytest.mark.parametrize("gid", ["", "e\u0301", "a\nb", "a\u200bb", "x" * 1025, b"bytes", 7, "\ud800", "a\ufdd0",
                                 "a\ue000", "a\u2028", "a\u3164", "a\ufe00"])
def test_refused_gids(gid):
    pp, authorities, crypto = setup(eta=2, width=2, labels=("org:a",))
    with pytest.raises(FEValidationError, match="gid"):
        authorities["org:a"].issue(gid, [1, 1])


def test_the_unicode_rule_of_a_gid_is_applied_at_issue_only(monkeypatch):
    """The rule of :func:`check_gid` depends on the Unicode database of the running Python, so a key made under
    one version must decrypt under another: a reader checks the bytes only (as the identity directory does)."""
    pp, authorities, crypto = setup(eta=2, width=2, labels=("org:a", "org:b"))
    gid = "u\ufdd0"                                     # a noncharacter: unassigned under every Unicode version
    with pytest.raises(FEValidationError, match="Unicode"):
        ma.check_gid(gid)
    monkeypatch.setattr(ma, "check_gid", ma._gid_text)  # an authority whose Unicode database accepted the gid
    keys = [authorities[label].issue(gid, [1, 2]) for label in ("org:a", "org:b")]
    monkeypatch.undo()
    assert crypto.decrypt(crypto.encrypt([3, 4], "and(org:a, org:b)"), keys) == 11


def test_refused_weights():
    pp, authorities, crypto = setup(eta=2, width=2, labels=("org:a",))
    for weights, message in (([0, 0], "all zero"), ([1], "entries"), ([11, 0], "bound"), ([True, 1], "bool")):
        with pytest.raises(FEValidationError, match=message):
            authorities["org:a"].issue("alice", weights)


def test_collect_keys_refusals():
    pp, authorities, crypto = setup(eta=2, width=3)
    a, b = authorities["org:a"], authorities["org:b"]
    with pytest.raises(FEKeyError, match="gid"):
        collect_keys([a.issue("alice", [1, 1]), b.issue("bob", [1, 1])])
    with pytest.raises(FEKeyError, match="two keys of the attribute"):
        collect_keys([a.issue("alice", [1, 1]), a.issue("alice", [1, 1])])
    other_pp, other, _ = setup(eta=2, width=3, max_rows=8)
    with pytest.raises(FEKeyError, match="pp_binding"):
        collect_keys([a.issue("alice", [1, 1]), other["org:b"].issue("alice", [1, 1])])
    for bad in ([], {"gid": "alice"}, "keys"):
        with pytest.raises(FEValidationError):
            collect_keys(bad)
    np = pytest.importorskip("numpy")
    for field, value in (("y", np.array(["1", "1"])), ("gid", 7), ("k", None), ("pp_binding", ["x"])):
        key = dict(a.issue("alice", [1, 1]), **{field: value})
        with pytest.raises(FEValidationError, match="gid" if field == "gid" else field):
            collect_keys([key, b.issue("alice", [1, 1])])


def test_elements_outside_their_groups_are_refused():
    """The native deserializer checks subgroup membership: a curve point outside G1, an Fq12 element outside GT."""
    pp, authorities, crypto = setup(eta=2, width=3)
    bad_g1, bad_gt = g1_outside_the_subgroup(), gt_outside_the_subgroup()
    for field in ("p", "y"):
        pk = authorities["org:a"].public_key()
        pk[field] = bad_g1 if field == "p" else [bad_g1, pk["y"][1]]
        with pytest.raises(FEValidationError, match="does not deserialize"):
            SIFEMAABPairing({"keys": {"pp": pp, "authorities": [pk]}})
    ct = crypto.encrypt([1, 2], "and(org:a, org:b)")
    keys = [authorities[label].issue("alice", [1, 1]) for label in ("org:a", "org:b")]
    changes = {"c2": lambda c: c["c2"].__setitem__(1, bad_g1), "c4": lambda c: c["c4"][1].__setitem__(0, bad_g1),
               "c0": lambda c: c["c0"].__setitem__(0, bad_gt), "c1": lambda c: c["c1"][0].__setitem__(1, bad_gt),
               "c3": lambda c: c["c3"][1][1].__setitem__(0, bad_gt)}
    for field, change in changes.items():
        bad = copy.deepcopy(ct)
        change(bad)
        with pytest.raises(FEValidationError, match="does not deserialize"):
            crypto.decrypt(bad, keys)


def test_a_gt_field_holding_an_element_of_another_group_is_refused_by_name():
    """A field of GT elements (``c0``, ``c1``, ``c3``) that holds an element tagged as another group is refused with
    ``FEValidationError`` naming the field and GT; the record reader had no name for GT and raised ``KeyError``."""
    pp, authorities, crypto = setup(eta=2, width=3)
    ct = crypto.encrypt([1, 2], "and(org:a, org:b)")
    keys = [authorities[label].issue("alice", [1, 1]) for label in ("org:a", "org:b")]
    g1 = ct["c2"][0]
    changes = {"c0": lambda c: c["c0"].__setitem__(0, g1), "c1": lambda c: c["c1"][1].__setitem__(0, g1),
               "c3": lambda c: c["c3"][0][1].__setitem__(1, g1)}
    for field, change in changes.items():
        bad = copy.deepcopy(ct)
        change(bad)
        with pytest.raises(FEValidationError, match="{} must be a list of serialised elements of GT".format(field)):
            crypto.decrypt(bad, keys)
    assert crypto.decrypt(ct, keys) == 3


def test_a_corrupted_authority_may_publish_the_inverse_of_an_honest_key():
    """Any group elements are admissible public keys of a corrupted authority; the others still decrypt."""
    pp, authorities, crypto = setup(eta=2, width=3)
    group = crypto.group
    honest = authorities["org:a"].public_key()
    rogue = {"attribute": "org:x", "pp_binding": honest["pp_binding"],
             "p": group.serialize(1 / group.deserialize(honest["p"].encode())).decode(),
             "y": [group.serialize(1 / group.deserialize(item.encode())).decode() for item in honest["y"]]}
    crypto = SIFEMAABPairing({"keys": {"pp": pp, "authorities": [rogue] + [a.public_key()
                                                                         for a in authorities.values()]}})
    ct = crypto.encrypt([5, -6], "or(org:x, and(org:b, org:c))")
    keys = [authorities[label].issue("erin", [2, 1]) for label in ("org:b", "org:c")]
    assert crypto.decrypt(ct, keys) == 4


def test_objects_of_another_setup_or_tampered_are_refused():
    pp, authorities, crypto = setup(eta=2, width=3)
    other_pp, other, other_crypto = setup(eta=2, width=3, max_rows=8)
    ct = crypto.encrypt([1, 2], "and(org:a, org:b)")
    keys = [authorities[label].issue("alice", [1, 1]) for label in ("org:a", "org:b")]
    with pytest.raises(FEValidationError, match="other public parameters"):
        other_crypto.decrypt(ct, [other[label].issue("alice", [1, 1]) for label in ("org:a", "org:b")])
    with pytest.raises(FEValidationError, match="other public parameters"):
        SIFEMAABPairing({"keys": {"pp": pp, "authorities": [other["org:a"].public_key()]}})
    tampered = dict(pp, eta=3)
    with pytest.raises(FEValidationError, match="pp_binding"):
        SIFEMAABPairing({"keys": {"pp": tampered}})
    with pytest.raises(FEKeyError):
        SIFEMAABPairing({"keys": {}})
    changed = copy.deepcopy(ct)
    changed["policy"] = changed["policy"].replace("org:b", "org:c")
    with pytest.raises(FEValidationError, match="policy_digest"):
        crypto.decrypt(changed, keys)
    for field, value in (("c2", ct["c2"][:1]), ("c0", ct["c0"] + ct["c0"][:1]), ("c4", [row[:1] for row in ct["c4"]])):
        with pytest.raises(FEValidationError):
            crypto.decrypt(dict(ct, **{field: value}), keys)
    swapped = copy.deepcopy(ct)
    swapped["c2"][0] = keys[0]["k"]              # a G2 element where a G1 one belongs
    with pytest.raises(FEValidationError):
        crypto.decrypt(swapped, keys)
    with pytest.raises(FEValidationError, match="fusion weight"):
        crypto.decrypt(ct, keys, fusion_weight=[1, 2])
    duplicate = [authorities["org:a"].public_key(), authorities["org:a"].public_key()]
    with pytest.raises(FEValidationError, match="two public keys"):
        SIFEMAABPairing({"keys": {"pp": pp, "authorities": duplicate}})
    short = authorities["org:a"].public_key()
    short["y"] = short["y"][:1]
    with pytest.raises(FEValidationError):
        SIFEMAABPairing({"keys": {"pp": pp, "authorities": [short]}})


def test_authority_refuses_copy_and_pickle():
    pp, authorities, crypto = setup(eta=2, width=2, labels=("org:a",))
    for action in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="authority"):
            action(authorities["org:a"])
    assert "alpha" not in repr(authorities["org:a"]) and "org:a" in repr(authorities["org:a"])


# ---------------------------------------------------------------------------
# hash inputs


def test_hash_messages_are_the_documented_bytes():
    binding = "ab" * 32
    ctx = struct.pack(">I", 64) + binding.encode()
    index_list = struct.pack(">I", 2) + struct.pack(">Q", 1) + struct.pack(">Q", 2)
    assert ma.h1_message(binding, "org:a", 2, 2) == ctx + struct.pack(">I", 5) + b"org:a" + struct.pack(">Q", 2) + \
        index_list
    assert ma.h2_message(binding, 3, 1, 2) == ctx + struct.pack(">I", 3) + struct.pack(">Q", 1) + index_list
    u = [5, -1]
    assert ma.h3_message(binding, "al", u, 2, 1, R) == (
        ctx + struct.pack(">I", 2) + b"al" + index_list + struct.pack(">I", 2) + (5).to_bytes(32, "big")
        + (R - 1).to_bytes(32, "big") + struct.pack(">I", 2) + struct.pack(">Q", 1))


def test_hash_messages_are_injective_on_neighbours():
    binding = "cd" * 32
    assert ma.h3_message(binding, "ab", [1], 2, 1, R) != ma.h3_message(binding, "a", [1], 2, 1, R)
    assert ma.h3_message(binding, "a", [1, 2], 2, 1, R) != ma.h3_message(binding, "a", [1], 2, 1, R)
    assert ma.h1_message(binding, "org:a", 1, 2) != ma.h1_message(binding, "org:a", 1, 3)
    assert ma.h1_message(binding, "o:ab", 1, 2) != ma.h1_message(binding, "o:a", 1, 2)
    assert len({ma.DST_H1, ma.DST_H2, ma.DST_H3}) == 3 and all(len(d) <= 255 for d in (ma.DST_H1, ma.DST_H2, ma.DST_H3))
    assert all(d.endswith(b"_BLS12381G2_XMD:SHA-256_SSWU_RO_") for d in (ma.DST_H1, ma.DST_H2, ma.DST_H3))


def test_hash_known_answer():
    """H1, H2, H3 of fixed inputs under the scheme's DSTs (RFC 9380 hash_to_curve, BLS12381G2 RO suite)."""
    pp, authorities, crypto = setup(eta=2, width=2, labels=("org:a",))
    group = crypto.group
    point = group.hash(ma.h1_message("00" * 32, "org:a", 1, 2), G2, dst=ma.DST_H1)
    assert group.serialize(point).decode() == KAT_H1
    assert group.serialize(crypto._params.h1("org:a")[0]) != group.serialize(point)    # other pp_binding
    point = group.hash(ma.h2_message("00" * 32, 2, 1, 2), G2, dst=ma.DST_H2)
    assert group.serialize(point).decode() == KAT_H2
    point = group.hash(ma.h3_message("00" * 32, "alice", [1, -1], 2, 1, R), G2, dst=ma.DST_H3)
    assert group.serialize(point).decode() == KAT_H3


#: Frozen when the encoding was written (2026-11-24): a change of the DST, the encoding or the suite changes it.
KAT_H1 = ("2:jI1/mUvbA/DhHxkeoqr8DpY3c2j581msjK6Zi86cYARG6VKaMxtORVIQP6KbobOqDImjOLsAp4hVa+HudSZnRJNvGbYcy4LU9QNvrpDmkQgQ"
          "plYJ/iGflTY27I+/mIS1")
KAT_H2 = ("2:rMr/AVACyymHuemNFClH0ie5n2yDd2LGv8UmuZ5OLqCzocHUq0FQJ5tlZ17zpbKeASbAa/DEKhdzATu24oZNId9rQ7VcY5fiT8uG+n2LgmAgU"
          "Xi7QZ67PFiWZvICVO7s")
KAT_H3 = ("2:tfqgzM0n+3+jE6wjmR/DQioGkZ4rysctSxxbX0YUYSqOPG46w/VGshZCdmaBTSQxFidAVc00ZiZQS2QsTXYdgf/bMqKO3j38alBvQ7z6T7ZYT"
          "+uadPt+UdP3xrtrPiQ3")


# ---------------------------------------------------------------------------
# the collusion of Wan26 App. A.2


def encrypt_original(crypto, v, policy):
    """DP23 Sec. 5 as published (test only): the column-wise masks ``x_{j,k}`` and ``f_j`` shared by all rows."""
    group, order, params = crypto.group, crypto.order, crypto._params
    msp = compile_formula(parse(policy), order)
    n, d, cols = crypto.eta, crypto.width, msp.num_cols
    g1, gt = params.g1, crypto._gt
    rand = lambda: int(group.random(ZR))  # noqa: E731
    b = [[rand() for _ in range(n)] for _ in range(cols)]
    x = [[rand() for _ in range(n)] for _ in range(d - 1)]          # x_{j,k}, j = 2..d
    f = [rand() for _ in range(d - 1)]                              # f_j
    h2 = params.h2()
    ct = {"c0": [gt ** ((v[k] + b[0][k]) % order) for k in range(n)], "c1": [], "c2": [], "c3": [], "c4": []}
    for row, label in zip(msp.matrix, msp.row_labels):
        p, y = crypto._authorities[label]
        h1 = params.h1(label)
        r_i = int(group.random(ZR))
        padded = list(row) + [0] * (d - cols)
        mb = [sum(row[c] * b[c][k] for c in range(cols)) % order for k in range(n)]
        ct["c1"].append([gt ** mb[k] * pair(p ** r_i, h1[k]) for k in range(n)])
        ct["c2"].append(g1 ** r_i)
        ct["c3"].append([[pair(g1 ** (padded[j + 1] * x[j][k] % order) * y[j] ** r_i, h2[j][k]) for k in range(n)]
                         for j in range(d - 1)])
        ct["c4"].append([g1 ** (padded[j + 1] * f[j] % order) * y[j] ** r_i for j in range(d - 1)])
    return ct, msp


def encrypt_library(crypto, v, policy):
    """The library's ciphertext, decoded to group elements."""
    record = crypto.encrypt(v, policy)
    group = crypto.group
    ct = {
        "c0": [group.deserialize(item.encode()) for item in record["c0"]],
        "c1": [[group.deserialize(item.encode()) for item in row] for row in record["c1"]],
        "c2": [group.deserialize(item.encode()) for item in record["c2"]],
        "c3": [[[group.deserialize(item.encode()) for item in part] for part in row] for row in record["c3"]],
        "c4": [[group.deserialize(item.encode()) for item in row] for row in record["c4"]],
    }
    return ct, compile_formula(parse(policy), crypto.order)


def row_value(crypto, ct, i, gid, u, key):
    """``R_i(gid, u)`` of Wan26 Eq. (21): what a holder of the key of row i's attribute computes alone."""
    group, order, params = crypto.group, crypto.order, crypto._params
    u_mod = [value % order for value in u]
    h3 = params.h3(gid, u)
    value = multiexp(ct["c1"][i], u_mod, group)
    for j in range(crypto.width - 1):
        value = value * multiexp(ct["c3"][i][j], u_mod, group) * pair(ct["c4"][i][j], multiexp(h3[j], u_mod, group))
    return value / pair(ct["c2"][i], group.deserialize(key["k"].encode()))


def collusion(crypto, ct, msp, corrupt, alpha, y, users, u):
    """Wan26 Eqs. (22), (23) on row 0, the corrupted authority's: strip its row of the authority's key, use the
    column masks it exposes to strip each user's row of its GID part, combine the rows of different users.

    The policy's matrix is that of ``and(corrupt, u_1, ..., u_m)``: row 0 is ``(1, -1, ..., -1)`` and row ``j`` is
    ``e_{j+1}``, each honest row held by a user of its own (``users[j]``: ``(gid, key)``). Returns the attacker's
    ``gT^<v, u>``.
    """
    group, order, params = crypto.group, crypto.order, crypto._params
    assert msp.row_labels[0] == corrupt
    u_mod = [value % order for value in u]
    h1, h2 = params.h1(corrupt), params.h2()
    c2 = ct["c2"][0]
    # S1 = gT^((M_0 B) u): the corrupted row's C1 without the authority's alpha part
    s1 = multiexp([ct["c1"][0][k] / pair(c2, h1[k]) ** alpha for k in range(crypto.eta)], u_mod, group)
    total = s1
    for row in range(1, msp.num_rows):
        j = row - 1                                         # the column of this row is j + 2 (index j of the j list)
        m0 = msp.matrix[0][row]                             # the corrupted row's entry in that column
        inv = pow(m0, -1, order)
        f_j = (ct["c4"][0][j] / c2 ** y[j]) ** inv          # g1^(f_j) of the original scheme
        x_jk = [(ct["c3"][0][j][k] / pair(c2, h2[j][k]) ** y[j]) ** inv for k in range(crypto.eta)]
        gid, key = users[row]
        h3 = params.h3(gid, u)
        strip = multiexp(x_jk, u_mod, group) * pair(f_j, multiexp(h3[j], u_mod, group))
        total = total * (row_value(crypto, ct, row, gid, u, key) / strip)
    return multiexp(ct["c0"], u_mod, group) / total


def corrupt_authority(pp, label, identity=False):
    """An authority the adversary made: its secrets known (and, with *identity*, the identity element as its key)."""
    authority = SIFEMAABPairingAuthority(pp, label)
    if identity:
        authority._alpha, authority._y = 0, [0] * len(authority._y)
        group = authority._params.group
        authority._public = dict(authority._public, p=group.serialize(group.init(G1)).decode(),
                                 y=[group.serialize(group.init(G1)).decode()] * len(authority._y))
    return authority, authority._alpha, authority._y


@pytest.mark.parametrize("width", [3, 4, 5])
@pytest.mark.parametrize("identity", [False, True])
def test_the_collusion_breaks_the_original_and_not_the_repair(width, identity):
    """``and(x, a_1, ..., a_{d-1})``, x corrupted, each a_j held by a user of its own GID.

    The original scheme gives ``gT^<v, u>`` to the colluders, none of whom satisfies the policy (with x, each holds
    two of its d attributes); the repaired one does not, with the same attack code and the same keys. With
    *identity*, the corrupted authority publishes the identity element as its key.
    """
    labels = ["org:x"] + ["org:a{}".format(j) for j in range(1, width)]
    kg = SIFEMAABPairingKeyGenerator({"eta": 2, "max_columns": width, "bound_x": 10, "bound_y": 10})
    kg.setup()
    pp = kg.get_public_parameters()
    corrupt, alpha, y = corrupt_authority(pp, "org:x", identity=identity)
    honest = {label: SIFEMAABPairingAuthority(pp, label) for label in labels[1:]}
    crypto = SIFEMAABPairing({"keys": {"pp": pp, "authorities": [corrupt._public] + [a.public_key()
                                                                                       for a in honest.values()]}})
    policy = "and({})".format(", ".join(labels))
    u = [1, -2]
    users = {row: ("user-{}".format(row), honest[label].issue("user-{}".format(row), u))
             for row, label in enumerate(labels) if row}
    rng = random.Random(width)
    for _ in range(2):
        v = [rng.randint(-10, 10), rng.randint(-10, 10)]
        expected = crypto._gt ** (inner(v, u) % crypto.order)
        ct, msp = encrypt_original(crypto, v, policy)
        assert collusion(crypto, ct, msp, "org:x", alpha, y, users, u) == expected
        ct, msp = encrypt_library(crypto, v, policy)
        attack = collusion(crypto, ct, msp, "org:x", alpha, y, users, u)
        assert all(attack != crypto._gt ** (value % crypto.order) for value in range(-200, 201))


def test_legitimate_holder_decrypts_both_versions():
    """One GID holding the honest attributes, the corrupted authority's key under that GID made by the
    adversary: an authorized identity, which decrypts the original and the repaired ciphertexts alike."""
    pp, authorities, crypto = setup(eta=2, width=3, labels=("org:b", "org:c"))
    corrupt, alpha, y = corrupt_authority(pp, "org:a")
    crypto = SIFEMAABPairing({"keys": {"pp": pp, "authorities": [corrupt.public_key()] + [
        a.public_key() for a in authorities.values()]}})
    u, v = [2, 3], [-4, 5]
    keys = [corrupt.issue("carol", u), authorities["org:b"].issue("carol", u), authorities["org:c"].issue("carol", u)]
    policy = "and(org:a, org:b, org:c)"
    assert crypto.decrypt(crypto.encrypt(v, policy), keys) == inner(v, u)
    ct, msp = encrypt_original(crypto, v, policy)
    value = multiexp(ct["c0"], [w % crypto.order for w in u], crypto.group)
    weights = msp.reconstruction(["org:a", "org:b", "org:c"])
    total = None
    for i, omega in weights.items():
        part = row_value(crypto, ct, i, "carol", u, keys[i]) ** omega
        total = part if total is None else total * part
    assert value / total == crypto._gt ** (inner(v, u) % crypto.order)


# ---------------------------------------------------------------------------
# structure of the masks


def test_the_masks_are_zero_sharings_of_the_whole_row():
    """Width 4, ``and(org:a, org:b)`` (2 columns): the corrupted row's residuals ``C4_{0,j} / C2_0^(y_j)`` and
    ``C3_{0,j,k} / e(C2_0, h2[j,k])^(y_j)`` are ``g1^(M_0 f^(j))`` and ``e(g1, h2)^(M_0 w^(j,k))``: not the identity in
    any column, the padded ones included. In the original scheme they are the identity in the padded columns."""
    pp, authorities, crypto = setup(eta=2, width=4, labels=("org:b",))
    corrupt, alpha, y = corrupt_authority(pp, "org:a")
    crypto = SIFEMAABPairing({"keys": {"pp": pp, "authorities": [corrupt.public_key(),
                                                                 authorities["org:b"].public_key()]}})
    group = crypto.group
    one_g1, one_gt = group.init(G1), group.init(GT, 1)
    h2 = crypto._params.h2()

    def residuals(ct):
        c2 = ct["c2"][0]
        c4 = [ct["c4"][0][j] / c2 ** y[j] for j in range(3)]
        c3 = [[ct["c3"][0][j][k] / pair(c2, h2[j][k]) ** y[j] for k in range(2)] for j in range(3)]
        return c4, c3

    c4, c3 = residuals(encrypt_library(crypto, [1, 2], "and(org:a, org:b)")[0])
    assert all(value != one_g1 for value in c4)
    assert all(value != one_gt for part in c3 for value in part)
    assert len(set(group.serialize(value) for value in c4)) == 3      # independent per j
    assert len(set(group.serialize(value) for part in c3 for value in part)) == 6   # and per (j, k)
    c4, c3 = residuals(encrypt_original(crypto, [1, 2], "and(org:a, org:b)")[0])
    assert c4[1] == c4[2] == one_g1 and all(value == one_gt for part in c3[1:] for value in part)
    assert c4[0] != one_g1


def test_folded_decryption_is_the_product_of_the_row_values():
    """decrypt folds all rows into one multi-pairing; the product of the rows' values of Eq. (21), each raised to
    its reconstruction coefficient, gives the same ``gT^<z, u>``."""
    pp, authorities, crypto = setup(eta=3, width=3)
    u, v = [1, -1, 2], [3, 4, -5]
    policy = "2of(org:a, org:b, org:c)"
    ct, msp = encrypt_library(crypto, v, policy)
    keys = {label: authorities[label].issue("dave", u) for label in ("org:a", "org:c")}
    weights = msp.reconstruction(keys)
    total = None
    for i, omega in weights.items():
        part = row_value(crypto, ct, i, "dave", u, keys[msp.row_labels[i]]) ** omega
        total = part if total is None else total * part
    order = crypto.order
    assert multiexp(ct["c0"], [w % order for w in u], crypto.group) / total == crypto._gt ** (inner(v, u) % order)
