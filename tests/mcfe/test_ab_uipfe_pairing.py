"""The multi-client attribute-based unbounded IPFE (DMPT25 Sec. 6.1 with LL20's slotted IPFE): what it computes, what
it refuses, the records, the known answers of its building blocks, and the rule of one ciphertext per client and label.

A key whose policy a client's attributes do not satisfy, or that weights an index beyond a client's vector, gives a
``FEKeyError``; malformed input, ciphertexts that are not those of every client under one label, or objects of another
setup a ``FEValidationError``; a key and ciphertexts that are well formed but were not made for each other (other
labels, spliced keys) a ``ValueError`` from the discrete log.
"""

import hashlib
import json
import os

import numpy as np
import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.ab_uipfe import MCABUIPFECiphertext, MCABUIPFEClientKey, MCABUIPFEFunctionalKey
from pyfe4ai.schemes.common import ab_uipfe
from pyfe4ai.schemes.common.ab_uipfe import ATT_LEN, FE_LEN, SlotIPFE, ab_ct_vectors, ab_key_vectors
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import MASK_PRF, MCFEABUIPFEPairing, MCFEABUIPFEPairingKeyGenerator
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import mask_prf, mask_share, read_weights
from pyfe4ai.schemes.mcfe.labels import encode_label

KAT_FILE = os.path.join(os.path.dirname(__file__), "kat", "ab_uipfe_v1.json")
POLICY = "and(purpose:research, or(region:EU, region:CH))"
ATTRS = {"nid_0": ["purpose:research", "region:EU"], "nid_1": ["purpose:research", "region:CH", "org:A"],
         "nid_2": ["region:EU", "purpose:research"]}

pytestmark = pytest.mark.usefixtures("own_parameter_cache")


@pytest.fixture
def make_ab(own_parameter_cache):
    def build(n=3, **overrides):
        config = {"n": n, "bound_x": 100, "bound_y": 10, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = MCFEABUIPFEPairingKeyGenerator(config)
        kg.setup()
        pp = kg.get_public_parameters()
        clients = {nid: MCFEABUIPFEPairing({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}})
                   for nid in kg.lst_nid}
        return kg, clients, MCFEABUIPFEPairing({"keys": {"pp": pp}})
    return build


def key(kg, y, policy=POLICY):
    return kg.get_decryption_keys("agg", credentials={"fusion_weight": y, "policy": policy})


def inner(xs, ys):
    total = 0
    for nid, weights in ys.items():
        weights = read_weights(weights, 10**6, 10**6, nid)
        total += sum(w * xs[nid][i - 1] for i, w in weights.items())
    return total


def encrypt_all(clients, xs, label="round-1", attrs=ATTRS):
    return {nid: clients[nid].encrypt(xs[nid], label, attributes=attrs[nid]) for nid in clients}


# ---------------------------------------------------------------------------
# what the scheme computes


def test_create_and_registry():
    entry = pyfe4ai.get_scheme("mcfe/ab_uipfe_pairing")
    assert entry.status.status == "experimental"
    assert entry.has("access_control") and entry.has("labels")
    assert entry.crypto is MCFEABUIPFEPairing and entry.key_generator is MCFEABUIPFEPairingKeyGenerator


@pytest.mark.parametrize("policy,attrs", [
    (POLICY, ATTRS),
    ("2of(a:x, a:y, a:z)", {"nid_0": ["a:x", "a:z"], "nid_1": ["a:y", "a:z"], "nid_2": ["a:x", "a:y", "a:z"]}),
    ("or(and(a:x, a:y), and(a:x, a:z))", {"nid_0": ["a:x", "a:y"], "nid_1": ["a:x", "a:z"], "nid_2": ["a:x", "a:z"]}),
])
def test_unbounded_vectors_index_sets_and_per_client_attributes(make_ab, policy, attrs):
    kg, clients, agg = make_ab()
    xs = {"nid_0": [3, -4, 5], "nid_1": [1, 2, 3, 9, -100], "nid_2": [7]}
    ys = {"nid_0": [1, 2, -3], "nid_1": {2: 5, 5: -1}, "nid_2": [4]}      # permissive: I_y within each vector
    dk = key(kg, ys, policy)
    cts = encrypt_all(clients, xs, attrs=attrs)
    assert agg.decrypt(cts, dk, label="round-1") == inner(xs, ys)
    assert agg.decrypt(cts, dk, fusion_weight=ys) == inner(xs, ys)


def test_one_key_serves_every_label_and_zero_weights(make_ab):
    kg, clients, agg = make_ab()
    ys = {"nid_0": [0, 1], "nid_1": [2], "nid_2": {1: 0}}
    dk = key(kg, ys)
    for r in range(3):
        xs = {"nid_0": [r, 2 * r], "nid_1": [-r], "nid_2": [5]}
        assert agg.decrypt(encrypt_all(clients, xs, "round-{}".format(r)), dk) == inner(xs, ys)


def test_other_numbers_of_clients(make_ab):
    for n in (1, 2):
        kg, clients, agg = make_ab(n=n)
        xs = {nid: [i + 1, -i] for i, nid in enumerate(kg.lst_nid)}
        ys = {nid: [2, 3] for nid in kg.lst_nid}
        attrs = {nid: ["region:EU", "purpose:research"] for nid in kg.lst_nid}
        assert agg.decrypt(encrypt_all(clients, xs, attrs=attrs), key(kg, ys)) == inner(xs, ys)


def test_the_masks_of_a_label_sum_to_zero(make_ab):
    kg, clients, _ = make_ab(n=4)
    order = clients["nid_0"].order
    for label in ("a", "b"):
        encoded = encode_label(label)
        total = sum(mask_share(nid, c.lst_nid, c._seeds, c.pp["pp_binding"], encoded, order)
                    for nid, c in clients.items())
        assert total % order == 0
        assert mask_share("nid_0", clients["nid_0"].lst_nid, clients["nid_0"]._seeds, clients["nid_0"].pp["pp_binding"],
                          encoded, order) != 0


def test_client_keys_hold_their_own_instances(make_ab):
    kg, clients, _ = make_ab()
    keys = {nid: kg.get_private_keys(nid) for nid in kg.lst_nid}
    for nid, ek in keys.items():
        assert set(ek) == set(MCABUIPFEClientKey.FIELDS)
        assert set(ek["seeds"]) == set(kg.lst_nid) - {nid}
    # independent instances, pairwise seeds agree
    assert keys["nid_0"]["fe"]["w"] != keys["nid_1"]["fe"]["w"]
    assert keys["nid_0"]["seeds"]["nid_1"] == keys["nid_1"]["seeds"]["nid_0"]
    assert keys["nid_0"]["seeds"]["nid_1"] != keys["nid_0"]["seeds"]["nid_2"]
    assert kg.get_private_keys("nobody") is None


def test_record_sizes(make_ab):
    kg, clients, _ = make_ab()
    ys = {"nid_0": [1, 2, 3], "nid_1": [1], "nid_2": {2: 1}}
    dk = key(kg, ys)
    assert ATT_LEN == 15 and FE_LEN == 41
    for nid in kg.lst_nid:
        assert len(dk["k_rows"][nid]) == 3 and all(len(r) == ATT_LEN for r in dk["k_rows"][nid])
        assert len(dk["k_fe"][nid]) == len(read_weights(ys[nid], 10, 10, nid))
        assert all(len(v) == FE_LEN for v in dk["k_fe"][nid])
    ct = clients["nid_1"].encrypt([1, 2, 3, 4], "r", attributes=ATTRS["nid_1"])
    assert set(ct) == set(MCABUIPFECiphertext.FIELDS)
    assert len(ct["c_attr"]) == 3 and len(ct["c_fe"]) == 4
    assert all(len(v) == FE_LEN for v in ct["c_fe"]) and all(len(v) == ATT_LEN for v in ct["c_attr"])
    assert set(dk) == set(MCABUIPFEFunctionalKey.FIELDS)


def test_objects_survive_json(make_ab):
    kg, clients, agg = make_ab()
    xs = {"nid_0": [1], "nid_1": [2], "nid_2": [3]}
    ys = {nid: [1] for nid in kg.lst_nid}
    dk = json.loads(json.dumps(key(kg, ys)))
    cts = json.loads(json.dumps(encrypt_all(clients, xs)))
    assert agg.decrypt(cts, dk) == 6


# ---------------------------------------------------------------------------
# what it refuses


def test_a_client_failing_the_policy_is_refused(make_ab):
    kg, clients, agg = make_ab()
    xs = {nid: [1, 2] for nid in kg.lst_nid}
    attrs = dict(ATTRS, nid_2=["region:EU"])            # nid_2 lacks purpose:research
    with pytest.raises(FEKeyError, match="nid_2"):
        agg.decrypt(encrypt_all(clients, xs, attrs=attrs), key(kg, {nid: [1] for nid in kg.lst_nid}))


def test_a_non_permissive_key_is_refused(make_ab):
    kg, clients, agg = make_ab()
    xs = {"nid_0": [1, 2], "nid_1": [1], "nid_2": [1, 2, 3]}
    with pytest.raises(FEKeyError, match="index 2 of nid_1"):
        agg.decrypt(encrypt_all(clients, xs), key(kg, {nid: [1, 1] for nid in kg.lst_nid}))


def test_mixed_labels_are_refused_and_relabelled_mixes_give_no_value(make_ab):
    kg, clients, agg = make_ab()
    xs = {nid: [1, 2] for nid in kg.lst_nid}
    dk = key(kg, {nid: [1, 1] for nid in kg.lst_nid})
    a, b = encrypt_all(clients, xs, "L1"), encrypt_all(clients, xs, "L2")
    mixed = dict(a, nid_1=b["nid_1"])
    with pytest.raises(FEValidationError, match="different labels"):
        agg.decrypt(mixed, dk)
    with pytest.raises(FEValidationError, match="claim the label"):
        agg.decrypt(a, dk, label="L2")
    forged = dict(mixed, nid_1=dict(b["nid_1"], label=a["nid_0"]["label"]))     # the claim fits, s_k does not
    with pytest.raises(ValueError):
        agg.decrypt(forged, dk)


def test_spliced_keys_give_no_value(make_ab):
    kg, clients, agg = make_ab()
    xs = {nid: [1, 2] for nid in kg.lst_nid}
    ys = {nid: [1, 1] for nid in kg.lst_nid}
    k1, k2 = key(kg, ys), key(kg, ys)
    spliced = dict(k1, k_rows=dict(k1["k_rows"], nid_1=k2["k_rows"]["nid_1"]),
                   k_fe=dict(k1["k_fe"], nid_1=k2["k_fe"]["nid_1"]))
    cts = encrypt_all(clients, xs)
    assert agg.decrypt(cts, k1) == agg.decrypt(cts, k2) == 9
    with pytest.raises(ValueError):
        agg.decrypt(cts, spliced)


def test_a_client_encrypts_once_under_a_label(make_ab):
    _, clients, _ = make_ab()
    c = clients["nid_0"]
    c.encrypt([10, 20], "L", attributes=ATTRS["nid_0"])
    with pytest.raises(FEValidationError, match="encrypts once under a label"):
        c.encrypt([11, 20], "L", attributes=ATTRS["nid_0"])


@pytest.mark.parametrize("weights,match", [
    ({"nid_0": [], "nid_1": [1], "nid_2": [1]}, "at least one index"),
    ({"nid_0": {0: 1}, "nid_1": [1], "nid_2": [1]}, "indices from 1"),
    ({"nid_0": [11], "nid_1": [1], "nid_2": [1]}, "bound"),
    ({"nid_0": [1], "nid_1": [1]}, "every client"),
    ({"nid_0": "1", "nid_1": [1], "nid_2": [1]}, "list of weights"),
])
def test_bad_weights_are_refused(make_ab, weights, match):
    kg, _, _ = make_ab()
    with pytest.raises(FEValidationError, match=match):
        key(kg, weights)


def test_limits(make_ab):
    kg, clients, _ = make_ab(max_dim=4)
    with pytest.raises(FEValidationError, match="max_dim"):
        key(kg, {nid: [1] * 5 for nid in kg.lst_nid})
    with pytest.raises(FEValidationError, match="max_dim"):
        clients["nid_0"].encrypt([1] * 5, "r", attributes=["a:b"])
    with pytest.raises(FEValidationError):
        clients["nid_0"].encrypt([101], "r", attributes=["a:b"])
    with pytest.raises(FEValidationError, match="attributes"):
        clients["nid_0"].encrypt([1], "r")
    with pytest.raises(FEValidationError, match="2\\*\\*48"):
        MCFEABUIPFEPairingKeyGenerator({"n": 3, "bound_x": 2**20, "bound_y": 2**20, "max_dim": 2**10})


def test_records_of_another_setup_and_tampered_records(make_ab):
    kg, clients, agg = make_ab()
    kg2, clients2, _ = make_ab()
    xs = {nid: [1, 2] for nid in kg.lst_nid}
    dk = key(kg, {nid: [1, 1] for nid in kg.lst_nid})
    cts = encrypt_all(clients, xs)
    with pytest.raises(FEValidationError, match="pp_binding"):
        agg.decrypt(cts, key(kg2, {nid: [1, 1] for nid in kg.lst_nid}))
    with pytest.raises(FEValidationError):
        agg.decrypt(dict(cts, nid_0=encrypt_all(clients2, xs)["nid_0"]), dk)
    with pytest.raises(FEValidationError, match="c_fe of nid_1"):
        agg.decrypt(dict(cts, nid_1=dict(cts["nid_1"], c_fe=[cts["nid_1"]["c_fe"][0][:-1]] * 2)), dk)
    with pytest.raises(FEValidationError, match="mask_prf"):
        agg.decrypt(dict(cts, nid_1=dict(cts["nid_1"], mask_prf="other")), dk)
    with pytest.raises(FEValidationError, match="attributes_digest"):
        agg.decrypt(dict(cts, nid_1=dict(cts["nid_1"], attributes=["org:A"])), dk)
    with pytest.raises(FEValidationError, match="is the one of"):
        agg.decrypt(dict(cts, nid_1=cts["nid_2"]), dk)
    bad = dict(dk, y=dict(dk["y"], nid_0={"1": "1", "2": "2"}))
    with pytest.raises(FEValidationError, match="index and weight"):      # the public slot shows the weights
        agg.decrypt(cts, bad)
    swapped = dict(dk, k_fe=dict(dk["k_fe"], nid_0=dk["k_fe"]["nid_0"][::-1]))
    with pytest.raises(FEValidationError, match="index and weight"):      # and the index each vector is for
        agg.decrypt(cts, swapped)
    rows = dk["k_rows"]["nid_0"]
    with pytest.raises(FEValidationError, match="attribute"):
        agg.decrypt(cts, dict(dk, k_rows=dict(dk["k_rows"], nid_0=[rows[1], rows[0], rows[2]])))
    with pytest.raises(FEValidationError, match="policy_digest"):
        agg.decrypt(cts, dict(dk, policy_digest="0" * 64))
    with pytest.raises(FEValidationError, match="fusion weight"):
        agg.decrypt(cts, dk, fusion_weight={nid: [1, 2] for nid in kg.lst_nid})
    tampered = dict(kg.get_private_keys("nid_0"), seeds={"nid_1": "zz" * 32, "nid_2": "00" * 32})
    with pytest.raises(FEValidationError, match="hex"):
        MCFEABUIPFEPairing({"id": "nid_0", "keys": {"pp": kg.get_public_parameters(), "sk": tampered}})
    with pytest.raises(FEValidationError, match="is for 'nid_0'"):
        MCFEABUIPFEPairing({"id": "nid_1", "keys": {"pp": kg.get_public_parameters(),
                                                    "sk": kg.get_private_keys("nid_0")}})


def test_a_label_is_reserved_only_by_an_encryption_that_goes_through(make_ab):
    kg, clients, _ = make_ab()
    c = clients["nid_0"]
    with pytest.raises(FEValidationError):
        c.encrypt([1000], "L", attributes=["a:b"])          # out of bounds: refused before the label is taken
    c.encrypt([1], "L", attributes=["a:b"])
    c.encrypt_lst_ndarray([np.array([1.0])], "L", attributes=["a:b"])      # element labels are other labels than "L"
    c.encrypt_lst_ndarray([np.array([1.0, 2.0])], "R", attributes=["a:b"])
    with pytest.raises(FEValidationError, match="once under a label"):
        c.encrypt_lst_ndarray([np.array([1.0, 2.0])], "R", attributes=["a:b"])


# ---------------------------------------------------------------------------
# arrays (the path of the ML adapter)


def test_arrays_with_per_client_attributes(make_ab):
    kg, clients, agg = make_ab()
    clients_p = {nid: MCFEABUIPFEPairing({"id": nid, "precision": 1, "keys": c.keys}) for nid, c in clients.items()}
    agg_p = MCFEABUIPFEPairing({"precision": 1, "keys": {"pp": kg.get_public_parameters()}})
    rng = np.random.default_rng(1)
    arrays = {nid: [rng.integers(-50, 50, size=(2, 2)) / 10, rng.integers(-50, 50, size=3) / 10]
              for nid in kg.lst_nid}
    weights = {"nid_0": [1], "nid_1": [2], "nid_2": [-3]}
    dk = key(kg, weights)
    enc = {nid: clients_p[nid].encrypt_lst_ndarray(arrays[nid], "round-7", attributes=ATTRS[nid])
           for nid in kg.lst_nid}
    agg_p.check_ndarray_ct(enc, label="round-7")
    out = agg_p.decrypt_lst_ndarray_ct(enc, dk=dk, fusion_weight=weights, label="round-7")
    for layer in range(2):
        want = sum(weights[nid][0] * arrays[nid][layer] for nid in kg.lst_nid)
        assert np.allclose(np.asarray(out[layer], dtype=float), want)
    with pytest.raises(FEValidationError, match="claim the label"):
        agg_p.check_ndarray_ct(enc, label="round-8")
    with pytest.raises(FEKeyError, match="index 1 alone"):
        agg_p.decrypt_lst_ndarray_ct(enc, dk=key(kg, {nid: [1, 1] for nid in kg.lst_nid}), label="round-7")
    again = MCFEABUIPFEPairing({"id": "nid_2", "precision": 1, "keys": clients["nid_2"].keys})   # a fresh object
    failing = dict(enc, nid_2=again.encrypt_lst_ndarray(arrays["nid_2"], "round-7", attributes=["region:EU"]))
    with pytest.raises(FEKeyError, match="nid_2"):
        agg_p.decrypt_lst_ndarray_ct(failing, dk=dk, label="round-7")


# ---------------------------------------------------------------------------
# known answers of the building blocks (exponents and the mask PRF; no group element)


Q = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001     # the order of BLS12-381


def _stream(tag: bytes):
    """A deterministic ``draw`` for the known answers: SHAKE-256 of a counter, read to 64 bytes, mod q."""
    counter = [0]

    def draw(count, q=Q):
        out = []
        for _ in range(count):
            data = hashlib.shake_256(tag + counter[0].to_bytes(8, "big")).digest(64)
            counter[0] += 1
            out.append(int.from_bytes(data, "big") % q)
        return out
    return draw


def kat_values() -> dict:
    """The values that ``tests/mcfe/kat/ab_uipfe_v1.json`` records (regenerate with ``python -m
    tests.mcfe.test_ab_uipfe_pairing``)."""
    from pyfe4ai.policy import compile_formula, parse, attribute_to_zq

    draw = _stream(b"PYFE4AI-V10-ABUIPFE-KAT")
    att = SlotIPFE.generate(ab_uipfe.ATT_PUB, ab_uipfe.ATT_PRIV, Q, draw)
    fe = SlotIPFE.generate(ab_uipfe.FE_PUB, ab_uipfe.FE_PRIV, Q, draw)
    msp = compile_formula(parse(POLICY), Q)
    rows_j = [attribute_to_zq(label, Q) for label in msp.row_labels]
    k_rows, k_fe = ab_key_vectors({1: 3, 3: -2}, [draw(1)[0], 0], msp, rows_j, Q, draw)
    attrs_j = [attribute_to_zq(label, Q) for label in sorted(ATTRS["nid_0"])]
    c_rows, c_fe = ab_ct_vectors([5, -7, 9], [draw(1)[0], 0], attrs_j, Q, draw)
    keys = [att.key(p, v, draw(1)[0]) for p, v in k_rows] + [fe.key(*k_fe[i], draw(1)[0]) for i in sorted(k_fe)]
    cts = [att.ciphertext(p, v, draw(1)[0]) for p, v in c_rows] + [fe.ciphertext(p, v, draw(1)[0]) for p, v in c_fe]
    digest = hashlib.sha256(json.dumps([keys, cts]).encode()).hexdigest()
    prf = [hex(mask_prf(bytes(range(32)), "binding-{}".format(i), encode_label("round-{}".format(i)), Q))
           for i in range(3)]
    return {"mask_prf": MASK_PRF, "prf": prf, "exponents_sha256": digest, "key_lengths": [len(k) for k in keys],
            "ct_lengths": [len(c) for c in cts]}


def test_known_answers():
    with open(KAT_FILE, encoding="utf-8") as f:
        expected = json.load(f)
    assert kat_values() == expected["values"]


def test_the_known_answer_vectors_decrypt():
    """The exponent layer alone: the key and ciphertext vectors of the known answers give <x, y> + <s, alpha> per row
    reconstruction, as the scheme's decryption does in the groups."""
    from pyfe4ai.policy import compile_formula, parse, attribute_to_zq

    draw = _stream(b"check")
    att = SlotIPFE.generate(ab_uipfe.ATT_PUB, ab_uipfe.ATT_PRIV, Q, draw)
    fe = SlotIPFE.generate(ab_uipfe.FE_PUB, ab_uipfe.FE_PRIV, Q, draw)
    msp = compile_formula(parse(POLICY), Q)
    alpha, s = draw(2)
    k_rows, k_fe = ab_key_vectors({1: 3, 3: -2}, [alpha, 0], msp, [attribute_to_zq(lb, Q) for lb in msp.row_labels],
                                  Q, draw)
    labels = sorted(ATTRS["nid_0"])
    c_rows, c_fe = ab_ct_vectors([5, -7, 9], [s, 0], [attribute_to_zq(lb, Q) for lb in labels], Q, draw)
    ip = lambda u, v: sum(a * b for a, b in zip(u, v)) % Q   # noqa: E731
    nu = sum(ip(fe.ciphertext(*c_fe[i - 1], draw(1)[0]), fe.key(*k_fe[i], draw(1)[0])) for i in k_fe)
    mu = 0
    for row, w in msp.reconstruction(labels).items():
        pos = labels.index(msp.row_labels[row])
        mu += w * ip(att.ciphertext(*c_rows[pos], draw(1)[0]), att.key(*k_rows[row], draw(1)[0]))
    assert (nu - mu) % Q == (3 * 5 - 2 * 9 + s * alpha) % Q


if __name__ == "__main__":       # regenerate the known answers
    os.makedirs(os.path.dirname(KAT_FILE), exist_ok=True)
    with open(KAT_FILE, "w", encoding="utf-8") as f:
        json.dump({"kat": "pyfe4ai mcfe/ab_uipfe_pairing building blocks, known answers",
                   "generator": "python -m tests.mcfe.test_ab_uipfe_pairing", "values": kat_values()}, f, indent=1)
        f.write("\n")
