"""Tests of ``sife/ib_pairing_rom`` (ET25 Sec. 5 in a type-3 group, random oracle).

Besides correctness and the refusals, three checks follow the proof of ET25 Thm. 3 on real BLS12-381 elements:

* the reduction B2 to DBDH-a12 (Game 3 -> 4): with the oracle programmed as ``H(id)_l = g1^t_l h2^r_l``, keys
  answered as ``(g1^a)^<t, y>`` and the challenge built from ``(g1^a, g2^c, T)``, everything B2 hands the adversary
  is, for ``T = e(g1, g2)^(abc)``, the library's own output byte for byte (with ``s = c``);
* the simulator of Game 5: a challenge that encrypts another ``x^`` (one the keys asked before it cannot tell
  apart) and keys asked after it with the correction of ``KGen*_1`` decrypt, through the library, to ``<x, y>``; the
  uncorrected key reads ``<x^, y>``;
* the hashes of the coordinates: with related coordinates (``H(id)_2 = H(id)_1^2``) a ciphertext alone gives
  ``2 x_1 - x_2``; with the library's hashes it does not.
"""

import base64
import copy
import json
import os
import random

import pytest

import pyfe4ai
from pyfe4ai.primitives.pairing.pairing_backend import pairing_available

if not pairing_available("BLS12-381"):
    pytest.skip("sife/ib_pairing_rom runs on BLS12-381 only", allow_module_level=True)

from pyfe4ai import backend as native_backend  # noqa: E402
from pyfe4ai.core.exceptions import FEKeyError, FESecurityWarning, FEValidationError  # noqa: E402
from pyfe4ai.core.stability import tier  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, multiexp, pair  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt  # noqa: E402
from pyfe4ai.schemes.common.ac_binding import pp_digest  # noqa: E402
from pyfe4ai.schemes.common.ac_codec import serialize_vec  # noqa: E402
from pyfe4ai.schemes.sife import ib_pairing_rom as rom  # noqa: E402
from pyfe4ai.schemes.sife.ib_pairing_rom import SIFEIBPairingROM, SIFEIBPairingROMKeyGenerator  # noqa: E402

pytestmark = [pytest.mark.native, pytest.mark.usefixtures("own_parameter_cache")]

PP_DOMAIN = b"pyfe4ai/sife/ib-pairing-rom/pp-binding/v1|"
ETA = 4
X, Y = [3, -1, 0, 7], [1, 2, -4, 5]
ALICE, BOB = "alice@example.org", "bob@example.org"
#: H(id)_1 for the binding "0" * 64 and the identity "id" (frozen: the hash input and the DST of the construction)
KNOWN_H = "1:hMlTrY4aA/kDeo/z1RBQuAUXR2HNi+CSRiAURFLhy23Z81L1JC3RQTVxAHivJsPJ"


def ip(x, y):
    return sum(a * b for a, b in zip(x, y))


@pytest.fixture
def make():
    def build(**overrides):
        config = {"eta": ETA, "bound_x": 10, "bound_y": 10}
        config.update(overrides)
        kg = SIFEIBPairingROMKeyGenerator(config)
        kg.setup()
        return kg, SIFEIBPairingROM({"keys": {"pp": kg.get_public_parameters()}})
    return build


@pytest.fixture
def fixed(make):
    kg, crypto = make()
    ct = crypto.encrypt(X, identity=ALICE)
    dk = kg.get_decryption_keys("s", credentials={"identity": ALICE, "fusion_weight": Y})
    return kg, crypto, ct, dk


def key(kg, identity, y):
    return kg.get_decryption_keys("s", credentials={"identity": identity, "fusion_weight": y})


# ---------------------------------------------------------------------------
# registry and configuration


def test_registered_as_experimental_with_the_identity_capability():
    entry = pyfe4ai.get_scheme("sife/ib_pairing_rom")
    assert entry.status.status == "experimental" and tier("sife/ib_pairing_rom") == "experimental"
    assert entry.has("identity", "pairing") and not entry.has("access_control")
    kg, crypto = pyfe4ai.create("sife/ib_pairing_rom", eta=2)
    assert (type(kg), crypto) == (SIFEIBPairingROMKeyGenerator, SIFEIBPairingROM)
    assert "sife/ib_pairing_rom" in pyfe4ai.list_schemes(capabilities="identity")


def test_standard_profile_builds_with_the_bls12_381_warning():
    with pytest.warns(FESecurityWarning, match="BLS12-381"):
        kg = SIFEIBPairingROMKeyGenerator({"eta": 2, "security_profile": "standard"})
    kg.setup()
    assert kg.get_public_parameters()["pairing_group_param"] == "BLS12-381"


@pytest.mark.parametrize("group", ["MNT224", "BN254", "SS512", "bls12-381x", 381])
def test_other_groups_are_refused(group):
    with pytest.raises(FEValidationError, match="BLS12-381 only"):
        SIFEIBPairingROMKeyGenerator({"pairing_group_param": group})


@pytest.mark.parametrize("name", ["eta", "bound_x", "bound_y"])
@pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
def test_limits_must_be_positive_ints(name, value):
    with pytest.raises(FEValidationError, match=name):
        SIFEIBPairingROMKeyGenerator({name: value})


def test_the_limits_of_eta_and_of_the_discrete_log():
    SIFEIBPairingROMKeyGenerator({"eta": 1, "bound_x": 2 ** 24, "bound_y": 2 ** 24})
    with pytest.raises(FEValidationError, match="2\\*\\*48"):
        SIFEIBPairingROMKeyGenerator({"eta": 2, "bound_x": 2 ** 24, "bound_y": 2 ** 24})
    with pytest.raises(FEValidationError, match="4096"):
        SIFEIBPairingROMKeyGenerator({"eta": 4097, "bound_x": 1, "bound_y": 1})


# ---------------------------------------------------------------------------
# correctness


def test_decrypts(fixed):
    kg, crypto, ct, dk = fixed
    assert crypto.decrypt(ct, dk) == ip(X, Y)
    assert crypto.decrypt(ct, dk, Y) == ip(X, Y)


def test_random_signed_vectors(make):
    rng = random.Random(1)
    kg, crypto = make(eta=6, bound_x=50, bound_y=50)
    for i in range(12):
        x = [rng.randint(-50, 50) for _ in range(6)]
        y = [rng.randint(-50, 50) for _ in range(6)]
        identity = "client-{}".format(i % 3)
        assert crypto.decrypt(crypto.encrypt(x, identity=identity), key(kg, identity, y)) == ip(x, y)


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_inner_products(sign, make):
    kg, crypto = make(eta=3, bound_x=7, bound_y=9)
    x, y = [7] * 3, [sign * 9] * 3
    assert crypto.decrypt(crypto.encrypt(x, identity=ALICE), key(kg, ALICE, y)) == sign * 189


def test_zero_vectors_and_one_coordinate(make):
    kg, crypto = make(eta=1)
    assert crypto.decrypt(crypto.encrypt([0], identity=ALICE), key(kg, ALICE, [5])) == 0
    assert crypto.decrypt(crypto.encrypt([4], identity=ALICE), key(kg, ALICE, [0])) == 0
    assert crypto.decrypt(crypto.encrypt([-4], identity=ALICE), key(kg, ALICE, [3])) == -12


def test_keys_of_one_identity_are_deterministic_and_combine_linearly(make):
    kg, crypto = make()
    assert key(kg, ALICE, Y) == key(kg, ALICE, Y)
    assert key(kg, ALICE, Y)["sigma"] != key(kg, BOB, Y)["sigma"]
    # r_id is the same for every key of an identity (the proof needs it): kappa is linear in y
    y2 = [2, 0, 1, -3]
    order = kg.order
    k1, k2, k12 = key(kg, ALICE, Y), key(kg, ALICE, y2), key(kg, ALICE, [a + b for a, b in zip(Y, y2)])
    assert (int(k1["kappa"]) + int(k2["kappa"])) % order == int(k12["kappa"])


@pytest.mark.parametrize("threads", [1, 4])
def test_threads_do_not_change_the_result(threads, fixed):
    kg, crypto, ct, dk = fixed
    before = native_backend.get_threads()
    native_backend.set_threads(threads)
    try:
        assert crypto.decrypt(ct, dk) == ip(X, Y)
        assert crypto.decrypt(crypto.encrypt(X, identity=ALICE), dk) == ip(X, Y)
    finally:
        native_backend.set_threads(before)


def test_shapes_and_sizes(fixed):
    kg, crypto, ct, dk = fixed
    assert list(ct) == ["identity", "c", "d", "e", "pp_binding"]
    assert ct["c"].startswith("2:") and ct["d"].startswith("3:") and len(ct["e"]) == ETA
    assert all(item.startswith("3:") for item in ct["e"])
    assert list(dk) == ["identity", "y", "sigma", "kappa", "pp_binding"] and dk["sigma"].startswith("1:")
    assert all(len(base64.b64decode(item[2:])) == 576 for item in [ct["d"]] + ct["e"])    # GT: 576 bytes
    assert len(base64.b64decode(ct["c"][2:])) == 96 and len(base64.b64decode(dk["sigma"][2:])) == 48
    pp = kg.get_public_parameters()
    assert [pp[name][:2] for name in ("g1", "g2", "h1", "h2")] == ["1:", "2:", "2:", "1:"]


def test_the_master_key_is_not_published(fixed):
    kg, crypto, ct, dk = fixed
    pp = kg.get_public_parameters()
    assert set(kg.msk) == {"a", "prf_key"}
    text = json.dumps(pp)
    assert kg.msk["a"] not in text and kg.msk["prf_key"] not in text


def test_records_round_trip_through_json(fixed):
    kg, crypto, ct, dk = fixed
    pp, ct2, dk2 = (json.loads(json.dumps(item)) for item in (kg.get_public_parameters(), ct, dk))
    assert SIFEIBPairingROM({"keys": {"pp": pp}}).decrypt(ct2, dk2) == ip(X, Y)


def test_a_rerandomised_ciphertext_decrypts_to_the_same_value(fixed):
    """The scheme is CPA only: C, D, E can be re-randomised with public values (documented)."""
    kg, crypto, ct, dk = fixed
    group, t = crypto.group, 12345
    bases = crypto.identity_bases(ALICE)
    c = group.deserialize(ct["c"].encode()) * (crypto.g2 ** t)
    d = group.deserialize(ct["d"].encode()) * (crypto.z ** t)
    e = [group.deserialize(item.encode()) * (base ** t) for item, base in zip(ct["e"], bases)]
    moved = dict(ct, c=serialize_vec(group, [c])[0], d=serialize_vec(group, [d])[0], e=serialize_vec(group, e))
    assert moved != ct and crypto.decrypt(moved, dk) == ip(X, Y)


# ---------------------------------------------------------------------------
# identities


def test_a_key_of_another_identity_is_refused(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEKeyError, match="another identity"):
        crypto.decrypt(ct, key(kg, BOB, Y))


def test_a_ciphertext_whose_identity_field_was_changed_does_not_decrypt(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(dict(ct, identity=BOB), key(kg, BOB, Y))


def test_a_key_whose_identity_field_was_changed_does_not_decrypt(fixed):
    kg, crypto, ct, dk = fixed
    bob_ct = crypto.encrypt(X, identity=BOB)
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(bob_ct, dict(dk, identity=BOB))


@pytest.mark.parametrize("bad", [None, "", 7, b"alice", ["alice"], "x" * 257, "\ud800"])
def test_encryption_needs_an_identity(bad, make):
    kg, crypto = make()
    with pytest.raises(FEValidationError, match="identity"):
        crypto.encrypt(X, identity=bad)


@pytest.mark.parametrize("bad", ["é", "a\u0000b", "a​b", "", None, 3])
def test_keys_only_for_identities_the_key_centre_may_add(bad, make):
    kg, crypto = make()
    with pytest.raises(FEValidationError):
        key(kg, bad, Y)


def test_identities_are_case_and_byte_sensitive(make):
    kg, crypto = make()
    ct = crypto.encrypt(X, identity="Alice")
    with pytest.raises(FEKeyError):
        crypto.decrypt(ct, key(kg, "alice", Y))
    assert crypto.decrypt(ct, key(kg, "Alice", Y)) == ip(X, Y)


# ---------------------------------------------------------------------------
# the hash of the identity (independent coordinates)


def test_the_hash_inputs_differ_only_in_the_coordinate(fixed):
    kg, crypto, ct, dk = fixed
    binding = kg.get_public_parameters()["pp_binding"]
    msgs = [rom.h_message(binding, ALICE, coordinate) for coordinate in range(1, ETA + 1)]
    assert len(set(msgs)) == ETA
    assert all(m[:-4] == msgs[0][:-4] for m in msgs) and [m[-4:] for m in msgs] == [
        coordinate.to_bytes(4, "big") for coordinate in range(1, ETA + 1)]
    assert msgs[0] == (len(binding).to_bytes(4, "big") + binding.encode() + len(ALICE).to_bytes(4, "big")
                       + ALICE.encode() + b"\x00\x00\x00\x01")


def test_the_points_of_the_coordinates_are_distinct_and_per_setup(fixed, make):
    kg, crypto, ct, dk = fixed
    points = rom.hash_identity(crypto.group, crypto.pp["pp_binding"], ALICE, ETA)
    assert len({crypto.group.serialize(p) for p in points}) == ETA
    assert points == rom.hash_identity(crypto.group, crypto.pp["pp_binding"], ALICE, ETA)
    other = make()[1]
    assert rom.hash_identity(other.group, other.pp["pp_binding"], ALICE, ETA)[0] != points[0]
    # a known answer of H: RFC 9380 hash_to_curve into G1 of the length-prefixed binding, identity and coordinate
    known = crypto.group.serialize(rom.hash_identity(crypto.group, "0" * 64, "id", 1)[0]).decode()
    msg = b"\x00\x00\x00\x40" + b"0" * 64 + b"\x00\x00\x00\x02id\x00\x00\x00\x01"
    assert rom.DST_H == b"PYFE4AI-V1-IBIPFE-ET25-S5-H_BLS12381G1_XMD:SHA-256_SSWU_RO_"
    assert known == crypto.group.serialize(crypto.group.hash(msg, G1, dst=rom.DST_H)).decode() == KNOWN_H


def _related_hash(group, binding, identity, eta):
    first = group.hash(rom.h_message(binding, identity, 1), G1, dst=rom.DST_H)
    return [first ** (coordinate + 1) for coordinate in range(eta)]


def _two_x1_minus_x2(crypto, ct):
    group = crypto.group
    e1, e2 = (group.deserialize(item.encode()) for item in ct["e"][:2])
    return bounded_discrete_log_gt(group, crypto.gt, (e1 ** 2) / e2, 64)


def test_related_hashes_of_the_coordinates_would_leak_x_without_a_key(make, monkeypatch):
    kg, crypto = make()
    monkeypatch.setattr(rom, "hash_identity", _related_hash)
    leaky = SIFEIBPairingROM({"keys": {"pp": kg.get_public_parameters()}})
    for x in ([3, -1, 0, 7], [-5, 2, 9, 9], [10, 10, -10, 0]):
        assert _two_x1_minus_x2(leaky, leaky.encrypt(x, identity=ALICE)) == 2 * x[0] - x[1]


def test_the_library_hashes_do_not(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(ValueError, match="discrete log"):
        _two_x1_minus_x2(crypto, ct)


# ---------------------------------------------------------------------------
# the proof of ET25 Thm. 3 on real elements


class _Instance:
    """A setup with known exponents: ``a``, ``b``, the oracle programmed as ``H(id)_l = g1^t_l h2^r_l`` and
    ``r_id`` set to the same ``r`` (Game 2), installed into a library key generator and crypto object."""

    def __init__(self, make, monkeypatch, rng):
        self.kg, _ = make()
        group = self.group = self.kg.group
        order = self.order = self.kg.order
        self.g1, self.g2 = group.random(G1), group.random(G2)
        self.a, self.b = rng.randrange(1, order), rng.randrange(1, order)
        h1, h2 = self.g2 ** self.a, self.g1 ** self.b
        g1_s, h2_s = serialize_vec(group, [self.g1, h2])
        g2_s, h1_s = serialize_vec(group, [self.g2, h1])
        body = dict(self.kg.pp, g1=g1_s, g2=g2_s, h1=h1_s, h2=h2_s)
        del body["pp_binding"]
        body["pp_binding"] = pp_digest(body, PP_DOMAIN)
        self.kg.pp = body
        self.kg.msk = dict(self.kg.msk, a=str(self.a))
        self.kg._h = rom._Cache(ETA)
        self.t, self.r = {}, {}

        def program(identity):
            if identity not in self.t:
                self.t[identity] = [rng.randrange(order) for _ in range(ETA)]
                self.r[identity] = [rng.randrange(order) for _ in range(ETA)]
            return self.t[identity], self.r[identity]

        self.program = program

        def hash_identity(group_, binding, identity, eta):
            t, r = program(identity)
            return [multiexp([self.g1, h2], [t_l, r_l], group) for t_l, r_l in zip(t, r)]

        monkeypatch.setattr(rom, "hash_identity", hash_identity)
        monkeypatch.setattr(self.kg, "r_id", lambda identity: program(identity)[1])
        self.crypto = SIFEIBPairingROM({"keys": {"pp": body}})
        self.gt = pair(self.g1, self.g2)

    def ser(self, items):
        return serialize_vec(self.group, items)


def test_the_reduction_b2_hands_out_the_library_s_keys_and_ciphertext(make, monkeypatch):
    rng = random.Random(7)
    inst = _Instance(make, monkeypatch, rng)
    group, order, a = inst.group, inst.order, inst.a
    c = rng.randrange(1, order)
    # the DBDH-a12 instance: (g1, g2, g1^a, g2^a, g1^b, g2^c, T) with T = e(g1, g2)^(abc)
    g1a, g2c = inst.g1 ** a, inst.g2 ** c
    t_real = inst.gt ** (a * inst.b * c % order)
    for identity, y in ((ALICE, Y), (BOB, [0, 1, 0, -1]), (ALICE, [10, -10, 5, 0])):
        t, r = inst.program(identity)
        b2_key = (group.serialize(g1a ** (ip(t, y) % order)).decode(), str(ip(r, y) % order))
        real = key(inst.kg, identity, y)
        assert (real["sigma"], real["kappa"]) == b2_key
    # the challenge: C = g2^c, D = T, E_l = e(g1, g2)^(x_l) e(g1^a, g2^c)^(t_l) T^(r_l)
    t, r = inst.program(ALICE)
    eac = pair(g1a, g2c)
    b2_ct = [g2c, t_real] + [(inst.gt ** (x_l % order)) * (eac ** t_l) * (t_real ** r_l)
                             for x_l, t_l, r_l in zip(X, t, r)]
    monkeypatch.setattr(rom, "random_nonzero_zr", lambda group_: group.init(0, c))
    real_ct = inst.crypto.encrypt(X, identity=ALICE)
    assert [real_ct["c"], real_ct["d"]] + real_ct["e"] == inst.ser(b2_ct)
    assert inst.crypto.decrypt(real_ct, key(inst.kg, ALICE, Y)) == ip(X, Y)
    # control: with a random T the challenge differs from the real one
    t_random = inst.gt ** rng.randrange(order)
    other = [g2c, t_random] + [(inst.gt ** (x_l % order)) * (eac ** t_l) * (t_random ** r_l)
                               for x_l, t_l, r_l in zip(X, t, r)]
    assert inst.ser(other)[1:] != [real_ct["d"]] + real_ct["e"]


def test_the_simulator_of_game_5_decrypts_to_the_true_inner_products(make, monkeypatch):
    rng = random.Random(11)
    inst = _Instance(make, monkeypatch, rng)
    order, a, b = inst.order, inst.a, inst.b
    y_pre = [1, 2, -1, 0]                         # asked before the challenge
    v = [1, 0, 1, 5]                              # <v, y_pre> = 0: x^ = x + v fits the key asked before
    assert ip(v, y_pre) == 0
    x_hat = [xi + vi for xi, vi in zip(X, v)]
    t, r = inst.program(ALICE)
    s, s2 = rng.randrange(1, order), rng.randrange(1, order)
    assert s != s2
    # Enc*: C = g2^s, D = e(g1, g2)^(a b s'), E_l = e(g1, g2)^(x^_l + a s t_l + a b s' r_l)
    sim_ct = {"identity": ALICE, "c": inst.ser([inst.g2 ** s])[0],
              "d": inst.ser([inst.gt ** (a * b * s2 % order)])[0],
              "e": inst.ser([inst.gt ** ((xh + a * s * t_l + a * b * s2 * r_l) % order)
                             for xh, t_l, r_l in zip(x_hat, t, r)]),
              "pp_binding": inst.kg.pp["pp_binding"]}
    pre = key(inst.kg, ALICE, y_pre)
    assert inst.crypto.decrypt(sim_ct, pre) == ip(X, y_pre)
    inv = pow(s2 - s, -1, order)
    for y_post in (Y, [3, 3, 3, 3], [0, 0, 1, 0]):
        delta = ip(x_hat, y_post) - ip(X, y_post)
        assert delta != 0
        sigma = inst.g1 ** ((a * ip(t, y_post) - delta * inv) % order)
        kappa = (ip(r, y_post) + delta * inv * pow(a * b, -1, order)) % order
        post = dict(key(inst.kg, ALICE, y_post), sigma=inst.ser([sigma])[0], kappa=str(kappa))
        assert inst.crypto.decrypt(sim_ct, post) == ip(X, y_post)
        # control: the real key, without the correction of KGen*_1, reads the x^ the simulated ciphertext encodes
        assert inst.crypto.decrypt(sim_ct, key(inst.kg, ALICE, y_post)) == ip(x_hat, y_post) != ip(X, y_post)


# ---------------------------------------------------------------------------
# refusals


@pytest.mark.parametrize("bad", [[11, 0, 0, 0], [0, 0, 0], [0.5, 0, 0, 0], [True, 0, 0, 0]])
def test_plaintexts_out_of_bounds_are_refused(bad, make):
    kg, crypto = make()
    with pytest.raises(FEValidationError):
        crypto.encrypt(bad, identity=ALICE)


@pytest.mark.parametrize("bad", [[11, 0, 0, 0], [0, 0, 0], ["1", 0, 0, 0]])
def test_weights_out_of_bounds_are_refused(bad, make):
    kg, crypto = make()
    with pytest.raises(FEValidationError):
        key(kg, ALICE, bad)


def test_a_wrong_fusion_weight_is_refused(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError, match="fusion weight"):
        crypto.decrypt(ct, dk, [0, 0, 0, 1])


def test_objects_of_another_setup_are_refused(fixed, make):
    kg, crypto, ct, dk = fixed
    kg2, crypto2 = make()
    with pytest.raises(FEValidationError, match="other public parameters"):
        crypto2.decrypt(ct, key(kg2, ALICE, Y))
    with pytest.raises(FEValidationError, match="other public parameters"):
        crypto.decrypt(ct, key(kg2, ALICE, Y))


def test_public_parameters_are_checked(fixed):
    kg, crypto, ct, dk = fixed
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError, match="pp_binding"):
        SIFEIBPairingROM({"keys": {"pp": dict(pp, eta=5)}})
    for name, value in (("construction", "et25-s5-type3-g1keys-v0"), ("pairing_group_param", "BN254")):
        body = {k: v for k, v in pp.items() if k != "pp_binding"}
        body[name] = value
        body["pp_binding"] = pp_digest(body, PP_DOMAIN)
        with pytest.raises(FEValidationError, match="construction|BLS12-381 only"):
            SIFEIBPairingROM({"keys": {"pp": body}})
    with pytest.raises(FEKeyError):
        SIFEIBPairingROM({"keys": {}})


@pytest.mark.parametrize("name,kind", [("g1", G1), ("h2", G1), ("g2", G2), ("h1", G2)])
def test_degenerate_public_parameters_are_refused(name, kind, fixed):
    kg, crypto, ct, dk = fixed
    group = crypto.group
    body = {k: v for k, v in kg.get_public_parameters().items() if k != "pp_binding"}
    body[name] = serialize_vec(group, [group.init(kind)])[0]
    body["pp_binding"] = pp_digest(body, PP_DOMAIN)
    with pytest.raises(FEValidationError, match="degenerate"):
        SIFEIBPairingROM({"keys": {"pp": body}})


def test_elements_of_the_wrong_group_are_refused(fixed):
    kg, crypto, ct, dk = fixed
    pp = kg.get_public_parameters()
    with pytest.raises(FEValidationError):
        crypto.decrypt(dict(ct, c=pp["h2"]), dk)
    with pytest.raises(FEValidationError, match="GT"):
        crypto.decrypt(dict(ct, d=pp["h2"]), dk)
    with pytest.raises(FEValidationError, match="GT"):
        crypto.decrypt(dict(ct, e=[pp["g1"]] * ETA), dk)
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, dict(dk, sigma=pp["h1"]))


@pytest.mark.parametrize("field", ["identity", "c", "d", "e", "pp_binding"])
def test_a_ciphertext_without_a_field_is_refused(field, fixed):
    kg, crypto, ct, dk = fixed
    broken = {k: v for k, v in ct.items() if k != field}
    with pytest.raises(FEValidationError):
        crypto.decrypt(broken, dk)


@pytest.mark.parametrize("field", ["identity", "y", "sigma", "kappa", "pp_binding"])
def test_a_key_without_a_field_is_refused(field, fixed):
    kg, crypto, ct, dk = fixed
    broken = {k: v for k, v in dk.items() if k != field}
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, broken)


@pytest.mark.parametrize("change", [
    {"e": []}, {"e": "3:x"}, {"identity": 7}, {"identity": ["alice"]},
])
def test_malformed_ciphertexts_are_refused(change, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(dict(ct, **change), dk)


@pytest.mark.parametrize("change", [
    {"kappa": "-1"}, {"kappa": "01"}, {"kappa": 5}, {"y": ["1", "2"]}, {"y": ["11", "0", "0", "0"]},
])
def test_malformed_keys_are_refused(change, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, dict(dk, **change))


def test_a_changed_kappa_or_y_does_not_decrypt(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(ct, dict(dk, kappa=str((int(dk["kappa"]) + 1) % kg.order)))
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(ct, dict(dk, y=["2", "2", "-4", "5"]))


def test_keys_need_setup_and_credentials():
    kg = SIFEIBPairingROMKeyGenerator({"eta": 2})
    with pytest.raises(FEKeyError, match="setup"):
        key(kg, ALICE, [1, 1])
    kg.setup()
    with pytest.raises(FEKeyError, match="credentials"):
        kg.get_decryption_keys("s")
    assert kg.get_private_keys("nid") is None


def test_the_ndarray_helpers_are_not_implemented(fixed):
    kg, crypto, ct, dk = fixed
    for method in (crypto.encrypt_lst_ndarray, crypto.compute_lst_ndarray_ct, crypto.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError):
            method([])


def test_the_identity_caches_stay_small(make):
    kg, crypto = make(eta=1)
    for i in range(rom.MAX_CACHED_IDENTITIES + 5):
        crypto.encrypt([1], identity="id-{}".format(i))
        key(kg, "id-{}".format(i), [1])
    assert len(crypto._bases) <= rom.MAX_CACHED_IDENTITIES and len(kg._h) <= rom.MAX_CACHED_IDENTITIES


@pytest.mark.parametrize("eta,identities", [(1, 64), (100, 64), (101, 63), (4096, 1)])
def test_the_caches_are_bounded_by_elements(eta, identities):
    """Before the bound, 64 identities of eta GT elements each were about 151 MB at eta = 4096."""
    assert rom._capacity(eta) == identities and rom._capacity(eta) * eta <= max(eta, rom.MAX_CACHED_ELEMENTS)


def test_the_public_parameters_are_copied(fixed):
    kg, crypto, ct, dk = fixed
    pp = copy.deepcopy(kg.get_public_parameters())
    crypto2 = SIFEIBPairingROM({"keys": {"pp": pp}})
    pp["eta"] = 99
    assert crypto2.decrypt(ct, dk) == ip(X, Y)


# ---------------------------------------------------------------------------
# fork: no randomness is shared with a forked child


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_a_forked_child_draws_its_own_randomness(fixed):
    kg, crypto, ct, dk = fixed
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        try:
            child_ct = crypto.encrypt(X, identity=ALICE)
            child_key = key(kg, ALICE, Y)
            os.write(write, json.dumps([child_ct, child_key]).encode())
        except BaseException as exc:  # noqa: BLE001
            os.write(write, json.dumps({"error": type(exc).__name__}).encode())
        os._exit(0)
    os.close(write)
    chunks = []
    while True:
        chunk = os.read(read, 1 << 16)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read)
    os.waitpid(pid, 0)
    child = json.loads(b"".join(chunks))
    assert not isinstance(child, dict), child
    child_ct, child_key = child
    parent_ct = crypto.encrypt(X, identity=ALICE)
    assert child_ct["c"] != parent_ct["c"] and child_ct["d"] != parent_ct["d"]
    assert child_key == key(kg, ALICE, Y)           # keys are deterministic per identity and y
    assert crypto.decrypt(child_ct, dk) == ip(X, Y)


# ---------------------------------------------------------------------------
# known answers (tests/sife/kat/ib_pairing_kat.py)


def _kat():
    from tests.sife.kat import ib_pairing_kat

    if not ib_pairing_kat.ROM.exists():
        pytest.skip("no fixture in this tree")
    return ib_pairing_kat, json.loads(ib_pairing_kat.ROM.read_text("utf-8"))


def test_known_answers():
    kat, data = _kat()
    assert data["format"] == kat.FORMAT and data["scheme"] == "sife/ib_pairing_rom"
    for case in data["cases"]:
        crypto = SIFEIBPairingROM({"keys": {"pp": case["pp"]}})
        for dk, expected in zip(case["dks"], case["results"]):
            if expected == kat.REFUSED:
                with pytest.raises(FEKeyError):
                    crypto.decrypt(case["ct"], dk)
            else:
                assert crypto.decrypt(case["ct"], dk) == expected
    assert [case["results"] for case in data["cases"]] == [[-67, 0, 10, kat.REFUSED], [5400, kat.REFUSED]]


def test_known_answers_are_reproduced_from_their_seeds():
    kat, data = _kat()
    assert kat.rom_fixture() == data
