"""Tests of ``sife/ib_pairing`` (ET25 Sec. 3 over ACGU20 Sec. 3.2 Fig. 7 with the encoding of App. C.1).

Besides correctness and the refusals, two checks follow the proof:

* the function encoding of the module (:class:`~pyfe4ai.schemes.sife.ib_pairing.Layout`) meets ACGU20 Def. 3.5 in
  the form the composition needs: for a pair of vectors of ``Z_p^(eta+1)`` that a key may not tell apart (another
  identity, or ``<x0 - x1, y^> = 0 mod p``) the row spaces of ``(C0|K|e_0)`` and ``(C1|K|e_0)`` agree (``w0``
  revealed, as every key of Fig. 7 holds ``k3 = [W_0 k1]_2``), and they differ for a pair the key separates: every
  case for ``p = 3`` and ``eta = 1``, random cases for larger primes;
* the simulator of ET25 Thm. 1 on real elements: a challenge that encrypts ``(x^, 1)`` with ``x^`` fitted to the keys
  asked before it, and keys asked after it with ``t = <x, y> - <x^, y>``, decrypt through the library to the true
  inner products; the real key asked after it does not.
"""

import copy
import json
import os
import random

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai import backend as native_backend  # noqa: E402
from pyfe4ai.core.exceptions import FEKeyError, FESecurityWarning, FEValidationError  # noqa: E402
from pyfe4ai.core.stability import tier  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr  # noqa: E402
from pyfe4ai.schemes.common import acgu20_fig7 as fig7  # noqa: E402
from pyfe4ai.schemes.common.ac_binding import pp_digest  # noqa: E402
from pyfe4ai.schemes.common.ac_codec import serialize_vec  # noqa: E402
from pyfe4ai.schemes.sife import ib_pairing  # noqa: E402
from pyfe4ai.schemes.sife.ib_pairing import Layout, SIFEIBPairing, SIFEIBPairingKeyGenerator  # noqa: E402

pytestmark = pytest.mark.usefixtures("own_parameter_cache")

PP_DOMAIN = b"pyfe4ai/sife/ib-pairing/pp-binding/v1|"
ETA = 4
X, Y = [3, -1, 0, 7], [1, 2, -4, 5]
ALICE, BOB = "alice@example.org", "bob@example.org"
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001


def ip(x, y):
    return sum(a * b for a, b in zip(x, y))


@pytest.fixture
def make():
    def build(**overrides):
        config = {"eta": ETA, "bound_x": 10, "bound_y": 10, "pairing_group_param": GROUP}
        config.update(overrides)
        kg = SIFEIBPairingKeyGenerator(config)
        kg.setup()
        return kg, SIFEIBPairing({"keys": {"pp": kg.get_public_parameters()}})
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
    entry = pyfe4ai.get_scheme("sife/ib_pairing")
    assert entry.status.status == "experimental" and tier("sife/ib_pairing") == "experimental"
    assert entry.has("identity", "pairing") and not entry.has("access_control")
    kg, crypto = pyfe4ai.create("sife/ib_pairing", eta=2, pairing_group_param=GROUP)
    assert (type(kg), crypto) == (SIFEIBPairingKeyGenerator, SIFEIBPairing)
    assert pyfe4ai.list_schemes(capabilities="identity") == ["sife/ib_pairing", "sife/ib_pairing_rom"]


def test_standard_profile_builds_with_the_bls12_381_warning():
    if GROUP != "BLS12-381":
        pytest.skip("the standard profile uses BLS12-381")
    with pytest.warns(FESecurityWarning, match="BLS12-381"):
        kg = SIFEIBPairingKeyGenerator({"eta": 2, "security_profile": "standard"})
    kg.setup()
    assert kg.get_public_parameters()["pairing_group_param"] == "BLS12-381"


@pytest.mark.parametrize("name", ["eta", "bound_x", "bound_y"])
@pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
def test_limits_must_be_positive_ints(name, value):
    with pytest.raises(FEValidationError, match=name):
        SIFEIBPairingKeyGenerator({name: value, "pairing_group_param": GROUP})


def test_the_limits_of_eta_and_of_the_discrete_log():
    SIFEIBPairingKeyGenerator({"eta": 1, "bound_x": 2 ** 18, "bound_y": 2 ** 18, "pairing_group_param": GROUP})
    with pytest.raises(FEValidationError, match="2\\*\\*36"):
        SIFEIBPairingKeyGenerator({"eta": 2, "bound_x": 2 ** 18, "bound_y": 2 ** 18, "pairing_group_param": GROUP})
    with pytest.raises(FEValidationError, match="4096"):
        SIFEIBPairingKeyGenerator({"eta": 4097, "bound_x": 1, "bound_y": 1, "pairing_group_param": GROUP})


# ---------------------------------------------------------------------------
# correctness


def test_decrypts(fixed):
    kg, crypto, ct, dk = fixed
    assert crypto.decrypt(ct, dk) == ip(X, Y)
    assert crypto.decrypt(ct, dk, Y) == ip(X, Y)


def test_random_signed_vectors(make):
    rng = random.Random(2)
    kg, crypto = make(eta=5, bound_x=40, bound_y=40)
    for i in range(10):
        x = [rng.randint(-40, 40) for _ in range(5)]
        y = [rng.randint(-40, 40) for _ in range(5)]
        identity = "client-{}".format(i % 3)
        assert crypto.decrypt(crypto.encrypt(x, identity=identity), key(kg, identity, y)) == ip(x, y)


@pytest.mark.parametrize("sign", [1, -1])
def test_extreme_inner_products(sign, make):
    kg, crypto = make(eta=3, bound_x=7, bound_y=9)
    assert crypto.decrypt(crypto.encrypt([7] * 3, identity=ALICE), key(kg, ALICE, [sign * 9] * 3)) == sign * 189


def test_zero_vectors_and_one_coordinate(make):
    kg, crypto = make(eta=1)
    assert crypto.decrypt(crypto.encrypt([0], identity=ALICE), key(kg, ALICE, [5])) == 0
    assert crypto.decrypt(crypto.encrypt([4], identity=ALICE), key(kg, ALICE, [0])) == 0
    assert crypto.decrypt(crypto.encrypt([-4], identity=ALICE), key(kg, ALICE, [3])) == -12


def test_the_last_coordinate_of_the_key_is_the_prf_s(make):
    """t = <r_id, y> mod p from the PRF: the same for every key of (id, y), linear in y, other per identity;
    the group elements are new for every key (fresh r), and every one decrypts."""
    kg, crypto = make()
    order = kg.order
    k1, k2 = key(kg, ALICE, Y), key(kg, ALICE, Y)
    assert k1["t"] == k2["t"] == str(ip(kg.r_id(ALICE), Y) % order)
    assert k1["k1"] != k2["k1"] and k1["k_id"] != k2["k_id"]
    y2 = [2, 0, 1, -3]
    assert (int(k1["t"]) + int(key(kg, ALICE, y2)["t"])) % order == int(
        key(kg, ALICE, [a + b for a, b in zip(Y, y2)])["t"])
    assert key(kg, BOB, Y)["t"] != k1["t"]
    ct = crypto.encrypt(X, identity=ALICE)
    assert crypto.decrypt(ct, k1) == crypto.decrypt(ct, k2) == ip(X, Y)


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
    pp = kg.get_public_parameters()
    assert list(ct) == ["identity", "c1", "c_x", "pp_binding"]
    assert len(ct["c1"]) == 2 and len(ct["c_x"]) == ETA + 1 and all(len(e) == 3 for e in ct["c_x"])
    assert list(dk) == ["identity", "y", "t", "k1", "k3", "k_id", "pp_binding"]
    assert (len(dk["k1"]), len(dk["k3"]), len(dk["k_id"])) == (3, 2, 2)
    assert len(pp["a"]) == 2 and len(pp["w_a"]) == 2 * ETA + 3
    assert set(kg.msk) == {"g2", "b", "w_b", "prf_key"} and len(kg.msk["w_b"]) == 2 * ETA + 3


def test_the_master_key_is_not_published(fixed):
    kg, crypto, ct, dk = fixed
    text = json.dumps(kg.get_public_parameters())
    assert kg.msk["prf_key"] not in text and all(value not in text for value in kg.msk["b"])


def test_records_round_trip_through_json(fixed):
    kg, crypto, ct, dk = fixed
    pp, ct2, dk2 = (json.loads(json.dumps(item)) for item in (kg.get_public_parameters(), ct, dk))
    assert SIFEIBPairing({"keys": {"pp": pp}}).decrypt(ct2, dk2) == ip(X, Y)


def test_a_power_of_a_ciphertext_is_another_ciphertext_of_the_same_plaintext(fixed):
    """CPA only: ciphertexts can be re-randomised (documented)."""
    kg, crypto, ct, dk = fixed
    group, t = crypto.group, 98765
    power = lambda items: serialize_vec(group, [group.deserialize(i.encode()) ** t for i in items])  # noqa: E731
    moved = dict(ct, c1=power(ct["c1"]), c_x=[power(entry) for entry in ct["c_x"]])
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
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(crypto.encrypt(X, identity=BOB), dict(dk, identity=BOB))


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


def test_the_identity_map(fixed, make):
    kg, crypto, ct, dk = fixed
    binding, order = crypto.pp["pp_binding"], crypto.order
    assert ib_pairing.identity_scalar(binding, ALICE, order) == ib_pairing.identity_scalar(binding, ALICE, order)
    assert ib_pairing.identity_scalar(binding, ALICE, order) != ib_pairing.identity_scalar(binding, BOB, order)
    assert ib_pairing.identity_scalar(binding, ALICE, order) != ib_pairing.identity_scalar("0" * 64, ALICE, order)
    # a known answer: SHAKE-256 of the domain, the length-prefixed binding and identity, 64 bytes, mod r
    import hashlib
    data = b"pyfe4ai/sife/ib-pairing/identity/v1|" + b"\x00\x00\x00\x40" + b"0" * 64 + b"\x00\x00\x00\x02id"
    assert ib_pairing.identity_scalar("0" * 64, "id", BLS_R) == int.from_bytes(
        hashlib.shake_256(data).digest(64), "big") % BLS_R


# ---------------------------------------------------------------------------
# ACGU20 Def. 3.5 for the encoding of the module (App. C.1), w0 revealed, over all of Z_p


def _rank(rows, p):
    rows = [list(r) for r in rows]
    rank, ncols = 0, len(rows[0]) if rows else 0
    for col in range(ncols):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col] % p), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col], p - 2, p)
        rows[rank] = [v * inv % p for v in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] % p:
                f = rows[i][col]
                rows[i] = [(v - f * w) % p for v, w in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def _matrix(layout, columns):
    """The ``(count x len(columns))`` matrix of combinations ``[(variable, coef), ...]``."""
    m = [[0] * len(columns) for _ in range(layout.count)]
    for j, column in enumerate(columns):
        for variable, coef in column:
            m[variable][j] += coef
    return m


def _same_rowspace(a, b, p):
    return _rank(a, p) == _rank(b, p) == _rank(a + b, p)


def _view(layout, x_hat, ident, y_hat, key_ident, p):
    """``(C | K | e_0)`` for a ciphertext of ``(x^, id)`` and a key of ``(y^, id')`` (``K`` left out without
    ``y^``)."""
    columns = layout.ciphertext_columns(x_hat, ident, p)
    if y_hat is not None:
        columns = columns + [layout.key_entry(y_hat, key_ident, p)]
    return _matrix(layout, columns + [[(layout.w0, 1)]])


@pytest.mark.parametrize("p,eta,cases", [(5, 2, 60), (7, 3, 40), (BLS_R, 3, 15)])
def test_the_encoding_meets_def_3_5_with_w0_revealed(p, eta, cases):
    rng = random.Random(p * 31 + eta)
    layout = Layout(eta)
    d = layout.dim
    checked = control = 0
    for _ in range(cases):
        ident, other = rng.randrange(p), rng.randrange(p)
        y_hat = [rng.randrange(p) for _ in range(d)]
        x0 = [rng.randrange(p) for _ in range(d)]
        # same identity, <x0 - x1, y^> = 0 mod p (x1 != x0 when y^ has a nonzero entry)
        delta = [rng.randrange(p) for _ in range(d)]
        nz = next((k for k in range(d) if y_hat[k] % p), None)
        if nz is not None:
            rest = sum(delta[k] * y_hat[k] for k in range(d) if k != nz) % p
            delta[nz] = -rest * pow(y_hat[nz], p - 2, p) % p
        x1 = [(a + b) % p for a, b in zip(x0, delta)]
        assert _same_rowspace(_view(layout, x0, ident, y_hat, ident, p), _view(layout, x1, ident, y_hat, ident, p), p)
        # another identity: any x0, x1
        if other != ident:
            x1_any = [rng.randrange(p) for _ in range(d)]
            assert _same_rowspace(_view(layout, x0, ident, y_hat, other, p),
                                  _view(layout, x1_any, ident, y_hat, other, p), p)
        # no key
        assert _same_rowspace(_view(layout, x0, ident, None, None, p),
                              _view(layout, [rng.randrange(p) for _ in range(d)], ident, None, None, p), p)
        checked += 1
        # control: the same identity and <x0 - x1, y^> != 0 must differ
        if nz is not None:
            bad = list(x1)
            bad[nz] = (bad[nz] + 1) % p
            assert not _same_rowspace(_view(layout, x0, ident, y_hat, ident, p),
                                      _view(layout, bad, ident, y_hat, ident, p), p)
            control += 1
    assert checked == cases and control > 0


def test_the_encoding_meets_def_3_5_exactly_for_p_3():
    """Every identity pair, key vector and plaintext pair for p = 3, eta = 1: the row spaces agree exactly when the
    key may not tell the plaintexts apart (another identity, or <x0 - x1, y^> = 0), and also without a key."""
    import itertools
    p, layout = 3, Layout(1)
    vectors = list(itertools.product(range(p), repeat=layout.dim))
    agree = differ = 0
    for ident, key_ident in itertools.product(range(p), repeat=2):
        for y_hat in vectors:
            for x0, x1 in itertools.product(vectors, repeat=2):
                same = _same_rowspace(_view(layout, list(x0), ident, list(y_hat), key_ident, p),
                                      _view(layout, list(x1), ident, list(y_hat), key_ident, p), p)
                hidden = ident != key_ident or ip([a - b for a, b in zip(x0, x1)], y_hat) % p == 0
                assert same == hidden, (ident, key_ident, y_hat, x0, x1)
                agree, differ = agree + same, differ + (not same)
    for x0, x1 in itertools.product(vectors, repeat=2):
        assert _same_rowspace(_view(layout, list(x0), 0, None, None, p), _view(layout, list(x1), 0, None, None, p), p)
    assert agree and differ


def test_the_encoding_decodes_to_w0_times_the_inner_product():
    """Correctness of C.1 with Decode = (y^, -1): w^T (C|K) d = w0 <x^, y^> for random w."""
    rng = random.Random(9)
    p, layout = BLS_R, Layout(3)
    for _ in range(20):
        ident = rng.randrange(p)
        x_hat = [rng.randrange(p) for _ in range(layout.dim)]
        y_hat = [rng.randrange(p) for _ in range(layout.dim)]
        w = [rng.randrange(p) for _ in range(layout.count)]
        value = lambda column: sum(coef * w[v] for v, coef in column) % p  # noqa: E731
        decoded = (sum(y * value(c) for y, c in zip(y_hat, layout.ciphertext_columns(x_hat, ident, p)))
                   - value(layout.key_entry(y_hat, ident, p))) % p
        assert decoded == w[0] * ip(x_hat, y_hat) % p


# ---------------------------------------------------------------------------
# the simulator of ET25 Thm. 1 on real elements


def _solve(rows, rhs, p, rng):
    """A solution ``x`` of ``rows x = rhs`` mod *p* (rows linearly independent), free entries random."""
    n = len(rows[0])
    aug = [list(r) + [b] for r, b in zip(rows, rhs)]
    pivots, rank = [], 0
    for col in range(n):
        pivot = next((i for i in range(rank, len(aug)) if aug[i][col] % p), None)
        if pivot is None:
            continue
        aug[rank], aug[pivot] = aug[pivot], aug[rank]
        inv = pow(aug[rank][col], p - 2, p)
        aug[rank] = [v * inv % p for v in aug[rank]]
        for i in range(len(aug)):
            if i != rank and aug[i][col] % p:
                f = aug[i][col]
                aug[i] = [(v - f * w) % p for v, w in zip(aug[i], aug[rank])]
        pivots.append(col)
        rank += 1
    x = [rng.randrange(p) for _ in range(n)]
    for i, col in enumerate(pivots):
        x[col] = (aug[i][n] - sum(aug[i][c] * x[c] for c in range(n) if c != col)) % p
    return x


def _inner_key(kg, identity, y, t):
    """The library's key format for ``y^ = (y, t)`` with any ``t`` (the simulator's KGen*_1)."""
    order, layout = kg.order, kg.layout
    ident = ib_pairing.identity_scalar(kg.pp["pp_binding"], identity, order)
    r = int(random_nonzero_zr(kg.group))
    elements = fig7.key_elements(kg.group, kg.msk,
                                 fig7.key_exponents(kg.msk, r, order, [layout.key_entry(y + [t], ident, order)]))
    return dict(key(kg, identity, y), t=str(t % order), k1=elements[0:3], k3=elements[3:5], k_id=elements[5:7])


def test_the_simulator_of_thm_1_decrypts_to_the_true_inner_products(make):
    rng = random.Random(5)
    kg, crypto = make()
    order = kg.order
    r = kg.r_id(ALICE)
    pre = [[1, 2, -1, 0], [0, 3, 3, -2]]                  # keys of id* asked before the challenge
    z_pre = [ip(X, y) for y in pre]
    t_pre = [ip(r, y) % order for y in pre]
    # Enc*: (x^, 1) with <x^, y_i> + t_i = z_i for the keys asked before
    x_hat = _solve(pre, [(z - t) % order for z, t in zip(z_pre, t_pre)], order, rng)
    ident = ib_pairing.identity_scalar(kg.pp["pp_binding"], ALICE, order)
    s = int(random_nonzero_zr(kg.group))
    columns, c1 = fig7.encrypt_columns(kg.group, s, kg.layout.ciphertext_columns(x_hat + [1], ident, order),
                                       lambda i: crypto._w_a[i], crypto._a)
    sim_ct = {"identity": ALICE, "c1": c1, "c_x": columns, "pp_binding": kg.pp["pp_binding"]}
    for y, z in zip(pre, z_pre):
        assert crypto.decrypt(sim_ct, key(kg, ALICE, y)) == z
    # KGen*_1: t = z - <x^, y> for the keys asked after it
    for y in (Y, [3, 3, 3, 3], [0, 0, 1, 0]):
        z = ip(X, y)
        assert crypto.decrypt(sim_ct, _inner_key(kg, ALICE, y, z - ip(x_hat, y))) == z
        # control: the real key (t = <r_id, y>) does not decrypt the simulated ciphertext
        with pytest.raises(ValueError, match="discrete log"):
            crypto.decrypt(sim_ct, key(kg, ALICE, y))
    # keys of other identities are unaffected
    assert crypto.decrypt(crypto.encrypt(X, identity=BOB), key(kg, BOB, Y)) == ip(X, Y)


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
        SIFEIBPairing({"keys": {"pp": dict(pp, eta=5)}})
    for name, value in (("construction", "et25-s3-acgu20-fig7-c1-v0"), ("w_a", pp["w_a"][:-1]),
                        ("a", pp["a"][:1])):
        body = {k: v for k, v in pp.items() if k != "pp_binding"}
        body[name] = value
        body["pp_binding"] = pp_digest(body, PP_DOMAIN)
        with pytest.raises(FEValidationError):
            SIFEIBPairing({"keys": {"pp": body}})
    with pytest.raises(FEKeyError):
        SIFEIBPairing({"keys": {}})


def test_elements_of_the_wrong_group_are_refused(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(dict(ct, c1=dk["k3"]), dk)
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, dict(dk, k1=ct["c_x"][0]))


@pytest.mark.parametrize("field", ["identity", "c1", "c_x", "pp_binding"])
def test_a_ciphertext_without_a_field_is_refused(field, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt({k: v for k, v in ct.items() if k != field}, dk)


@pytest.mark.parametrize("field", ["identity", "y", "t", "k1", "k3", "k_id", "pp_binding"])
def test_a_key_without_a_field_is_refused(field, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, {k: v for k, v in dk.items() if k != field})


@pytest.mark.parametrize("change", [{"c_x": []}, {"c1": "1:x"}, {"identity": 7}])
def test_malformed_ciphertexts_are_refused(change, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(dict(ct, **change), dk)


@pytest.mark.parametrize("change", [{"t": "-1"}, {"t": "01"}, {"t": 5}, {"y": ["1", "2"]}, {"k_id": []}])
def test_malformed_keys_are_refused(change, fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(FEValidationError):
        crypto.decrypt(ct, dict(dk, **change))


def test_a_changed_t_or_y_does_not_decrypt(fixed):
    kg, crypto, ct, dk = fixed
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(ct, dict(dk, t=str((int(dk["t"]) + 1) % kg.order)))
    with pytest.raises(ValueError, match="discrete log"):
        crypto.decrypt(ct, dict(dk, y=["2", "2", "-4", "5"]))


def test_degenerate_public_parameters_are_refused(fixed):
    """[a]_1 holding the identity encrypted to identity elements; sife/ib_pairing_rom refuses such
    parameters too."""
    kg, crypto, ct, dk = fixed
    group = crypto.group
    body = {k: v for k, v in kg.get_public_parameters().items() if k != "pp_binding"}
    body["a"] = serialize_vec(group, [group.init(G1)] * 2)
    body["pp_binding"] = pp_digest(body, PP_DOMAIN)
    with pytest.raises(FEValidationError, match="degenerate"):
        SIFEIBPairing({"keys": {"pp": body}})


def test_an_identity_base_is_refused(fixed):
    kg, crypto, ct, dk = fixed
    one = serialize_vec(crypto.group, [crypto.group.init(G2)] * 2)
    with pytest.raises(FEValidationError, match="identity"):
        crypto.decrypt(ct, dict(dk, k3=one))


def test_keys_need_setup_and_credentials():
    kg = SIFEIBPairingKeyGenerator({"eta": 2, "pairing_group_param": GROUP})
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


def test_the_public_parameters_are_copied(fixed):
    kg, crypto, ct, dk = fixed
    pp = copy.deepcopy(kg.get_public_parameters())
    crypto2 = SIFEIBPairing({"keys": {"pp": pp}})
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
            os.write(write, json.dumps([crypto.encrypt(X, identity=ALICE), key(kg, ALICE, Y)]).encode())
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
    parent_ct, parent_key = crypto.encrypt(X, identity=ALICE), key(kg, ALICE, Y)
    assert child_ct["c1"] != parent_ct["c1"] and child_key["k1"] != parent_key["k1"]
    assert child_key["t"] == parent_key["t"]
    assert crypto.decrypt(child_ct, parent_key) == crypto.decrypt(parent_ct, child_key) == ip(X, Y)


# ---------------------------------------------------------------------------
# known answers (tests/sife/kat/ib_pairing_kat.py)


def _kat():
    from tests.sife.kat import ib_pairing_kat

    if not ib_pairing_kat.STD.exists():
        pytest.skip("no fixture in this tree")
    return ib_pairing_kat, json.loads(ib_pairing_kat.STD.read_text("utf-8"))


def test_known_answers():
    kat, data = _kat()
    assert data["format"] == kat.FORMAT and data["scheme"] == "sife/ib_pairing"
    if not pyfe4ai.primitives.pairing.pairing_backend.pairing_available(data["group"]):
        pytest.skip("the fixture is on {}".format(data["group"]))
    for case in data["cases"]:
        crypto = SIFEIBPairing({"keys": {"pp": case["pp"]}})
        for dk, expected in zip(case["dks"], case["results"]):
            if expected == kat.REFUSED:
                with pytest.raises(FEKeyError):
                    crypto.decrypt(case["ct"], dk)
            else:
                assert crypto.decrypt(case["ct"], dk) == expected
    assert [case["results"] for case in data["cases"]] == [[-67, 0, 10, kat.REFUSED], [5400, kat.REFUSED]]


def test_known_answers_are_reproduced_from_their_seeds():
    kat, data = _kat()
    if GROUP != data["group"]:
        pytest.skip("the fixture is on {}".format(data["group"]))
    assert kat.std_fixture() == data
