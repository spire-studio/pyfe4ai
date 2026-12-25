"""The stateless bounded-collusion schemes ``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive``
(:mod:`pyfe4ai.schemes.bcfe._gvw12`): the field, the parameter bounds against exhaustive enumeration, the
arithmetization of a circuit on shares, correctness, deterministic keys, the records and their checks, the
refusals, the size estimates, a coalition of ``q`` keys against one of more (the attack), and the known answers.
Small circuits and small ``stat_param`` keep the Python backend fast; the adaptive scheme beyond ``q = 1`` runs only
with the native extension."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import os
import pickle
import random
from fractions import Fraction
from pathlib import Path

import pytest

import pyfe4ai
from pyfe4ai import backend
from pyfe4ai.circuits import Builder, DataLayout, Field, KeyLayout, OutputLayout, ParamCircuit
from pyfe4ai.circuits import linear_threshold
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.primitives import bcfe_kem, garbling, gf2k
from pyfe4ai.schemes.bcfe import _gvw12 as core
from pyfe4ai.schemes.bcfe import _gvw12_base as base

NA = "bcfe/gvw12_ristretto255"
AD = "bcfe/gvw12_ristretto255_adaptive"
KAT = Path(__file__).parent / "kat" / "gvw12_kat.json"


def _param_circuit(name, m, n, build, n_out=1):
    b = Builder(m, n)
    for h in build(b):
        b.output(h)
    return ParamCircuit(name, {}, b.build(), KeyLayout([Field("w", m, 1, False)]), DataLayout([Field("x", n, 1, False)]),
                        OutputLayout([Field("y", n_out, 1, False)]))


def parity(n):
    """``XOR_i w_i x_i``: data degree 1."""
    def build(b):
        acc = b.zero
        for i in range(n):
            acc = b.xor(acc, b.and_(b.key(i), b.data(i)))
        return [acc]
    return _param_circuit("selected_parity", n, n, build)


def mixed():
    """Three outputs of data degree 0, 1 and 2, with INV on a data element and a data-only product."""
    def build(b):
        w0, w1, x0, x1, x2 = b.key(0), b.key(1), b.data(0), b.data(1), b.data(2)
        return [b.and_(w0, w1), b.xor(b.inv(x0), b.and_(w0, x1)), b.xor(b.and_(w1, b.and_(x0, x2)), b.and_(x1, x2))]
    return _param_circuit("mixed", 2, 3, build, n_out=3)


def make(tmp_path, scheme, circuit, **options):
    kg, crypto = pyfe4ai.create(scheme, circuit=circuit, cache_dir=str(tmp_path), **options)
    kg.setup()
    return kg, crypto({"keys": {"pp": kg.get_public_parameters()}})


def bits(rng, n):
    return [rng.randint(0, 1) for _ in range(n)]


def shake_rand(tag: bytes):
    """``rand(n)`` reading SHAKE-256(tag) in order (the known answers)."""
    state = {"pos": 0}

    def rand(nbytes: int) -> bytes:
        pos = state["pos"]
        state["pos"] += nbytes
        return hashlib.shake_256(tag).digest(pos + nbytes)[pos:]

    return rand


@contextlib.contextmanager
def fixed_instance_seeds(tag: bytes):
    """The tests' hook of the backend set to a SHAKE-256 stream: the instances' seeds (drawn by the backend
    operations) become deterministic."""
    old = backend._random_override
    backend._random_override = shake_rand(tag)
    try:
        yield
    finally:
        backend._random_override = old


@pytest.fixture(params=["python", "native"])
def backend_name(request):
    try:
        with backend.backend(request.param):
            yield request.param
    except ImportError:
        pytest.skip("the native extension is not built")


def native_or_skip():
    try:
        with backend.backend("native"):
            pass
    except ImportError:
        pytest.skip("the native extension is not built")


# ---------------------------------------------------------------------------
# the field


def test_the_field_polynomials_are_irreducible_and_the_arithmetic_holds():
    rng = random.Random(1)
    for k, poly in gf2k.IRREDUCIBLE.items():
        assert poly.bit_length() - 1 == k and gf2k.is_irreducible(poly)
        for _ in range(20):
            a, b, c = (rng.randrange(1 << k) for _ in range(3))
            assert gf2k.mul(a, b ^ c, k) == gf2k.mul(a, b, k) ^ gf2k.mul(a, c, k)
            if a:
                assert gf2k.mul(a, gf2k.inv(a, k), k) == 1
        points = rng.sample(range(1, 1 << k), min(4, (1 << k) - 1))
        coeffs = [rng.randrange(1 << k) for _ in points]
        values = [gf2k.evaluate(coeffs, x, k) for x in points]
        assert gf2k.interpolate_at_zero(points, values, k) == coeffs[0]
    assert not gf2k.is_irreducible(0b101)  # X^2 + 1 = (X + 1)^2
    assert [gf2k.field_bits_for(n) for n in (1, 2, 3, 255, 256)] == [1, 2, 2, 8, 9]
    with pytest.raises(ValueError):
        gf2k.lagrange_at_zero([1, 1], 4)


# ---------------------------------------------------------------------------
# the parameters


def _exact_gamma(n_inst, size, q, t):
    """Pr[|union of pairwise intersections| > t] for q uniform size-subsets of [N], by enumeration."""
    subsets = list(itertools.combinations(range(n_inst), size))
    bad = 0
    for sets in itertools.product(subsets, repeat=q):
        inter = set()
        for a, b in itertools.combinations(sets, 2):
            inter |= set(a) & set(b)
        bad += len(inter) > t
    return Fraction(bad, len(subsets) ** q)


def _exact_delta(zero_shares, v, q):
    subsets = list(itertools.combinations(range(zero_shares), v))
    bad = 0
    for sets in itertools.product(subsets, repeat=q):
        seen = set()
        for s in sets:
            if seen and set(s) <= seen:
                bad += 1
                break
            seen |= set(s)
    return Fraction(bad, len(subsets) ** q)


@pytest.mark.parametrize("n_inst,t,q,degree", [(7, 2, 2, 1), (9, 2, 2, 2), (6, 1, 3, 1), (7, 1, 3, 2), (8, 2, 3, 1)])
def test_the_key_set_bound_covers_the_exact_probability(n_inst, t, q, degree):
    """Whenever the bound accepts sigma, the exact probability is at most 2^-(sigma+1)."""
    exact = _exact_gamma(n_inst, degree * t + 1, q, t)
    for sigma in range(1, 30):
        if core.gamma_bound_ok(n_inst, t, q, degree, sigma):
            assert exact <= Fraction(1, 2 ** (sigma + 1)), (sigma, exact)
    if q == 2:  # exact for q = 2: accepted exactly up to the largest sigma the probability allows
        allowed = [s for s in range(1, 30) if exact <= Fraction(1, 2 ** (s + 1))]
        assert [s for s in range(1, 30) if core.gamma_bound_ok(n_inst, t, q, degree, s)] == allowed


@pytest.mark.parametrize("zero_shares,v,q", [(6, 3, 2), (7, 2, 3), (8, 3, 3), (6, 2, 4)])
def test_the_zero_sharing_bound_covers_the_exact_probability(zero_shares, v, q):
    exact = _exact_delta(zero_shares, v, q)
    for sigma in range(1, 30):
        if core.delta_bound_ok(zero_shares, v, q, sigma):
            assert exact <= Fraction(1, 2 ** (sigma + 1)), (sigma, exact)


#: Regression of the parameters: a change here changes every record (q, D, sigma) -> (t, N, |Gamma|, S, v, k).
PARAMETERS = {
    (1, 1, 40): (0, 1, 1, 1, 1, 1),
    (2, 1, 8): (4, 12, 5, 12, 5, 4),
    (2, 1, 40): (18, 45, 19, 45, 19, 6),
    (2, 2, 40): (25, 389, 51, 45, 19, 9),
    (3, 1, 40): (29, 420, 30, 129, 24, 9),
    (2, 1, 128): (63, 133, 64, 133, 64, 8),
    (3, 1, 128): (98, 1319, 99, 402, 78, 11),
}


@pytest.mark.parametrize("key", sorted(PARAMETERS))
def test_the_parameters_are_the_recorded_ones_and_minimal(key):
    p = core.choose_parameters(*key)
    assert (p.t, p.n_instances, p.gamma_size, p.zero_shares, p.delta_size, p.field_bits) == PARAMETERS[key]
    core.check_parameters(p)
    q, degree, sigma = key
    if q > 1:
        # one instance fewer, at the same t, misses the bound; likewise one zero-sharing fewer
        assert not core.gamma_bound_ok(p.n_instances - 1, p.t, q, degree, sigma)
        assert not core.delta_bound_ok(p.zero_shares - 1, p.delta_size, q, sigma)
        n = p.n_instances - 1
        with pytest.raises(FEValidationError):
            core.check_parameters(core.Parameters(q, sigma, degree, p.t, n, p.gamma_size, p.zero_shares, p.delta_size,
                                                  gf2k.field_bits_for(n)))


def test_the_parameters_refuse_what_is_out_of_range():
    for args in ((0, 1, 40), (17, 1, 40), (2, 0, 40), (2, 17, 40), (2, 1, 0), (2, 1, 257)):
        with pytest.raises(FEValidationError):
            core.choose_parameters(*args)
    p = core.choose_parameters(2, 1, 8)
    for bad in (core.Parameters(*[p[i] if i != 5 else p.gamma_size + 1 for i in range(9)]),
                core.Parameters(*[p[i] if i != 8 else p.field_bits + 1 for i in range(9)]),
                core.Parameters(*[p[i] if i != 7 else p.delta_size - 1 for i in range(9)])):
        with pytest.raises(FEValidationError):
            core.check_parameters(bad)


# ---------------------------------------------------------------------------
# the degree and the instance circuit


def test_the_data_degree():
    assert core.data_degree(parity(4).circuit) == 1
    assert core.data_degree(mixed().circuit) == 2
    assert core.data_degree(linear_threshold(2, 2, 2).circuit) > core.MAX_DEGREE


def _random_circuit(rng, m, n, gates):
    b = Builder(m, n)
    wires = [b.key(i) for i in range(m)] + [b.data(i) for i in range(n)]
    for _ in range(gates):
        op = rng.choice(("xor", "and", "inv"))
        a, c = rng.choice(wires), rng.choice(wires)
        h = b.inv(a) if op == "inv" else (b.xor(a, c) if op == "xor" else b.and_(a, c))
        if h >= 0:
            wires.append(h)
    outs = [h for h in wires[m:] if h >= 0][-2:]
    for h in outs:
        b.output(h)
    return b.build()


def _reference_g(circuit, w, delta, u, z, k):
    """``C(w, u) + sum_{a in Delta} z_a`` evaluated in GF(2^k) gate by gate (key wires stay bits)."""
    vals = list(w) + list(u)
    for op, a, c in circuit.gates:
        if op == 1:
            vals.append(vals[a] ^ vals[c])
        elif op == 2:
            vals.append(gf2k.mul(vals[a], vals[c], k))
        else:
            vals.append(vals[a] ^ 1)
    out = []
    for o, wire in enumerate(circuit.outputs):
        acc = vals[wire]
        for a in delta:
            acc ^= z[a][o]
        out.append(acc)
    return out


@pytest.mark.parametrize("k", [1, 3, 8])
def test_the_instance_circuit_is_the_arithmetization(k):
    rng = random.Random(k)
    for trial in range(6):
        c = _random_circuit(rng, 2, 3, 12)
        S = 3
        g = core.compile_instance_circuit(c, k, S)
        assert (g.m, g.n, g.n_out) == (c.m + S, k * (c.n + S * c.n_out), k * c.n_out)
        for _ in range(4):
            w = bits(rng, c.m)
            delta = sorted(rng.sample(range(S), rng.randint(1, S)))
            u = [rng.randrange(1 << k) for _ in range(c.n)]
            z = [[rng.randrange(1 << k) for _ in range(c.n_out)] for _ in range(S)]
            kappa = core.key_bits_of(w, delta, S)
            data = [(e >> j) & 1 for e in u + [z[a][o] for a in range(S) for o in range(c.n_out)] for j in range(k)]
            got = g.evaluate_plain(kappa, data)
            want = _reference_g(c, w, delta, u, z, k)
            assert [sum(got[o * k + j] << j for j in range(k)) for o in range(c.n_out)] == want


# ---------------------------------------------------------------------------
# end to end


@pytest.mark.parametrize("data_wires", ["hardwired", "labels"])
@pytest.mark.parametrize("q,circuit", [(1, parity(3)), (2, parity(3)), (2, mixed())], ids=["q1", "q2", "mixed"])
def test_the_non_adaptive_scheme_decrypts_c(tmp_path, backend_name, data_wires, q, circuit):
    rng = random.Random(q)
    kg, crypto = make(tmp_path, NA, circuit, q=q, stat_param=8, data_wires=data_wires)
    ws = [{"w": bits(rng, circuit.circuit.m)} for _ in range(q)]
    keys = [kg.issue_key(w) for w in ws]
    for _ in range(2):
        x = {"x": bits(rng, circuit.circuit.n)}
        ct = crypto.encrypt(x)
        assert len(ct["components"]) == kg.params.n_instances
        for w, key in zip(ws, keys):
            assert crypto.decrypt(ct, key) == circuit.evaluate(w, x)


@pytest.mark.parametrize("circuit", [parity(1), mixed()], ids=["parity1", "mixed"])
def test_the_adaptive_scheme_decrypts_c_with_one_instance(tmp_path, circuit):
    rng = random.Random(5)
    kg, crypto = make(tmp_path, AD, circuit, q=1)
    x = {"x": bits(rng, circuit.circuit.n)}
    ct = crypto.encrypt(x)                        # the ciphertext first: the key comes after it
    w = {"w": bits(rng, circuit.circuit.m)}
    key = kg.issue_key(w)
    assert crypto.decrypt(ct, key) == circuit.evaluate(w, x)


def test_the_adaptive_scheme_with_two_keys_natively(tmp_path):
    native_or_skip()
    with backend.backend("native"):
        rng = random.Random(6)
        circuit = parity(2)
        kg, crypto = make(tmp_path, AD, circuit, q=2, stat_param=4)
        ws = [{"w": [1, 0]}, {"w": [1, 1]}]
        keys = [kg.issue_key(ws[0])]
        x = {"x": bits(rng, 2)}
        ct = crypto.encrypt(x)
        keys.append(kg.issue_key(ws[1]))          # a key after the ciphertext
        for w, key in zip(ws, keys):
            assert crypto.decrypt(ct, key) == circuit.evaluate(w, x)


def test_a_later_key_decrypts_an_older_ciphertext_without_a_claim(tmp_path):
    """The non-adaptive scheme's tables are fixed at setup: a later key works (the docs make no claim for it)."""
    kg, crypto = make(tmp_path, NA, parity(3), q=2, stat_param=8)
    ct = crypto.encrypt({"x": [1, 0, 1]})
    assert crypto.decrypt(ct, kg.issue_key({"w": [1, 1, 1]})) == {"y": 0}


def test_keys_are_deterministic_and_nothing_is_written(tmp_path):
    kg, crypto = make(tmp_path, NA, parity(4), q=2, stat_param=8)
    files = sorted(os.listdir(kg.directory))
    mtimes = [os.stat(os.path.join(kg.directory, f)).st_mtime_ns for f in files]
    a = kg.issue_key({"w": [1, 0, 1, 1]})
    assert kg.issue_key({"w": [1, 0, 1, 1]}) == a                 # GVW12 Sec. 5.2: a PRF on the function
    b = kg.issue_key({"w": [0, 0, 1, 1]})
    assert (a["gamma"], a["delta"]) != (b["gamma"], b["delta"])
    assert len(a["gamma"]) == kg.params.gamma_size and len(a["delta"]) == kg.params.delta_size
    assert sorted(os.listdir(kg.directory)) == files
    assert [os.stat(os.path.join(kg.directory, f)).st_mtime_ns for f in files] == mtimes
    again = type(kg).open(kg.directory)
    assert again.issue_key({"w": [1, 0, 1, 1]}) == a              # the same key after a restart


# ---------------------------------------------------------------------------
# records


def test_the_records_round_trip_through_json_and_pickle(tmp_path):
    kg, crypto = make(tmp_path, NA, mixed(), q=2, stat_param=8, data_wires="labels")
    w, x = {"w": [1, 1]}, {"x": [0, 1, 1]}
    pp, key, ct = (json.loads(json.dumps(r)) for r in (kg.get_public_parameters(), kg.issue_key(w), crypto.encrypt(x)))
    fresh = type(crypto)({"keys": {"pp": pp}})
    assert fresh.decrypt(ct, key) == mixed().evaluate(w, x)
    assert pickle.loads(pickle.dumps(fresh)).decrypt(ct, key) == mixed().evaluate(w, x)


def test_the_checks_of_the_records(tmp_path):
    kg, crypto = make(tmp_path, NA, parity(3), q=2, stat_param=8)
    pp, key = kg.get_public_parameters(), kg.issue_key({"w": [1, 1, 0]})
    ct = crypto.encrypt({"x": [1, 0, 1]})
    cls = type(crypto)
    for field, value in (("q", 3), ("n_instances", pp["n_instances"] + 1), ("kem", "x"), ("degree", 2)):
        bad = dict(pp, **{field: value})
        with pytest.raises(FEValidationError):
            cls({"keys": {"pp": bad}}).encrypt({"x": [1, 0, 1]})
    bad = dict(pp, setup_nonce="00" * 32)
    with pytest.raises(FEValidationError, match="pp_digest"):
        cls({"keys": {"pp": bad}}).encrypt({"x": [0, 0, 0]})
    other_kg, other = make(tmp_path / "other", NA, parity(3), q=2, stat_param=8)
    with pytest.raises(FEValidationError, match="other public parameters"):
        crypto.decrypt(other.encrypt({"x": [1, 0, 1]}), key)
    with pytest.raises(FEKeyError, match="other public parameters"):
        crypto.decrypt(ct, other_kg.issue_key({"w": [1, 1, 0]}))
    for field, value in (("gamma", key["gamma"][::-1]), ("delta", key["delta"][:-1]), ("scheme", AD)):
        with pytest.raises(FEKeyError):
            crypto.decrypt(ct, dict(key, **{field: value}))
    damaged = copy.deepcopy(key)
    scalars = bytearray(base.from_b64(key["scalars"], "scalars"))
    scalars[0] ^= 1
    damaged["scalars"] = base.b64(bytes(scalars))
    with pytest.raises(FESchemeError, match="does not decrypt"):
        crypto.decrypt(ct, damaged)
    for field, value in (("components", ct["components"][:-1]), ("ct_nonce", "zz")):
        with pytest.raises(FEValidationError):
            crypto.decrypt(dict(ct, **{field: value}), key)


def test_a_damaged_component_fails_with_the_one_error(tmp_path):
    """A damaged label gives garbage at one instance of the key; here the interpolated value is not a bit (a fixed
    setup and fixed seeds: with other ones the garbage interpolates to a wrong bit about 2^-k of the time; the outputs
    are not authenticated, as the documentation states)."""
    kg, cls = pyfe4ai.create(NA, circuit=parity(3), q=2, stat_param=8, cache_dir=str(tmp_path))
    kg._setup_with(bytes(32), bytes(range(32)), bytes(range(1, 33)))
    crypto = cls({"keys": {"pp": kg.get_public_parameters()}})
    pp = crypto._pp()
    key = kg.issue_key({"w": [1, 1, 1]})
    with fixed_instance_seeds(b"damaged-seeds"):
        ct = base.encrypt_with(pp, [1, 0, 1], shake_rand(b"damaged"))
    i = key["gamma"][0]
    comp = ct["components"][i]
    label_cts = bytearray(base.from_b64(comp["label_cts"], "label_cts"))
    label_cts[16] ^= 0xFF                         # position (0, 1): the label the key (w_0 = 1) opens
    bad = copy.deepcopy(ct)
    bad["components"][i]["label_cts"] = base.b64(bytes(label_cts))
    with pytest.raises(FESchemeError, match="does not decrypt"):
        crypto.decrypt(bad, key)
    assert crypto.decrypt(ct, key) == {"y": 0}


def test_the_estimates_are_the_record_sizes(tmp_path):
    for scheme, circuit, q in ((NA, mixed(), 2), (NA, parity(2), 1), (AD, parity(1), 1)):
        kg, crypto = make(tmp_path / scheme.replace("/", "_") / str(q), scheme, circuit, q=q, stat_param=8)
        est = kg.estimate()
        ct = crypto.encrypt({"x": [0] * circuit.circuit.n})
        key = kg.issue_key({"w": [1] * circuit.circuit.m})
        comp = ct["components"][0]
        size = sum(len(base.from_b64(v, k)) for k, v in comp.items() if k not in ("instance", "R")) + 32
        assert size == est["component_bytes"]
        assert len(base.from_b64(kg.get_public_parameters()["pks"], "pks")) == est["public_key_bytes"]
        assert (len(base.from_b64(key["scalars"], "s")) + len(base.from_b64(key["r_bits"], "r"))) == est["key_bytes"]


# ---------------------------------------------------------------------------
# refusals


def test_the_refusals(tmp_path):
    with pytest.raises(FEConfigError):
        pyfe4ai.create(NA)
    with pytest.raises(FEValidationError, match="data degree above 16"):
        pyfe4ai.create(NA, circuit=linear_threshold(2, 2, 2))
    with pytest.raises(FEValidationError, match="exceeds max_bytes"):
        pyfe4ai.create(NA, circuit=parity(3), max_bytes=1000)
    with pytest.raises(FEValidationError, match="exceeds max_group_ops"):
        pyfe4ai.create(AD, circuit=parity(3), max_group_ops=1000)
    for options in ({"q": 0}, {"q": 17}, {"stat_param": 0}, {"data_wires": "x"}, {"max_bytes": 0}):
        with pytest.raises(FEValidationError):
            pyfe4ai.create(NA, circuit=parity(3), **options)
    with pytest.raises(FEValidationError, match="standard"):
        pyfe4ai.create(NA, circuit=parity(3), security_profile="standard", stat_param=64)
    kg, _ = pyfe4ai.create(NA, circuit=parity(3), security_profile="standard")
    assert kg.stat_param == 128 and kg.params.n_instances == 133
    assert pyfe4ai.create(NA, circuit=parity(3))[0].stat_param == 40


def test_the_test_hook_is_refused(tmp_path):
    kg, crypto = make(tmp_path, NA, parity(2), q=1)
    old = backend._random_override
    backend._random_override = lambda n: bytes(n)
    try:
        with pytest.raises(FESchemeError, match="test randomness"):
            kg.setup()
        with pytest.raises(FESchemeError, match="test randomness"):
            crypto.encrypt({"x": [1, 1]})
    finally:
        backend._random_override = old


def test_the_bit_encryption_refuses_the_identity_as_a_public_key(tmp_path, backend_name):
    """As the label KEM of the non-adaptive scheme: a table entry that encodes the identity is refused."""
    from pyfe4ai.primitives import bcfe_nc

    kg, crypto = make(tmp_path, AD, parity(1), q=1)
    pp = crypto._pp()
    table = bytearray(pp.table(0))
    for pos in (0, len(table) // 64, len(table) // 32 - 1):
        bad = bytes(table[:32 * pos]) + bytes(32) + bytes(table[32 * (pos + 1):])
        with pytest.raises(ValueError, match="identity"):
            bcfe_nc.encrypt_instance(pp.geo.garbled_encoding, pp.geo.data_wires, pp.digest, bytes(16), 0, b"\x00",
                                     bad, bytes(32))


def test_open_refuses_a_master_key_of_another_setup(tmp_path):
    kg, _ = make(tmp_path / "a", NA, parity(2), q=2, stat_param=8)
    kg2, _ = make(tmp_path / "b", NA, parity(2), q=2, stat_param=8)
    msk = json.loads(Path(kg2.directory, base.MSK_FILE).read_text())
    target = Path(kg.directory, base.MSK_FILE)
    mine = json.loads(target.read_text())
    target.write_text(json.dumps(dict(mine, msk_seed=msk["msk_seed"])))
    with pytest.raises(FEConfigError, match="does not derive"):
        type(kg).open(kg.directory)


# ---------------------------------------------------------------------------
# coalitions: q keys against more


def _broken_instance_shares(pp, ct, key_a, key_b, i, n):
    """Two keys of one SS10 instance: their labels at a key bit where they differ give the garbling's offset, so
    both labels of every key wire; evaluating ``G`` with ``w = e_l`` and an empty ``Delta`` gives the share
    ``mu_l(i + 1)`` (the parity circuit: ``G = u_l``). Returns the ``n`` shares."""
    geo = pp.geo
    nonce = bytes.fromhex(ct["ct_nonce"])
    comp = ct["components"][i]
    actives = []
    for key in (key_a, key_b):
        idx = key["gamma"].index(i)
        per = geo.m_key + 1
        raw = base.from_b64(key["scalars"], "scalars")[32 * per * idx:32 * per * (idx + 1)]
        w = garbling.unpack_bits(base.from_b64(key["w"], "w"), geo.m)
        kappa = core.key_bits_of(w, key["delta"], geo.S)
        labels = bcfe_kem.recover_labels(pp.digest, nonce, i, bytes.fromhex(comp["R"]),
                                         base.from_b64(comp["label_cts"], "l"), raw, kappa)
        actives.append((kappa, [labels[16 * j:16 * (j + 1)] for j in range(geo.m_key + 1)]))
    (ka, la), (kb, lb) = actives
    j = next(j for j in range(geo.m_key) if ka[j] != kb[j])
    offset = bytes(x ^ y for x, y in zip(la[j], lb[j]))
    shares = []
    for l in range(n):
        target = [1 if jj == l else 0 for jj in range(geo.m)] + [0] * geo.S
        key_active = b"".join(la[jj] if target[jj] == ka[jj] else bytes(x ^ y for x, y in zip(la[jj], offset))
                              for jj in range(geo.m_key)) + la[geo.m_key]
        out = garbling.evaluate(geo.garbled_encoding, geo.data_wires, bcfe_kem.instance_salt(pp.digest, nonce, i),
                                base.from_b64(comp["tables"], "t"), base.from_b64(comp["decode"], "d"), key_active,
                                base.from_b64(comp["data_active"], "a"))
        shares.append(sum(b << jj for jj, b in enumerate(garbling.unpack_bits(out, geo.n_o))))
    return shares


def test_q_keys_leave_at_most_t_broken_instances_and_more_keys_recover_x(tmp_path):
    """q = 2, stat_param 8 (N = 12, t = 4, |Gamma| = 5). Two keys: their key sets meet in at most t instances, whose
    shares are consistent with any x. More keys: the instances shared by two keys pass t, and their shares
    interpolate to x."""
    n = 4
    kg, cls = pyfe4ai.create(NA, circuit=parity(n), q=2, stat_param=8, cache_dir=str(tmp_path))
    kg._setup_with(bytes(range(7, 39)), bytes(range(9, 41)), bytes(32))   # fixed: the key sets are a fixed draw
    crypto = cls({"keys": {"pp": kg.get_public_parameters()}})
    pp = crypto._pp()
    t, k = pp.params.t, pp.params.field_bits
    x = [1, 0, 1, 1]
    ct = crypto.encrypt({"x": x})
    rng = random.Random(7)
    masks = []
    while len(masks) < 8:
        m = bits(rng, n)
        if m not in masks and any(m):
            masks.append(m)
    keys = [kg.issue_key({"w": m}) for m in masks]

    def broken(upto):
        owners = {}
        for idx, key in enumerate(keys[:upto]):
            for i in key["gamma"]:
                owners.setdefault(i, []).append(idx)
        return {i: o for i, o in owners.items() if len(o) >= 2}

    # q keys: their sets meet in at most t instances (the event of the bound held), and t points of a polynomial of
    # degree t say nothing of its value at 0
    assert len(broken(2)) <= t
    upto = next(u for u in range(3, len(keys) + 1) if len(broken(u)) >= t + 1)
    assert upto > 2                                              # more than q keys
    pts = dict(list(broken(upto).items())[:t + 1])
    shares = {i: _broken_instance_shares(pp, ct, keys[o[0]], keys[o[1]], i, n) for i, o in pts.items()}
    recovered = [gf2k.interpolate_at_zero([i + 1 for i in shares], [shares[i][l] for i in shares], k) for l in range(n)]
    assert recovered == x


# ---------------------------------------------------------------------------
# known answers


def _kat_case(tmp_path, scheme, circuit, q, sigma, data_wires):
    kg, crypto = pyfe4ai.create(scheme, circuit=circuit, q=q, stat_param=sigma, data_wires=data_wires,
                                cache_dir=str(tmp_path))
    kg._setup_with(bytes(range(32)), bytes(range(32, 64)), bytes(range(64, 96)))
    pp = kg.get_public_parameters()
    w = {"w": [1] * circuit.circuit.m}
    key = kg.issue_key(w)
    parsed = base.parse_pp(pp, scheme, kg.KIND)
    with fixed_instance_seeds(b"PYFE4AI-GVW12-KAT-SEEDS"):
        ct = base.encrypt_with(parsed, [1, 0, 1][:circuit.circuit.n], shake_rand(b"PYFE4AI-GVW12-KAT"))
    crypto = crypto({"keys": {"pp": pp}})
    out = crypto.decrypt(ct, key)

    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    return {"pp_digest": pp["pp_digest"], "key": digest(key), "ct": digest(ct), "y": out}


KAT_CASES = {
    "na_parity3_q2_s4_hardwired": (NA, lambda: parity(3), 2, 4, "hardwired"),
    "na_mixed_q2_s4_labels": (NA, mixed, 2, 4, "labels"),
    "ad_parity1_q1": (AD, lambda: parity(1), 1, 40, "hardwired"),
}


def generate_kat(tmp_path) -> dict:
    return {name: _kat_case(tmp_path / name, s, c(), q, sigma, dw) for name, (s, c, q, sigma, dw) in KAT_CASES.items()}


def test_the_known_answers(tmp_path, backend_name):
    want = json.loads(KAT.read_text())
    assert generate_kat(tmp_path) == want
