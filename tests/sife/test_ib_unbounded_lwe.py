"""sife/ib_unbounded_lwe: the lattice identity-based unbounded IPFE (CT26 Sec. 5), toy only.

Correctness for every length up to max_length over signed inputs; strictness (a key decrypts only its identity and
its length); the two preimage relations of the keys; k_{j,l} shared by every key of a length, T_{l,id} fixed per
identity and length, so keys are linear in y; the coins of T_{l,id} per identity; the checks of digests, parameters,
identities, weights and lengths; the parameter derivation's inequalities; the standard refusal; the parameter
record; the known answers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import pyfe4ai
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.registry import get_scheme
from pyfe4ai.primitives.lattice import ib_unbounded_lwe_params as ibu
from pyfe4ai.primitives.lattice.trapdoor import GADGET_SIGMA
from pyfe4ai.schemes.sife import ib_unbounded_lwe as mod
from pyfe4ai.schemes.sife.ib_unbounded_lwe import SIFEIBUnboundedLWE, SIFEIBUnboundedLWEKeyGenerator

KAT = Path(__file__).parent / "kat" / "ib_unbounded_lwe_v1.json"
CONFIG = {"lwe_n": 4, "max_length": 3, "bound_x": 3, "bound_y": 3}


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _fresh(config=CONFIG, cls=SIFEIBUnboundedLWEKeyGenerator):
    import os
    import tempfile

    old = os.environ.get("PYFE4AI_CACHE_DIR")
    os.environ["PYFE4AI_CACHE_DIR"] = tempfile.mkdtemp()
    try:
        k = cls(config)
        k.setup()
    finally:
        if old is None:
            os.environ.pop("PYFE4AI_CACHE_DIR")
        else:
            os.environ["PYFE4AI_CACHE_DIR"] = old
    return k


@pytest.fixture(scope="module")
def kg():
    return _fresh()


@pytest.fixture(scope="module")
def pp(kg):
    return kg.get_public_parameters()


def _key(kg, identity, y):
    return kg.get_decryption_keys("sid", credentials={"identity": identity, "fusion_weight": y})


def _ip(x, y):
    return sum(a * b for a, b in zip(x, y))


def test_create_and_round_trip_every_length(kg, pp):
    created = pyfe4ai.create("sife/ib_unbounded_lwe", **CONFIG)
    assert created.crypto is SIFEIBUnboundedLWE and isinstance(created.key_generator, SIFEIBUnboundedLWEKeyGenerator)
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp, "sk": kg.get_private_keys()}})
    rnd = random.Random(1)
    for identity in ("alice", "Zoë"):
        for length in (1, 2, 3):
            for _ in range(2):
                x = [rnd.randint(-3, 3) for _ in range(length)]
                y = [rnd.randint(-3, 3) for _ in range(length)]
                ct = fe.encrypt(x, identity=identity)
                assert fe.decrypt(ct, _key(kg, identity, y), y) == _ip(x, y)


def test_extreme_inputs(kg, pp):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    for x, y in (([3, 3, 3], [3, 3, 3]), ([-3, -3, -3], [3, 3, 3]), ([0], [-3]), ([3], [-3])):
        ct = fe.encrypt(x, identity="edge")
        assert fe.decrypt(ct, _key(kg, "edge", y), y) == _ip(x, y)


def test_strict_identity_and_length(kg, pp):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 2], identity="alice")
    with pytest.raises(FESchemeError, match="another identity"):
        fe.decrypt(ct, _key(kg, "bob", [1, 1]), [1, 1])
    with pytest.raises(FESchemeError, match="length"):
        fe.decrypt(ct, _key(kg, "alice", [1, 1, 1]), [1, 1, 1])
    with pytest.raises(FESchemeError, match="length"):
        fe.decrypt(ct, _key(kg, "alice", [1]), [1])


def _matrices(kg, identity):
    pub = kg.pub
    return pub, np.concatenate([pub.A, pub.a_id(mod.identity_bits(identity, kg.pub_seed))], axis=1)


def test_the_keys_solve_their_targets(kg):
    pub, a_ext = _matrices(kg, "alice")
    q, m = kg.params.q, kg.params.m
    for length in (1, 3):
        cols = kg._t_columns("alice", length)
        for j in range(1, length + 1):
            k = np.array(kg._k_jl(j, length), dtype=object)
            big = np.concatenate([pub.B, pub.W + j * pub.G, pub.Y + length * pub.G], axis=1)
            assert ((big.dot(k) - pub.v) % q == 0).all()
            d = np.array(pub.gadget_times(k[m:2 * m]), dtype=object)
            assert ((a_ext.dot(np.array(cols[j - 1], dtype=object)) - d) % q == 0).all()


def test_keys_share_k_and_are_linear_in_y(kg):
    a = _key(kg, "alice", [1, 0, 0])
    b = _key(kg, "alice", [0, 2, -1])
    c = _key(kg, "alice", [1, 2, -1])
    d = _key(kg, "bob", [1, 2, -1])
    assert a["k"] == b["k"] == c["k"] == d["k"]
    assert [int(u) + int(v) for u, v in zip(a["t_y"], b["t_y"])] == [int(w) for w in c["t_y"]]
    assert c["t_y"] != d["t_y"]
    assert kg._k_jl(1, 2) != kg._k_jl(1, 3)


def test_the_coins_of_t_depend_on_the_identity(kg):
    m = kg.params.m
    ta, tb = kg._t_columns("alice", 2), kg._t_columns("bob", 2)
    for ca, cb in zip(ta, tb):
        assert ca[m:] != cb[m:]          # the A_id columns (drawn first) differ
        assert ca[:m] != cb[:m]


def test_digest_and_parameter_checks(kg, pp):
    tampered = dict(pp)
    block = bytearray(bytes.fromhex(pp["A_block"]))
    block[5] ^= 1
    tampered["A_block"] = block.hex()
    with pytest.raises(FEValidationError, match="pp_digest"):
        SIFEIBUnboundedLWE({"keys": {"pp": tampered}})
    with pytest.raises(FEKeyError):
        SIFEIBUnboundedLWE({"keys": {"pp": dict(pp, scheme="sife/ib_lwe")}})
    with pytest.raises(FEKeyError, match="other public parameters"):
        SIFEIBUnboundedLWE({"keys": {"pp": pp, "sk": {"pp_digest": "00" * 32}}})
    resealed = dict(pp, chi2=str(int(pp["chi2"]) - 1))
    resealed["pp_digest"] = mod.pp_digest(resealed)
    with pytest.raises(FEValidationError, match="derived"):
        SIFEIBUnboundedLWE({"keys": {"pp": resealed}})
    other = _fresh()
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1], identity="alice")
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(ct, other.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1]}),
                   [1, 1])
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(dict(ct, pp_digest="11" * 32), _key(kg, "alice", [1, 1]), [1, 1])


def test_weights_plaintexts_and_lengths_are_checked(kg, pp):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1], identity="alice")
    with pytest.raises(FESchemeError, match="weights differ"):
        fe.decrypt(ct, _key(kg, "alice", [1, 1]), [1, 2])
    for bad in ([4], [1, 1, 1, 1], []):
        with pytest.raises(FEValidationError):
            fe.encrypt(bad, identity="alice")
        with pytest.raises(FEValidationError):
            _key(kg, "alice", bad)
    with pytest.raises(FEKeyError):
        fe.decrypt(ct, {}, [1, 1])
    with pytest.raises(FEValidationError):
        fe.decrypt(dict(ct, c0=ct["c0"][:-1]), _key(kg, "alice", [1, 1]), [1, 1])
    with pytest.raises(FEValidationError):
        fe.decrypt(dict(ct, c2=[ct["c2"][0][:-1], ct["c2"][1]]), _key(kg, "alice", [1, 1]), [1, 1])


def test_ciphertext_and_key_integers_have_one_spelling(kg, pp):
    """Integers in ciphertexts and keys are ints or canonical ASCII decimal strings: "+v", " v", "0v", "1_2",
    non-ASCII digits and "-0", which int() reads, are refused (the same rule as sife/kp_ab_lwe)."""
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 2], identity="alice")
    dk = _key(kg, "alice", [1, 1])
    assert fe.decrypt(ct, dk, [1, 1]) == 3
    v = ct["c0"][0]
    arabic = "".join(chr(0x660 + int(d)) for d in v)
    for alt in ("+" + v, " " + v, v + " ", "0" + v, arabic, v[0] + "_" + v[1:]):
        with pytest.raises(FEValidationError, match="canonical"):
            fe.decrypt(dict(ct, c0=[alt] + ct["c0"][1:]), dk, [1, 1])
        with pytest.raises(FEValidationError, match="canonical"):
            fe.decrypt(dict(ct, c1=[alt] + ct["c1"][1:]), dk, [1, 1])
    t = dk["t_y"][0]
    for alt in ("+" + t, "0" + t, "-0" if t == "0" else t + "_0", "\uff11"):
        with pytest.raises(FEValidationError, match="canonical"):
            fe.decrypt(ct, dict(dk, t_y=[alt] + dk["t_y"][1:]), [1, 1])
    with pytest.raises(FEValidationError, match="too long"):       # beyond the interpreter's int-digit limit
        fe.decrypt(ct, dict(dk, t_y=["1" * 5000] + dk["t_y"][1:]), [1, 1])


@pytest.mark.parametrize("identity", ["", "a\u0000b", "e\u0301", "\u200b", None, 7, "x" * 257, "\ud800"])
def test_bad_identities_are_refused_by_the_key_centre(kg, identity):
    with pytest.raises(FEValidationError):
        _key(kg, identity, [1, 1])


@pytest.mark.parametrize("identity", ["", None, 7, "x" * 257, "\ud800"])
def test_bad_identities_are_refused_by_the_encryptor(pp, identity):
    with pytest.raises(FEValidationError):
        SIFEIBUnboundedLWE({"keys": {"pp": pp}}).encrypt([1, 1], identity=identity)


def test_keys_need_credentials_and_setup():
    k = SIFEIBUnboundedLWEKeyGenerator(CONFIG)
    with pytest.raises(FEKeyError):
        k.get_public_parameters()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid", credentials={"identity": "a", "fusion_weight": [1]})
    k.setup()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid")


@pytest.mark.parametrize("bad", [{"lwe_n": 3}, {"max_length": 0}, {"bound_x": -1}, {"lwe_sigma": 0},
                                 {"stat_param": 7}])
def test_bad_configurations(bad):
    with pytest.raises(FEValidationError):
        SIFEIBUnboundedLWEKeyGenerator(dict(CONFIG, **bad))


def test_the_derived_parameters_meet_their_constraints():
    for n, ell, b, kappa in ((4, 3, 3, 8), (16, 8, 8, 16), (8, 1, 0, 12)):
        p = ibu.derive_ib_unbounded_lwe_parameters(n, ell, b, b, 4, kappa)
        g2 = GADGET_SIGMA ** 2
        assert p.tau1 ** 2 == p.sigma_p_b ** 2 + g2 and p.tau2 ** 2 == p.sigma_p_a ** 2 + g2
        assert isinstance(p.tau1, Fraction) and isinstance(p.tau2, Fraction)
        assert p.k == p.q.bit_length() and p.m == 2 * n + n * p.k + p.m_pad
        assert p.m >= (n + 1) * p.k + 2 * kappa + math.ceil(math.log2(n))
        assert float(p.tau2) * math.sqrt(2 * math.pi) >= 20 * max(b, 1) * math.sqrt(ell)
        assert 2 * p.m * p.entropy_bits >= 2 * n * p.k + 2 * 128
        assert p.chi1 >= 2 ** kappa * 4 * p.m and p.chi2 >= 2 ** kappa * 3 * p.m * p.chi1 * float(p.tau1)
        assert p.K == 2 * ell * b * b + 1 and p.q // p.K > 2 ** 20


def test_standard_profile_refuses_and_quotes_the_standard_point():
    with pytest.raises(FEValidationError, match="toy only"):
        pyfe4ai.create("sife/ib_unbounded_lwe", security_profile="standard")
    points = [ibu.ib_unbounded_lwe_standard_point(ell, b, b) for ell in (4, 100) for b in (4, 16)]
    assert all(p["beyond_table"] and p["lwe_n"] == 6144 for p in points)
    assert min(p["log2_q_over_chi"] for p in points) >= 357
    assert min(p["pk_blocks_bytes"] for p in points) > 1.2e12
    assert min(p["ciphertext_bytes_per_coordinate"] for p in points) > 0.3e9
    refused = get_scheme("sife/ib_unbounded_lwe").refused
    for phrase in ("2^357", "n > 6144", "1.2 TB", "0.3 GB per coordinate", "no security proof"):
        assert phrase in refused


def test_not_for_federated_learning(pp):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    for method in (fe.encrypt_lst_ndarray, fe.compute_lst_ndarray_ct, fe.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError, match="identity directory"):
            method([])


def test_the_ml_adapter_refuses_with_the_reason():
    from pyfe4ai.ml import FESchemeWrapper

    with pytest.raises(NotImplementedError, match="no security proof.*identity directory"):
        FESchemeWrapper("sife", "ib_unbounded_lwe", CONFIG)


def test_the_parameter_record_is_reused_for_the_same_configuration():
    a = SIFEIBUnboundedLWEKeyGenerator(CONFIG)
    b = SIFEIBUnboundedLWEKeyGenerator(CONFIG)
    assert a.pub_seed == b.pub_seed and a.params == b.params
    with pytest.warns(Warning):
        c = SIFEIBUnboundedLWEKeyGenerator(dict(CONFIG, bound_x=2))
    assert c.pub_seed != a.pub_seed


def _key_digest(key):
    return hashlib.sha256((",".join(",".join(kj) for kj in key["k"]) + "|" + ",".join(key["t_y"])).encode()
                          ).hexdigest()


def test_known_answers():
    kat = json.loads(KAT.read_text(encoding="utf-8"))
    k = SIFEIBUnboundedLWEKeyGenerator(kat["config"])
    k.pub_seed = kat["pub_seed"]
    k._setup_from(kat["r_seed_a"].encode(), kat["r_seed_b"].encode(), kat["prf_key"].encode())
    pp = k.get_public_parameters()
    assert (pp["q"], pp["m"], pp["pp_digest"]) == (kat["q"], kat["m"], kat["pp_digest"])
    dk2 = k.get_decryption_keys("s", credentials={"identity": kat["identity"], "fusion_weight": kat["y2"]})
    assert _key_digest(dk2) == kat["key2_sha256"]
    dk1 = k.get_decryption_keys("s", credentials={"identity": kat["identity"], "fusion_weight": kat["y1"]})
    assert _key_digest(dk1) == kat["key1_sha256"]
    fe = SIFEIBUnboundedLWE({"keys": {"pp": pp}})
    assert fe.decrypt(kat["ciphertext"], dk1, kat["y1"]) == kat["inner_product"]
