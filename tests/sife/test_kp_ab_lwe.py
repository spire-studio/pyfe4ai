"""sife/kp_ab_lwe: the lattice key-policy attribute-based IPFE (PD21 Sec. 4 with BGG+14), toy only.

Correctness for policies over signed inputs; refusal of keys whose policy the labels do not satisfy, of policies too
deep or naming labels outside the universe; the keys solve (A | B_f) sk = D y; one R_f per policy, so keys are linear
in y; the checks of digests, parameters, labels, weights and ciphertext fields; the parameter derivation's
inequalities; the standard refusal; the ML refusal; the parameter record; the known answers."""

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
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.registry import get_scheme
from pyfe4ai.policy.encoding import parse
from pyfe4ai.primitives.lattice import kp_ab_lwe_params as kpp
from pyfe4ai.primitives.lattice.bgg_eval import eval_pk
from pyfe4ai.primitives.lattice.trapdoor import GADGET_SIGMA
from pyfe4ai.schemes.sife import kp_ab_lwe as mod
from pyfe4ai.schemes.sife.kp_ab_lwe import SIFEKPABLWE, SIFEKPABLWEKeyGenerator

KAT = Path(__file__).parent / "kat" / "kp_ab_lwe_v1.json"
UNIVERSE = ["org:x", "role:a", "role:b"]
CONFIG = {"universe": UNIVERSE, "lwe_n": 4, "max_depth": 2, "eta": 2, "bound_x": 3, "bound_y": 3}


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _fresh(config=CONFIG, cls=SIFEKPABLWEKeyGenerator):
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


def _key(kg, policy, y):
    return kg.get_decryption_keys("sid", credentials={"policy": policy, "fusion_weight": y})


def _ip(x, y):
    return sum(a * b for a, b in zip(x, y))


POLICIES = [
    ("role:a", ["role:a"], True),
    ("and(role:a, org:x)", ["org:x", "role:a"], True),
    ("and(role:a, org:x)", ["role:a"], False),
    ("or(role:b, and(role:a, org:x))", ["org:x", "role:a"], True),
    ("or(role:b, and(role:a, org:x))", ["org:x"], False),
    ("1of(org:x, role:a, role:b)", ["role:b"], True),
    ("2of(role:a, role:b)", ["role:b"], False),
    ("2of(role:a, role:b)", ["role:a", "role:b"], True),
    ("and(org:x, role:a, role:b)", ["org:x", "role:a", "role:b"], True),
    ("role:b", [], False),
]


def test_create_and_round_trip(kg, pp):
    created = pyfe4ai.create("sife/kp_ab_lwe", **CONFIG)
    assert created.crypto is SIFEKPABLWE and isinstance(created.key_generator, SIFEKPABLWEKeyGenerator)
    fe = SIFEKPABLWE({"keys": {"pp": pp, "sk": kg.get_private_keys()}})
    rnd = random.Random(1)
    for policy, labels, ok in POLICIES:
        x = [rnd.randint(-3, 3) for _ in range(2)]
        y = [rnd.randint(-3, 3) for _ in range(2)]
        ct = fe.encrypt(x, attributes=labels)
        assert ct["attributes"] == sorted(labels)
        if ok:
            assert fe.decrypt(ct, _key(kg, policy, y), y) == _ip(x, y)
        else:
            with pytest.raises(FESchemeError, match="do not satisfy"):
                fe.decrypt(ct, _key(kg, policy, y), y)


def test_extreme_inputs(kg, pp):
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    for x, y in (([3, 3], [3, 3]), ([-3, -3], [3, 3]), ([0, 0], [-3, 3]), ([3, -3], [-3, 3])):
        ct = fe.encrypt(x, attributes={"role:a", "org:x"})
        assert fe.decrypt(ct, _key(kg, "and(role:a, org:x)", y), y) == _ip(x, y)


def test_policies_are_checked(kg):
    with pytest.raises(FEValidationError, match="not in the universe"):
        _key(kg, "and(role:a, role:z)", [1, 1])
    with pytest.raises(FEValidationError, match="depth 3"):
        _key(kg, "and(org:x, or(role:a, and(role:b, org:x)))", [1, 1])
    with pytest.raises(FEValidationError):
        _key(kg, "and(role:a", [1, 1])
    with pytest.raises(FEValidationError):
        _key(kg, 7, [1, 1])
    with pytest.raises(FEValidationError, match="entry"):
        kg.get_decryption_keys("s", credentials={"policy": "role:a"})


def _bf(kg, policy):
    circuit = mod.policy_circuit(parse(policy), kg.universe, kg.params.max_depth)
    return eval_pk(circuit, kg.pub.Bs, kg.pub.layout)


def test_the_keys_solve_their_targets(kg):
    q = kg.params.q
    for policy in ("role:a", "or(role:b, and(role:a, org:x))"):
        for y in ([1, 0], [2, -3]):
            sk = np.array([int(v) for v in _key(kg, policy, y)["sk"]], dtype=object)
            big = np.concatenate([kg.pub.A, _bf(kg, policy)], axis=1)
            assert ((big.dot(sk) - kg.pub.D.dot(np.array(y, dtype=object))) % q == 0).all()


def test_one_r_f_per_policy_so_keys_are_linear_in_y(kg):
    a = _key(kg, "and(role:a, org:x)", [1, 0])
    b = _key(kg, "and(role:a, org:x)", [0, 2])
    c = _key(kg, "and(role:a, org:x)", [1, 2])
    d = _key(kg, "and(org:x, role:a)", [1, 2])            # another formula, another B_f
    assert [int(u) + int(v) for u, v in zip(a["sk"], b["sk"])] == [int(w) for w in c["sk"]]
    assert _key(kg, "and(role:a, org:x)", [1, 2]) == c
    assert c["sk"] != d["sk"]


def test_digest_and_parameter_checks(kg, pp):
    tampered = dict(pp)
    block = bytearray(bytes.fromhex(pp["A_block"]))
    block[5] ^= 1
    tampered["A_block"] = block.hex()
    with pytest.raises(FEValidationError, match="pp_digest"):
        SIFEKPABLWE({"keys": {"pp": tampered}})
    with pytest.raises(FEKeyError):
        SIFEKPABLWE({"keys": {"pp": dict(pp, scheme="sife/kp_ab_pairing")}})
    with pytest.raises(FEKeyError, match="other public parameters"):
        SIFEKPABLWE({"keys": {"pp": pp, "sk": {"pp_digest": "00" * 32}}})
    for field, value in (("tau", str(int(pp["tau"]) - 1)), ("universe", ["role:a", "org:x"]),
                         ("universe", ["org:x", "org:x"]), ("max_depth", 9), ("universe", "org:x")):
        resealed = dict(pp, **{field: value})
        resealed["pp_digest"] = mod.pp_digest(resealed)
        with pytest.raises(FEValidationError):
            SIFEKPABLWE({"keys": {"pp": resealed}})
    other = _fresh()
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1], attributes=["role:a"])
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(ct, other.get_decryption_keys("s", credentials={"policy": "role:a", "fusion_weight": [1, 1]}),
                   [1, 1])
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(dict(ct, pp_digest="11" * 32), _key(kg, "role:a", [1, 1]), [1, 1])


def test_inputs_are_checked(kg, pp):
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1], attributes=["role:a"])
    dk = _key(kg, "role:a", [1, 1])
    with pytest.raises(FESchemeError, match="weights differ"):
        fe.decrypt(ct, dk, [1, 2])
    for bad in ([4, 0], [1, 1, 1], [1]):
        with pytest.raises(FEValidationError):
            fe.encrypt(bad, attributes=["role:a"])
        with pytest.raises(FEValidationError):
            _key(kg, "role:a", bad)
    for bad in (None, "role:a", ["role:z"], [7]):
        with pytest.raises(FEValidationError):
            fe.encrypt([1, 1], attributes=bad)
    with pytest.raises(FEKeyError):
        fe.decrypt(ct, {}, [1, 1])
    m, q = kg.params.m, kg.params.q
    bad_cts = [dict(ct, c0=ct["c0"][:-1]), dict(ct, c=ct["c"][:-1]), dict(ct, c=[ct["c"][0][:-1]] + ct["c"][1:]),
               dict(ct, ct2=ct["ct2"] + ["0"]), dict(ct, c0=[str(q)] + ct["c0"][1:]), dict(ct, c0="12"),
               dict(ct, attributes=["role:a", "role:a"]), dict(ct, attributes=["role:z"]), dict(ct, attributes="r"),
               {k: v for k, v in ct.items() if k != "c"}]
    for bad in bad_cts:
        with pytest.raises(FEValidationError):
            fe.decrypt(bad, dk, [1, 1])
    for bad in (dict(dk, sk=dk["sk"][:-1]), dict(dk, sk=[True] + dk["sk"][1:]), dict(dk, policy=7),
                dict(dk, policy='["leaf","role:z"]'), {k: v for k, v in dk.items() if k != "sk"}):
        with pytest.raises(FEValidationError):
            fe.decrypt(ct, bad, [1, 1])
    assert len(ct["c"]) == len(UNIVERSE) and all(len(row) == m for row in ct["c"])


def test_a_key_of_another_policy_with_the_ciphertexts_labels_swapped_is_refused(kg, pp):
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1], attributes=["role:b"])
    with pytest.raises(FESchemeError, match="do not satisfy"):
        fe.decrypt(ct, _key(kg, "role:a", [1, 1]), [1, 1])
    # the labels are a claim: relabelled ciphertexts decrypt to noise, not <x, y> = 2 (at random 1 in K each)
    outs = [fe.decrypt(dict(fe.encrypt([1, 1], attributes=["role:b"]), attributes=["role:a"]),
                       _key(kg, "role:a", [1, 1]), [1, 1]) for _ in range(4)]
    assert outs.count(2) < 4


def test_keys_need_credentials_and_setup():
    k = SIFEKPABLWEKeyGenerator(CONFIG)
    with pytest.raises(FEKeyError):
        k.get_public_parameters()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid", credentials={"policy": "role:a", "fusion_weight": [1, 1]})
    k.setup()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid")
    with pytest.raises(FEConfigError, match="universe"):
        SIFEKPABLWEKeyGenerator({"lwe_n": 4})


@pytest.mark.parametrize("bad", [{"lwe_n": 3}, {"max_depth": -1}, {"max_depth": 9}, {"eta": 0}, {"bound_x": -1},
                                 {"lwe_sigma": 0}, {"lwe_sigma": 2 ** 32 + 1}, {"stat_param": 7}, {"universe": []},
                                 {"universe": "role:a"},
                                 {"universe": ["bad label"]}, {"universe": ["r:%d" % i for i in range(65)]}])
def test_bad_configurations(bad):
    with pytest.raises(FEValidationError):
        SIFEKPABLWEKeyGenerator(dict(CONFIG, **bad))


def test_the_derived_parameters_meet_their_constraints():
    from pyfe4ai.primitives.lattice.bgg_eval import level_factor

    for n, d, ell, b, kappa in ((4, 0, 2, 3, 8), (4, 2, 2, 3, 16), (8, 2, 4, 8, 16), (8, 1, 1, 0, 12)):
        p = kpp.derive_kp_ab_lwe_parameters(n, 3, d, ell, b, b, 4, kappa)
        g2 = GADGET_SIGMA ** 2
        assert p.rho ** 2 == p.sigma_p ** 2 + g2 and isinstance(p.rho, Fraction)
        assert p.k == p.q.bit_length() and p.m == 2 * n + n * p.k + p.m_pad
        assert p.m_pad >= (n + 1) * p.k + 2 * kappa + math.ceil(math.log2(n)) + 2 * math.log2(64 * p.m)
        gamma = 20 * math.sqrt(p.m) * level_factor(n, p.k, p.m) ** d          # BGG+14 Lemma 2.5
        assert math.isclose(p.gamma_s, gamma)
        assert float(p.rho) ** 2 >= 2 * float(g2) * (1 + gamma ** 2) + float(g2)
        assert float(p.rho) * math.sqrt(2 * math.pi) >= 20 * max(b, 1) * math.sqrt(ell)
        assert p.m * p.entropy_bits >= 2 * n * p.k + 2 * 128
        tail = max(12, math.sqrt(2 * math.log(2) * (kappa + math.log2(ell) + 1)))
        assert p.tau >= 2 ** kappa * math.sqrt(ell) * tail * 4 * float(p.rho) * math.sqrt(p.m) * gamma
        assert p.K == 2 * ell * b * b + 1 and p.q // p.K > 2 * 12 * p.tau * max(b, 1) * math.sqrt(ell)


def test_large_configurations_derive_without_overflow():
    p = kpp.derive_kp_ab_lwe_parameters(16, 1, 8, 4, 8, 8, 4, 256)
    assert p.q.bit_length() == p.k and p.tau.bit_length() > 512          # tau^2 beyond the range of a float
    assert all(kpp.kp_ab_lwe_standard_point(1, d, 1, 1, 1)["beyond_table"] for d in (7, 8))


def test_log2_theta_and_pythagorean_width():
    from pyfe4ai.primitives.lattice.ib_lwe_params import theta
    from pyfe4ai.primitives.lattice.ib_unbounded_lwe_params import pythagorean_width as old

    for t in (0.05, 0.4, 0.99, 1.0, 1.7):
        assert math.isclose(kpp.log2_theta(t), math.log2(theta(t)), rel_tol=1e-12)
    for w in (5.3, 100.0, 1234.5, 2.0 ** 40 + 0.3):
        assert kpp.pythagorean_width(w) == old(w)
    sp, rho = kpp.pythagorean_width(2.0 ** 90)
    assert rho >= 2 ** 90 and rho - 2 ** 90 < 30 and rho ** 2 == sp ** 2 + GADGET_SIGMA ** 2


def test_standard_profile_refuses_and_quotes_the_standard_point():
    with pytest.raises(FEValidationError, match="toy only"):
        pyfe4ai.create("sife/kp_ab_lwe", security_profile="standard", universe=UNIVERSE)
    points = [kpp.kp_ab_lwe_standard_point(1, d, ell, b, b) for d in (0, 1, 2) for ell in (1, 4) for b in (1, 8)]
    assert all(p["beyond_table"] for p in points if p["max_depth"] >= 1)
    assert min(p["lwe_n"] for p in points) >= 5900
    assert min(p["pk_block_bytes"] for p in points) > 200e9
    assert min(p["m"] * p["log2_q"] / 8 for p in points) > 60e6
    refused = get_scheme("sife/kp_ab_lwe").refused
    assert kpp.kp_ab_lwe_standard_point(1, 0, 4, 8, 8)["beyond_table"]       # the toy default bounds
    for phrase in ("5952 to 6144", "small bounds", "n > 6144", "200 GB", "60 MB per label"):
        assert phrase in refused


def test_not_for_federated_learning(pp):
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    for method in (fe.encrypt_lst_ndarray, fe.compute_lst_ndarray_ct, fe.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError, match="kp_ab_pairing"):
            method([])


def test_the_ml_adapter_refuses_with_the_reason():
    from pyfe4ai.ml import FESchemeWrapper

    with pytest.raises(NotImplementedError, match="toy parameters only.*kp_ab_pairing"):
        FESchemeWrapper("sife", "kp_ab_lwe", CONFIG)


def test_the_parameter_record_is_reused_for_the_same_configuration():
    a = SIFEKPABLWEKeyGenerator(CONFIG)
    b = SIFEKPABLWEKeyGenerator(dict(CONFIG, universe=list(reversed(UNIVERSE))))
    assert a.pub_seed == b.pub_seed and a.params == b.params
    with pytest.warns(Warning):
        c = SIFEKPABLWEKeyGenerator(dict(CONFIG, universe=UNIVERSE + ["role:c"]))
    assert c.pub_seed != a.pub_seed


def _key_digest(key):
    return hashlib.sha256((key["policy"] + "|" + ",".join(key["sk"])).encode()).hexdigest()


def test_known_answers():
    kat = json.loads(KAT.read_text(encoding="utf-8"))
    k = SIFEKPABLWEKeyGenerator(kat["config"])
    k.pub_seed = kat["pub_seed"]
    k._setup_from(kat["r_seed"].encode(), kat["prf_key"].encode())
    pp = k.get_public_parameters()
    assert (pp["q"], pp["m"], pp["pp_digest"]) == (kat["q"], kat["m"], kat["pp_digest"])
    dk2 = k.get_decryption_keys("s", credentials={"policy": kat["policy"], "fusion_weight": kat["y2"]})
    assert _key_digest(dk2) == kat["key2_sha256"]
    dk1 = k.get_decryption_keys("s", credentials={"policy": kat["policy"], "fusion_weight": kat["y1"]})
    assert _key_digest(dk1) == kat["key1_sha256"]
    fe = SIFEKPABLWE({"keys": {"pp": pp}})
    assert fe.decrypt(kat["ciphertext"], dk1, kat["y1"]) == kat["inner_product"]
