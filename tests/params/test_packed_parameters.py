"""The packing factor of the selective Ring-LWE schemes (sife/ring_lwe, mife/ring_lwe; BMMS21 Remark 1).

One ciphertext packs up to ``ring_n`` vectors. Since 1.0 ``sigma1`` carries the factor that covers the challenge
differences of such a ciphertext: ``sqrt(D*)`` for sife/ring_lwe (prime ``q``), ``sqrt(max(1, D*/n))`` for
mife/ring_lwe with a prime ``q`` and ``sqrt(max(1, F(D*)/n))`` with an RNS one, ``D* = min(eta - 1, ring_n)``,
``F(d) = sum_{k <= d} max(1, k/4)``. The MCFE ring_lwe family keeps the derivation of earlier versions. Checked
here: the formulas, the parameters and records of every scheme of the family (the MCFE ones and every configuration
whose factor is 1 against digests computed with the code before the change), ``ring_n="auto"``, the RNS
moduli of three factors, the regeneration of the records of the earlier derivation and the refusal to pack under
their public parameters (``standard``).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import tempfile
import warnings
from pathlib import Path

import gmpy2 as gp
import pytest

import pyfe4ai
from pyfe4ai import backend as native_backend
from pyfe4ai.backend import native_impl
from pyfe4ai.core import versions
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError, FEWarning
from pyfe4ai.primitives.lattice import ring_lwe_utils as rlu
from pyfe4ai.schemes.mcfe.ring_lwe import MCFERingLWE, MCFERingLWEKeyGenerator
from pyfe4ai.schemes.mife import ring_lwe as mife_rlwe
from pyfe4ai.schemes.sife import ring_lwe as sife_rlwe

pytestmark = pytest.mark.core

# ---------------------------------------------------------------------------
# the parameter records of many configurations, as one digest (the constants come from the code before the change)

#: MCFE ring_lwe family: every configuration below must derive exactly what the code before the change derived.
MCFE_ENTRIES = [
    (scheme, dict(eta=eta, n=n, bound_x=x, bound_y=y, ring_n=ring_n, ring_modulus=rm,
                  **({"s": 3, "t": 2, "lst_sid": ["s0", "s1", "s2"]} if scheme.endswith("threshold") else {})))
    for scheme in ("mcfe/ring_lwe", "mcfe/ring_lwe_decentralized", "mcfe/ring_lwe_threshold")
    for eta in (1, 3, 8, 31) for n in (2, 10) for x, y in ((8, 8), (100, 100)) for ring_n in (16, 1024)
    for rm in ("prime", "rns")
] + [
    (scheme, dict(eta=eta, n=n, bound_x=x, bound_y=y, ring_n="auto", ring_modulus=rm, security_profile="standard"))
    for scheme in ("mcfe/ring_lwe", "mcfe/ring_lwe_decentralized")
    for eta, n, x, y in ((64, 10, 100, 100), (31, 10, 1500, 132), (16, 2, 100, 100)) for rm in ("prime", "rns")
]
#: Configurations whose packing factor is 1 (sife/ring_lwe with eta <= 2; mife/ring_lwe with eta <= 2 or n >= D*,
#: resp. n >= F(D*) for an RNS q): unchanged too.
UNCHANGED_ENTRIES = [
    ("sife/ring_lwe", dict(eta=eta, bound_x=x, bound_y=y, ring_n=ring_n))
    for eta in (1, 2) for x, y in ((8, 8), (100, 100), (1500, 132)) for ring_n in (16, 1024, 4096)
] + [
    ("sife/ring_lwe", dict(eta=2, bound_x=100, bound_y=100, ring_n="auto", security_profile="standard")),
] + [
    ("mife/ring_lwe", dict(eta=eta, n=n, bound_x=x, bound_y=y, ring_n=ring_n, ring_modulus=rm))
    for eta, n, rm in ((1, 2, "prime"), (2, 2, "prime"), (2, 3, "rns"), (3, 2, "prime"), (3, 2, "rns"),
                       (4, 3, "prime"), (4, 3, "rns"), (8, 10, "prime"), (8, 10, "rns"), (31, 30, "prime"))
    for x, y in ((8, 8), (100, 100)) for ring_n in (16, 1024)
] + [
    ("mife/ring_lwe", dict(eta=16, n=100, bound_x=100, bound_y=100, ring_n="auto", security_profile="standard")),
    ("mife/ring_lwe", dict(eta=4, n=10, bound_x=100, bound_y=100, ring_n="auto", ring_modulus="rns",
                           security_profile="standard")),
]
#: _param_records_digest(...) of the two lists, computed with the code before the change (this
#: module's helper and lists run against an archive of that code).
MCFE_DIGEST = "c8308243d45d1b817972f8244bc2ba14d9ab7cbf9a8691ff0825677cbf7416fd"
UNCHANGED_DIGEST = "9b5e41087e6dc546b9252f4a9fab05ff5fa6fc445f3e3177d6979fae0c3e3a11"


def _param_records_digest(entries) -> str:
    """The parameter records (without the random seed of ``a``) that the key generators of *entries* write, or the
    class of their refusal, as one sha256."""
    out = {}
    for scheme, cfg in entries:
        key = scheme + " " + json.dumps(cfg, sort_keys=True)
        with tempfile.TemporaryDirectory() as d, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                pyfe4ai.create(scheme, dict(cfg, cache_dir=d))
            except FEValidationError:
                out[key] = "refused"
                continue
            records = {}
            for path in sorted(Path(d).rglob("*.json")):
                record = json.loads(path.read_text(encoding="utf-8"))
                record.pop("A_seed", None)
                records[path.relative_to(d).as_posix()] = record
            out[key] = records
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def test_the_mcfe_family_derives_what_it_derived_before():
    assert _param_records_digest(MCFE_ENTRIES) == MCFE_DIGEST


def test_configurations_with_factor_one_derive_what_they_derived_before():
    assert _param_records_digest(UNCHANGED_ENTRIES) == UNCHANGED_DIGEST


# ---------------------------------------------------------------------------
# the formulas


def test_packing_rank_and_integer_basis_bound():
    assert [rlu.bmms21_packing_rank(eta, 4096) for eta in (1, 2, 3, 31, 65, 128)] == [0, 1, 2, 30, 64, 127]
    assert rlu.bmms21_packing_rank(100, 16) == 16 and rlu.bmms21_packing_rank(17, 16) == 16
    assert rlu.bmms21_packing_rank(16, 16) == 15
    for d in range(0, 400):  # the closed form is the sum
        assert rlu.integer_basis_bound(d) == sum(max(1.0, k / 4.0) for k in range(1, d + 1))
    # the note's table: F(D*) for eta 2, 3, 4, 5, 8, 16, 31, 64, 65, 128
    assert [rlu.integer_basis_bound(rlu.bmms21_packing_rank(e, 8192)) for e in (2, 3, 4, 5, 8, 16, 31, 64, 65, 128)] \
        == [1, 2, 3, 4, 8.5, 31.5, 117.75, 505.5, 521.5, 2033.5]


@pytest.mark.parametrize("ring_modulus", ["prime", "rns"])
@pytest.mark.parametrize("clients", [1, 2, 10, 100])
def test_packing_factor_is_one_for_eta_one_and_two(ring_modulus, clients):
    for eta in (1, 2):
        for ring_n in (2, 16, 4096):
            assert rlu.bmms21_packing_factor(eta, ring_n, ring_modulus=ring_modulus, clients=clients) == 1.0


def test_packing_factor_values():
    f = rlu.bmms21_packing_factor
    assert f(3, 4096) == math.sqrt(2) and f(31, 8192) == math.sqrt(30) and f(65, 8192) == math.sqrt(64)
    assert f(31, 8192, ring_modulus="rns") == math.sqrt(117.75)
    assert f(40, 16) == 4.0 and f(40, 64) == math.sqrt(39)  # D* is capped at ring_n
    # MIFE: the derivation for n eta already holds sqrt(n)
    assert f(64, 8192, clients=10) == math.sqrt(6.3)
    assert f(64, 8192, ring_modulus="rns", clients=10) == math.sqrt(505.5 / 10)
    assert f(31, 8192, clients=30) == 1.0 and f(31, 8192, clients=29) == math.sqrt(30 / 29)
    assert f(4, 8192, clients=3) == 1.0 and f(4, 8192, clients=2) == math.sqrt(1.5)
    assert f(16, 8192, ring_modulus="rns", clients=31) == math.sqrt(31.5 / 31)
    with pytest.raises(FEValidationError):
        f(4, 16, ring_modulus="crt")


@pytest.mark.parametrize("eta, x, y, ring_n", [(3, 4, 4, 16), (8, 100, 100, 4096), (31, 1500, 132, 8192),
                                                (65, 16, 2683, 8192), (40, 7, 3, 16)])
def test_sife_parameters_carry_the_factor(eta, x, y, ring_n):
    base = rlu.bmms21_selective_parameters(128, eta, x, y, ring_n)
    packed = sife_rlwe.ring_lwe_parameters(128, eta, gp.mpz(x), gp.mpz(y), ring_n)
    factor = math.sqrt(min(eta - 1, ring_n))
    assert packed["sigma1"] == pytest.approx(base["sigma1"] * factor, rel=1e-12)
    assert packed["sigma2"] == pytest.approx(base["sigma2"] * factor, rel=1e-12)
    assert packed["sigma1"] >= math.sqrt(2) * 2 * x * math.sqrt(eta) * factor * packed["sigma_prime"] * (1 - 1e-12)
    assert packed["p"] == base["p"] and packed["q"] > base["q"]
    assert (packed["sigma"], packed["sigma_prime"], packed["rlwe_width"]) == (
        base["sigma"], base["sigma_prime"], base["rlwe_width"])
    # correctness with the larger widths
    noise = eta * y * (2 * ring_n * 128 * packed["sigma1"] * packed["sigma2"] + math.sqrt(128) * packed["sigma3"])
    assert noise < packed["q"] // (2 * packed["p"])


@pytest.mark.parametrize("eta, x, y", [(1, 8, 8), (2, 100, 100), (2, 1500, 132)])
def test_sife_parameters_unchanged_for_eta_one_and_two(eta, x, y):
    for ring_n in (16, 4096):
        assert sife_rlwe.ring_lwe_parameters(128, eta, gp.mpz(x), gp.mpz(y), ring_n) == \
            rlu.bmms21_selective_parameters(128, eta, gp.mpz(x), gp.mpz(y), ring_n)


@pytest.mark.parametrize("n, eta, ring_modulus", [(2, 4, "prime"), (2, 64, "prime"), (10, 64, "prime"),
                                                   (2, 16, "rns"), (2, 64, "rns"), (100, 64, "prime")])
def test_mife_parameters_carry_the_factor_and_mcfe_none(n, eta, ring_modulus):
    ring_n = 1024
    mife = mife_rlwe.ring_lwe_parameters(128, n, eta, gp.mpz(100), gp.mpz(100), ring_n, ring_modulus)
    mcfe = mife_rlwe.ring_lwe_parameters(128, n, eta, gp.mpz(100), gp.mpz(100), ring_n, ring_modulus, packed=False)
    d = min(eta - 1, ring_n)
    w = d if ring_modulus == "prime" else rlu.integer_basis_bound(d)
    factor = math.sqrt(max(1.0, w / n))
    assert mife["sigma1"] == pytest.approx(mcfe["sigma1"] * factor, rel=1e-12)
    assert mife["p"] == mcfe["p"]
    # the slot IPFE's condition: sigma1 >= sqrt(2) 2 (3X) sqrt(eta) b sigma', b = sqrt(D*) or sqrt(F(D*))
    assert mife["sigma1"] >= math.sqrt(2) * 2 * 300 * math.sqrt(eta) * math.sqrt(w) * mife["sigma_prime"] * (1 - 1e-12)
    assert (mife == mcfe) == (factor == 1.0)


# ---------------------------------------------------------------------------
# the key generators: ring_n="auto", the examples' configurations, the MCFE ones


def _kg(scheme, cache, **cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pyfe4ai.create(scheme, dict(cfg, cache_dir=str(cache)))[0]


def test_auto_ring_n_recomputes_the_factor_for_every_candidate(tmp_path):
    kg = _kg("sife/ring_lwe", tmp_path, eta=40, bound_x=7, bound_y=3, ring_n=16)
    for ring_n in (16, 32, 64, 1024):
        want = sife_rlwe.ring_lwe_parameters(kg.sec_param, 40, kg.bound_x, kg.bound_y, ring_n)
        assert kg._params_for(ring_n) == (want["q"], want["rlwe_width"])
    # D* = min(39, ring_n): factor 4 at 16, sqrt(39) from 64 on
    base = rlu.bmms21_selective_parameters(kg.sec_param, 40, 7, 3, 16)
    assert kg.sigma1 == pytest.approx(4 * base["sigma1"], rel=1e-12)
    mkg = _kg("mife/ring_lwe", tmp_path, n=2, eta=40, bound_x=7, bound_y=3, ring_n=16, ring_modulus="rns")
    for ring_n in (16, 64):
        want = mife_rlwe.ring_lwe_parameters(mkg.sec_param, 2, 40, mkg.bound_x, mkg.bound_y, ring_n, "rns")
        assert mkg._params_for(ring_n) == (want["q"], want["rlwe_width"])


@pytest.mark.parametrize("scheme, cfg, want", [
    # the two inference examples (examples/ml_inference_*.py): 8192 / 116 and 4096 / 107 before
    ("sife/ring_lwe", dict(eta=31, bound_x=1500, bound_y=132), (8192, 121)),
    ("sife/ring_lwe", dict(eta=65, bound_x=16, bound_y=2683), (8192, 115)),
    ("sife/ring_lwe", dict(eta=2, bound_x=100, bound_y=100), (4096, 88)),
    ("mife/ring_lwe", dict(n=10, eta=64, bound_x=100, bound_y=100), (8192, 124)),
    ("mife/ring_lwe", dict(n=10, eta=31, bound_x=1500, bound_y=132, ring_modulus="rns"), (8192, 134)),
    ("mcfe/ring_lwe", dict(n=10, eta=64, bound_x=100, bound_y=100), (8192, 122)),
])
def test_standard_profile_choices(tmp_path, scheme, cfg, want):
    kg = _kg(scheme, tmp_path, ring_n="auto", security_profile="standard", **cfg)
    assert (kg.ring_n, int(kg.q).bit_length()) == want


# ---------------------------------------------------------------------------
# RNS: three or more factors where two below 2^62 do not hold q (MIFE only)


def test_mife_rns_takes_three_factors_where_two_do_not_hold_q(tmp_path):
    cfg = dict(n=10, eta=31, bound_x=1500, bound_y=132, ring_n="auto", security_profile="standard",
               ring_modulus="rns")
    kg = _kg("mife/ring_lwe", tmp_path, **cfg)
    q, factors = int(kg.q), [int(f) for f in kg.q_factors]
    assert len(factors) == 3 and math.prod(factors) == q and len(set(factors)) == 3
    assert all(gp.is_prime(f) and f % (2 * kg.ring_n) == 1 and f.bit_length() <= rlu.RNS_MAX_FACTOR_BITS
               for f in factors)
    assert gp.gcd(q // int(kg.p), q) == 1
    record = json.loads(next(Path(tmp_path).rglob("param-rns.json")).read_text(encoding="utf-8"))
    assert record["q_factors"] == [str(f) for f in factors] and record["ring_modulus"] == "rns"
    assert record["construction"] == versions.MIFE_RING_LWE_PACKED_RECORD
    # the MCFE family keeps two factors and refuses
    with pytest.raises(FEValidationError, match="2 factors"):
        _kg("mcfe/ring_lwe", tmp_path, **cfg)
    # where two factors hold q, they stay two (the derivation of earlier versions)
    two = _kg("mife/ring_lwe", tmp_path, n=2, eta=16, bound_x=100, bound_y=100, ring_n="auto",
              security_profile="standard", ring_modulus="rns")
    assert len(two.q_factors) == 2 and int(two.q).bit_length() == 109


@pytest.mark.skipif(not native_backend.available(), reason="native extension not built")
def test_mife_three_factor_modulus_native_and_python_agree(tmp_path):
    cfg = {"n": 2, "lst_nid": ["a", "b"], "eta": 4, "ring_n": 16, "bound_x": 2 ** 20, "bound_y": 2 ** 10,
           "ring_modulus": "rns", "cache_dir": str(tmp_path)}
    kg = mife_rlwe.MIFERingLWEKeyGenerator(cfg)
    kg.setup()
    pp = kg.get_public_parameters()
    assert len(pp["q_factors"]) == 3
    with native_backend.backend("native"):  # whatever PYFE4AI_BACKEND selects
        assert native_impl.ring_context(pp["q"], 16) is not None
    rng = random.Random(7)
    xs = {nid: [[rng.randint(-2 ** 20, 2 ** 20) for _ in range(16)] for _ in range(4)] for nid in ("a", "b")}
    ys = {nid: [rng.randint(-2 ** 10, 2 ** 10) for _ in range(4)] for nid in ("a", "b")}
    want = [sum(ys[nid][r] * xs[nid][r][k] for nid in xs for r in range(4)) for k in range(16)]
    keys = {}
    for name in ("python", "native"):
        with native_backend.backend(name):
            keys[name] = kg.get_decryption_keys("s", credentials={"fusion_weight": ys})
    assert keys["python"] == keys["native"]
    for enc in ("python", "native"):
        for fmt in ("json", "binary"):
            with native_backend.backend(enc):
                cts = {nid: mife_rlwe.MIFERingLWE({"id": nid, "ct_format": fmt, "keys": {
                    "pp": pp, "sk": kg.get_private_keys(nid)}}).encrypt(xs[nid]) for nid in xs}
            for dec in ("python", "native"):
                with native_backend.backend(dec):
                    agg = mife_rlwe.MIFERingLWE({"id": "agg", "keys": {"pp": pp}})
                    assert agg.decrypt(cts, keys["native"], ys) == want, (enc, fmt, dec)


# ---------------------------------------------------------------------------
# records of the earlier derivation: regenerated (cache), refused for packing (public parameters, standard)


def _only_record(folder) -> Path:
    records = list(Path(folder).rglob("param*.json"))
    assert len(records) == 1, records
    return records[0]


def _write_earlier_record(path: Path, scheme: str) -> None:
    """Rewrite the record at *path* as versions 0.5.0 and earlier wrote it: their marker and their widths."""
    record = json.loads(path.read_text(encoding="utf-8"))
    eta, ring_n, x, y = record["eta"], record["ring_n"], gp.mpz(record["bound_x"]), gp.mpz(record["bound_y"])
    if scheme == "sife/ring_lwe":
        old = rlu.bmms21_selective_parameters(record["sec_param"], eta, x, y, ring_n)
        record["param_version"] = versions.SIFE_RING_LWE_RECORD
    else:
        old = rlu.bmms21_selective_parameters(record["sec_param"], record["n"] * eta, x, y, ring_n,
                                              security_bound_x=3 * x)
        record["construction"] = versions.RING_LWE_RECORD
    record.update(p=gp.digits(old["p"]), q=gp.digits(old["q"]), sigma1=old["sigma1"], sigma2=old["sigma2"],
                  sigma3=old["sigma3"])
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("scheme, cfg, marker", [
    ("sife/ring_lwe", dict(eta=4, bound_x=8, bound_y=8, ring_n=16), versions.SIFE_RING_LWE_PACKED_RECORD),
    ("mife/ring_lwe", dict(n=2, eta=4, bound_x=8, bound_y=8, ring_n=16), versions.MIFE_RING_LWE_PACKED_RECORD),
])
def test_a_cached_record_of_the_earlier_derivation_is_regenerated(tmp_path, scheme, cfg, marker):
    kg = _kg(scheme, tmp_path, **cfg)
    path = _only_record(tmp_path)
    new = json.loads(path.read_text(encoding="utf-8"))
    assert new.get("param_version", new.get("construction")) == marker
    _write_earlier_record(path, scheme)
    with pytest.warns(FEWarning, match="does not match this configuration"):
        again = pyfe4ai.create(scheme, dict(cfg, cache_dir=str(tmp_path)))[0]
    assert again.sigma1 == kg.sigma1 and again.q == kg.q
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    assert rewritten.get("param_version", rewritten.get("construction")) == marker
    # the marker is checked, not only the values: the new widths under the earlier marker are regenerated too
    field = "param_version" if scheme == "sife/ring_lwe" else "construction"
    rewritten[field] = versions.SIFE_RING_LWE_RECORD if scheme == "sife/ring_lwe" else versions.RING_LWE_RECORD
    path.write_text(json.dumps(rewritten), encoding="utf-8")
    with pytest.warns(FEWarning, match="does not match this configuration"):
        pyfe4ai.create(scheme, dict(cfg, cache_dir=str(tmp_path)))
    # and the values: the earlier widths under the new marker are regenerated
    _write_earlier_record(path, scheme)
    record = json.loads(path.read_text(encoding="utf-8"))
    record[field] = marker
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.warns(FEWarning, match="does not match this configuration"):
        pyfe4ai.create(scheme, dict(cfg, cache_dir=str(tmp_path)))
    # and the record now written is reused without a warning
    text = path.read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FEWarning)
        pyfe4ai.create(scheme, dict(cfg, cache_dir=str(tmp_path)))
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("scheme, cfg, marker", [
    ("sife/ring_lwe", dict(eta=2, bound_x=8, bound_y=8, ring_n=16), versions.SIFE_RING_LWE_RECORD),
    ("mife/ring_lwe", dict(n=3, eta=4, bound_x=8, bound_y=8, ring_n=16), versions.RING_LWE_RECORD),
    ("mcfe/ring_lwe", dict(n=2, eta=31, bound_x=8, bound_y=8, ring_n=16), versions.RING_LWE_RECORD),
])
def test_records_whose_derivation_did_not_change_are_reused(tmp_path, scheme, cfg, marker):
    _kg(scheme, tmp_path, **cfg)
    path = _only_record(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record.get("param_version", record.get("construction")) == marker
    _write_earlier_record(path, scheme)  # the same values as the record written now
    assert json.loads(path.read_text(encoding="utf-8")) == record
    with warnings.catch_warnings():
        warnings.simplefilter("error", FEWarning)
        pyfe4ai.create(scheme, dict(cfg, cache_dir=str(tmp_path)))


def _earlier_pp(pp: dict, profile) -> dict:
    """*pp* with the ``sigma1`` of versions 0.5.0 and earlier and the profile *profile*; ``None``: the shape of
    version 0.3.0, without ``security_profile`` and ``gaussian_sampler``."""
    x, y = gp.mpz(pp["bound_x"]), gp.mpz(pp["bound_y"])
    if "n" in pp:
        old = rlu.bmms21_selective_parameters(pp["sec_param"], pp["n"] * pp["eta"], x, y, pp["ring_n"],
                                              security_bound_x=3 * x)
    else:
        old = rlu.bmms21_selective_parameters(pp["sec_param"], pp["eta"], x, y, pp["ring_n"])
    if profile is None:
        return {k: v for k, v in dict(pp, sigma1=old["sigma1"]).items() if k not in ("security_profile", "gaussian_sampler")}
    return dict(pp, sigma1=old["sigma1"], security_profile=profile)


def test_sife_refuses_to_pack_under_earlier_standard_parameters(tmp_path):
    kg = _kg("sife/ring_lwe", tmp_path, eta=3, bound_x=4, bound_y=4, ring_n=16)
    kg.setup()
    pp, sk = kg.get_public_parameters(), kg.get_private_keys()
    one, two = [[1], [2], [3]], [[1, -1], [2, 0], [3, 4]]
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1, 1]})
    old_std = _earlier_pp(pp, "standard")
    crypto = sife_rlwe.SIFERingLWE({"keys": {"pp": old_std, "sk": sk}})
    with pytest.raises(FEKeyError, match="one vector per ciphertext"):
        crypto.encrypt(two)
    assert crypto.decrypt(crypto.encrypt(one), dk, [1, 1, 1]) == [6]  # one vector: within the earlier proof
    # under toy nothing is refused, and parameters of this version pack under standard
    for keys_pp in (_earlier_pp(pp, "toy"), dict(pp, security_profile="standard"), pp):
        c = sife_rlwe.SIFERingLWE({"keys": {"pp": keys_pp, "sk": sk}})
        assert c.decrypt(c.encrypt(two), dk, [1, 1, 1]) == [6, 3]
    # a ciphertext packed under the earlier parameters still decrypts
    packed = sife_rlwe.SIFERingLWE({"keys": {"pp": _earlier_pp(pp, "toy"), "sk": sk}}).encrypt(two)
    assert sife_rlwe.SIFERingLWE({"keys": {"pp": old_std}}).decrypt(packed, dk, [1, 1, 1]) == [6, 3]
    # public parameters of version 0.3.0 record no profile: taken as standard
    old_03 = _earlier_pp(pp, None)
    assert "security_profile" not in old_03
    with pytest.raises(FEKeyError, match="one vector per ciphertext"):
        sife_rlwe.SIFERingLWE({"keys": {"pp": old_03, "sk": sk}}).encrypt(two)
    c = sife_rlwe.SIFERingLWE({"keys": {"pp": old_03, "sk": sk}})
    assert c.decrypt(c.encrypt(one), dk, [1, 1, 1]) == [6]
    # this version's sigma1 after a decimal encoding of 15 digits (or as a string) still packs, and a verdict follows
    # the values of the public parameters, not the dict
    for sigma1 in (float("%.15g" % pp["sigma1"]), "%.15g" % pp["sigma1"], pp["sigma1"] * (1 - 1e-12)):
        c = sife_rlwe.SIFERingLWE({"keys": {"pp": dict(pp, security_profile="standard", sigma1=sigma1), "sk": sk}})
        assert c.decrypt(c.encrypt(two), dk, [1, 1, 1]) == [6, 3]
    same = dict(pp, security_profile="standard")
    c = sife_rlwe.SIFERingLWE({"keys": {"pp": same, "sk": sk}})
    c.encrypt(two)
    same["sigma1"] = old_std["sigma1"]
    with pytest.raises(FEKeyError, match="one vector per ciphertext"):
        c.encrypt(two)


def test_the_packing_check_tolerates_a_15_digit_round_trip():
    """Across many configurations, this version's sigma1 written with 15 significant digits is accepted, and the
    earlier one (the smallest factor above 1 included) is refused."""
    class Holder:
        pass
    for eta in range(3, 40):
        for bx in (3, 8, 100, 1500):
            P = sife_rlwe.ring_lwe_parameters(128, eta, gp.mpz(bx), gp.mpz(bx), 1024)
            old = rlu.bmms21_selective_parameters(128, eta, gp.mpz(bx), gp.mpz(bx), 1024)
            pp = {"security_profile": "standard", "sec_param": 128, "eta": eta, "bound_x": str(bx),
                  "bound_y": str(bx), "ring_n": 1024}
            sife_rlwe.check_packing_covered(Holder(), dict(pp, sigma1=float("%.15g" % P["sigma1"])))
            with pytest.raises(FEKeyError):
                sife_rlwe.check_packing_covered(Holder(), dict(pp, sigma1=old["sigma1"]))
    # a MIFE factor close to 1: an RNS q with D* = 13, F(13) = 24.25 = n + 1/4 (F is a multiple of 1/4)
    n, eta = 24, 14
    mpp = {"security_profile": "standard", "sec_param": 128, "n": n, "eta": eta, "bound_x": "8", "bound_y": "8",
           "ring_n": 1024, "q_factors": ["0", "0"]}
    old = rlu.bmms21_selective_parameters(128, n * eta, gp.mpz(8), gp.mpz(8), 1024, security_bound_x=3 * gp.mpz(8))
    assert rlu.bmms21_packing_factor(eta, 1024, ring_modulus="rns", clients=n) == math.sqrt(24.25 / 24)
    with pytest.raises(FEKeyError):
        sife_rlwe.check_packing_covered(Holder(), dict(mpp, sigma1=old["sigma1"]), mife_rlwe._derived_parameters)


def test_mife_refuses_to_pack_under_earlier_standard_parameters_and_mcfe_does_not(tmp_path):
    kg = _kg("mife/ring_lwe", tmp_path, n=2, eta=4, bound_x=4, bound_y=4, ring_n=16)
    kg.setup()
    pp = kg.get_public_parameters()
    sks = {nid: kg.get_private_keys(nid) for nid in kg.lst_nid}
    xs = {nid: [[1, 2], [0, 1], [3, -1], [2, 2]] for nid in kg.lst_nid}
    ys = {nid: [1, 1, 1, 1] for nid in kg.lst_nid}
    dk = kg.get_decryption_keys("s", credentials={"fusion_weight": ys})
    old_std = _earlier_pp(pp, "standard")
    assert old_std["sigma1"] < pp["sigma1"]
    with pytest.raises(FEKeyError, match="one vector per ciphertext"):
        mife_rlwe.MIFERingLWE({"id": "nid_0", "keys": {"pp": old_std, "sk": sks["nid_0"]}}).encrypt(xs["nid_0"])
    cts = {nid: mife_rlwe.MIFERingLWE({"id": nid, "keys": {"pp": old_std, "sk": sks[nid]}}).encrypt(
        [row[:1] for row in xs[nid]]) for nid in kg.lst_nid}
    assert mife_rlwe.MIFERingLWE({"keys": {"pp": old_std}}).decrypt(cts, dk, ys) == [12]
    for keys_pp in (_earlier_pp(pp, "toy"), dict(pp, security_profile="standard")):
        cts = {nid: mife_rlwe.MIFERingLWE({"id": nid, "keys": {"pp": keys_pp, "sk": sks[nid]}}).encrypt(xs[nid])
               for nid in kg.lst_nid}
        assert mife_rlwe.MIFERingLWE({"keys": {"pp": keys_pp}}).decrypt(cts, dk, ys) == [12, 8]
    # MCFE: its parameters did not change, so its standard public parameters pack as before
    mkg = MCFERingLWEKeyGenerator({"n": 2, "eta": 4, "bound_x": 4, "bound_y": 4, "ring_n": 16,
                                   "cache_dir": str(tmp_path / "mcfe")})
    mkg.setup()
    mpp = dict(mkg.get_public_parameters(), security_profile="standard")
    assert mpp["sigma1"] == old_std["sigma1"]
    ct = MCFERingLWE({"id": "nid_0", "keys": {"pp": mpp, "sk": mkg.get_private_keys("nid_0")}}).encrypt(
        xs["nid_0"], "l")
    assert ct["k"] == 2


def test_mife_rns_factor_where_the_prime_one_is_one(tmp_path):
    """n = eta = 8: D* / n = 7/8, so a prime q has factor 1, but F(D*) / n = 8.5 / 8, so an RNS q has factor
    sqrt(1.0625): the record marker and the refusal follow the modulus."""
    n = eta = 8
    assert rlu.bmms21_packing_factor(eta, 16, clients=n) == 1.0
    assert rlu.bmms21_packing_factor(eta, 16, ring_modulus="rns", clients=n) == math.sqrt(8.5 / 8)
    markers = {}
    for rm in ("prime", "rns"):
        folder = tmp_path / rm
        kg = _kg("mife/ring_lwe", folder, n=n, eta=eta, bound_x=4, bound_y=4, ring_n=16, ring_modulus=rm)
        record = json.loads(_only_record(folder).read_text(encoding="utf-8"))
        markers[rm] = record["construction"]
        kg.setup()
        pp = kg.get_public_parameters()
        old_std = _earlier_pp(pp, "standard")
        client = mife_rlwe.MIFERingLWE({"id": kg.lst_nid[0], "keys": {"pp": old_std,
                                                                      "sk": kg.get_private_keys(kg.lst_nid[0])}})
        two = [[1, 2]] * eta
        if rm == "prime":
            assert old_std["sigma1"] == pp["sigma1"]
            assert client.encrypt(two)["k"] == 2
        else:
            assert old_std["sigma1"] < pp["sigma1"]
            with pytest.raises(FEKeyError, match="one vector per ciphertext"):
                client.encrypt(two)
    assert markers == {"prime": versions.RING_LWE_RECORD, "rns": versions.MIFE_RING_LWE_PACKED_RECORD}


@pytest.mark.parametrize("bound_x, factors", [(2 ** 20, 3), (2 ** 30, 4)])
def test_mife_rns_modulus_of_three_or_four_factors_does_not_warn(tmp_path, bound_x, factors):
    """Up to four factors the modulus runs on the native ring: no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FEWarning)
        kg = pyfe4ai.create("mife/ring_lwe", dict(n=2, eta=8, bound_x=bound_x, bound_y=2 ** 30, ring_n=16,
                                                  ring_modulus="rns", cache_dir=str(tmp_path)))[0]
    assert len(kg.q_factors) == factors


def test_mife_rns_modulus_of_five_factors_warns(tmp_path):
    """Above 248 bits the RNS modulus has five factors or more, which run on the Python path, as for the
    threshold MCFE."""
    with pytest.warns(FEWarning, match="more than the native ring"):
        kg = pyfe4ai.create("mife/ring_lwe", dict(n=2, eta=8, bound_x=2 ** 50, bound_y=2 ** 30, ring_n=16,
                                                  ring_modulus="rns", cache_dir=str(tmp_path)))[0]
    assert len(kg.q_factors) >= 5
