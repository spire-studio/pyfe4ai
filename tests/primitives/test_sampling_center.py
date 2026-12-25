"""The arbitrary-centre discrete Gaussian sampler (pyfe4ai.primitives.sampling_center).

Known answers (the reference's integers for fixed XofRandom seeds: the contract the native kernel must meet), the
fixed-point exponential against MPFR, the base table, the range checks, the bit-consumption contract, a chi-squared
test of the distribution for several widths and centres, and the isochrony of the rejection loop (trials per sample
independent of the width and the centre)."""

from __future__ import annotations

import hashlib
import math
import re
from fractions import Fraction
from pathlib import Path

import gmpy2 as gp
import pytest

from pyfe4ai import backend
from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives import sampling_center as sc
from pyfe4ai.primitives.sampling import XofRandom

ROOT = Path(__file__).resolve().parents[2]

# (sigma^2, centre) -> the first 12 samples and the XofRandom calls used, seed b"pyfe4ai/kat/center/v1|<s2>|<c>"
KAT = {
    ("81/16", "1/3"): ([-2, -1, 1, -3, 2, 0, 5, 0, -5, -1, 6, 2], 58),
    ("625/16", "-7/2"): ([-15, -7, -5, -9, -4, 5, -7, 11, 5, 2, 13, 3], 23),
    ("16", "123456789/1000"): (
        [123459, 123460, 123456, 123462, 123458, 123453, 123462, 123456, 123460, 123460, 123452, 123458], 38),
    ("27", "-5/9"): ([0, -1, -3, 1, -10, -1, 1, -8, -8, -1, -1, -6], 44),
}
# sigma^2 = 20, centres k / 7 for k in [-500, 500): SHA-256 of the samples joined by commas, and the calls
KAT_MANY = ("5bd37d2a05bb37988ee5e0ed5c5fd732b9cfb285ece9454457f6586e0a6e8c55", 2962)


def _no_reference(*args, **kwargs):
    raise AssertionError("the native backend fell back to the Python reference")


@pytest.fixture(params=["python", "native"])
def which_backend(request, monkeypatch):
    if request.param == "native" and not backend.available():
        pytest.skip("the native extension is not built")
    with backend.backend(request.param):
        if request.param == "native":  # the native kernel itself, not a fallback to the reference
            monkeypatch.setattr(sc, "_gaussian_center_reference", _no_reference)
        yield request.param


@pytest.mark.parametrize("key", sorted(KAT))
def test_known_answers(key, which_backend):
    s2, c = Fraction(key[0]), Fraction(key[1])
    rng = XofRandom(b"pyfe4ai/kat/center/v1|" + key[0].encode() + b"|" + key[1].encode())
    out = sc.discrete_gaussian_center(s2, [sc.fixed_center(c)] * 12, rng)
    assert (out, rng._counter) == KAT[key]


def test_known_answers_many_centres(which_backend):
    rng = XofRandom(b"pyfe4ai/kat/center/v1|many")
    xs = sc.discrete_gaussian_center(Fraction(20), [sc.fixed_center(Fraction(k, 7)) for k in range(-500, 500)], rng)
    assert (hashlib.sha256(",".join(map(str, xs)).encode()).hexdigest(), rng._counter) == KAT_MANY


def test_the_exponential_tables_are_the_floor_values():
    with gp.context(precision=400):
        assert sc._LN2 == int(gp.floor(gp.log(2) * gp.mpfr(2) ** 120))
        assert sc._INV_LN2 == (1 << 176) // sc._LN2
        for j, v in enumerate(sc._EXP_J64):
            assert v == int(gp.floor(gp.exp(-gp.mpfr(j) / 64) * gp.mpfr(2) ** 120)), j
    for i, v in enumerate(sc._INV_FACT):
        assert v == (1 << 120) // math.factorial(i)


def test_the_exponential_tables_are_those_of_the_native_core():
    """The fixed-point exponential is shared with rust/core/src/facct.rs: its tables must be equal."""
    src = ROOT / "rust" / "core" / "src" / "facct.rs"
    if not src.exists():
        pytest.skip("the Rust sources are not in this tree")
    text = src.read_text(encoding="utf-8")
    table = re.search(r"const EXP_J64: \[u128; 64\] = \[(.*?)\];", text, flags=re.S).group(1)
    assert tuple(int(v, 16) for v in re.findall(r"0x([0-9a-f]+)", table)) == sc._EXP_J64
    assert int(re.search(r"const LN2: u128 = 0x([0-9a-f]+);", text).group(1), 16) == sc._LN2
    assert int(re.search(r"const INV_LN2: u128 = 0x([0-9a-f]+);", text).group(1), 16) == sc._INV_LN2
    assert re.search(r"pub\(crate\) const F: u32 = 120;", text)


@pytest.mark.parametrize("seed", range(4))
def test_the_exponential_is_within_2_110(seed):
    import random

    rnd = random.Random(seed)
    points = [0, 1, sc._LN2, 120 * (1 << 120) - 1, (1 << 120) // 64]
    points += [rnd.randrange(0, 121 << 120) for _ in range(400)]
    with gp.context(precision=300):
        for a in points:
            exact = gp.exp(-gp.mpfr(a) / gp.mpfr(2) ** 120) * gp.mpfr(2) ** 120
            assert abs(gp.mpfr(sc.exp_neg_fixed(a)) - exact) < gp.mpfr(2) ** 10, a
    assert sc.exp_neg_fixed(120 << 120) == 0 and sc.exp_neg_fixed((1 << 128) - 1) == 0


def test_the_base_table():
    cdt = sc.base_cdt()
    assert len(cdt) == sc.CDT_SIZE
    assert all(a < b for a, b in zip(cdt, cdt[1:])) and cdt[-1] < 1 << sc.CDT_BITS
    # the tail beyond the table is below 2^-128
    assert (1 << sc.CDT_BITS) - cdt[-1] < 2 ** (sc.CDT_BITS - 128) * 4


@pytest.mark.parametrize("bad", [Fraction(5), Fraction(40), 0, -1, 1.5, "9", float("nan")])
def test_widths_outside_the_range_or_not_exact_are_refused(bad):
    with pytest.raises(FEValidationError):
        sc.center_table(bad)


def test_the_range_ends_are_accepted():
    for s in (sc.SIGMA_MIN, sc.SIGMA_MAX):
        assert sc.center_table(s * s).sigma_sq == s * s
    assert sc.center_table(gp.mpq(20)).sigma_sq == 20


def test_fixed_centres_floor():
    assert sc.fixed_center(Fraction(-1, 3)) == -((1 << 64) // 3) - 1
    assert sc.fixed_center(5) == 5 << 64
    assert sc.fixed_center(Fraction(1, 2)) == 1 << 63


class _Recorder:
    def __init__(self, rng):
        self.rng, self.calls = rng, []

    def getrandbits(self, k):
        self.calls.append(k)
        return self.rng.getrandbits(k)


def test_one_call_of_trial_bits_per_trial():
    rec = _Recorder(XofRandom(b"calls"))
    out = sc._gaussian_center_reference(Fraction(30), [sc.fixed_center(Fraction(2, 3))] * 50, rec)
    assert len(out) == 50 and set(rec.calls) == {sc.TRIAL_BITS} and len(rec.calls) >= 50


def test_empty_input():
    assert sc.discrete_gaussian_center(Fraction(20), []) == []
    with pytest.raises(FEValidationError):
        sc.discrete_gaussian_center(Fraction(2), [])


def _exact_probabilities(s2: Fraction, c: Fraction, lo: int, hi: int) -> dict:
    with gp.context(precision=200):
        s2m, cm = gp.mpfr(gp.mpq(s2.numerator, s2.denominator)), gp.mpfr(gp.mpq(c.numerator, c.denominator))
        w = {z: gp.exp(-(z - cm) ** 2 / (2 * s2m)) for z in range(lo, hi + 1)}
        total = sum(w.values())
        return {z: float(v / total) for z, v in w.items()}


@pytest.mark.parametrize("s2,c", [
    (Fraction(81, 16), Fraction(0)), (Fraction(81, 16), Fraction(1, 2)), (Fraction(16), Fraction(-7, 3)),
    (Fraction(625, 16), Fraction(1, 1000)), (Fraction(27), Fraction(10 ** 9 + 1, 4)),
])
def test_the_distribution_chi_squared(s2, c):
    """Pearson's chi-squared against the exact D_{Z,sigma,c} (bins with at least 5 expected samples, the tails
    merged); deterministic seeds, so the outcome does not vary. The threshold is the 1 - 10^-6 quantile."""
    n = 30000
    rng = XofRandom(b"chi2|" + str(s2).encode() + b"|" + str(c).encode())
    xs = sc._gaussian_center_reference(s2, [sc.fixed_center(c)] * n, rng)
    base = math.floor(c)
    sigma = math.sqrt(s2)
    lo, hi = base - int(12 * sigma) - 2, base + int(12 * sigma) + 2
    probs = _exact_probabilities(s2, c, lo, hi)
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    assert min(xs) > lo and max(xs) < hi
    bins, cur_e, cur_o = [], 0.0, 0
    for z in range(lo, hi + 1):
        cur_e += n * probs[z]
        cur_o += counts.get(z, 0)
        if cur_e >= 5:
            bins.append((cur_o, cur_e))
            cur_e, cur_o = 0.0, 0
    if cur_e:
        o, e = bins.pop()
        bins.append((o + cur_o, e + cur_e))
    stat = sum((o - e) ** 2 / e for o, e in bins)
    dof = len(bins) - 1
    # Wilson-Hilferty approximation of the 1 - 10^-6 quantile of chi^2(dof)
    z = 4.753
    quantile = dof * (1 - 2 / (9 * dof) + z * math.sqrt(2 / (9 * dof))) ** 3
    assert stat < quantile, (stat, dof, quantile)


def test_trials_per_sample_do_not_depend_on_the_width_or_the_centre():
    """The acceptance rate is SIGMA_MIN rho_{sigma,f}(Z) / (2 sigma rho_{SIGMA_MAX}(Z>=0)), about 0.338 for every
    width and centre: the number of trials (one XofRandom call each) per sample stays within 0.06 of 2.96."""
    with gp.context(precision=200):
        smax2 = gp.mpfr(sc.SIGMA_MAX ** 2)
        half = sum(gp.exp(-gp.mpfr(i * i) / (2 * smax2)) for i in range(200))
        expected = float(2 * half / (gp.mpfr(sc.SIGMA_MIN) * gp.sqrt(2 * gp.const_pi())))
    n = 8000
    for s2 in (sc.SIGMA_MIN ** 2, Fraction(20), sc.SIGMA_MAX ** 2):
        for c in (Fraction(0), Fraction(1, 2), Fraction(-7, 3)):
            rng = XofRandom(b"iso|" + str(s2).encode() + str(c).encode())
            sc._gaussian_center_reference(s2, [sc.fixed_center(c)] * n, rng)
            assert abs(rng._counter / n - expected) < 0.06, (s2, c, rng._counter / n, expected)
