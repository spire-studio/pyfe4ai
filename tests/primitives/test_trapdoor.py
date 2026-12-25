"""MP12 gadget trapdoors (pyfe4ai.primitives.lattice.trapdoor) and the parameters of sife/ib_lwe
(pyfe4ai.primitives.lattice.ib_lwe_params).

Known answers of the gadget sampler and of SamplePre (the contract of the native kernel), the gadget lattice for
moduli of every size, A x = u, the fixed-point Cholesky factor, the block packing, and statistical checks that the
perturbation does its job: preimages are spherical (variance s^2 per coordinate, no correlation between x1 and R x2,
which is perfect without the perturbation)."""

from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction

import gmpy2 as gp
import pytest

from pyfe4ai import backend
from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives import sampling_center as sc
from pyfe4ai.primitives.lattice import ib_lwe_params as ibp
from pyfe4ai.primitives.lattice import trapdoor as td
from pyfe4ai.primitives.sampling import XofRandom

Q40 = 1099511627689  # the largest prime below 2^40
KAT_DIGEST = "4bd2595208900530308b43f9e5692517ed1d53ba88a9930bdc75a4c6d5e79eaf"
KAT_PREIMAGE = ("35fa8d2c41ffe8e57d8bccb00262b5e9d6dbe64b59f1519e0aa6dd2e69e5165e", 3100, [452, -1038, 205, -710, 76])
KAT_GADGET = ([-2, -2, 6, -5, 3, -2, 0, -7, -2, -7, -3, -1, 1, -4, 0, 0, 3, 2, -4, 9, -8, 5, 10, 0, -6, -5, 0, 11, -1,
               2, 1, 5, -7, -2, -6, -4, 6, -3, -5, 5], 110)


def _no_reference(*args, **kwargs):
    raise AssertionError("the native backend fell back to the Python reference")


@pytest.fixture(params=["python", "native"])
def which_backend(request, monkeypatch):
    if request.param == "native" and not backend.available():
        pytest.skip("the native extension is not built")
    with backend.backend(request.param):
        if request.param == "native":  # the native kernel itself, not a fallback to the reference
            monkeypatch.setattr(td.MP12Trapdoor, "_preimage_reference", _no_reference)
        yield request.param


@pytest.fixture(scope="module")
def kat_trapdoor():
    return td.MP12Trapdoor(Q40, 8, "ab" * 32, b"pyfe4ai/kat/trapdoor/r", Fraction(600))


def test_gadget_known_answer():
    g = td.GadgetLattice(Q40)
    rng = XofRandom(b"pyfe4ai/kat/gadget")
    assert (g.sample(987654321, rng), rng._counter) == KAT_GADGET


@pytest.mark.parametrize("bits", [3, 5, 24, 31, 40, 53, 61, 62, 63, 64, 89, 127])
def test_gadget_lattice_for_every_size(bits):
    q = int(gp.prev_prime(1 << bits))
    g = td.GadgetLattice(q)
    assert g.k == bits
    assert all(sc.SIGMA_MIN ** 2 <= w <= sc.SIGMA_MAX ** 2 for w in g.widths)
    # det S_q = q: the product of the Gram-Schmidt norms
    prod = Fraction(1)
    for nb in g.norms:
        prod *= nb
    assert prod == q * q
    rng = XofRandom(b"gadget|%d" % bits)
    for v in (0, 1, q - 1, q // 3):
        x = g.sample(v, rng)
        assert sum(b << i for i, b in enumerate(x)) % q == v


def test_gadget_lattice_refuses_even_moduli():
    for q in (2, 1 << 20, 0):
        with pytest.raises(FEValidationError):
            td.GadgetLattice(q)


def test_gadget_samples_are_centred_with_the_width():
    g = td.GadgetLattice(Q40)
    rng = XofRandom(b"gadget-moments")
    xs = [g.sample(random.Random(i).randrange(Q40), rng) for i in range(300)]
    flat = [v for x in xs for v in x[1:-1]]  # inner coordinates
    mean = sum(flat) / len(flat)
    var = sum(v * v for v in flat) / len(flat)
    # x in Lambda_v^perp(g^T) ~ D_{., sigma_G}: per coordinate about sigma_G^2 (27) on the inner ones
    assert abs(mean) < 0.3 and 20 < var < 34, (mean, var)


def test_ternary_matrix():
    a = td.ternary_matrix(b"seed", 7, 50)
    assert a == td.ternary_matrix(b"seed", 7, 50) and a != td.ternary_matrix(b"seed", 7, 50, attempt=1)
    flat = [v for row in a for v in row]
    assert set(flat) <= {-1, 0, 1} and 100 < flat.count(0) < 250


def test_cholesky_fixed():
    m = [[Fraction(4), Fraction(2)], [Fraction(2), Fraction(3)]]
    bits = 100
    fixed = [[int(v * (1 << bits)) for v in row] for row in m]
    L = td._cholesky_fixed(fixed, bits)
    for i in range(2):
        for j in range(2):
            s = sum(L[i][t] * L[j][t] for t in range(2)) / 2 ** (2 * bits)
            assert abs(s - float(m[i][j])) < 1e-12
    assert td._cholesky_fixed([[1 << bits, 2 << bits], [2 << bits, 1 << bits]], bits) is None


def test_block_packing():
    rows = [[0, 5, Q40 - 1], [7, 8, 9]]
    data = td.pack_block(rows, Q40)
    assert len(data) == 6 * 5 and td.unpack_block(data, 2, 3, Q40) == rows
    with pytest.raises(FEValidationError):
        td.unpack_block(data[:-1], 2, 3, Q40)
    with pytest.raises(FEValidationError):
        td.unpack_block(b"\xff" * 30, 2, 3, Q40)


def test_trapdoor_known_answers(kat_trapdoor, which_backend):
    t = kat_trapdoor
    assert t.attempt == 0 and t.digest().hex() == KAT_DIGEST
    u = [(i * 1234567891) % Q40 for i in range(8)]
    rng = XofRandom(b"pyfe4ai/kat/trapdoor/x")
    x = t.preimage(u, rng)
    assert (hashlib.sha256(",".join(map(str, x)).encode()).hexdigest(), rng._counter, x[:5]) == KAT_PREIMAGE


def test_preimages_solve_the_target(kat_trapdoor):
    t = kat_trapdoor
    rng = XofRandom(b"targets")
    for i in range(5):
        u = [random.Random(100 + i).randrange(Q40) for _ in range(8)]
        x = t.preimage(u, rng)
        assert len(x) == t.m == 2 * 8 + 8 * 40 and t.a_times(x) == u


def test_the_trapdoor_block_is_g_minus_abar_r(kat_trapdoor):
    t = kat_trapdoor
    n, k = t.n, t.k
    for i in range(n):
        for j in range(n * k):
            abar_r = t.R[i][j] + sum(t.a_hat[i][s] * t.R[n + s][j] for s in range(n))
            g = (1 << (j % k)) if j // k == i else 0
            assert t.B[i][j] == (g - abar_r) % Q40
    # A [R; I] = G: the trapdoor relation, column by column
    for j in range(0, n * k, 37):
        col = [t.R[i][j] for i in range(2 * n)] + [1 if c == j else 0 for c in range(n * k)]
        assert t.a_times(col) == [(1 << (j % k)) if j // k == i else 0 for i in range(n)]


def test_preimages_are_spherical(kat_trapdoor):
    """Covariance s^2 I: the variance per coordinate is s^2 (within 12 %), and x1 is uncorrelated with R x2 (without
    the perturbation x1 = R x2 exactly, a correlation of 1)."""
    t = kat_trapdoor
    s2 = float(t.s_sq)
    rng = XofRandom(b"spherical")
    xs = [t.preimage([random.Random(i).randrange(Q40) for _ in range(8)], rng) for i in range(40)]
    n2 = 2 * t.n
    var = sum(v * v for x in xs for v in x) / (len(xs) * t.m)
    assert abs(var / s2 - 1) < 0.12, (var, s2)
    num = den1 = den2 = 0
    for x in xs:
        rx2 = [sum(r * b for r, b in zip(row, x[n2:])) for row in t.R]
        for a, b in zip(x[:n2], rx2):
            num += a * b
            den1 += a * a
            den2 += b * b
    corr = num / math.sqrt(den1 * den2)
    assert abs(corr) < 0.08, corr


def test_too_small_a_width_is_refused():
    with pytest.raises(FEValidationError, match="too small"):
        td.MP12Trapdoor(Q40, 8, "cd" * 32, b"r" * 32, Fraction(30))


def test_preimage_target_length(kat_trapdoor):
    with pytest.raises(FEValidationError):
        kat_trapdoor.preimage([1, 2, 3], XofRandom(b"x"))


def test_the_python_backend_has_no_native_preimage(kat_trapdoor):
    with backend.backend("python"):
        assert backend.ops().trapdoor_preimage(kat_trapdoor, [0] * 8, XofRandom(b"x")) is None


# ---------------------------------------------------------------------------
# parameters


@pytest.mark.parametrize("n,eta,bx,by", [(8, 1, 1, 1), (16, 2, 4, 4), (32, 4, 8, 8), (64, 16, 16, 16), (16, 3, 100, 7)])
def test_derived_parameters_meet_their_constraints(n, eta, bx, by):
    p = ibp.derive_ib_lwe_parameters(n, eta, bx, by)
    assert gp.is_prime(p.q) and p.q.bit_length() == p.k and p.m == 2 * n + n * p.k
    assert p.K == 2 * eta * bx * by + 1
    sg2 = float(td.GADGET_SIGMA ** 2)
    s = math.sqrt(p.sigma_p ** 2 + sg2)
    assert abs(s - p.s) < 1e-9
    # Lemma A.4: s sqrt(2 pi) >= 10 * 2 X sqrt(eta)
    assert s * math.sqrt(2 * math.pi) >= 20 * max(bx, 1) * math.sqrt(eta) - 1e-9
    # min-entropy: m h >= 2 n k + 2 lambda
    assert p.m * p.entropy_bits >= 2 * n * p.k + 256
    # correctness margin: q / K >= 4 * 12 sigma Y sqrt(eta) sqrt(s1(Z)^2 + 1)
    hv = math.sqrt((s * (math.sqrt(eta) + math.sqrt(p.m) + 6)) ** 2 + 1)
    assert p.sigma_ct >= 2 * p.lwe_sigma * hv
    assert p.q / p.K >= 4 * 12 * p.sigma_ct * max(by, 1) * math.sqrt(eta) * hv
    assert p.lwe_128_bound is None  # toy dimensions are below the estimator table


def test_large_bounds_raise_the_width():
    small = ibp.derive_ib_lwe_parameters(16, 4, 4, 4)
    large = ibp.derive_ib_lwe_parameters(16, 4, 2000, 4)
    assert large.sigma_p > small.sigma_p and large.s * math.sqrt(2 * math.pi) >= 20 * 2000 * 2


@pytest.mark.parametrize("bad", [(1, 1, 1, 1), (8, 0, 1, 1), (8, 1, -1, 1), (8, 1, 1, 1, 0)])
def test_bad_sizes_are_refused(bad):
    with pytest.raises(FEValidationError):
        ibp.derive_ib_lwe_parameters(*bad)


def test_the_native_kernel_takes_the_default_toy_parameters():
    """The configurations of sife/ib_lwe up to lwe_n = 64, eta = 16, X = Y = 16 (the defaults are lwe_n = 64,
    eta = 4) and the known-answer trapdoor are within the native kernel's range (its i128 bounds), so their
    preimages run natively."""
    if not backend.available():
        pytest.skip("the native extension is not built")
    from pyfe4ai.backend import native_impl

    p = ibp.derive_ib_lwe_parameters(64, 16, 16, 16)
    t = td.MP12Trapdoor(p.q, 64, "ef" * 32, b"r" * 32, p.sigma_p)
    assert native_impl._mp12_object(t) is not None


def test_a_trapdoor_beyond_the_native_range_falls_back_to_the_same_values():
    """q above 2^63: the native backend hands the preimage to the reference, with the same draws."""
    q = int(gp.prev_prime(1 << 64))
    t = td.MP12Trapdoor(q, 2, "01" * 32, b"r" * 32, Fraction(300))
    u = [5, q - 7]
    with backend.backend("python"):
        ref = t.preimage(u, XofRandom(b"wide"))
    if backend.available():
        with backend.backend("native"):
            assert t.preimage(u, XofRandom(b"wide")) == ref
    assert t.a_times(ref) == u


def _covariance_zmax(t, n_samples, seed):
    """max |z| over the entries of the empirical covariance of preimages against s^2 I (se from the Gaussian's 4th
    moments: s^2 sqrt(1 / N) off the diagonal, s^2 sqrt(2 / N) on it)."""
    import numpy as np

    rnd = random.Random(seed)
    rng = XofRandom(b"covariance|%d" % seed)
    xs = np.empty((n_samples, t.m), dtype=np.float64)
    for i in range(n_samples):
        u = [rnd.randrange(t.q) for _ in range(t.n)]
        xs[i] = t.preimage(u, rng)
    s2 = float(t.s_sq)
    cov = xs.T @ xs / n_samples
    z = 0.0
    for i in range(t.m):
        for j in range(i, t.m):
            se = s2 * math.sqrt((2 if i == j else 1) / n_samples)
            z = max(z, abs(cov[i, j] - (s2 if i == j else 0)) / se)
    return z


def test_the_perturbation_gives_a_spherical_covariance_with_a_control(monkeypatch):
    """At a small sigma_p, where sigma_G^2 [R; I][R; I]^T is a large part of s^2, the covariance of the preimages is
    s^2 I (max |z| over the 105 entries below 5.5, about 4e-6 under the null), and the same trapdoor with the
    conditional centre of p1 dropped (mu = 0, which leaves Cov(x1, x2) = sigma_G^2 R) fails. Native
    where the extension is built (40000 preimages), else Python with fewer."""
    n_samples = 40000 if backend.available() else 6000
    t = td.MP12Trapdoor(31, 2, "c3" * 32, b"pyfe4ai/test/covariance/R", Fraction(15))
    assert t.m == 14
    with backend.backend("native" if backend.available() else "python"):
        assert _covariance_zmax(t, n_samples, 1) < 5.5
    # control: the reference with mu = 0 (the Python backend, where the change takes effect)
    original = td.MP12Trapdoor.perturbation_centers

    def without_mu(self, p2, y):
        shift = td.CHOL_BITS + td.CONT_BITS - sc.CENTER_BITS
        return [sum(a * b for a, b in zip(self.L[i], y)) >> shift for i in range(2 * self.n)]

    monkeypatch.setattr(td.MP12Trapdoor, "perturbation_centers", without_mu)
    with backend.backend("python"):
        assert _covariance_zmax(t, 6000, 2) > 8
    monkeypatch.setattr(td.MP12Trapdoor, "perturbation_centers", original)
