"""The lattice identity-based IPFE line (sife/ib_lwe, sampling_center, trapdoor): regression tests.

* The toy computational trapdoor is recovered from the public key by lattice reduction: B = G - [I | Ahat] R
  gives, per column of R, an LWE instance with n samples and a ternary secret and error, all with the same
  Ahat. One LLL of the 2n-dimensional lattice {(e, s) : e + Ahat s = 0 mod q} and Babai's nearest plane per
  column return R (here at the tests' lwe_n = 8 in pure Python; with fpylll the same takes about 30 s at
  the default lwe_n = 64 and 10 min at 128). The documentation quoted the toy points as about 2^33 to 2^40.
* The native SamplePre (rust/core/src/mp12.rs, documented constant-time in the secret values) divided
  secret i128 values: the centre of p1 by div_euclid (dividend -(R p2) mu_num 2^64) and u - A p by
  rem_euclid. The release build called ___divti3 / ___modti3 (compiler_builtins u128_div_rem, which branches
  on the leading zeros of the dividend) and branched on the remainder's sign.
* The arbitrary-centre sampler is documented "within about 2^-105 of D_{Z,sigma,c}" per sample; the exact
  output distribution of its integer algorithm was about 2^-62 to 2^-66 away (the exponent uses a 64-bit
  1/(sigma sqrt 2) and a 64-bit e, so t is off by about 2^-56, not 2^-100).
* The public parameters' digest (and the encryption key, which carries it) bound only q, n, A_seed and B:
  a copy of the public parameters with sigma_ct = 1 passed every check of SIFEIBLWE with the genuine
  encryption key, and its ciphertexts fell to the same lattice reduction.
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import gmpy2 as gp
import pytest

from pyfe4ai.core.exceptions import FEError
from pyfe4ai.primitives import sampling_center as sc
from pyfe4ai.schemes.sife.ib_lwe import SIFEIBLWE, SIFEIBLWEKeyGenerator

ROOT = Path(__file__).resolve().parents[2]
CONFIG = {"lwe_n": 8, "eta": 3, "bound_x": 6, "bound_y": 6}


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


# ------------------------------------------------------------------------------- the toy trapdoor


def _lll(basis, delta=Fraction(99, 100)):
    """Textbook LLL, exact rationals, incremental Gram-Schmidt."""
    b = [list(v) for v in basis]
    n = len(b)

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    bstar, mu, B = [], [[Fraction(0)] * n for _ in range(n)], [Fraction(0)] * n
    for i in range(n):
        v = [Fraction(x) for x in b[i]]
        for j in range(i):
            mu[i][j] = Fraction(dot(b[i], bstar[j])) / B[j]
            v = [x - mu[i][j] * y for x, y in zip(v, bstar[j])]
        bstar.append(v)
        B[i] = dot(v, v)

    def red(k, l):
        r = round(mu[k][l])
        if r:
            b[k] = [x - r * y for x, y in zip(b[k], b[l])]
            mu[k][l] -= r
            for j in range(l):
                mu[k][j] -= r * mu[l][j]

    k = 1
    while k < n:
        red(k, k - 1)
        if B[k] < (delta - mu[k][k - 1] ** 2) * B[k - 1]:
            m = mu[k][k - 1]
            bn = B[k] + m * m * B[k - 1]
            mu[k][k - 1] = m * B[k - 1] / bn
            B[k] = B[k - 1] * B[k] / bn
            B[k - 1] = bn
            b[k], b[k - 1] = b[k - 1], b[k]
            for j in range(k - 1):
                mu[k][j], mu[k - 1][j] = mu[k - 1][j], mu[k][j]
            for i in range(k + 1, n):
                t = mu[i][k]
                mu[i][k] = mu[i][k - 1] - m * t
                mu[i][k - 1] = t + mu[k][k - 1] * mu[i][k]
            k = max(k - 1, 1)
        else:
            for l in range(k - 2, -1, -1):
                red(k, l)
            k += 1
    return b


def _babai_residual(basis, target):
    """target minus the lattice vector Babai's nearest plane finds."""
    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    bstar, norms = [], []
    for v in basis:
        w = [Fraction(x) for x in v]
        for s, ns in zip(bstar, norms):
            c = dot(v, s) / ns
            w = [x - c * y for x, y in zip(w, s)]
        bstar.append(w)
        norms.append(dot(w, w))
    t = list(target)
    for i in range(len(basis) - 1, -1, -1):
        c = round(dot(t, bstar[i]) / norms[i])
        if c:
            t = [x - c * y for x, y in zip(t, basis[i])]
    return t


def _recover_r(q, n, k, a_hat, block):
    """R from public data only (q, n, Ahat expanded from the public seed, the block B)."""
    basis = [[q if j == i else 0 for j in range(2 * n)] for i in range(n)]
    basis += [[(-a_hat[i][j]) % q for i in range(n)] + [1 if c == j else 0 for c in range(n)] for j in range(n)]
    reduced = _lll(basis)
    cols = []
    for col in range(n * k):
        target = [(((1 << (col - i * k)) if i * k <= col < (i + 1) * k else 0) - block[i][col]) % q for i in range(n)]
        cols.append(_babai_residual(reduced, target + [0] * n))
    return [[cols[c][i] for c in range(n * k)] for i in range(2 * n)]


def test_the_toy_trapdoor_falls_to_lattice_reduction_as_documented():
    """Resolved in the documentation: the toy parameters have no security (a statistical trapdoor would need a
    perturbation over nk dimensions, out of reach of the Python reference). The recovery still succeeds; the
    documentation must say so and no longer quote the toy points as 2^33 to 2^40 or 2^38."""
    kg = SIFEIBLWEKeyGenerator(CONFIG)
    kg.setup()
    pp = kg.get_public_parameters()
    from pyfe4ai.primitives.lattice.lwe_matrix import SeededMatrix
    from pyfe4ai.primitives.lattice.trapdoor import unpack_block

    q, n = int(pp["q"]), int(pp["lwe_n"])
    k = q.bit_length()
    a_hat = [[int(v) for v in row] for row in SeededMatrix(pp["A_seed"], n, n, q).entries()]
    block = unpack_block(bytes.fromhex(pp["B"]), n, n * k, q)
    recovered = _recover_r(q, n, k, a_hat, block)
    assert recovered == kg.trapdoor.R  # the toy trapdoor falls, as documented
    security = (ROOT / "docs" / "security.rst")
    threat = (ROOT / "docs" / "threat_model.rst")
    if not security.exists():
        pytest.skip("the documentation sources are not in this tree")
    sec = " ".join(security.read_text(encoding="utf-8").split(".. _ib-lwe:", 1)[1].split(
        "Offline / online encryption", 1)[0].split())
    thr = " ".join(threat.read_text(encoding="utf-8").split("Identity-based inner-product FE (lattice, toy only)",
                                                             1)[1].split("Function-hiding", 1)[0].split())
    assert "no security" in sec and "LLL" in sec and "2^38" not in sec
    assert "which have none" in thr and "2^33" not in thr


# ---------------------------------------------------------------------------- division of secrets


def _fn_body(text: str, name: str) -> str:
    start = text.index("pub fn {}(".format(name))
    depth, i = 0, text.index("{", start)
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j + 1]
    raise AssertionError("unbalanced")


def test_native_preimage_has_no_variable_time_division_of_secrets():
    src = ROOT / "rust" / "core" / "src" / "mp12.rs"
    if not src.exists():
        pytest.skip("the Rust sources are not in this tree")
    body = _fn_body(src.read_text(encoding="utf-8"), "preimage")
    found = re.findall(r"\.(div_euclid|rem_euclid|checked_div|checked_rem)\(", body)
    assert not found, (
        "mp12::preimage divides secret i128 values ({}): ___divti3 / ___modti3 in the release build, "
        "variable-time, against the module's constant-time claim".format(", ".join(found)))


# ------------------------------------------------------------------- the arbitrary-centre sampler


def _exact_sd_log2(s2: Fraction, c: Fraction) -> float:
    table = sc.center_table(s2)
    cdt = sc.base_cdt()
    center = sc.fixed_center(c)
    base, frac = center >> sc.CENTER_BITS, center - ((center >> sc.CENTER_BITS) << sc.CENTER_BITS)
    probs, prev = {}, 0
    for z0 in range(sc.CDT_SIZE + 1):
        cur = cdt[z0] if z0 < sc.CDT_SIZE else 1 << 128
        weight = cur - prev
        prev = cur
        for b in (0, 1):
            z = z0 + 1 if b else -z0
            probs[z] = probs.get(z, 0) + weight * sc.exp_neg_fixed(sc._trial_exponent(table, z0, z, frac))
    total = sum(probs.values())
    with gp.context(precision=400):
        s2m = gp.mpfr(gp.mpq(s2.numerator, s2.denominator))
        f = gp.mpfr(frac) / gp.mpfr(2) ** sc.CENTER_BITS
        ideal = {z: gp.exp(-(z - f) ** 2 / (2 * s2m)) for z in range(-200, 201)}
        norm = sum(ideal.values())
        sd = sum(abs(gp.mpfr(probs.get(z, 0)) / gp.mpfr(total) - ideal[z] / norm) for z in ideal) / 2
        return float(gp.log2(sd))


@pytest.mark.parametrize("s2,c", [(Fraction(81, 16), Fraction(1, 3)), (Fraction(625, 16), Fraction(1, 1000))])
def test_one_sample_is_within_2_100_of_the_discrete_gaussian(s2, c):
    """The exact output distribution of the integer algorithm (the base table's weights times the acceptance
    thresholds exp_neg_fixed(t) / 2^120) against D_{Z,sigma,c} at 400 bits."""
    sd = _exact_sd_log2(s2, c)
    assert sd < -100, "statistical distance 2^{:.1f} per sample, documented about 2^-105".format(sd)


# ------------------------------------------------------------------ the noise width in the digest


def test_the_encryption_key_binds_the_noise_width_of_the_public_parameters():
    kg = SIFEIBLWEKeyGenerator(CONFIG)
    kg.setup()
    pp, ek = kg.get_public_parameters(), kg.get_private_keys()
    tampered = dict(pp, sigma_ct=1)
    with pytest.raises(FEError):
        enc = SIFEIBLWE({"keys": {"pp": tampered, "sk": ek}})
        enc.encrypt([1, 2, 3], identity="alice")
        pytest.fail("public parameters with sigma_ct {} -> 1 pass with the genuine encryption key".format(
            pp["sigma_ct"]))
