"""Parameters of the lattice key-policy attribute-based IPFE ``sife/kp_ab_lwe`` (PD21 Sec. 4).

Pal and Dutta, "Attribute-Based Access Control for Inner Product Functional
Encryption from LWE", LATINCRYPT 2021 (followed here: ePrint 2021/178 of
2021-02-21), Sec. 4, with
the evaluation algorithms of BGG+14 Sec. 4.1-4.3
(:mod:`pyfe4ai.primitives.lattice.bgg_eval`). The paper's parameter list (p.
18) is asymptotic; :func:`derive_kp_ab_lwe_parameters` solves the constraints
of the project's argument with explicit constants. All widths are standard
deviations (:func:`~pyfe4ai.primitives.sampling.discrete_gaussian_facct`).

* **Dimensions.** ``n`` (LWE), ``k = bits(q)``. ``A = [I | Ahat | G - Abar R |
  E]``: an MP12 computational trapdoor (``2 n + n k`` columns,
  :class:`~pyfe4ai.primitives.lattice.trapdoor.MP12Trapdoor`) and ``m_pad =
  (n + 1) k + 2 kappa + ceil(log2 n) + 2 ceil(log2(64 m))`` uniform columns
  ``E``, on which the generalized leftover hash lemma (BGG+14 Lemma 2.7) makes
  ``B_i = A S_i - a*_i G`` uniform given ``S_i^T e``: per column of ``S_i`` the
  statistical distance is at most ``2^-(kappa + 1) / sqrt(n)`` divided by the
  number of columns (at most ``64 m``, the universe's limit times ``m``), with
  the leakage counted as one value mod ``q`` per column. ``m`` is the sum;
  ``G`` is padded to ``n x m`` and every ``B_i`` is ``n x m``.
* **gamma_S**, the bound on ``s1(S_f)`` for a policy of multiplicative depth
  ``<= max_depth``: ``20 sqrt(m)`` for ``S_i in {+-1}^{m x m}`` (BGG+14 Lemma
  2.5, with overwhelming probability), times
  :func:`~pyfe4ai.primitives.lattice.bgg_eval.level_factor` per level.
* **rho** (the columns of ``R_f``): at least ``A``'s trapdoor width; the
  width of SampleLeft with ``S_f`` (tag ``-1``) for the keys of the policies
  that reject the challenge attribute, ``sqrt(2 sigma_G^2 (1 + gamma_S^2) +
  sigma_G^2)`` as for MP12; the width condition of ACGU20's Lemma A.4 for the
  final ALS argument (``rho sqrt(2 pi) >= 20 X sqrt(l)``) and its min-entropy
  condition over the ``m`` rows of ``Z1``, ``m log2 theta(2 X sqrt(l) / (rho
  sqrt(2 pi))) >= 2 n k + 2 lambda``. Rounded up to ``(sigma_G^2 t + 1/t) /
  2`` so that the trapdoor's ``sigma_p`` is rational with ``rho^2 = sigma_p^2
  + sigma_G^2``.
* **Noise.** ``chi`` the LWE width of ``c0`` and ``e2`` (toy 4). ``tau`` (``e3``)
  floods the ``eta`` values ``Z^T (e1 | S_f*^T e1) = (Z_top + S_f* Z_bot)^T
  e1`` at ``2^-kappa`` (Lemma 1, ``SD <= ||c||_2 / tau``): each is Gaussian in
  ``e1`` of width at most ``chi NORM rho sqrt(m) (1 + gamma_S)``, so ``tau >=
  2^kappa sqrt(eta) t chi NORM rho sqrt(m) (1 + gamma_S)`` with the tail
  factor ``t = max(12, sqrt(2 ln 2 (kappa + log2 eta + 1)))``.
* **Correctness** with the library's tail factor 12: the decryption noise
  ``y^T (e2 + e3) - (R_f y)^T (e1 | e_f)``, ``e_f = M^T e1`` with ``s1(M) <=
  gamma_S``, has variance at most ``l Y^2 (chi^2 + tau^2) + (chi NORM rho Y
  sqrt(l) sqrt(m) (1 + gamma_S))^2``; ``q >= K (2 * 12 sqrt(var) + 2)``, ``K =
  2 l X Y + 1`` (signed inputs, centred decoding).

``kappa`` is ``stat_param``, ``lambda`` is ``sec_param``. Under ``toy`` the
defaults are small values for tests; the ``standard`` profile refuses the
scheme with :func:`kp_ab_lwe_standard_point`.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.lattice.bgg_eval import level_factor
from pyfe4ai.primitives.lattice.ib_lwe_params import TAIL, theta
from pyfe4ai.primitives.lattice.ib_unbounded_lwe_params import NORM, _mp12_sigma_p, _prime_below
from pyfe4ai.primitives.lattice.lwe_utils import WIDE_LWE_128_LOG_RATIO
from pyfe4ai.primitives.lattice.trapdoor import GADGET_SIGMA

#: The LWE width ``chi`` under ``toy`` (a toy value).
TOY_LWE_SIGMA = 4
#: The flooding and leftover-hash slack ``kappa`` under ``toy`` (a toy value; ``standard`` would need 128).
TOY_STAT_PARAM = 16
#: The smallest and largest modulus the derivation produces (bits).
MIN_Q_BITS, MAX_Q_BITS = 24, 4096
#: The bound on ``s1(S)`` of ``S in {+-1}^{m x m}`` over ``sqrt(m)`` (BGG+14 Lemma 2.5).
S1_SIGNS = 20
_SQ2PI = math.sqrt(2 * math.pi)
_G2 = float(GADGET_SIGMA ** 2)


class KPABLWEParameters(NamedTuple):
    """The derived parameters (see :func:`derive_kp_ab_lwe_parameters`)."""

    lwe_n: int
    attributes: int
    max_depth: int
    eta: int
    bound_x: int
    bound_y: int
    lwe_sigma: int
    stat_param: int
    q: int
    k: int
    m: int
    m_pad: int
    gamma_s: float
    sigma_p: Fraction
    rho: Fraction
    tau: int
    K: int
    entropy_bits: float


def pythagorean_width(minimum: float) -> tuple[Fraction, Fraction]:
    """``(sigma_p, rho)``, rational, ``rho^2 = sigma_p^2 + sigma_G^2``, ``rho >=
    minimum``: ``rho = (sigma_G^2 t + 1/t) / 2`` for the smallest integer ``t
    >= 1`` that reaches *minimum* (as
    :func:`~pyfe4ai.primitives.lattice.ib_unbounded_lwe_params.pythagorean_width`,
    with the first ``t`` computed exactly, so that widths beyond ``2^53`` take
    at most two steps)."""
    g2 = GADGET_SIGMA ** 2
    target = Fraction(minimum)
    t = max(1, math.ceil(2 * target / g2) - 1)
    while True:
        rho = (g2 * t + Fraction(1, t)) / 2
        if rho >= target:
            return (g2 * t - Fraction(1, t)) / 2, rho
        t += 1


def log2_theta(t: float) -> float:
    """``log2 sum_j exp(-pi j^2 t^2)`` (``t > 0``); for ``t < 1`` by Poisson
    summation, ``(1 / t) sum_j exp(-pi j^2 / t^2)``, whose terms fall fast
    (the direct sum needs about ``10 / t`` terms)."""
    if t >= 1:
        return math.log2(theta(t))
    dual = 1 + 2 * sum(math.exp(-math.pi * (j / t) ** 2) for j in range(1, 8))
    return math.log2(dual) - math.log2(t)


def _dims(n: int, k: int, kappa: int) -> tuple:
    core = 2 * n + n * k
    base = (n + 1) * k + 2 * kappa + math.ceil(math.log2(n))
    union = 2 * math.ceil(math.log2(64 * (core + base + 256)))    # columns of the S_i: at most 64 m
    pad = base + union
    return core, pad, core + pad


def flooding_tail(kappa: int, eta: int) -> float:
    """The tail factor of the flooded values: ``max(12, sqrt(2 ln 2 (kappa +
    log2 eta + 1)))``, so that all ``eta`` stay within it except with
    probability ``2^-kappa``."""
    return max(float(TAIL), math.sqrt(2 * math.log(2) * (kappa + math.log2(eta) + 1)))


def _solve(n: int, depth: int, ell: int, bx: int, by: int, chi: float, kappa: int, lam: int) -> dict:
    K = 2 * ell * bx * by + 1
    dx = 2 * max(bx, 1) * math.sqrt(ell)
    k = MIN_Q_BITS
    for _ in range(200):
        _, pad, m = _dims(n, k, kappa)
        gamma_s = S1_SIGNS * math.sqrt(m) * level_factor(n, k, m) ** depth
        rho_min = max(math.sqrt(_mp12_sigma_p(n, k) ** 2 + _G2),
                      math.sqrt(_mp12_sigma_p(n, k, gamma_s) ** 2 + _G2),
                      20 * max(bx, 1) * math.sqrt(ell) / _SQ2PI)
        while True:
            sp, rho = pythagorean_width(rho_min)
            h = log2_theta(dx / (float(rho) * _SQ2PI))
            if m * h >= 2 * n * k + 2 * lam:
                break
            rho_min = float(rho) * 1.25
        with gp.context(gp.get_context(), precision=160):     # tau^2 can pass the range of a float
            spread = NORM * gp.mpfr(float(rho)) * gp.sqrt(m) * (1 + gp.mpfr(gamma_s))
            tau = int(gp.ceil(gp.mpfr(2) ** kappa * gp.sqrt(ell) * flooding_tail(kappa, ell) * chi * spread))
            yb = max(by, 1)
            var = ell * yb ** 2 * (chi ** 2 + gp.mpfr(tau) ** 2) + (chi * spread * yb * gp.sqrt(ell)) ** 2
            k_new = max(MIN_Q_BITS, int(gp.ceil(gp.log2(K * (2 * TAIL * gp.sqrt(var) + 2)))) + 1)
        if k_new == k:
            break
        k = k_new
    return {"K": K, "k": k, "m": m, "pad": pad, "gamma_s": gamma_s, "sp": sp, "rho": rho, "tau": tau, "h": h}


def derive_kp_ab_lwe_parameters(lwe_n: int, attributes: int, max_depth: int, eta: int, bound_x: int, bound_y: int,
                                lwe_sigma: int = TOY_LWE_SIGMA, stat_param: int = TOY_STAT_PARAM,
                                sec_param: int = 128) -> KPABLWEParameters:
    """Solve the constraints listed in the module docstring for ``q`` (the
    largest prime below ``2^k``) by a fixed point in ``k``.

    Raises:
        FEValidationError: For bad sizes, or when no modulus below
            ``2^MAX_Q_BITS`` fits.
    """
    n, attrs, depth, ell, bx, by, chi, kappa = (int(v) for v in (lwe_n, attributes, max_depth, eta, bound_x, bound_y,
                                                                lwe_sigma, stat_param))
    if n < 2 or attrs < 1 or depth < 0 or ell < 1 or bx < 0 or by < 0 or chi < 1 or kappa < 1:
        raise FEValidationError("need lwe_n >= 2, attributes >= 1, max_depth >= 0, eta >= 1, bounds >= 0, "
                                "lwe_sigma >= 1, stat_param >= 1")
    p = _solve(n, depth, ell, bx, by, chi, kappa, int(sec_param))
    if p["k"] > MAX_Q_BITS:
        raise FEValidationError("no modulus below 2^{} for these bounds".format(MAX_Q_BITS))
    q = _prime_below(p["k"])
    if q.bit_length() != p["k"]:
        raise FEValidationError("no prime of {} bits".format(p["k"]))
    return KPABLWEParameters(n, attrs, depth, ell, bx, by, chi, kappa, q, p["k"], p["m"], p["pad"], p["gamma_s"],
                             p["sp"], p["rho"], p["tau"], p["K"], p["h"])


def _standard_point(n: int, log_chi: int, attrs: int, depth: int, ell: int, bx: int, by: int, kappa: int) -> dict:
    p = _solve(n, depth, ell, bx, by, 2.0 ** log_chi, kappa, 128)
    k, m = p["k"], p["m"]
    key_bits = math.ceil(math.log2(TAIL * float(p["rho"]) * math.sqrt(ell) * max(by, 1))) + 1
    # a statistical MP12 trapdoor at 128 bits: the public block of A is n x nk (not seed-expandable)
    return {"lwe_n": n, "log2_chi": log_chi, "log2_q": k, "m": m, "log2_q_over_chi": k - log_chi,
            "stat_param": kappa, "max_depth": depth, "attributes": attrs, "pk_block_bytes": n * n * k * k / 8,
            "ciphertext_bytes": (m * (attrs + 1) + ell) * k / 8, "key_bytes": 2 * m * key_bits / 8}


def kp_ab_lwe_standard_point(attributes: int, max_depth: int, eta: int, bound_x: int, bound_y: int,
                             stat_param: int = 128) -> dict:
    """The smallest parameters of PD21 Sec. 4 (as implemented) that the
    estimator table of
    :data:`~pyfe4ai.primitives.lattice.lwe_utils.WIDE_LWE_128_LOG_RATIO`
    rates at 128 bits for ``LWE_{n, m, chi, q}`` (the problem of the final
    LWE step, ``c0``), for each tabulated ``chi``, with flooding at
    ``2^-stat_param``; the point with the smallest ciphertext. Returns
    ``{"beyond_table": True, ...}`` with the sizes at the table's largest
    ``n`` (a lower bound) when no tabulated ``n`` suffices. Sizes in bytes; an
    estimate."""
    best = None
    for log_chi, row in WIDE_LWE_128_LOG_RATIO.items():
        for n in sorted(row):
            pt = _standard_point(n, log_chi, attributes, max_depth, eta, bound_x, bound_y, stat_param)
            if pt["log2_q_over_chi"] <= row[n]:
                if best is None or pt["ciphertext_bytes"] < best["ciphertext_bytes"]:
                    best = pt
                break
    if best is not None:
        best["beyond_table"] = False
        return best
    n_max = max(WIDE_LWE_128_LOG_RATIO[min(WIDE_LWE_128_LOG_RATIO)])
    pt = _standard_point(n_max, min(WIDE_LWE_128_LOG_RATIO), attributes, max_depth, eta, bound_x, bound_y,
                         stat_param)
    pt["beyond_table"] = True
    return pt
