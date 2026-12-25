"""Parameters of the lattice identity-based unbounded IPFE ``sife/ib_unbounded_lwe`` (CT26 Sec. 5).

Cini and Tairi, "(Fine-Grained) Unbounded Inner-Product Functional Encryption
from LWE", ePrint 2026/062 (preprint of 2026-01-16), Sec. 5 (``Pi_3``) with the
parameter list of Sec. 3.1 (p. 15). The paper states every constraint up to
``O(.)`` and ``lambda^omega(1)``; :func:`derive_ib_unbounded_lwe_parameters`
solves them for the implementation with explicit constants. All widths are
standard deviations (the convention of
:func:`~pyfe4ai.primitives.sampling.discrete_gaussian_facct`).

* **Dimensions.** ``n`` (LWE), ``k = bits(q)``. ``A`` and ``B`` are MP12
  computational trapdoors (``2 n + n k`` columns,
  :class:`~pyfe4ai.primitives.lattice.trapdoor.MP12Trapdoor`), padded with
  uniform columns to ``m >= (n + 1) k + 2 kappa + log2 n``, the bound of the
  generalized leftover hash lemma used for ``W = B W~ - k G`` and ``Y = B Y~ -
  l* G`` (hybrids ``H_{3,k,1}``, ``H_{3,k,8}``). The gadget ``G`` is padded
  to ``n x m``.
* **tau1** (``k_{j,l}``): at least the width of ``B``'s own trapdoor and of
  the SampleRight step of ``H_{3,k,3}``, which samples with ``W~`` or ``Y~``
  (``{+-1}^{m x m}``, of which the ``n k`` gadget columns matter) as the
  trapdoor: ``sigma_p >= sqrt(2 sigma_G^2 (1 + s1^2))``, ``s1 = R_SLACK
  (sqrt(m) + sqrt(n k))``. The paper writes ``tau1 >= O(m^2)`` with its own
  trapdoor-quality measure.
* **tau2** (``T_l``): at least ``A``'s trapdoor width; the width condition of
  ACGU20's Lemma A.4 for the inner ALS layer (``tau2 sqrt(2 pi) >= 20 V
  sqrt(l_max)``) and its min-entropy condition, ``2 m log2 theta(2 V sqrt(l_max) / (tau2 sqrt(2
  pi))) >= 2 n k + 2 lambda``.
* Both are rounded up to ``(sigma_G^2 t + 1/t) / 2`` for an integer ``t``, so
  that the trapdoor's ``sigma_p = (sigma_G^2 t - 1/t) / 2`` and ``tau`` are
  rational with ``tau^2 = sigma_p^2 + sigma_G^2``: the extension columns of
  SampleLeft (Lemma 4) are drawn by FACCT at exactly ``tau``.
* **Noise.** ``chi`` the LWE width (toy 4). Noise flooding (Lemma 1, ``SD <=
  ||c|| / chi``) with ``2^-kappa``: ``chi' >= 2^kappa ||e_2 W~||`` with
  ``||e_2 W~|| <= 2 R_SLACK sqrt(m) * NORM chi sqrt(m)`` (``H_{3,k,6}``);
  ``chi'' >= 2^kappa ||[e_2|e_3|e_4]|| ||k||`` with both norms at ``NORM``
  times width times ``sqrt(3 m)`` (``H_{3,k,5}``).
* **Correctness** with the library's tail factor 12: the decryption noise
  ``sum_j y_j (e_{1,j} - <[e_2|e_3|e_4]_j, k_j>) - <e_0, T y>`` has variance
  at most ``l P^2 (chi''^2 + chi'^2 (NORM tau1)^2 3 m) + chi''^2 (tau2
  (sqrt(2m) + sqrt(l) + 6))^2 l P^2``; ``q >= K (2 * 12 sqrt(var) + 2)``,
  ``K = 2 l_max V P + 1`` (signed inputs, centred decoding).

``kappa`` is ``stat_param``. ``lambda`` (the min-entropy condition) is
``sec_param``. Under ``toy`` the defaults are small values for tests; the
``standard`` profile refuses the scheme with
:func:`ib_unbounded_lwe_standard_point`.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.lattice.ib_lwe_params import R_SLACK, TAIL, theta
from pyfe4ai.primitives.lattice.lwe_utils import WIDE_LWE_128_LOG_RATIO
from pyfe4ai.primitives.lattice.trapdoor import GADGET_SIGMA

#: Slack on the norm of a Gaussian vector over its width times ``sqrt(dim)``.
NORM = 1.2
#: The LWE width ``chi`` under ``toy`` (a toy value).
TOY_LWE_SIGMA = 4
#: The flooding and leftover-hash slack ``kappa`` under ``toy`` (a toy value; ``standard`` would need 128).
TOY_STAT_PARAM = 16
#: The smallest and largest modulus the derivation produces (bits).
MIN_Q_BITS, MAX_Q_BITS = 24, 4096
_SQ2PI = math.sqrt(2 * math.pi)
_G2 = GADGET_SIGMA ** 2


class IBULWEParameters(NamedTuple):
    """The derived parameters (see :func:`derive_ib_unbounded_lwe_parameters`)."""

    lwe_n: int
    max_length: int
    bound_x: int
    bound_y: int
    lwe_sigma: int
    stat_param: int
    q: int
    k: int
    m: int
    m_pad: int
    sigma_p_a: Fraction
    tau2: Fraction
    sigma_p_b: Fraction
    tau1: Fraction
    chi1: int
    chi2: int
    K: int
    entropy_bits: float


def pythagorean_width(minimum: float) -> tuple[Fraction, Fraction]:
    """``(sigma_p, tau)``, rational, ``tau^2 = sigma_p^2 + sigma_G^2`` and ``tau
    >= minimum``: ``tau = (sigma_G^2 t + 1/t) / 2`` for the smallest integer
    ``t >= 1`` that reaches *minimum*."""
    t = max(1, math.ceil((2 * minimum) / float(_G2)) - 1)
    while True:
        tau = (_G2 * t + Fraction(1, t)) / 2
        if tau >= minimum:
            return (_G2 * t - Fraction(1, t)) / 2, tau
        t += 1


def _prime_below(bits: int) -> int:
    v = gp.mpz(1) << bits
    while True:
        v -= 1
        if gp.is_prime(v, 50):
            return int(v)


def _mp12_sigma_p(n: int, k: int, s1_extra: float = 0.0) -> float:
    s1 = max(math.sqrt(0.5) * (math.sqrt(2 * n) + math.sqrt(n * k)) * R_SLACK, s1_extra)
    return math.sqrt(2 * float(_G2) * (1 + s1 ** 2))


def _solve(n: int, ell: int, bx: int, by: int, chi: float, kappa: int, lam: int) -> dict:
    K = 2 * ell * bx * by + 1
    dx = 2 * max(bx, 1) * math.sqrt(ell)
    k = MIN_Q_BITS
    for _ in range(200):
        m = max(2 * n + n * k, (n + 1) * k + 2 * kappa + math.ceil(math.log2(n)))
        # tau1: B's trapdoor and the SampleRight step with W~ / Y~ in {+-1}^{m x m}
        s1_right = R_SLACK * (math.sqrt(m) + math.sqrt(n * k))
        tau1_min = math.sqrt(_mp12_sigma_p(n, k, s1_right) ** 2 + float(_G2))
        sp_b, tau1 = pythagorean_width(tau1_min)
        # tau2: A's trapdoor, Lemma A.4, min-entropy over 2m rows
        tau2_min = max(math.sqrt(_mp12_sigma_p(n, k) ** 2 + float(_G2)), 20 * max(bx, 1) * math.sqrt(ell) / _SQ2PI)
        while True:
            sp_a, tau2 = pythagorean_width(tau2_min)
            h = math.log2(theta(dx / (float(tau2) * _SQ2PI)))
            if 2 * m * h >= 2 * n * k + 2 * lam:
                break
            tau2_min = float(tau2) * 1.25
        chi1 = math.ceil(2 ** kappa * 2 * R_SLACK * math.sqrt(m) * NORM * chi * math.sqrt(m))
        chi2 = math.ceil(2 ** kappa * NORM * chi1 * math.sqrt(3 * m) * NORM * float(tau1) * math.sqrt(3 * m))
        var = (ell * by ** 2 * (chi2 ** 2 + chi1 ** 2 * (NORM * float(tau1)) ** 2 * 3 * m)
               + chi2 ** 2 * (float(tau2) * (math.sqrt(2 * m) + math.sqrt(ell) + 6)) ** 2 * ell * max(by, 1) ** 2)
        k_new = max(MIN_Q_BITS, math.ceil(math.log2(K * (2 * TAIL * math.sqrt(var) + 2))) + 1)
        if k_new == k:
            break
        k = k_new
    return {"K": K, "k": k, "m": m, "sp_b": sp_b, "tau1": tau1, "sp_a": sp_a, "tau2": tau2, "h": h,
            "chi1": chi1, "chi2": chi2}


def derive_ib_unbounded_lwe_parameters(lwe_n: int, max_length: int, bound_x: int, bound_y: int,
                                       lwe_sigma: int = TOY_LWE_SIGMA, stat_param: int = TOY_STAT_PARAM,
                                       sec_param: int = 128) -> IBULWEParameters:
    """Solve the constraints of CT26 Sec. 3.1 (p. 15), as listed in the module
    docstring, for ``q`` (the largest prime below ``2^k``), by a fixed point
    in ``k``.

    Raises:
        FEValidationError: For bad sizes, or when no modulus below
            ``2^MAX_Q_BITS`` fits.
    """
    n, ell, bx, by, chi, kappa = (int(v) for v in (lwe_n, max_length, bound_x, bound_y, lwe_sigma, stat_param))
    if n < 2 or ell < 1 or bx < 0 or by < 0 or chi < 1 or kappa < 1:
        raise FEValidationError("need lwe_n >= 2, max_length >= 1, bounds >= 0, lwe_sigma >= 1, stat_param >= 1")
    p = _solve(n, ell, bx, by, chi, kappa, int(sec_param))
    if p["k"] > MAX_Q_BITS:
        raise FEValidationError("no modulus below 2^{} for these bounds".format(MAX_Q_BITS))
    q = _prime_below(p["k"])
    k = q.bit_length()
    core = 2 * n + n * k
    m = max(core, (n + 1) * k + 2 * kappa + math.ceil(math.log2(n)))
    return IBULWEParameters(n, ell, bx, by, chi, kappa, q, k, m, m - core, p["sp_a"], p["tau2"], p["sp_b"],
                            p["tau1"], p["chi1"], p["chi2"], p["K"], p["h"])


def _standard_point(n: int, log_chi: int, ell: int, bx: int, by: int, kappa: int) -> dict:
    p = _solve(n, ell, bx, by, 2.0 ** log_chi, kappa, 128)
    k, m = p["k"], p["m"]
    # statistical MP12 trapdoors at 128 bits: the public block of A and of B is n x nk (not seed-expandable)
    key_bits = math.ceil(math.log2(TAIL * float(p["tau1"]))) + 1
    return {"lwe_n": n, "log2_chi": log_chi, "log2_q": k, "m": m, "log2_q_over_chi": k - log_chi,
            "stat_param": kappa, "pk_blocks_bytes": 2 * n * n * k * k / 8,
            "ciphertext_bytes_per_coordinate": (3 * m + 1) * k / 8, "ciphertext_bytes_fixed": 2 * m * k / 8,
            "key_bytes_per_coordinate": 3 * m * key_bits / 8}


def ib_unbounded_lwe_standard_point(max_length: int, bound_x: int, bound_y: int, stat_param: int = 128) -> dict:
    """The smallest parameters of CT26 Sec. 5 that the estimator table of
    :data:`~pyfe4ai.primitives.lattice.lwe_utils.WIDE_LWE_128_LOG_RATIO`
    rates at 128 bits for ``LWE_{n, m, chi, q}`` (the problem of
    ``H_{3,k,7}``, the one with the largest ``q / chi``), for each tabulated
    ``chi``, with flooding at ``2^-stat_param``; the point with the smallest
    ciphertext per coordinate. Returns ``{"beyond_table": True, ...}`` with
    the sizes at the table's largest ``n`` (a lower bound) when no tabulated
    ``n`` suffices. Sizes in bytes; an estimate."""
    best = None
    for log_chi, row in WIDE_LWE_128_LOG_RATIO.items():
        for n in sorted(row):
            pt = _standard_point(n, log_chi, max_length, bound_x, bound_y, stat_param)
            if pt["log2_q_over_chi"] <= row[n]:
                if best is None or pt["ciphertext_bytes_per_coordinate"] < best["ciphertext_bytes_per_coordinate"]:
                    best = pt
                break
    if best is not None:
        best["beyond_table"] = False
        return best
    n_max = max(WIDE_LWE_128_LOG_RATIO[min(WIDE_LWE_128_LOG_RATIO)])
    pt = _standard_point(n_max, min(WIDE_LWE_128_LOG_RATIO), max_length, bound_x, bound_y, stat_param)
    pt["beyond_table"] = True
    return pt
