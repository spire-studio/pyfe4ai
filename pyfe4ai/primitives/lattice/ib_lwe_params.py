"""Parameters of the lattice identity-based IPFE ``sife/ib_lwe`` (ACGU20 Sec. 4).

Abdalla, Catalano, Gay, Ursu, "Inner-Product Functional Encryption with
Fine-Grained Access Control" (ASIACRYPT 2020; full version ePrint 2020/577),
Sec. 4, Fig. 11 with the ALS variant of App. A. The paper states the
constraints asymptotically; :func:`derive_ib_lwe_parameters` solves them for
the implementation (MP12 computational trapdoor of
:mod:`pyfe4ai.primitives.lattice.trapdoor`, signed bounds ``|x_i| <= X``,
``|y_i| <= Y``, centred decoding) by the project's own estimate:

* **width of ``Z_id``.** The Gaussian parameter of ``Z`` is at least ``10
  |x'|`` for ``x' = (x1 - x0) / g``, at most ``2 X sqrt(eta)`` (Lemma A.4).
* **min-entropy.** Per coordinate the coset distribution of ``Z`` has
  min-entropy ``log2 theta(|x'| / rho_s)``, ``theta(t) = sum_j exp(-pi j^2
  t^2)``; the condition ``m h >= 2 n log2 q + 2 lambda`` is checked with that
  ``h`` (it then holds for ``m = n (k + 2)``).
* **noise.** ``sigma = 2 r s1([I; Z])`` (NoiseGen, Lemma 4.7), ``r`` the LWE
  width of the reduction; ``s1(Z) <= s (sqrt(eta) + sqrt(m) + 6)`` (Lemma 4.1
  with constant 1, an estimate).
* **correctness** with the tail factor 12 of the library: ``q`` prime and
  ``q / K >= 4 * 12 sigma Y sqrt(eta) sqrt(s1(Z)^2 + 1)``, ``K = 2 eta X Y + 1``.

Under the ``standard`` profile the scheme is refused:
:func:`ib_lwe_standard_point` gives the 128-bit sizes the refusal quotes
(statistical MP12 trapdoor, read from
:data:`~pyfe4ai.primitives.lattice.lwe_utils.WIDE_LWE_128_LOG_RATIO`).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.lattice.lwe_utils import WIDE_LWE_128_LOG_RATIO, wide_lwe_bound
from pyfe4ai.primitives.lattice.trapdoor import GADGET_SIGMA

#: The tail factor of the decryption error (the library's ``GAUSSIAN_TAIL_CUT``).
TAIL = 12
#: Slack on the estimate of ``s1(R)`` (the trapdoor generation checks the real one).
R_SLACK = 1.25
#: The LWE width of the reduction under ``toy`` (a toy value).
TOY_LWE_SIGMA = 4
#: The smallest and largest modulus the derivation produces (bits).
MIN_Q_BITS, MAX_Q_BITS = 24, 1024
_SQ2PI = math.sqrt(2 * math.pi)


def theta(t: float) -> float:
    """``sum_j exp(-pi j^2 t^2)`` over the integers (``t > 0``)."""
    jmax = int(10 / t) + 2
    return 1 + 2 * sum(math.exp(-math.pi * (j * t) ** 2) for j in range(1, jmax))


class IBLWEParameters(NamedTuple):
    """The derived parameters (see :func:`derive_ib_lwe_parameters`)."""

    lwe_n: int
    eta: int
    bound_x: int
    bound_y: int
    lwe_sigma: int
    q: int
    k: int
    m: int
    sigma_p: int
    s: float
    sigma_ct: int
    K: int
    entropy_bits: float
    lwe_128_bound: int | None


def _prev_prime(bits: int) -> int:
    v = gp.mpz(1) << bits
    while True:
        v -= 1
        if gp.is_prime(v, 50):
            return int(v)


def derive_ib_lwe_parameters(lwe_n: int, eta: int, bound_x: int, bound_y: int, lwe_sigma: int = TOY_LWE_SIGMA,
                             sec_param: int = 128) -> IBLWEParameters:
    """Solve the constraints of ACGU20 Sec. 4 (by the estimate above) for ``q``.

    The fixed point in ``k = bits(q)``: ``m = 2n + nk``; ``s1(R)`` estimated
    as ``sqrt(1/2) (sqrt(2n) + sqrt(nk))`` times :data:`R_SLACK`; ``sigma_p =
    ceil(sqrt(2 sigma_G^2 (1 + s1(R)^2)))``, raised for Lemma A.4 (``s
    sqrt(2 pi) >= 20 X sqrt(eta)``) and for the min-entropy condition; ``s^2
    = sigma_p^2 + sigma_G^2``; the noise and the modulus as in the module
    docstring; ``q`` the largest prime below ``2^k``.

    Raises:
        FEValidationError: For bad sizes, or when no modulus below
            ``2^MAX_Q_BITS`` fits.
    """
    n, eta, bx, by, r = (int(v) for v in (lwe_n, eta, bound_x, bound_y, lwe_sigma))
    if n < 2 or eta < 1 or bx < 0 or by < 0 or r < 1:
        raise FEValidationError("need lwe_n >= 2, eta >= 1, bounds >= 0 and lwe_sigma >= 1")
    K = 2 * eta * bx * by + 1
    dx = max(2 * bx, 1) * math.sqrt(eta)          # max |x'|
    sg2 = float(GADGET_SIGMA ** 2)
    k = MIN_Q_BITS
    for _ in range(200):
        m = 2 * n + n * k
        s1_r = math.sqrt(0.5) * (math.sqrt(2 * n) + math.sqrt(n * k)) * R_SLACK
        sigma_p = math.ceil(math.sqrt(2 * sg2 * (1 + s1_r ** 2)))
        s_min = 20 * max(bx, 1) * math.sqrt(eta) / _SQ2PI   # Lemma A.4 in standard deviations
        sigma_p = max(sigma_p, math.ceil(math.sqrt(max(s_min ** 2 - sg2, 0))))
        while True:
            s = math.sqrt(sigma_p ** 2 + sg2)
            h = math.log2(theta(dx / (s * _SQ2PI)))
            if m * h >= 2 * n * k + 2 * sec_param:
                break
            sigma_p = math.ceil(sigma_p * 1.25)
        s1_z = s * (math.sqrt(eta) + math.sqrt(m) + 6)
        hv = math.sqrt(s1_z ** 2 + 1)
        sigma_ct = math.ceil(2 * r * hv)
        err = TAIL * sigma_ct * math.sqrt(eta) * max(by, 1) * hv
        k_new = max(MIN_Q_BITS, math.ceil(math.log2(4 * K * err)) + 1)
        if k_new == k:
            break
        k = k_new
    if k > MAX_Q_BITS:
        raise FEValidationError("no modulus below 2^{} for these bounds".format(MAX_Q_BITS))
    q = _prev_prime(k)
    return IBLWEParameters(n, eta, bx, by, r, q, q.bit_length(), 2 * n + n * q.bit_length(), sigma_p, s,
                           sigma_ct, K, h, wide_lwe_bound(n, r))


# ---------------------------------------------------------------------------
# the 128-bit point (statistical MP12 trapdoor), for the refusal

#: Smoothing factor of the statistical trapdoor's preimage parameter (MP12).
_ETA = 6.0


def _standard_point(n: int, log_r: int, eta: int, bx: int, by: int) -> dict:
    K = 2 * eta * bx * by + 1
    r = 2.0 ** log_r
    dx = 2 * bx * math.sqrt(eta)
    k = 32
    for _ in range(200):
        m = 2 * n * k                                       # mbar = nk (statistical) + nk
        s1_r = math.sqrt(n * k) + math.sqrt(n * k)
        rho_s = max(_ETA * math.sqrt(5.0) * math.sqrt(s1_r ** 2 + 1), 10 * dx)   # MP12; Lemma A.4
        h = math.log2(theta(dx / rho_s))
        m = max(m, math.ceil((2 * n * k + 2 * 128) / h))
        rho = rho_s / _SQ2PI
        hv = math.sqrt((rho * (math.sqrt(eta) + math.sqrt(m) + _ETA)) ** 2 + 1)
        sigma = 2 * r * hv
        k_new = math.ceil(math.log2(2 * K * TAIL * sigma * math.sqrt(eta) * by * hv)) + 1
        if k_new == k:
            break
        k = k_new
    key_bits = math.ceil(math.log2(TAIL * rho * math.sqrt(eta) * by)) + 1
    return {"lwe_n": n, "log2_q": k, "m": m, "log2_r": log_r, "log2_q_over_r": k - log_r,
            "pk_block_bytes": n * n * k * k / 8, "ciphertext_bytes": (m + eta) * k / 8,
            "key_bytes": m * key_bits / 8}


def ib_lwe_standard_point(eta: int, bound_x: int, bound_y: int) -> dict:
    """The smallest 128-bit parameters of ACGU20 Sec. 4 (by the project's estimate) for
    *eta*, *bound_x*, *bound_y*: for each tabulated error width ``r`` of
    :data:`~pyfe4ai.primitives.lattice.lwe_utils.WIDE_LWE_128_LOG_RATIO`, the
    smallest tabulated ``n`` whose bound covers ``log2(q / r)``, with the
    statistical MP12 trapdoor (the computational one would add an LWE problem
    with ternary errors, far below 128 bits at these moduli); the point with
    the smallest ciphertext. Sizes in bytes: the public block ``G - Abar R``
    (``n x nk`` entries mod ``q``, not seed-expandable), a ciphertext, a
    functional key (short integers). An estimate (the module docstring lists
    its assumptions)."""
    best = None
    for log_r, row in WIDE_LWE_128_LOG_RATIO.items():
        for n in sorted(row):
            p = _standard_point(n, log_r, eta, bound_x, bound_y)
            if p["log2_q_over_r"] <= row[n]:
                if best is None or p["ciphertext_bytes"] < best["ciphertext_bytes"]:
                    best = p
                break
    if best is None:
        raise FEValidationError("no 128-bit point within the estimator table for these bounds")
    return best


def as_fraction(value) -> Fraction:
    """An int or ``Fraction`` as a ``Fraction``."""
    return Fraction(value)
