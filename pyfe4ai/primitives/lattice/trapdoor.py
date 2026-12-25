"""MP12 gadget trapdoors: trapdoor generation, gadget sampling and SamplePre.

Micciancio and Peikert, "Trapdoors for Lattices: Simpler, Tighter, Faster,
Smaller" (EUROCRYPT 2012), Sec. 4-5, for a prime modulus ``q`` of ``k`` bits
and the binary gadget ``g = (1, 2, ..., 2^(k-1))``, ``G = I_n (x) g^T``:

* **trapdoor** (computational, MP12 Sec. 5.2): ``A = [Abar | G - Abar R] in
  Z_q^{n x m}``, ``Abar = [I_n | Ahat]`` with ``Ahat`` expanded from a public
  seed, ``R in {-1, 0, 1}^{2n x nk}`` (``P[0] = 1/2``) from a secret seed;
  ``m = 2n + nk``. ``A`` is pseudorandom if LWE in normal form with ternary
  secrets ``R`` is hard, and is a public invertible transform of a uniform
  matrix otherwise (``[I | Ahat]`` is ``H^-1 [H | H Ahat]``), which changes
  neither ``Lambda^perp(A)`` nor LWE. Only the block ``B = G - Abar R`` must
  be published in full (``n x nk`` entries mod q).
* **gadget sampling**: ``z <- D_{Lambda_v^perp(g^T), sigma_G}`` per
  coordinate ``v`` by Klein's algorithm (GPV08 ``SampleD``) over the basis
  ``S_q`` of ``Lambda^perp(g^T)`` (MP12 Sec. 4.2: ``s_i = 2 e_i - e_{i+1}``,
  ``i < k - 1``, and the binary digits of ``q``), whose Gram-Schmidt norms lie
  in ``[sqrt(3)/2, sqrt(5)]``; the one-dimensional widths ``sigma_G /
  |s~_i|`` are within :data:`~pyfe4ai.primitives.sampling_center.SIGMA_MIN`
  .. ``SIGMA_MAX`` for ``sigma_G`` = :data:`GADGET_SIGMA` (5.2) and every
  ``q``.
* **SamplePre** (MP12 Sec. 5.4): ``x = p + [R; I] z`` with a perturbation
  ``p`` of covariance ``s^2 I - sigma_G^2 [R; I][R^T I]``, so ``x`` follows
  ``D_{Lambda_u^perp(A), s}`` (statistically). ``p = (p1, p2)``: ``p2 <-
  D_{Z^{nk}, sigma_p}`` (FACCT, exact; ``s^2 = sigma_p^2 + sigma_G^2``), then
  ``p1`` given ``p2`` (the Schur complement, as Genise-Micciancio,
  EUROCRYPT 2018, Sec. 4): centre ``mu = -(sigma_G^2 / sigma_p^2) R p2``,
  covariance ``Sigma = s^2 I - kappa R R^T``, ``kappa = sigma_G^2 s^2 /
  sigma_p^2``, sampled by Peikert's convolution (CRYPTO 2010, Thm. 3.1):
  ``p1 <- D_{Z^{2n}, mu + L y, r}`` with ``L L^T = Sigma - r^2 I`` (a
  fixed-point Cholesky factor) and ``y <- D_{2^-f Z^{2n}, 1}`` (FACCT at
  width ``2^f``), ``r`` = :data:`ROUND_SIGMA`. Trapdoor generation checks that
  ``Sigma - 2 r^2 I`` is positive definite (so ``L L^T >= r^2``, as the
  convolution needs) and draws ``R`` again otherwise.

All widths are standard deviations (``rho(x) = exp(-x^2 / (2 sigma^2))``).
Every step is integer arithmetic with fixed-point constants computed once per
trapdoor, so a preimage depends only on the trapdoor, the target and the bits
drawn; :meth:`MP12Trapdoor.preimage` documents the order of the draws, which
the native kernel follows (see :meth:`~pyfe4ai.backend.interface.Backend.trapdoor_preimage`).

These samplers serve the toy-only identity-based scheme ``sife/ib_lwe``: the
precision of the one-dimensional sampler (about ``2^-120`` per sample) and the
computational trapdoor with ternary ``R`` are sized for toy parameters, not for
the ``2^-128`` budgets of the ``standard`` profile. At toy sizes the trapdoor
has no security at all: ``G - B = R_top + Ahat R_bot`` is LWE with ternary
secret and error, ``n`` samples per column and a large ``q``, and one LLL
reduction of the ``2n``-dimensional lattice ``{(e, s) : e + Ahat s = 0 mod
q}`` with Babai's nearest plane per column returns ``R`` (about 30 s at ``n =
64``).
"""

from __future__ import annotations

import hashlib
from fractions import Fraction
from functools import lru_cache
from math import isqrt

import numpy as np

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives import sampling_center as sc
from pyfe4ai.primitives.lattice.lwe_matrix import SeededMatrix
from pyfe4ai.primitives.sampling import XofRandom, discrete_gaussian_facct

#: The width of the gadget sampler, ``sigma_G = 26/5``.
GADGET_SIGMA = Fraction(26, 5)
#: The width of the randomised rounding of the perturbation.
ROUND_SIGMA = Fraction(4)
#: ``y <- D_{2^-f Z, 1}``: fractional bits of the near-continuous Gaussian.
CONT_BITS = 32
#: Fractional bits of the Cholesky factor used per sample.
CHOL_BITS = 64
#: Fractional bits of the Cholesky decomposition (working precision).
_CHOL_WORK_BITS = 224
#: Attempts at a trapdoor whose perturbation covariance is positive definite.
MAX_TRAPDOOR_ATTEMPTS = 8
#: Domain of the ternary ``R``: ``SHAKE-256`` through :class:`XofRandom`.
_R_DOMAIN = b"pyfe4ai/lattice/mp12/R/v1|"

_CF = sc.CENTER_BITS


def gadget_digits(value: int, k: int) -> list:
    """The ``k`` binary digits of ``0 <= value < 2^k``, least significant first."""
    return [(value >> i) & 1 for i in range(k)]


class GadgetLattice:
    """Klein's sampler over ``Lambda^perp(g^T)`` for a prime ``q`` of ``k`` bits.

    The basis ``S_q`` (columns ``s_0 .. s_{k-1}``), its exact Gram-Schmidt
    vectors, and per column ``i``: the width ``sigma_i^2 = sigma_G^2 /
    |s~_i|^2`` (exact) and the coefficients ``floor(2^CENTER_BITS s~_i[j] /
    |s~_i|^2)``, from which the centre of step ``i`` is an integer dot product.
    """

    def __init__(self, q: int, sigma_sq: Fraction = GADGET_SIGMA ** 2) -> None:
        q = int(q)
        if q < 3 or q % 2 == 0:
            raise FEValidationError("the gadget lattice needs an odd modulus q >= 3")
        self.q = q
        self.k = k = q.bit_length()
        self.sigma_sq = Fraction(sigma_sq)
        basis = []
        for i in range(k - 1):
            col = [0] * k
            col[i], col[i + 1] = 2, -1
            basis.append(col)
        basis.append(gadget_digits(q, k))
        self.basis = basis
        gs, norms = [], []
        for col in basis:
            v = [Fraction(c) for c in col]
            for b, nb in zip(gs, norms):
                mu = sum(x * y for x, y in zip(col, b)) / nb
                v = [x - mu * y for x, y in zip(v, b)]
            gs.append(v)
            norms.append(sum(x * x for x in v))
        self.norms = tuple(norms)
        self.coeffs = tuple(
            tuple((x.numerator << _CF) // (x.denominator) if x else 0 for x in (c / nb for c in b))
            for b, nb in zip(gs, norms)
        )
        self.widths = tuple(self.sigma_sq / nb for nb in norms)
        self.tables = tuple(sc.center_table(w) for w in self.widths)  # raises if a width leaves the range

    def sample(self, v: int, rng) -> list:
        """``x <- D_{Lambda_v^perp(g^T), sigma_G}``: ``<g, x> = v mod q``.

        Klein's algorithm from ``t`` = the digits of ``v``: for ``i = k - 1``
        down to 0, ``z_i <- D_{Z, c_i, sigma_i}`` with ``c_i = <c, s~_i> /
        |s~_i|^2`` (the current ``c``, starting at ``t``), then ``c <- c - z_i
        s_i``; the result is the final ``c``. One sample of
        :func:`~pyfe4ai.primitives.sampling_center.discrete_gaussian_center`
        per step, in that order.
        """
        cdt = sc.base_cdt()
        c = gadget_digits(int(v) % self.q, self.k)
        for i in range(self.k - 1, -1, -1):
            coeff = self.coeffs[i]
            center = sum(a * b for a, b in zip(c, coeff) if b)
            z = sc._sample_one(self.tables[i], cdt, center, rng)
            if z:
                col = self.basis[i]
                c = [a - z * b for a, b in zip(c, col)]
        return c


@lru_cache(maxsize=8)
def gadget_lattice(q: int, sigma_sq: Fraction = GADGET_SIGMA ** 2) -> GadgetLattice:
    """The :class:`GadgetLattice` of *q* (cached)."""
    return GadgetLattice(q, sigma_sq)


def ternary_matrix(seed: bytes, rows: int, cols: int, attempt: int = 0) -> list:
    """``rows x cols`` entries in ``{-1, 0, 1}`` (``P[0] = 1/2``) from *seed*:
    one ``getrandbits(2 rows cols)`` of an :class:`~pyfe4ai.primitives.sampling.XofRandom` keyed by
    ``_R_DOMAIN || attempt || seed``; entry ``e`` is ``b_{2e+1} - b_{2e}`` for
    the bits ``b`` of that integer, least significant first."""
    rng = XofRandom(_R_DOMAIN + attempt.to_bytes(4, "big") + seed)
    count = 2 * rows * cols
    data = rng.getrandbits(count).to_bytes((count + 7) // 8, "little")
    b = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")[:count].astype(np.int8)
    return (b[1::2] - b[0::2]).reshape(rows, cols).tolist()


def pack_block(rows: list, q: int) -> bytes:
    """The entries of *rows* (each below ``q``), row-major, ``ceil(bits(q) / 8)``
    big-endian bytes each."""
    width = (int(q).bit_length() + 7) // 8
    return b"".join(v.to_bytes(width, "big") for row in rows for v in row)


def unpack_block(data: bytes, rows: int, cols: int, q: int) -> list:
    """The inverse of :func:`pack_block`; entries must be below ``q``.

    Raises:
        FEValidationError: For a length other than ``rows cols`` entries or an
            entry ``>= q``.
    """
    width = (int(q).bit_length() + 7) // 8
    if len(data) != rows * cols * width:
        raise FEValidationError("the public block has {} bytes, expected {}".format(len(data), rows * cols * width))
    out = []
    for i in range(rows):
        row = [int.from_bytes(data[(i * cols + j) * width:(i * cols + j + 1) * width], "big") for j in range(cols)]
        if any(v >= q for v in row):
            raise FEValidationError("a public block entry is not reduced mod q")
        out.append(row)
    return out


def public_matrix_digest(q: int, n: int, a_seed: str, block: bytes) -> bytes:
    """SHA-256 of a public matrix ``[I | Ahat | B]``: ``q``, ``n``, the seed of
    ``Ahat`` and the packed ``B`` (:func:`pack_block`). Keys, encryption keys
    and ciphertexts carry it, so that they are never used with another
    matrix."""
    h = hashlib.sha256(b"pyfe4ai/lattice/mp12/A/v1|")
    h.update("{}|{}|{}|".format(int(q), int(n), a_seed).encode("ascii"))
    h.update(block)
    return h.digest()


def _cholesky_fixed(matrix: list, bits: int) -> list | None:
    """Lower-triangular ``L`` with ``L L^T = matrix`` in fixed point (*bits*
    fractional bits, floors), from the fixed-point *matrix* (same scale); None
    if a pivot is not positive."""
    n = len(matrix)
    scale = 1 << bits
    L = [[0] * n for _ in range(n)]
    for j in range(n):
        acc = matrix[j][j] * scale - sum(L[j][t] * L[j][t] for t in range(j))
        if acc <= 0:
            return None
        L[j][j] = isqrt(acc)
        if L[j][j] == 0:
            return None
        for i in range(j + 1, n):
            acc = matrix[i][j] * scale - sum(L[i][t] * L[j][t] for t in range(j))
            L[i][j] = acc // L[j][j]
    return L


class MP12Trapdoor:
    """A computational MP12 trapdoor ``A = [I | Ahat | G - Abar R]`` and its SamplePre.

    Args:
        q: Prime modulus.
        n: LWE dimension.
        a_seed: Public 32-byte hex seed of ``Ahat`` (``n x n``,
            :class:`~pyfe4ai.primitives.lattice.lwe_matrix.SeededMatrix`).
        r_seed: Secret seed of ``R`` (bytes, at least 32).
        sigma_p: Width of ``p2`` (an exact rational); ``s^2 = sigma_p^2 +
            sigma_G^2`` is the preimages' width.

    Raises:
        FEValidationError: If no trapdoor within :data:`MAX_TRAPDOOR_ATTEMPTS`
            attempts makes the perturbation covariance positive definite
            (``sigma_p`` too small for ``R``).
    """

    def __init__(self, q: int, n: int, a_seed: str, r_seed: bytes, sigma_p) -> None:
        self.q = q = int(q)
        self.n = n = int(n)
        self.gadget = gadget_lattice(q)
        self.k = k = self.gadget.k
        self.w = n * k
        self.m = 2 * n + n * k
        self.sigma_p = Fraction(sigma_p)
        self.sigma_g_sq = GADGET_SIGMA ** 2
        self.s_sq = self.sigma_p ** 2 + self.sigma_g_sq
        self.a_seed = a_seed
        self.a_hat = [[int(v) for v in row] for row in SeededMatrix(a_seed, n, n, q).entries()]
        for attempt in range(MAX_TRAPDOOR_ATTEMPTS):
            R = ternary_matrix(bytes(r_seed), 2 * n, n * k, attempt)
            L = self._perturbation_factor(R)
            if L is not None:
                break
        else:
            raise FEValidationError("no trapdoor in {} attempts: sigma_p = {} is too small for n = {}, k = {}"
                                    .format(MAX_TRAPDOOR_ATTEMPTS, self.sigma_p, n, k))
        self.attempt = attempt
        self.R = R
        self.L = L
        self.B = self._public_block()

    # -- generation -------------------------------------------------------------------

    def _perturbation_factor(self, R) -> list | None:
        """``L`` (:data:`CHOL_BITS` fractional bits) with ``L L^T = s^2 I -
        kappa R R^T - r^2 I``, or None unless ``s^2 I - kappa R R^T - 2 r^2 I``
        is positive definite."""
        n2 = len(R)
        rn = np.array(R, dtype=np.int64)
        rrt = (rn @ rn.T).tolist()  # exact: |entries| <= nk
        kappa = self.sigma_g_sq * self.s_sq / self.sigma_p ** 2
        r_sq = ROUND_SIGMA ** 2
        scale = 1 << _CHOL_WORK_BITS

        def fixed(diag) -> list:
            return [[((diag if i == j else 0) - kappa * rrt[i][j]) * scale // 1 for j in range(n2)]
                    for i in range(n2)]

        if _cholesky_fixed(fixed(self.s_sq - 2 * r_sq), _CHOL_WORK_BITS) is None:
            return None
        L = _cholesky_fixed(fixed(self.s_sq - r_sq), _CHOL_WORK_BITS)
        if L is None:
            return None
        shift = _CHOL_WORK_BITS - CHOL_BITS
        return [[v >> shift for v in row[:i + 1]] for i, row in enumerate(L)]

    def _public_block(self) -> list:
        """``B = G - Abar R mod q`` (``n x nk``), ``Abar R = R_top + Ahat R_bot``."""
        q, n, k = self.q, self.n, self.k
        top = self.R[:n]
        a = self.a_hat
        if q.bit_length() <= 62:
            bot = np.array(self.R[n:], dtype=np.int64)
            # Ahat = hi 2^31 + lo, both below 2^32: hi @ bot and lo @ bot are exact in int64 for n < 2^31
            hi = np.array([[v >> 31 for v in row] for row in a], dtype=np.int64) @ bot
            lo = np.array([[v & 0x7FFFFFFF for v in row] for row in a], dtype=np.int64) @ bot
        else:  # a larger q (sife/ib_unbounded_lwe): the same integers with Python ints
            hi = np.zeros((n, n * k), dtype=object)
            lo = np.array(a, dtype=object) @ np.array(self.R[n:], dtype=object)
        out = []
        for i in range(n):
            row = [-t - (int(h) << 31) - int(lw) for t, h, lw in zip(top[i], hi[i].tolist(), lo[i].tolist())]
            for j in range(k):
                row[i * k + j] += 1 << j
            out.append([v % q for v in row])
        return out

    # -- public products --------------------------------------------------------------

    def a_times(self, x: list) -> list:
        """``A x mod q`` for ``x`` of length ``m``."""
        n, q = self.n, self.q
        p1, p2 = x[:2 * n], x[2 * n:]
        out = []
        for i in range(n):
            acc = p1[i] + sum(a * b for a, b in zip(self.a_hat[i], p1[n:]))
            acc += sum(a * b for a, b in zip(self.B[i], p2))
            out.append(acc % q)
        return out

    def digest(self) -> bytes:
        """:func:`public_matrix_digest` of this trapdoor's public matrix."""
        return public_matrix_digest(self.q, self.n, self.a_seed, pack_block(self.B, self.q))

    # -- SamplePre --------------------------------------------------------------------

    def preimage(self, u: list, rng) -> list:
        """``x <- D_{Lambda_u^perp(A), s}``: ``A x = u mod q``.

        Draws, in this order, from *rng*: ``p2`` (``nk`` FACCT samples at
        ``sigma_p``), ``y`` (``2n`` FACCT samples at ``2^CONT_BITS``),
        ``p1`` (``2n`` samples of the centred sampler at width
        :data:`ROUND_SIGMA`, coordinate order), then the gadget samples of
        ``v = u - A p`` (coordinate ``0..n-1``, each by
        :meth:`GadgetLattice.sample`). With the native backend the extension
        draws the same bits and returns the same integers
        (:meth:`~pyfe4ai.backend.interface.Backend.trapdoor_preimage`).
        """
        from pyfe4ai import backend

        u = [int(v) % self.q for v in u]
        if len(u) != self.n:
            raise FEValidationError("the target has {} entries, expected n = {}".format(len(u), self.n))
        out = backend.ops().trapdoor_preimage(self, u, rng)
        if out is not None:
            return out
        return self._preimage_reference(u, rng)

    def kappa_fixed(self) -> int:
        """``floor(2^128 sigma_G^2 / sigma_p^2)``: the centre of ``p1`` is
        ``mu = -(R p2) sigma_G^2 / sigma_p^2``, computed as ``-sign(R p2)
        floor(|R p2| kappa / 2^64)`` (64 fractional bits, rounded toward zero:
        a multiplication by a public constant, no division of secrets) plus
        ``L y``."""
        num = self.sigma_g_sq.numerator * self.sigma_p.denominator ** 2
        den = self.sigma_g_sq.denominator * self.sigma_p.numerator ** 2
        return (num << 128) // den

    def perturbation_centers(self, p2: list, y: list) -> list:
        """The fixed-point centres ``mu + L y`` of ``p1`` (:data:`~pyfe4ai.primitives.sampling_center.CENTER_BITS`
        fractional bits) for the draws ``p2`` and ``y``."""
        kappa = self.kappa_fixed()
        shift = CHOL_BITS + CONT_BITS - _CF
        centers = []
        for i, row in enumerate(self.R):
            rp = sum(a * b for a, b in zip(row, p2) if a)
            mag = (abs(rp) * kappa) >> (128 - _CF)
            mu = -mag if rp > 0 else mag
            ly = sum(a * b for a, b in zip(self.L[i], y))
            centers.append(mu + (ly >> shift))
        return centers

    def _preimage_reference(self, u: list, rng) -> list:
        n, q = self.n, self.q
        p2 = [int(v) for v in discrete_gaussian_facct(self.sigma_p, self.w, rng=rng)]
        y = [int(v) for v in discrete_gaussian_facct(1 << CONT_BITS, 2 * n, rng=rng)]
        table = sc.center_table(ROUND_SIGMA ** 2)
        cdt = sc.base_cdt()
        p1 = [sc._sample_one(table, cdt, c, rng) for c in self.perturbation_centers(p2, y)]
        ap = self.a_times(p1 + p2)
        z = []
        for i in range(n):
            z.extend(self.gadget.sample((u[i] - ap[i]) % q, rng))
        x1 = [a + sum(r * b for r, b in zip(row, z) if r) for a, row in zip(p1, self.R)]
        x2 = [a + b for a, b in zip(p2, z)]
        return x1 + x2
