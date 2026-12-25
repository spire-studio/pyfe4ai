"""The binary fields ``GF(2^k)``, ``1 <= k <= 16``, of the GVW12 bounded-collusion schemes ``bcfe/gvw12_*``.

Elements are Python ints below ``2^k`` in the polynomial basis: bit ``i`` is
the coefficient of ``X^i``, so the int ``1`` is the field's one, the bits 0
and 1 of a boolean circuit are the elements 0 and 1, and addition is XOR.
Multiplication reduces modulo the fixed irreducible polynomial
:data:`IRREDUCIBLE` ``[k]`` (low-weight polynomials of the usual tables; the
tests check irreducibility with :func:`is_irreducible`). The evaluation point
of instance ``i`` (``1 <= i <= N``) is the element whose bits are those of
the integer ``i``, which is why ``2^k > N`` (:func:`field_bits_for`).

The construction of Gorbunov, Vaikuntanathan and Wee (CRYPTO 2012, GVW12)
Sec. 5 needs a field with more than ``N`` elements; a binary field lets a
boolean circuit be evaluated on shares directly (XOR is ``+``, AND is
``*``), which is how :mod:`pyfe4ai.schemes.bcfe._gvw12` arithmetizes ``C``.

Pure Python; secret values (shares, coefficients) pass through ordinary
ints: no constant-time claim.
"""

from __future__ import annotations

#: An irreducible polynomial of degree ``k`` for every ``1 <= k <= 16`` (bit ``i``: coefficient of ``X^i``).
IRREDUCIBLE = {
    1: 0b10,        # X
    2: 0x7,         # X^2 + X + 1
    3: 0xB,         # X^3 + X + 1
    4: 0x13,        # X^4 + X + 1
    5: 0x25,        # X^5 + X^2 + 1
    6: 0x43,        # X^6 + X + 1
    7: 0x83,        # X^7 + X + 1
    8: 0x11B,       # X^8 + X^4 + X^3 + X + 1 (the AES polynomial)
    9: 0x211,       # X^9 + X^4 + 1
    10: 0x409,      # X^10 + X^3 + 1
    11: 0x805,      # X^11 + X^2 + 1
    12: 0x1009,     # X^12 + X^3 + 1
    13: 0x201B,     # X^13 + X^4 + X^3 + X + 1
    14: 0x4021,     # X^14 + X^5 + 1
    15: 0x8003,     # X^15 + X + 1
    16: 0x1002B,    # X^16 + X^5 + X^3 + X + 1
}
#: The largest field (``N`` below ``2^16``).
MAX_FIELD_BITS = 16


def _check_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_FIELD_BITS:
        raise ValueError("the field is GF(2^k) with an integer k in [1, {}]".format(MAX_FIELD_BITS))
    return k


def field_bits_for(n_points: int) -> int:
    """The smallest ``k`` with ``2^k > n_points``: ``GF(2^k)`` holds the points ``0, 1, ..., n_points``.

    Raises:
        ValueError: If *n_points* is not an int in ``[1, 2^16)``.
    """
    if isinstance(n_points, bool) or not isinstance(n_points, int) or not 1 <= n_points < 1 << MAX_FIELD_BITS:
        raise ValueError("the number of evaluation points must be an int in [1, 2^16)")
    return n_points.bit_length()


def _poly_mod(a: int, m: int) -> int:
    dm = m.bit_length() - 1
    while a.bit_length() - 1 >= dm:
        a ^= m << (a.bit_length() - 1 - dm)
    return a


def is_irreducible(poly: int) -> bool:
    """Whether the polynomial *poly* over ``GF(2)`` (degree ``>= 1``) is irreducible: no factor of degree ``1`` to
    ``deg / 2`` (trial division; meant for the degrees of :data:`IRREDUCIBLE`)."""
    if isinstance(poly, bool) or not isinstance(poly, int) or poly < 2:
        raise ValueError("a polynomial of degree >= 1 is an int >= 2")
    deg = poly.bit_length() - 1
    for d in range(1, deg // 2 + 1):
        for f in range(1 << d, 1 << (d + 1)):
            if _poly_mod(poly, f) == 0:
                return False
    return True


def mul(a: int, b: int, k: int) -> int:
    """``a * b`` in ``GF(2^k)``."""
    poly = IRREDUCIBLE[k]
    out = 0
    while b:
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a >> k:
            a ^= poly
    return out


def power(a: int, e: int, k: int) -> int:
    """``a^e`` in ``GF(2^k)`` (``e >= 0``)."""
    out = 1
    while e:
        if e & 1:
            out = mul(out, a, k)
        a = mul(a, a, k)
        e >>= 1
    return out


def inv(a: int, k: int) -> int:
    """``a^-1`` in ``GF(2^k)`` (``a^(2^k - 2)``).

    Raises:
        ZeroDivisionError: For ``a = 0``.
    """
    if a == 0:
        raise ZeroDivisionError("0 has no inverse")
    return power(a, (1 << k) - 2, k)


def evaluate(coeffs, x: int, k: int) -> int:
    """The polynomial with coefficients *coeffs* (constant term first) at *x* (Horner)."""
    out = 0
    for c in reversed(coeffs):
        out = mul(out, x, k) ^ c
    return out


def lagrange_at_zero(points, k: int) -> list:
    """The Lagrange coefficients ``lambda_i`` with ``f(0) = sum lambda_i f(x_i)`` for every polynomial ``f`` of
    degree below ``len(points)``: ``lambda_i = prod_{j != i} x_j / (x_j - x_i)`` (``-`` is ``+`` here).

    Raises:
        ValueError: For repeated points, the point 0, or a point that is not an element of ``GF(2^k)``.
    """
    _check_k(k)
    points = list(points)
    if len(set(points)) != len(points):
        raise ValueError("the interpolation points must be distinct")
    for x in points:
        if isinstance(x, bool) or not isinstance(x, int) or not 0 < x < 1 << k:
            raise ValueError("an interpolation point is a nonzero element of GF(2^{})".format(k))
    out = []
    for i, xi in enumerate(points):
        num, den = 1, 1
        for j, xj in enumerate(points):
            if j != i:
                num = mul(num, xj, k)
                den = mul(den, xj ^ xi, k)
        out.append(mul(num, inv(den, k), k))
    return out


def interpolate_at_zero(points, values, k: int) -> int:
    """``f(0)`` of the polynomial of degree below ``len(points)`` through ``(points[i], values[i])``."""
    lam = lagrange_at_zero(points, k)
    if len(values) != len(lam):
        raise ValueError("one value per point")
    out = 0
    for coef, y in zip(lam, values):
        out ^= mul(coef, y, k)
    return out
