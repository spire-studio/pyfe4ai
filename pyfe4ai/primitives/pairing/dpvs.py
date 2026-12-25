"""Dual pairing vector spaces (DPVS) over an asymmetric pairing group.

A dual pair of bases is a pair of invertible matrices ``B, B*`` over ``Z_p``
with ``B B*^T = mu I``. Row ``i`` of ``B`` is the exponent vector of the basis
vector ``b_i = g1^(B_i)`` of ``G1^dim`` and row ``j`` of ``B*`` that of
``b*_j = g2^(B*_j)`` of ``G2^dim``, so that the coordinate-wise pairing

    e(b_i, b*_j) = prod_k e(b_ik, b*_jk) = e(g1, g2)^(mu delta_ij).

The module samples the pair, turns rows of a matrix into vectors of group
elements, combines vectors by scalars (:func:`encode` does the same from the
exponents, in one step) and pairs two vectors. It is shared by the DOT18
multi-input scheme (``mu`` random, ``g_T = e(g1, g2)^mu`` public) and the NPP22
schemes (``mu = 1``). Group elements are handled by
:mod:`pyfe4ai.primitives.pairing.pairing_backend`, so the functions run on
BLS12-381 and on charm groups alike; importing the module needs no backend.
"""

from collections.abc import Sequence

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.pairing.pairing_backend import ZR, PairingGroup, multi_pair, multiexp_many, pow_many
from pyfe4ai.primitives.pairing.pairing_utils import matrix_inverse_mod, transpose_mod


def random_dual_bases(
    group: PairingGroup, dim: int, mu: gp.mpz, order: gp.mpz
) -> tuple[list[list[gp.mpz]], list[list[gp.mpz]]]:
    """Draw a uniformly random pair of dual orthogonal bases ``(B, B*)`` over ``Z_order``.

    ``B`` is drawn entry by entry from ``group.random(ZR)``, again in full while
    it is singular, and ``B* = mu (B^-1)^T``, so that ``B B*^T = mu I``. The
    DOT18 scheme draws ``mu`` at random (and publishes ``e(g1, g2)^mu``); the
    NPP22 schemes pass ``mu = 1``.

    Args:
        group: Pairing group instance.
        dim: Vector dimension.
        mu: Scalar of the dual bases (``B B*^T = mu I``), nonzero modulo *order*.
        order: Group order, the modulus of the exponents.

    Returns:
        The two ``dim x dim`` matrices of ``mpz``, row by row.

    Raises:
        FEValidationError: For ``mu = 0`` modulo *order*, which makes ``B*`` the zero matrix.
    """
    if mu % order == 0:
        raise FEValidationError("mu must be nonzero modulo the group order: B* would be the zero matrix")
    while True:
        b = [
            [gp.mpz(int(group.random(ZR))) for _ in range(dim)]
            for _ in range(dim)
        ]
        try:
            b_inv, _ = matrix_inverse_mod(b, order)
            break
        except ValueError:
            continue
    b_star = transpose_mod(b_inv)
    b_star = [[(mu * entry) % order for entry in row] for row in b_star]
    return b, b_star


def basis_vectors(
    matrix: Sequence[Sequence[gp.mpz]], rows: Sequence[int], generator, group: PairingGroup
) -> list[list]:
    """The rows ``rows`` of ``matrix`` as vectors of group elements ``generator ** row``.

    Args:
        matrix: Exponent matrix, one row per basis vector (``B`` or ``B*``).
        rows: Indices of the rows to take, in the order of the result.
        generator: Generator of ``G1`` (for ``B``) or ``G2`` (for ``B*``).
        group: Pairing group instance.

    Returns:
        One list of ``len(matrix[i])`` group elements per index ``i`` of ``rows``.
    """
    return [pow_many(generator, matrix[i], group) for i in rows]


def combine(vectors: Sequence[list], scalars: Sequence[int], group: PairingGroup) -> list:
    """The linear combination ``prod_i vectors[i] ** scalars[i]``, coordinate by coordinate.

    Args:
        vectors: Vectors of group elements of one group and one length.
        scalars: One integer (or ``Z_p`` element) per vector, reduced modulo the group order.
        group: Pairing group instance.

    Returns:
        The vector whose coordinate ``j`` is ``prod_i vectors[i][j] ** scalars[i]``.

    Raises:
        FEValidationError: If there is no vector, the vectors differ in length,
            or there is not one scalar per vector.
    """
    if not vectors:
        raise FEValidationError("combine needs at least one vector")
    width = len(vectors[0])
    if any(len(vector) != width for vector in vectors):
        raise FEValidationError(
            "combine needs vectors of the same length, got lengths {}".format(sorted({len(v) for v in vectors}))
        )
    if len(scalars) != len(vectors):
        raise FEValidationError(
            "combine needs one scalar per vector, got {} scalars for {} vectors".format(len(scalars), len(vectors))
        )
    return multiexp_many(([vector[j] for vector in vectors] for j in range(width)), [scalars] * width, group)


def encode(
    coefficients: Sequence[int], matrix: Sequence[Sequence[gp.mpz]], generator, order: gp.mpz, group: PairingGroup
) -> list:
    """The vector ``generator ** (sum_i coefficients[i] matrix[i])``, coordinate by coordinate.

    The same vector as ``combine(basis_vectors(matrix, range(len(matrix)), generator, group), coefficients, group)``,
    but the combination is taken on the exponents, ``Z_order`` integers, and the group is touched once: a single
    :func:`~pyfe4ai.primitives.pairing.pairing_backend.pow_many` of *generator*, with one precomputation for it, in
    place of one exponentiation per entry of *matrix* and one multi-exponentiation per coordinate.

    Args:
        coefficients: One integer (or ``Z_order`` element) per row of *matrix*, reduced modulo *order*.
        matrix: Exponent matrix, one row per basis vector (``B`` or ``B*``), all of one length.
        generator: Generator of ``G1`` (for ``B``) or ``G2`` (for ``B*``).
        order: Group order, the modulus of the exponents.
        group: Pairing group instance.

    Returns:
        ``len(matrix[0])`` group elements.

    Raises:
        FEValidationError: If there is no row, the rows differ in length, or there
            is not one coefficient per row.
    """
    if not matrix:
        raise FEValidationError("encode needs at least one row")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise FEValidationError(
            "encode needs rows of the same length, got lengths {}".format(sorted({len(row) for row in matrix}))
        )
    if len(coefficients) != len(matrix):
        raise FEValidationError(
            "encode needs one coefficient per row, got {} coefficients for {} rows".format(
                len(coefficients), len(matrix))
        )
    exponents = [gp.mpz(0)] * width
    for coefficient, row in zip(coefficients, matrix):
        coefficient = gp.mpz(int(coefficient)) % order
        if coefficient:
            exponents = [total + coefficient * entry for total, entry in zip(exponents, row)]
    return pow_many(generator, [total % order for total in exponents], group)


def vector_pair(xs: list, ys: list):
    """The coordinate-wise pairing ``prod_k e(xs[k], ys[k])`` of a ``G1`` and a ``G2`` vector.

    One final exponentiation on BLS12-381 (see
    :func:`~pyfe4ai.primitives.pairing.pairing_backend.multi_pair`).

    Raises:
        FEValidationError: If the vectors are empty (the product of no
            pairings is not a group element) or differ in length.
    """
    if len(xs) != len(ys):
        raise FEValidationError(
            "vector_pair needs vectors of the same length, got lengths {} and {}".format(len(xs), len(ys))
        )
    if not xs:
        raise FEValidationError("vector_pair needs at least one coordinate")
    return multi_pair(xs, ys)


def dual_rows(dim: int, count: int, order: int, draw) -> tuple[list[list[int]], list[list[int]]]:
    """The first *count* rows ``A`` of ``B`` and ``C`` of ``B*`` of a uniformly random dual pair (``mu = 1``), drawn
    without the other rows: ``O(count dim)`` draws and no ``dim x dim`` inversion.

    For a uniformly random invertible ``B`` and ``B* = (B^-1)^T``, ``A`` is uniform among the ``count x dim`` matrices
    of rank *count*, and given ``A``, ``C`` is uniform on the affine space ``{C : A C^T = I}`` (the other rows of ``B``
    span a uniformly random complement of the rows of ``A``, and ``C`` is the dual basis of its annihilator; the
    stabiliser of the rows of ``A`` acts transitively on the complements). So ``A`` is drawn uniformly until it has
    full rank, and ``C`` by drawing its coordinates outside a set of pivot columns ``P`` of ``A`` uniformly and solving
    ``A_P C_P^T = I - A_rest C_rest^T`` for the rest. The pair has exactly the distribution of the first rows of a
    uniformly random dual pair (``tests/primitives/test_dpvs_rows.py`` checks it by enumeration over small fields).

    Args:
        dim: Vector dimension, at least *count*.
        count: Number of rows.
        order: The prime modulus.
        draw: A function of no argument that returns a uniformly random integer in ``[0, order)``.

    Returns:
        ``(A, C)``, two lists of *count* rows of *dim* integers in ``[0, order)``, with ``A C^T = I``.

    Raises:
        FEValidationError: For ``dim < count`` or ``count < 1``.
    """
    if count < 1 or dim < count:
        raise FEValidationError("dual_rows needs 1 <= count <= dim, got count {} and dim {}".format(count, dim))
    while True:
        a = [[draw() for _ in range(dim)] for _ in range(count)]
        pivots = _pivot_columns(a, order)
        if len(pivots) == count:
            break
    rest = [col for col in range(dim) if col not in pivots]
    c = [[0] * dim for _ in range(count)]
    for row in c:
        for col in rest:
            row[col] = draw()
    # A_P C_P^T = I - A_rest C_rest^T, entry (i, j): sum over the pivot columns of a[i][p] c[j][p]
    rhs = [[((1 if i == j else 0) - sum(a[i][col] * c[j][col] for col in rest)) % order for j in range(count)]
           for i in range(count)]
    a_p = [[gp.mpz(a[i][p]) for p in pivots] for i in range(count)]
    a_p_inv, _ = matrix_inverse_mod(a_p, gp.mpz(order))
    # C_P^T = A_P^-1 rhs
    for j in range(count):
        for k, p in enumerate(pivots):
            c[j][p] = int(sum(a_p_inv[k][i] * rhs[i][j] for i in range(count)) % order)
    return [[int(v) % order for v in row] for row in a], c


def _pivot_columns(rows: list[list[int]], order: int) -> list[int]:
    """The pivot columns of *rows* (Gaussian elimination modulo *order*): ``len(rows)`` of them iff the rows have full
    rank."""
    m = [[value % order for value in row] for row in rows]
    pivots, r = [], 0
    for col in range(len(m[0])):
        if r == len(m):
            break
        found = next((i for i in range(r, len(m)) if m[i][col]), None)
        if found is None:
            continue
        m[r], m[found] = m[found], m[r]
        inv = pow(m[r][col], -1, order)
        m[r] = [v * inv % order for v in m[r]]
        for i in range(len(m)):
            if i != r and m[i][col]:
                factor = m[i][col]
                m[i] = [(v - factor * w) % order for v, w in zip(m[i], m[r])]
        pivots.append(col)
        r += 1
    return pivots


def random_dual_rows(group: PairingGroup, dim: int, count: int, order) -> tuple[list[list[gp.mpz]], list[list[gp.mpz]]]:
    """:func:`dual_rows` with the draws of ``group.random(ZR)``: the first *count* rows of ``B`` and ``B*`` of a
    uniformly random dual pair of dimension *dim* (``mu = 1``), as ``mpz``."""
    a, c = dual_rows(dim, count, int(order), lambda: int(group.random(ZR)))
    return [[gp.mpz(v) for v in row] for row in a], [[gp.mpz(v) for v in row] for row in c]
