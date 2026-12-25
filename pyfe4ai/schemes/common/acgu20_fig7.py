"""ACGU20 Sec. 3.2 Fig. 7: the part of the scheme that does not depend on the function encoding.

Fig. 7 (Abdalla, Catalano, Gay and Ursu, ASIACRYPT 2020, ePrint 2020/577) turns a
function encoding (Def. 3.5) over variables ``w_0, ..., w_(count-1)`` into an
IPFE that is adaptively secure (Thm. 3.6, SXDH). Two schemes use it with
different encodings: ``sife/cp_ab_pairing_adaptive`` (App. C.4, read-once span
programs) and ``sife/ib_pairing`` (App. C.1, identities). Each encoding decides
which linear combinations of the variables a ciphertext and a key hold and how
decryption combines them; this module does the rest:

* :func:`draw_master`: ``a = (1, a2)``, ``b in Z_p^3`` and ``W_i in Z_p^(2x3)``
  for every variable; the public parameters hold ``[a]_1`` and ``[W_i^T a]_1``
  (:func:`public_parameters`), the master key the scalars ``b``, ``W_i b`` and a
  generator of G2 (:func:`master_key`), from which keys are the same as Fig. 7
  computes them from ``[b]_2`` and ``[W_i b]_2``.
* :func:`encrypt_columns`: ``c1 = [a s]_1`` and, for every column of the
  encoding (a combination ``sum_i coef_i w_i``), ``[s (sum_i coef_i W_i)^T
  a]_1``, three elements of G1.
* :func:`key_exponents`: the exponents of ``k1 = [b r]_2``, ``k3 = [W_0 b r]_2``
  and of every key entry ``[r sum_i coef_i W_i b]_2`` (two elements of G2),
  raised to a generator of G2 by :func:`key_elements`.
* :func:`decrypt`: for the decoded combination ``F`` of ciphertext columns and
  ``K`` of key entries, ``e(F, k1) e(c1, K) = e(c1, k3)^v``, and a bounded
  discrete log in the base ``e(c1, k3)``, new for every ciphertext and key.

``a2`` and ``r`` are drawn nonzero, ``s`` by the caller; ``b`` and the
``W_i`` are uniform. The draws are made in this order: ``g1``, ``g2``, ``a2``,
``b``, then the six entries of each ``W_i`` row by row.
"""

from __future__ import annotations

import gmpy2 as gp

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, GT, ZR, multi_pair
from pyfe4ai.primitives.pairing.pairing_backend import multiexp_many, pow_many
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.schemes.common.ac_codec import serialize_vec


def triples(items: list) -> list[list]:
    """*items* in consecutive groups of three."""
    return [items[i:i + 3] for i in range(0, len(items), 3)]


def draw_master(group, count: int):
    """Draw ``g1``, ``g2``, ``a = (1, a2)``, ``b`` and a ``W_i`` for each of *count* variables.

    Returns:
        ``(g1, g2, a, b, w_a, w_b)``: ``w_a`` the ``3 count`` scalars of the ``W_i^T a`` (variable by variable),
        ``w_b`` the pairs ``W_i b``.
    """
    order = gp.mpz(int(group.order()))
    g1 = group.random(G1)
    g2 = group.random(G2)
    a = [gp.mpz(1), gp.mpz(int(random_nonzero_zr(group)))]
    b = [gp.mpz(int(group.random(ZR))) for _ in range(3)]
    w_a, w_b = [], []
    for _ in range(count):
        w = [[gp.mpz(int(group.random(ZR))) for _ in range(3)] for _ in range(2)]
        w_a.extend((w[0][c] * a[0] + w[1][c] * a[1]) % order for c in range(3))
        w_b.append([(w[row][0] * b[0] + w[row][1] * b[1] + w[row][2] * b[2]) % order for row in range(2)])
    return g1, g2, a, b, w_a, w_b


def public_parameters(group, g1, a: list, w_a: list) -> tuple[list[str], list[list[str]]]:
    """The serialised ``[a]_1`` (two elements) and ``[W_i^T a]_1`` (a triple per variable)."""
    return serialize_vec(group, pow_many(g1, a, group)), triples(serialize_vec(group, pow_many(g1, w_a, group)))


def master_key(group, g2, b: list, w_b: list) -> dict:
    """The master key as kept: a generator of G2 and the scalars ``b`` and ``W_i b`` (decimal strings)."""
    return {
        "g2": group.serialize(g2).decode("utf-8"),
        "b": [gp.digits(value) for value in b],
        "w_b": [[gp.digits(value) for value in pair] for pair in w_b],
    }


def key_exponents(msk: dict, r: int, order: int, entries: list[list[tuple[int, int]]]) -> list[int]:
    """The exponents of a key for the randomness *r*: three of ``k1 = [b r]_2``, two of ``k3 = [W_0 b r]_2``, then
    two for each of *entries*, a combination ``[(variable, coef), ...]`` giving ``[r sum coef W_variable b]_2``."""
    b = [int(value) for value in msk["b"]]
    w_b = msk["w_b"]
    exps = [b[0] * r % order, b[1] * r % order, b[2] * r % order]
    exps += [int(w_b[0][row]) * r % order for row in range(2)]
    for entry in entries:
        exps += [sum(coef * int(w_b[variable][row]) for variable, coef in entry) * r % order for row in range(2)]
    return exps


def key_elements(group, msk: dict, exps: list[int]) -> list[str]:
    """The exponents *exps* raised to the generator of G2 of *msk*, serialised."""
    g2 = group.deserialize(msk["g2"].encode("utf-8"))
    return serialize_vec(group, pow_many(g2, exps, group))


def encrypt_columns(group, s: int, columns: list[list[tuple[int, int]]], element, a_elements: list):
    """The ciphertext of *columns* for the randomness *s*.

    Args:
        group: The pairing group.
        s: The randomness, nonzero.
        columns: Each a combination ``[(variable, coef), ...]`` of the encoding's variables.
        element: ``element(variable)``, the three G1 elements of ``[W_variable^T a]_1``.
        a_elements: The two G1 elements of ``[a]_1``.

    Returns:
        ``(columns, c1)``: a serialised triple per column, and the two serialised elements of ``c1 = [a s]_1``.
    """
    order = int(group.order())
    bases, exps = [], []
    for entries in columns:
        # the three elements of s sum_i coef_i [W_i^T a]_1, one multi-exponentiation each
        elements = [element(variable) for variable, _ in entries]
        scaled = [s * coef % order for _, coef in entries]
        for c in range(3):
            bases.append([item[c] for item in elements])
            exps.append(scaled)
    bases += [[a_elements[0]], [a_elements[1]]]
    exps += [[s], [s]]
    out = serialize_vec(group, multiexp_many(bases, exps, group))
    return triples(out[:-2]), out[-2:]


def decrypt(group, c1: list, columns: list, column_coefs: list[int], k1: list, k3: list, entries: list,
            entry_coefs: list[int], bound: int) -> int:
    """``v`` with ``e(F, k1) e(c1, K) = e(c1, k3)^v`` and ``|v| <= bound``.

    ``F = prod columns[j]^column_coefs[j]`` (each column three G1 elements) and ``K = prod
    entries[j]^entry_coefs[j]`` (each entry two G2 elements), the combination the encoding's ``Decode`` gives.

    Raises:
        FEValidationError: If the base ``e(c1, k3)`` is the identity.
        ValueError: If the discrete log is not found within *bound*.
    """
    g1_rows = [[column[c] for column in columns] for c in range(3)]
    g2_rows = [[entry[e] for entry in entries] for e in range(2)]
    folded = multiexp_many(g1_rows, [column_coefs] * 3, group)
    folded_k = multiexp_many(g2_rows, [entry_coefs] * 2, group)
    target = multi_pair(folded + c1, k1 + folded_k)
    base = multi_pair(c1, k3)
    if base == group.init(GT, 1):
        raise FEValidationError("the base e(c1, k3) of this ciphertext and key is the identity")
    return bounded_discrete_log_gt(group, base, target, bound, cache=False)
