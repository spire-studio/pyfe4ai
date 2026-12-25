"""``pyfe4ai.primitives.pairing.dpvs.dual_rows``: the first rows of a uniformly random dual pair, drawn without the
others. Over small prime fields the distribution is compared with an enumeration of every invertible matrix."""

import itertools
import random
from collections import Counter

import pytest

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives.pairing.dpvs import _pivot_columns, dual_rows


def _inverse(m, p):
    n = len(m)
    a = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(m)]
    for col in range(n):
        piv = next((i for i in range(col, n) if a[i][col] % p), None)
        if piv is None:
            return None
        a[col], a[piv] = a[piv], a[col]
        inv = pow(a[col][col], -1, p)
        a[col] = [v * inv % p for v in a[col]]
        for i in range(n):
            if i != col and a[i][col]:
                f = a[i][col]
                a[i] = [(v - f * w) % p for v, w in zip(a[i], a[col])]
    return [row[n:] for row in a]


def _first_rows_of_all_dual_pairs(p, dim, count):
    """Counter over (A, C) of the first *count* rows of B and B* = (B^-1)^T, over every invertible B."""
    out = Counter()
    for entries in itertools.product(range(p), repeat=dim * dim):
        b = [list(entries[i * dim:(i + 1) * dim]) for i in range(dim)]
        inv = _inverse(b, p)
        if inv is None:
            continue
        b_star = [[inv[j][i] for j in range(dim)] for i in range(dim)]
        out[(tuple(map(tuple, b[:count])), tuple(map(tuple, b_star[:count])))] += 1
    return out


@pytest.mark.parametrize("p,dim,count", [(2, 3, 1), (2, 3, 2), (3, 3, 1), (3, 3, 2), (2, 4, 3)])
def test_the_first_rows_of_a_random_dual_pair_are_uniform_on_the_pairs_the_sampler_covers(p, dim, count):
    """Every pair (A, C) with A of full rank and A C^T = I occurs equally often among the dual pairs, and nothing
    else occurs: the distribution that dual_rows draws from (A uniform of full rank, C uniform given A)."""
    counts = _first_rows_of_all_dual_pairs(p, dim, count)
    assert len(set(counts.values())) == 1
    full_rank = sum(1 for entries in itertools.product(range(p), repeat=count * dim)
                    if len(_pivot_columns([list(entries[i * dim:(i + 1) * dim]) for i in range(count)], p)) == count)
    assert len(counts) == full_rank * p ** (count * (dim - count))
    for a, c in counts:
        assert all(sum(a[i][k] * c[j][k] for k in range(dim)) % p == (i == j) for i in range(count) for j in range(count))


@pytest.mark.parametrize("p,dim,count", [(2, 3, 2), (3, 3, 2), (3, 4, 2)])
def test_the_sampler_draws_every_pair_and_only_those(p, dim, count):
    """Given A, the free coordinates of C map one to one onto {C : A C^T = I}: with every value of them the sampler
    reaches each such C exactly once (the draws are replayed from an iterator)."""
    rng = random.Random(1)
    for _ in range(5):
        while True:
            a = [[rng.randrange(p) for _ in range(dim)] for _ in range(count)]
            if len(_pivot_columns(a, p)) == count:
                break
        seen = Counter()
        for free in itertools.product(range(p), repeat=count * (dim - count)):
            draws = iter([v for row in a for v in row] + list(free))
            a_out, c = dual_rows(dim, count, p, lambda: next(draws))
            assert a_out == a
            seen[tuple(map(tuple, c))] += 1
        assert set(seen.values()) == {1}
        assert len(seen) == p ** (count * (dim - count))


def test_rows_are_dual_over_a_large_field():
    order = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
    rng = random.Random(2)
    a, c = dual_rows(40, 3, order, lambda: rng.randrange(order))
    assert all(sum(x * y for x, y in zip(a[i], c[j])) % order == (i == j) for i in range(3) for j in range(3))


@pytest.mark.parametrize("dim,count", [(2, 3), (3, 0)])
def test_bad_shapes_are_refused(dim, count):
    with pytest.raises(FEValidationError):
        dual_rows(dim, count, 5, lambda: 1)
