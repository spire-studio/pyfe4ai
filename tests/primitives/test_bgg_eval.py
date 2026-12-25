"""BGG+14 homomorphic evaluation (pyfe4ai.primitives.lattice.bgg_eval): Evalpk / Evalct / Evalsim on random circuits."""

import random

import gmpy2 as gp
import numpy as np
import pytest

from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.policy.encoding import parse
from pyfe4ai.primitives.lattice import bgg_eval as be


def _prime_below(bits):
    v = gp.mpz(1) << bits
    while True:
        v -= 1
        if gp.is_prime(v, 50):
            return int(v)


def _setup(qbits, n=2, pad=5, seed=1):
    q = _prime_below(qbits)
    k = q.bit_length()
    m = 2 * n + n * k + pad
    layout = be.GadgetLayout(q, n, m, 2 * n)
    rnd = random.Random(seed)
    A = np.array([[rnd.randrange(q) for _ in range(m)] for _ in range(n)], dtype=object)
    return q, n, m, layout, A, rnd


def _random_circuit(rnd, inputs, gates):
    out = []
    for t in range(gates):
        wires = inputs + t
        op = rnd.choice(be.GATES)
        if op == "not":
            out.append((op, rnd.randrange(wires)))
        else:
            out.append((op, rnd.randrange(wires), rnd.randrange(wires)))
    return be.Circuit(inputs, out)


@pytest.mark.parametrize("qbits", [31, 100])
def test_eval_sim_and_eval_pk_agree(qbits):
    """A S_f - f(x*) G = B_f for B_i = A S_i - x*_i G, and eval_ct of c_i = S_i^T c0 is S_f^T c0 exactly."""
    q, n, m, layout, A, rnd = _setup(qbits)
    for trial in range(6):
        inputs = 3
        circuit = _random_circuit(rnd, inputs, 5)
        xs = [rnd.randrange(2) for _ in range(inputs)]
        Ss = [np.array([[rnd.choice((-1, 1)) for _ in range(m)] for _ in range(m)], dtype=object)
              for _ in range(inputs)]
        Bs = [(A.dot(S) - x * layout.G) % q for S, x in zip(Ss, xs)]
        Bf = be.eval_pk(circuit, Bs, layout)
        Sf = be.eval_sim(circuit, xs, Ss, Bs, layout)
        fx = circuit.evaluate(xs)
        assert not np.any((A.dot(Sf) - fx * layout.G - Bf) % q)
        c0 = np.array([rnd.randrange(q) for _ in range(m)], dtype=object)
        cs = [S.T.dot(c0) % q for S in Ss]
        Bf2, cf = be.eval_ct(circuit, xs, Bs, cs, layout)
        assert not np.any((Bf2 - Bf) % q)
        assert not np.any((cf - Sf.T.dot(c0)) % q)


@pytest.mark.parametrize("qbits", [31, 100])
def test_eval_ct_noise_is_small(qbits):
    """c_f - (f(x) G + B_f)^T s is the propagated noise, within the gate bounds."""
    q, n, m, layout, A, rnd = _setup(qbits, seed=2)
    k = layout.k
    for trial in range(6):
        circuit = _random_circuit(rnd, 3, 4)
        xs = [rnd.randrange(2) for _ in range(3)]
        Bs = [np.array([[rnd.randrange(q) for _ in range(m)] for _ in range(n)], dtype=object) for _ in range(3)]
        s = np.array([rnd.randrange(q) for _ in range(n)], dtype=object)
        cs = [((x * layout.G + B).T.dot(s) + np.array([rnd.randint(-3, 3) for _ in range(m)], dtype=object)) % q
              for x, B in zip(xs, Bs)]
        Bf, cf = be.eval_ct(circuit, xs, Bs, cs, layout)
        e = (cf - (circuit.evaluate(xs) * layout.G + Bf).T.dot(s)) % q
        e = np.array([v - q if v > q // 2 else v for v in e], dtype=object)
        bound = 3 * (2 * n * k + 3) ** circuit.depth()
        assert max(abs(int(v)) for v in e) <= bound


def test_bit_decomposition_inverts_the_gadget():
    q, n, m, layout, A, rnd = _setup(100, n=3)
    X = np.array([[rnd.randrange(q) for _ in range(m)] for _ in range(n)], dtype=object)
    bits = layout.bits(X)
    BD = np.zeros((m, m), dtype=object)
    BD[layout.offset:layout.offset + n * layout.k] = bits.astype(object)
    assert not np.any((layout.G.dot(BD) - X) % q)
    Y = np.array([[rnd.randrange(q) for _ in range(m)] for _ in range(n)], dtype=object)
    assert not np.any((layout.times_bd(Y, bits) - Y.dot(BD)) % q)
    c = np.array([rnd.randrange(q) for _ in range(m)], dtype=object)
    assert not np.any((layout.bd_t_times(bits, c) - BD.T.dot(c)) % q)


def test_formula_circuit_matches_the_formula():
    from pyfe4ai.policy.formula import evaluate

    labels = ["r:a", "r:b", "r:c", "r:d", "r:e"]
    for text in ("and(r:a, r:b)", "or(r:a, and(r:b, r:c))", "or(and(r:a, r:b), and(r:c, r:d, r:e))",
                 "2of(r:a, r:b, r:c)", "r:a"):
        formula = parse(text)
        circuit = be.formula_circuit(formula, labels)
        for v in range(32):
            bits = [(v >> i) & 1 for i in range(5)]
            held = [label for label, b in zip(labels, bits) if b]
            assert circuit.evaluate(bits) == int(evaluate(formula, held))
            assert circuit.negated().evaluate(bits) == 1 - circuit.evaluate(bits)
    assert be.formula_circuit(parse("and(r:a, r:b, r:c, r:d)"), labels).depth() == 2
    assert be.formula_circuit(parse("and(r:a, or(r:b, and(r:c, r:d)))"), labels).depth() == 3
    assert be.formula_circuit(parse("r:a"), labels).negated().depth() == 0


def test_formula_circuit_refuses_unknown_labels():
    with pytest.raises(FEValidationError, match="not in the universe"):
        be.formula_circuit(parse("and(r:a, r:z)"), ["r:a", "r:b"])


@pytest.mark.parametrize("gates, why", [
    ([("nor", 0, 1)], "not one of"),
    ([("and", 0, 2)], "earlier wire"),
    ([("not", 0, 1)], "inputs"),
    ([("and", 0)], "inputs"),
    ([("and", True, 1)], "earlier wire"),
])
def test_circuit_validation(gates, why):
    with pytest.raises(FEValidationError, match=why):
        be.Circuit(2, gates)


def test_circuit_depth_ignores_not():
    c = be.Circuit(2, [("not", 0), ("and", 2, 1), ("not", 3), ("xor", 4, 0)])
    assert c.depth() == 2
    assert be.Circuit(2, [("not", 0), ("not", 2)]).depth() == 0
