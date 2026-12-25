"""Homomorphic evaluation of BGG+14 matrices and ciphertexts over boolean circuits.

Boneh, Gentry, Gorbunov, Halevi, Nikolaenko, Segev, Vaikuntanathan,
Vinayagamurthy, "Fully Key-Homomorphic Encryption, Arithmetic Circuit ABE and
Compact Garbled Circuits" (EUROCRYPT 2014; ePrint 2014/356), Sec. 4.1-4.3:
for ``c_i = (x_i G + B_i)^T s + e_i`` the three algorithms

* ``eval_pk(f, B_1..B_l) -> B_f``,
* ``eval_ct(f, x, B, c) -> c_f = (f(x) G + B_f)^T s + e_f``,
* ``eval_sim(f, x*, S, ...) -> S_f`` with ``A S_f - f(x*) G = B_f`` when
  ``B_i = A S_i - x*_i G``

for circuits of the fan-in-2 gates of :data:`GATES` over bits. ``G`` is the
gadget ``I_n (x) (1, 2, .., 2^(k-1))`` padded with zero columns to ``n x m``
(its ``n k`` columns start at ``offset`` of :class:`GadgetLayout`, where the MP12
trapdoor of :mod:`pyfe4ai.primitives.lattice.trapdoor` has them), and
``BD(X)`` (``m x m``, entries 0 or 1) is the bit decomposition with ``G
BD(X) = X``: row ``offset + i k + t`` holds bit ``t`` of row ``i`` of ``X``.

Gates (BGG+14 Eq. (8)-(10) with ``k = 2``, ``alpha = 1`` and ``R_1 = I``
instead of ``BD(G)``, which is also valid since ``G I = G`` and keeps the
noise of the left input as it is):

* ``and(u, v)``: ``B = B_v BD(-B_u)``, ``c = x_v c_u + BD(-B_u)^T c_v``,
  ``S = x*_v S_u + S_v BD(-B_u)``;
* ``or``, ``xor``, ``nand`` from it: ``x_u + x_v - x_u x_v``, ``x_u + x_v -
  2 x_u x_v``, ``1 - x_u x_v``;
* ``not(u)``: ``B = -B_u - G``, ``c = -c_u``, ``S = -S_u`` (exact: ``-c_u =
  ((1 - x_u) G + (-B_u - G))^T s - e_u``), so a constant needs no attribute.

The noise is linear in the inputs' noise: in the simulation, where ``c_i =
S_i^T c_0``, ``eval_ct`` returns exactly ``S_f^T c_0``. Per multiplicative
level ``s1`` of ``S`` grows by at most :func:`level_factor` (``xor``, the
worst gate, with ``s1(BD) <= sqrt(n k m)``, its Frobenius norm); ``not``
gates do not count (:meth:`Circuit.depth`).

Large moduli: ``B_v BD(X)`` and ``BD(X)^T c`` are computed exactly with
``int64`` matrix products over 32-bit limbs of the operand mod ``q`` (sums of
at most ``n k`` products below ``2^32``, below ``2^63`` for ``n k < 2^31``; no
floating point, so no BLAS rounding or floating-point flags).
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from pyfe4ai.core.exceptions import FEValidationError

#: The gates of a circuit -- fan-in 2 except ``not``.
GATES = ("and", "or", "xor", "nand", "not")
#: The most gates a circuit may have.
MAX_GATES = 4096
_LIMB = 32


class Circuit:
    """A boolean circuit over ``inputs`` bits.

    Wires ``0 .. inputs - 1`` are the inputs; gate ``t`` (``(op, a, b)``, or
    ``(op, a)`` for ``not``) computes wire ``inputs + t`` from earlier wires;
    *output* is a wire (the last gate's by default).

    Raises:
        FEValidationError: For an unknown gate, a reference to a wire that is
            not earlier, no inputs, more than :data:`MAX_GATES` gates, or an
            output wire that does not exist.
    """

    def __init__(self, inputs: int, gates, output: int | None = None) -> None:
        if type(inputs) is not int or inputs < 1:
            raise FEValidationError("a circuit needs at least one input, got {!r}".format(inputs))
        try:
            gates = [tuple(g) for g in gates]
        except TypeError as exc:
            raise FEValidationError("the gates are a list of (op, a[, b])") from exc
        if len(gates) > MAX_GATES:
            raise FEValidationError("{} gates are more than {}".format(len(gates), MAX_GATES))
        checked = []
        for t, gate in enumerate(gates):
            wire = inputs + t
            if not gate or gate[0] not in GATES:
                raise FEValidationError("gate {} is not one of {}".format(t, ", ".join(GATES)))
            args = gate[1:]
            if len(args) != (1 if gate[0] == "not" else 2):
                raise FEValidationError("gate {} ({}) has {} inputs".format(t, gate[0], len(args)))
            for a in args:
                if type(a) is not int or not 0 <= a < wire:
                    raise FEValidationError("gate {} reads wire {!r}, not an earlier wire".format(t, a))
            checked.append((gate[0],) + tuple(args))
        self.inputs = inputs
        self.gates = tuple(checked)
        last = inputs + len(checked) - 1
        if output is None:
            output = last
        if type(output) is not int or not 0 <= output <= last:
            raise FEValidationError("the output wire {!r} does not exist".format(output))
        self.output = output

    def to_list(self) -> list:
        """``[inputs, gates, output]`` (JSON)."""
        return [self.inputs, [list(g) for g in self.gates], self.output]

    def negated(self) -> Circuit:
        """The circuit of ``1 - f``: one more ``not`` gate on the output."""
        return Circuit(self.inputs, list(self.gates) + [("not", self.output)])

    def wire_values(self, bits) -> list:
        """The value of every wire for the input *bits* (0 or 1 each)."""
        bits = [int(b) for b in bits]
        if len(bits) != self.inputs or any(b not in (0, 1) for b in bits):
            raise FEValidationError("a circuit of {} inputs needs {} bits".format(self.inputs, self.inputs))
        vals = list(bits)
        for gate in self.gates:
            a = vals[gate[1]]
            if gate[0] == "not":
                vals.append(1 - a)
                continue
            b = vals[gate[2]]
            vals.append({"and": a & b, "or": a | b, "xor": a ^ b, "nand": 1 - (a & b)}[gate[0]])
        return vals

    def evaluate(self, bits) -> int:
        """``f(bits)``."""
        return self.wire_values(bits)[self.output]

    def depth(self) -> int:
        """The multiplicative depth of the output: binary gates count 1, ``not`` 0."""
        d = [0] * self.inputs
        for gate in self.gates:
            d.append(d[gate[1]] if gate[0] == "not" else 1 + max(d[gate[1]], d[gate[2]]))
        return d[self.output]


def formula_circuit(formula, labels) -> Circuit:
    """The circuit of a monotone formula of :mod:`pyfe4ai.policy` over the
    attribute *labels* (input ``i`` is ``labels[i]``): a threshold gate is
    rewritten by :func:`~pyfe4ai.policy.zero_one.threshold_to_cnf`, an ``And``
    or ``Or`` of several children becomes ``and`` or ``or`` gates combined two
    at a time, the two shallowest first (the least depth); a sub-formula object
    used twice is compiled once.

    Raises:
        FEValidationError: For a formula that does not validate, a label that
            is not among *labels*, or too large a circuit.
    """
    from pyfe4ai.policy.formula import And, Formula, Leaf, Or, Threshold, _children, validate_formula
    from pyfe4ai.policy.zero_one import threshold_to_cnf

    if not isinstance(formula, Formula):
        raise FEValidationError("the policy must be a Formula, got {}".format(type(formula).__name__))
    validate_formula(formula)
    labels = list(labels)
    index = {label: i for i, label in enumerate(labels)}
    stack, seen, has_threshold = [formula], set(), False
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, Threshold):
            has_threshold = True
        if not isinstance(node, Leaf):
            stack.extend(_children(node))
    if has_threshold:
        formula = threshold_to_cnf(formula)
    gates: list = []
    depth = [0] * len(labels)
    memo: dict = {}

    def wire(node) -> int:          # the formula is at most MAX_DEPTH (32) deep
        key = id(node)
        if key in memo:
            return memo[key]
        if isinstance(node, Leaf):
            if node.label not in index:
                raise FEValidationError("the policy names the attribute {!r}, which is not in the universe"
                                        .format(node.label))
            out = index[node.label]
        else:
            op = "and" if isinstance(node, And) else "or"
            if not isinstance(node, (And, Or)):
                raise FEValidationError("unexpected policy node {}".format(type(node).__name__))
            heap = [(depth[w], i, w) for i, w in enumerate(wire(c) for c in _children(node))]
            heapq.heapify(heap)
            count = len(heap)
            while len(heap) > 1:
                d1, _, w1 = heapq.heappop(heap)
                d2, _, w2 = heapq.heappop(heap)
                gates.append((op, w1, w2))
                depth.append(1 + max(d1, d2))
                count += 1
                heapq.heappush(heap, (depth[-1], count, len(labels) + len(gates) - 1))
                if len(gates) > MAX_GATES:
                    raise FEValidationError("the policy needs more than {} gates".format(MAX_GATES))
            out = heap[0][2]
        memo[key] = out
        return out

    return Circuit(len(labels), gates, wire(formula))


def level_factor(n: int, k: int, m: int) -> float:
    """The bound on the growth of ``s1(S)`` per multiplicative level: ``2 + 2
    sqrt(n k m)`` (``xor``: ``s1(S_u) + s1(S_v) (1 + 2 s1(BD))``)."""
    return 2.0 + 2.0 * math.sqrt(n * k * m)


class GadgetLayout:
    """The padded gadget ``G`` (``n x m``) mod ``q`` and the products with
    ``BD(X)``. Matrices are ``numpy`` object arrays of Python ints in ``[0,
    q)``."""

    def __init__(self, q: int, n: int, m: int, offset: int) -> None:
        self.q, self.n, self.m = int(q), int(n), int(m)
        self.k = self.q.bit_length()
        self.offset = int(offset)
        if self.n * self.k >= 1 << 31:
            raise FEValidationError("n k = {} is too large for the int64 limb products".format(self.n * self.k))
        if self.offset < 0 or self.offset + self.n * self.k > self.m:
            raise FEValidationError("the gadget's {} columns do not fit at {} in m = {}"
                                    .format(self.n * self.k, self.offset, self.m))
        self._limbs = -(-self.k // _LIMB)
        G = np.zeros((self.n, self.m), dtype=object)
        for i in range(self.n):
            for t in range(self.k):
                G[i, self.offset + i * self.k + t] = 1 << t
        self.G = G

    def bits(self, X) -> np.ndarray:
        """The ``n k`` non-zero rows of ``BD(X)`` (``uint8``, ``n k x m``):
        row ``i k + t`` is bit ``t`` of row ``i`` of *X*."""
        n, m, k = self.n, self.m, self.k
        width = (k + 7) // 8
        flat = [int(v) for v in np.asarray(X, dtype=object).reshape(-1)]
        if len(flat) != n * m:
            raise FEValidationError("BD needs an n x m matrix")
        raw = np.frombuffer(b"".join(v.to_bytes(width, "little") for v in flat), dtype=np.uint8)
        b = np.unpackbits(raw.reshape(n * m, width), axis=1, bitorder="little")[:, :k]
        return np.ascontiguousarray(b.reshape(n, m, k).transpose(0, 2, 1).reshape(n * k, m))

    def _limb_split(self, values) -> np.ndarray:
        """``(L, len)`` int64: the 32-bit limbs of the ints in *values* (below ``2^(32 L)``)."""
        L = self._limbs
        flat = [int(v) for v in values]
        raw = np.frombuffer(b"".join(v.to_bytes(4 * L, "little") for v in flat), dtype="<u4")
        return raw.reshape(len(flat), L).T.astype(np.int64)

    def _combine(self, parts) -> list:
        """``sum_l parts[l] 2^(32 l) mod q`` as Python ints (parts: exact int64)."""
        acc = None
        for limb, part in enumerate(parts):
            ints = part.astype(object) * (1 << (_LIMB * limb))
            acc = ints if acc is None else acc + ints
        return acc % self.q

    def times_bd(self, B, bits) -> np.ndarray:
        """``B BD(X) mod q`` (``n x m``) for ``bits`` = :meth:`bits` of ``X``."""
        lo, hi = self.offset, self.offset + self.n * self.k
        Bg = np.asarray(B, dtype=object)[:, lo:hi]
        rows = Bg.shape[0]
        limbs = self._limb_split(Bg.reshape(-1)).reshape(self._limbs, rows, hi - lo)
        bi = bits.astype(np.int64)
        return np.array(self._combine([limbs[i] @ bi for i in range(self._limbs)]), dtype=object).reshape(rows, -1)

    def bd_t_times(self, bits, c) -> np.ndarray:
        """``BD(X)^T c mod q`` (length ``m``) for a vector *c* of length ``m``."""
        lo, hi = self.offset, self.offset + self.n * self.k
        limbs = self._limb_split(np.asarray(c, dtype=object)[lo:hi])
        bt = np.ascontiguousarray(bits.T.astype(np.int64))
        return np.array(self._combine([bt @ limbs[i] for i in range(self._limbs)]), dtype=object)


def _neg_minus_g(layout: GadgetLayout, B) -> np.ndarray:
    return (-B - layout.G) % layout.q


def eval_pk(circuit: Circuit, Bs, layout: GadgetLayout) -> np.ndarray:
    """``B_f`` for the input matrices *Bs* (``n x m`` each)."""
    return _walk(circuit, Bs, layout)[0]


def eval_ct(circuit: Circuit, bits, Bs, cs, layout: GadgetLayout) -> tuple:
    """``(B_f, c_f)``: ``c_f = (f(x) G + B_f)^T s + e_f`` for ``c_i = (x_i G
    + B_i)^T s + e_i`` (*bits* = ``x``, *cs* the ``c_i``, length ``m`` each)."""
    B, c, _ = _walk(circuit, Bs, layout, bits=bits, cs=cs)
    return B, c


def eval_sim(circuit: Circuit, bits_star, Ss, Bs, layout: GadgetLayout) -> np.ndarray:
    """``S_f`` (``m x m`` integers) with ``A S_f - f(x*) G = B_f``, for
    ``B_i = A S_i - x*_i G`` (*Ss* the ``S_i``, *Bs* the ``B_i``). For tests
    and the security argument; the scheme never calls it."""
    return _walk(circuit, Bs, layout, bits=bits_star, Ss=Ss)[2]


def _walk(circuit: Circuit, Bs, layout: GadgetLayout, bits=None, cs=None, Ss=None) -> tuple:
    q = layout.q
    if len(Bs) != circuit.inputs:
        raise FEValidationError("the circuit has {} inputs, got {} matrices".format(circuit.inputs, len(Bs)))
    vals = circuit.wire_values(bits) if bits is not None else None
    Bw = [np.asarray(B, dtype=object) % q for B in Bs]
    cw = [np.asarray(c, dtype=object) % q for c in cs] if cs is not None else None
    Sw = [np.asarray(S, dtype=object) for S in Ss] if Ss is not None else None
    lo, hi = layout.offset, layout.offset + layout.n * layout.k

    def mult(u: int, v: int) -> tuple:
        bits_u = layout.bits((-Bw[u]) % q)
        B = layout.times_bd(Bw[v], bits_u)
        c = (vals[v] * cw[u] + layout.bd_t_times(bits_u, cw[v])) % q if cw is not None else None
        S = vals[v] * Sw[u] + Sw[v][:, lo:hi].dot(bits_u.astype(object)) if Sw is not None else None
        return B, c, S

    for gate in circuit.gates:
        op, u = gate[0], gate[1]
        if op == "not":
            Bw.append(_neg_minus_g(layout, Bw[u]))
            if cw is not None:
                cw.append((-cw[u]) % q)
            if Sw is not None:
                Sw.append(-Sw[u])
            continue
        v = gate[2]
        Bm, cm, Sm = mult(u, v)
        if op == "and":
            B, c, S = Bm, cm, Sm
        elif op == "nand":
            B = _neg_minus_g(layout, Bm)
            c = (-cm) % q if cw is not None else None
            S = -Sm if Sw is not None else None
        else:
            two = 1 if op == "or" else 2
            B = (Bw[u] + Bw[v] - two * Bm) % q
            c = (cw[u] + cw[v] - two * cm) % q if cw is not None else None
            S = Sw[u] + Sw[v] - two * Sm if Sw is not None else None
        Bw.append(B)
        if cw is not None:
            cw.append(c)
        if Sw is not None:
            Sw.append(S)
    out = circuit.output
    return Bw[out], (cw[out] if cw is not None else None), (Sw[out] if Sw is not None else None)
