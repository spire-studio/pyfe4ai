"""Bristol Fashion import and export (:mod:`pyfe4ai.circuits.bristol`), and the cross-checks it allows.

* Round trip: every library circuit exported and imported again is the same circuit (digest), in both bit orders.
* Gate semantics: XOR, AND, INV, EQ (a constant), EQW (a copy) and MAND as the format defines them, on every
  input, against a small evaluator of the Bristol text written here (independent of the module's).
* Standard circuits written here from their textbook constructions, not with :class:`~pyfe4ai.circuits.Builder`
  (no circuit file is downloaded): a ripple-carry adder (one AND per bit), an unsigned comparator, a schoolbook
  multiplier and an equality test. Their import evaluates to the integer arithmetic; the builder's own adder,
  multiplier and comparator compute the same functions; and the garbler (both backends, both data-wire modes)
  and the whole scheme evaluate the imported circuits to the plaintext.
* Random Bristol circuits with every gate type evaluate, after import, as the text does.
* Malformed or hostile files are refused with the line named.
"""

from __future__ import annotations

import random

import pytest

import pyfe4ai
from pyfe4ai import backend as native_backend
from pyfe4ai import circuits
from pyfe4ai.circuits import Builder, from_bristol, parse_bristol, to_bristol
from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives import garbling as gc

SALT = bytes(range(56))


@pytest.fixture(params=["python", "native"])
def backend_name(request):
    try:
        with native_backend.backend(request.param):
            yield request.param
    except ImportError:
        pytest.skip("the native extension is not built")


# ---------------------------------------------------------------------------
# an evaluator of the text, independent of the module


def eval_text(text: str, inputs: list) -> list:
    """The output bits (one list per output value) of a Bristol Fashion text for the input bits *inputs*."""
    rows = [line.split() for line in text.splitlines() if line.split()]
    _, n_wires = map(int, rows[0])
    in_widths, out_widths = list(map(int, rows[1][1:])), list(map(int, rows[2][1:]))
    value = {}
    wire = 0
    for bits in inputs:
        for b in bits:
            value[wire] = b
            wire += 1
    for row in rows[3:]:
        k_in, k_out, kind = int(row[0]), int(row[1]), row[-1]
        ins, outs = [int(t) for t in row[2:2 + k_in]], [int(t) for t in row[2 + k_in:2 + k_in + k_out]]
        if kind == "XOR":
            value[outs[0]] = value[ins[0]] ^ value[ins[1]]
        elif kind == "AND":
            value[outs[0]] = value[ins[0]] & value[ins[1]]
        elif kind == "INV":
            value[outs[0]] = value[ins[0]] ^ 1
        elif kind == "EQ":
            value[outs[0]] = ins[0]
        elif kind == "EQW":
            value[outs[0]] = value[ins[0]]
        elif kind == "MAND":
            for j in range(k_out):
                value[outs[j]] = value[ins[j]] & value[ins[k_out + j]]
    out, wire = [], n_wires - sum(out_widths)
    for bits in out_widths:
        out.append([value[w] for w in range(wire, wire + bits)])
        wire += bits
    assert len(inputs) == len(in_widths)
    return out


def bits_of(value: int, width: int) -> list:
    return [(value >> i) & 1 for i in range(width)]


def int_of(bits) -> int:
    return sum(b << i for i, b in enumerate(bits))


# ---------------------------------------------------------------------------
# standard circuits, written as Bristol text from their textbook constructions


class Text:
    """A Bristol Fashion text under construction: inputs, then gates writing new wires, then the outputs copied
    to the last wires."""

    def __init__(self, widths):
        self.widths = list(widths)
        self.next = sum(widths)
        self.gates = []

    def gate(self, kind, *ins):
        out = self.next
        self.next += 1
        self.gates.append("{} 1 {} {} {}".format(len(ins), " ".join(map(str, ins)), out, kind))
        return out

    def finish(self, outputs) -> str:
        first = self.next
        lines = list(self.gates)
        for k, w in enumerate(outputs):
            lines.append("1 1 {} {} EQW".format(w, first + k))
        head = ["{} {}".format(len(lines), first + len(outputs)),
                "{} {}".format(len(self.widths), " ".join(map(str, self.widths))), "1 {}".format(len(outputs)), ""]
        return "\n".join(head + lines) + "\n"


def adder_text(n: int) -> str:
    """``a + b mod 2^n``: the ripple-carry adder with one AND per bit, c' = c ^ ((a ^ c) & (b ^ c))."""
    t = Text([n, n])
    a, b = list(range(n)), list(range(n, 2 * n))
    out = [t.gate("XOR", a[0], b[0])]
    carry = t.gate("AND", a[0], b[0])
    for i in range(1, n):
        x = t.gate("XOR", a[i], carry)
        y = t.gate("XOR", b[i], carry)
        out.append(t.gate("XOR", x, b[i]))
        if i < n - 1:
            carry = t.gate("XOR", carry, t.gate("AND", x, y))
    return t.finish(out)


def less_than_text(n: int) -> str:
    """``[a < b]`` (unsigned): the borrow of ``a - b``, b' = (NOT a & b) | (NOT (a ^ b) & borrow)."""
    t = Text([n, n])
    borrow = None
    for i in range(n):
        a, b = i, n + i
        na = t.gate("INV", a)
        lt = t.gate("AND", na, b)
        if borrow is None:
            borrow = lt
            continue
        eq = t.gate("INV", t.gate("XOR", a, b))
        keep = t.gate("AND", eq, borrow)
        # OR as XOR of two disjoint terms: lt and keep are never both 1
        borrow = t.gate("XOR", lt, keep)
    return t.finish([borrow])


def multiplier_text(n: int) -> str:
    """``a * b`` in ``2n`` bits: the schoolbook array of partial products a_i & b_j, added row by row with full
    adders (s = x ^ y ^ c, c' = (x & y) ^ (c & (x ^ y))); MAND gates for each row's partial products."""
    t = Text([n, n])
    zero = t.next
    t.next += 1
    t.gates.append("1 1 0 {} EQ".format(zero))
    acc = [zero] * (2 * n)
    for j in range(n):
        # the row a_i & b_j, i = 0 .. n - 1, in one MAND
        outs = list(range(t.next, t.next + n))
        t.next += n
        t.gates.append("{} {} {} {} {} MAND".format(2 * n, n, " ".join(str(i) for i in range(n)),
                                                     " ".join(str(n + j) for _ in range(n)), " ".join(map(str, outs))))
        carry = zero
        for i in range(n):
            x, y = acc[i + j], outs[i]
            s1 = t.gate("XOR", x, y)
            acc[i + j] = t.gate("XOR", s1, carry)
            carry = t.gate("XOR", t.gate("AND", x, y), t.gate("AND", carry, s1))
        for k in range(i + j + 1, 2 * n):
            s = t.gate("XOR", acc[k], carry)
            carry = t.gate("AND", acc[k], carry)
            acc[k] = s
    return t.finish(acc)


def equal_text(n: int) -> str:
    """``[a == b]``: AND of the n XNORs, through EQW copies of the inputs."""
    t = Text([n, n])
    acc = None
    for i in range(n):
        ca = t.gate("EQW", i)
        same = t.gate("INV", t.gate("XOR", ca, n + i))
        acc = same if acc is None else t.gate("AND", acc, same)
    return t.finish([acc])


STANDARD = {
    "adder8": (adder_text(8), lambda a, b: [(a + b) % 256], [8]),
    "less_than8": (less_than_text(8), lambda a, b: [int(a < b)], [1]),
    "multiplier6": (multiplier_text(6), lambda a, b: [a * b], [12]),
    "equal5": (equal_text(5), lambda a, b: [int(a == b)], [1]),
}


@pytest.mark.parametrize("name", sorted(STANDARD))
def test_standard_circuits_compute_their_arithmetic(name):
    text, expected, out_widths = STANDARD[name]
    parsed = parse_bristol(text)
    n = parsed.inputs[0]
    pc = from_bristol(text, key_inputs=[0])
    rng = random.Random(name)
    cases = [(0, 0), (2 ** n - 1, 2 ** n - 1), (2 ** n - 1, 0), (0, 2 ** n - 1)]
    cases += [(rng.randrange(2 ** n), rng.randrange(2 ** n)) for _ in range(60)]
    for a, b in cases:
        want = expected(a, b)
        assert [int_of(v) for v in eval_text(text, [bits_of(a, n), bits_of(b, n)])] == want
        assert [int_of(v) for v in parsed.evaluate([bits_of(a, n), bits_of(b, n)])] == want
        assert pc.evaluate({"in0": a}, {"in1": b}) == {"out0": want[0]}


def test_the_builders_arithmetic_is_the_standard_circuits():
    """The builder's adder, multiplier and comparator (signed words: compared on the same bits) compute the
    functions of the independently written circuits."""
    n = 6
    b = Builder(n, n)
    a_w, b_w = b.key_word(0, n), b.data_word(0, n)
    b.output_word(b.add(a_w, b_w)[:n])
    add = b.build()
    b = Builder(n, n)
    b.output_word(b.mul_shift_add(b.zero_extend(b.key_word(0, n), 2 * n), b.zero_extend(b.data_word(0, n), 2 * n),
                                  2 * n))
    mul = b.build()
    b = Builder(n, n)
    b.output(b.lt(b.zero_extend(b.key_word(0, n), n + 1), b.zero_extend(b.data_word(0, n), n + 1)))
    lt = b.build()
    imported = {"add": from_bristol(adder_text(n), [0]).circuit, "mul": from_bristol(multiplier_text(n), [0]).circuit,
                "lt": from_bristol(less_than_text(n), [0]).circuit}
    for x in range(2 ** n):
        for y in range(0, 2 ** n, 3):
            w_bits, x_bits = bits_of(x, n), bits_of(y, n)
            assert add.evaluate_plain(w_bits, x_bits) == imported["add"].evaluate_plain(w_bits, x_bits)
            assert mul.evaluate_plain(w_bits, x_bits) == imported["mul"].evaluate_plain(w_bits, x_bits)
            assert lt.evaluate_plain(w_bits, x_bits) == imported["lt"].evaluate_plain(w_bits, x_bits)


@pytest.mark.parametrize("mode", ["hardwired", "labels"])
@pytest.mark.parametrize("name", ["adder8", "multiplier6", "less_than8"])
def test_the_garbler_evaluates_the_standard_circuits(backend_name, mode, name):
    text, expected, _ = STANDARD[name]
    pc = from_bristol(text, key_inputs=[0])
    c = pc.circuit
    ops = native_backend.ops()
    rng = random.Random(name + mode)
    n = c.n
    for _ in range(12):
        a, b = rng.randrange(2 ** c.m), rng.randrange(2 ** n)
        res = ops.gc_garble(c.encode(), mode, SALT, gc.pack_bits(bits_of(b, n), n))
        delta = int.from_bytes(res["delta"], "little")
        key0 = [res["key0"][i:i + 16] for i in range(0, len(res["key0"]), 16)]
        active = b"".join((int.from_bytes(k, "little") ^ (delta if bit else 0)).to_bytes(16, "little")
                          for k, bit in zip(key0, bits_of(a, c.m)))
        out = ops.gc_evaluate(c.encode(), mode, SALT, res["tables"], res["decode"], active, res["data_active"])
        assert int_of(gc.unpack_bits(out, c.n_out)) == expected(a, b)[0]


def test_the_scheme_runs_an_imported_circuit(tmp_path, backend_name):
    pc = from_bristol(multiplier_text(6), key_inputs=[0], name="multiplier6")
    kg, BCFE = pyfe4ai.create("bcfe/gc_ristretto255", circuit=pc, cache_dir=str(tmp_path))
    kg.setup()
    key = kg.issue_key({"in0": 37}, requester="holder")
    pp = kg.get_public_parameters()
    enc = BCFE({"keys": {"pp": pp}, "authority_vk": kg.verification_key})
    for b in (0, 1, 29, 63):
        assert BCFE({"keys": {"pp": pp}}).decrypt(enc.encrypt({"in1": b}), key) == {"out0": 37 * b}


# ---------------------------------------------------------------------------
# round trip and gate semantics

LIBRARY = [
    circuits.linear_threshold(n=3, bw=4, bx=4), circuits.linear_score(n=2, bw=3, bx=3, shift=1),
    circuits.mlp(3, 2, 4, 4, 4, 2), circuits.argmax_scores(3, 2, 3, 3), circuits.mlp_argmax(2, 2, 3, 3, 3, 3, 1),
]


@pytest.mark.parametrize("bit_order", ["lsb_first", "msb_first"])
@pytest.mark.parametrize("index", range(len(LIBRARY)), ids=[pc.name for pc in LIBRARY])
def test_library_circuits_round_trip(index, bit_order):
    pc = LIBRARY[index]
    c = pc.circuit
    text = to_bristol(pc, bit_order=bit_order)
    back = from_bristol(text, key_inputs=[0], bit_order=bit_order)
    assert back.circuit == c and back.circuit.digest() == c.digest()
    assert back.params == {"inputs": [c.m, c.n], "outputs": [c.n_out], "key_inputs": [0], "bit_order": bit_order}
    rng = random.Random(index)
    for _ in range(25):
        w, x = [rng.randint(0, 1) for _ in range(c.m)], [rng.randint(0, 1) for _ in range(c.n)]
        flip = (lambda v: v) if bit_order == "lsb_first" else (lambda v: v[::-1])
        assert flip(eval_text(text, [flip(w), flip(x)])[0]) == c.evaluate_plain(w, x)


def test_a_circuit_without_data_wires_round_trips():
    b = Builder(3, 0)
    b.output(b.and_(b.key(0), b.xor(b.key(1), b.key(2))))
    c = b.build()
    text = to_bristol(c)
    assert text.splitlines()[1] == "1 3"
    back = from_bristol(text, key_inputs=[0])
    assert back.circuit == c and back.data_layout.n_bits == 0


#: Each gate on its own, as ``C(w, x)`` with ``w`` the first input value: (text, expected output of (w, x)).
GATES = {
    "XOR": ("1 3\n2 1 1\n1 1\n2 1 0 1 2 XOR\n", lambda w, x: w ^ x),
    "AND": ("1 3\n2 1 1\n1 1\n2 1 0 1 2 AND\n", lambda w, x: w & x),
    "INV": ("2 4\n2 1 1\n1 1\n1 1 0 2 INV\n2 1 2 1 3 AND\n", lambda w, x: (1 - w) & x),
    "EQ0": ("2 4\n2 1 1\n1 1\n1 1 0 2 EQ\n2 1 0 2 3 XOR\n", lambda w, x: w),
    "EQ1": ("2 4\n2 1 1\n1 1\n1 1 1 2 EQ\n2 1 0 2 3 XOR\n", lambda w, x: 1 - w),
    "EQW": ("2 4\n2 1 1\n1 1\n1 1 0 2 EQW\n2 1 2 1 3 XOR\n", lambda w, x: w ^ x),
    "MAND": ("2 6\n2 1 1\n1 1\n4 2 0 0 1 1 2 3 MAND\n2 1 2 3 5 XOR\n", lambda w, x: 0),
}


@pytest.mark.parametrize("gate", sorted(GATES))
def test_gate_semantics(gate):
    text, expected = GATES[gate]
    pc = from_bristol(text, key_inputs=[0]) if gate != "MAND" else None
    for w in (0, 1):
        for x in (0, 1):
            assert eval_text(text, [[w], [x]]) == [[expected(w, x)]]
            assert parse_bristol(text).evaluate([[w], [x]]) == [[expected(w, x)]]
            if pc is not None:
                assert pc.evaluate({"in0": w}, {"in1": x}) == {"out0": expected(w, x)}


def test_mand_ands_each_pair():
    text = "1 8\n2 2 2\n1 2\n4 2 0 1 2 3 6 7 MAND\n"
    pc = from_bristol(text, key_inputs=[0])
    for a in range(4):
        for b in range(4):
            assert eval_text(text, [bits_of(a, 2), bits_of(b, 2)]) == [bits_of(a & b, 2)]
            assert pc.evaluate({"in0": a}, {"in1": b}) == {"out0": a & b}


def test_a_constant_output_is_refused():
    with pytest.raises(FEValidationError, match="constant"):
        from_bristol(GATES["MAND"][0], key_inputs=[0])                 # w AND x XOR w AND x = 0


def test_key_inputs_pick_the_key_wires_and_order_follows_the_inputs():
    text = "2 8\n3 2 2 1\n1 1\n2 1 0 2 5 AND\n2 1 5 4 7 XOR\n"        # in0 (2 bits), in1 (2), in2 (1)
    by_data = from_bristol(text, key_inputs=[1])
    assert (by_data.circuit.m, by_data.circuit.n) == (2, 3)
    assert [f.name for f in by_data.key_layout.fields] == ["in1"]
    assert [f.name for f in by_data.data_layout.fields] == ["in0", "in2"]
    both = from_bristol(text, key_inputs=[2, 0])
    assert [f.name for f in both.key_layout.fields] == ["in0", "in2"]
    for v0 in range(4):
        for v1 in range(4):
            for v2 in range(2):
                want = eval_text(text, [bits_of(v0, 2), bits_of(v1, 2), [v2]])[0][0]
                assert by_data.evaluate({"in1": v1}, {"in0": v0, "in2": v2}) == {"out0": want}
                assert both.evaluate({"in0": v0, "in2": v2}, {"in1": v1}) == {"out0": want}


def test_msb_first_reads_values_the_other_way():
    text = adder_text(4)
    reversed_text = to_bristol(from_bristol(text, [0]), bit_order="msb_first")
    pc = from_bristol(reversed_text, key_inputs=[0], bit_order="msb_first")
    for a in range(16):
        for b in range(16):
            assert pc.evaluate({"in0": a}, {"in1": b}) == {"out0": (a + b) % 16}
            out = eval_text(reversed_text, [bits_of(a, 4)[::-1], bits_of(b, 4)[::-1]])[0]
            assert int_of(out[::-1]) == (a + b) % 16


def test_random_bristol_circuits_import_as_they_evaluate():
    rng = random.Random(2026)
    for trial in range(60):
        widths = [rng.randint(1, 4) for _ in range(rng.randint(1, 3))]
        t = Text(widths)
        live = list(range(sum(widths)))
        for _ in range(rng.randint(1, 30)):
            kind = rng.choice(["XOR", "AND", "INV", "EQW", "EQ", "MAND"])
            if kind == "EQ":
                out = t.next
                t.next += 1
                t.gates.append("1 1 {} {} EQ".format(rng.randint(0, 1), out))
                live.append(out)
            elif kind == "MAND":
                k = rng.randint(1, 3)
                ins = [rng.choice(live) for _ in range(2 * k)]
                outs = list(range(t.next, t.next + k))
                t.next += k
                t.gates.append("{} {} {} {} MAND".format(2 * k, k, " ".join(map(str, ins)), " ".join(map(str, outs))))
                live += outs
            elif kind in ("INV", "EQW"):
                live.append(t.gate(kind, rng.choice(live)))
            else:
                live.append(t.gate(kind, rng.choice(live), rng.choice(live)))
        outputs = [rng.choice(live) for _ in range(rng.randint(1, 3))]
        text = t.finish(outputs)
        n_keys = rng.randint(1, len(widths))
        keys = sorted(rng.sample(range(len(widths)), n_keys))
        try:
            pc = from_bristol(text, key_inputs=keys)
        except FEValidationError as exc:
            assert "constant" in str(exc)
            continue
        for _ in range(8):
            values = [rng.randrange(2 ** w) for w in widths]
            want = eval_text(text, [bits_of(v, w) for v, w in zip(values, widths)])[0]
            w_vals = {"in{}".format(i): values[i] for i in keys}
            x_vals = {"in{}".format(i): values[i] for i in range(len(widths)) if i not in keys}
            assert pc.evaluate(w_vals, x_vals) == {"out0": int_of(want)}


# ---------------------------------------------------------------------------
# malformed files

GOOD = "1 3\n2 1 1\n1 1\n2 1 0 1 2 AND\n"


@pytest.mark.parametrize("text, match", [
    ("", "header"),
    ("1 3\n2 1 1\n", "header"),
    ("1\n2 1 1\n1 1\n2 1 0 1 2 AND\n", "first line"),
    ("2 3\n2 1 1\n1 1\n2 1 0 1 2 AND\n", "gates declared"),
    ("1 3\n2 1 1\n1 1\n2 1 0 3 2 AND\n", "read before"),
    ("1 3\n2 1 1\n1 1\n2 1 0 2 2 AND\n", "read before"),
    ("2 3\n2 1 1\n1 1\n2 1 0 1 2 AND\n2 1 0 1 2 XOR\n", "written twice"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 1 AND\n", "written twice"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 5 AND\n", "out of range"),
    ("1 3\n2 1 1\n1 1\n1 1 0 1 2 AND\n", "wire numbers"),
    ("1 3\n2 1 1\n1 1\n1 1 0 2 AND\n", "another number"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 2 NAND\n", "type"),
    ("1 3\n2 1 1\n1 1\n1 1 2 2 EQ\n", "constant"),
    ("1 3\n2 1 1\n1 1\n2 1 0 -1 2 AND\n", "decimal"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 2 AND extra\n", "type"),
    ("1 4\n2 1 1\n1 1\n2 1 0 1 2 AND\n", "never written"),
    ("1 3\n2 2 1\n1 1\n2 1 0 1 2 AND\n", "more wires"),
    ("1 3\n2 1\n1 1\n2 1 0 1 2 AND\n", "values"),
    ("1 3\n2 1 0\n1 1\n2 1 0 1 2 AND\n", "at least one bit"),
    ("1 67108864\n2 1 1\n1 1\n2 1 0 1 2 AND\n", "2\\^26"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 99999999999999 AND\n", "too large"),
    ("1 3\n2 1 1\n1 1\n2 1 0 1 2 AND\né", "ASCII"),
    ("1 3\n2 1 1\n1 1\n2 1 0 ١ 2 AND\n", "ASCII"),
])
def test_malformed_files_are_refused(text, match):
    with pytest.raises(FEValidationError, match=match):
        from_bristol(text, key_inputs=[0])


@pytest.mark.parametrize("keys", [[], [2], [0, 0], [-1], [True], "0", None, [0.0]])
def test_key_inputs_are_checked(keys):
    with pytest.raises(FEValidationError):
        from_bristol(GOOD, key_inputs=keys)


def test_other_arguments_are_checked():
    with pytest.raises(FEValidationError):
        from_bristol(GOOD, key_inputs=[0], bit_order="little")
    with pytest.raises(FEValidationError):
        from_bristol(12, key_inputs=[0])
    with pytest.raises(FEValidationError):
        to_bristol("not a circuit")
    with pytest.raises(FEValidationError):
        to_bristol(LIBRARY[0], bit_order="big")
    assert from_bristol(GOOD.encode("ascii"), key_inputs=[0]).circuit == from_bristol(GOOD, key_inputs=[0]).circuit
    with pytest.raises(FEValidationError, match="ASCII"):
        from_bristol(b"\xff" + GOOD.encode(), key_inputs=[0])


# ---------------------------------------------------------------------------
# memory and time on hostile input


def test_the_parser_checks_the_header_before_reading_the_gates():
    import tracemalloc

    text = b"0\n" * (1 << 20)                                         # 2 MiB, no header
    tracemalloc.start()
    try:
        with pytest.raises(FEValidationError):
            parse_bristol(text)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * len(text)
    with pytest.raises(FEValidationError, match="max_gates"):
        parse_bristol("5000001 5000003\n2 1 1\n1 1\n" + "2 1 0 1 2 AND\n")
    with pytest.raises(FEValidationError, match="max_gates"):
        from_bristol(adder_text(8), [0], max_gates=10)
    assert from_bristol(adder_text(8), [0], max_gates=10 ** 6).circuit == from_bristol(adder_text(8), [0]).circuit
    with pytest.raises(FEValidationError, match="more gate lines"):
        parse_bristol("1 4\n2 1 1\n1 1\n2 1 0 1 2 AND\n2 1 0 1 3 XOR\n")
    with pytest.raises(FEValidationError, match="max_gates"):
        parse_bristol(GOOD, max_gates=0)


def test_key_selection_is_linear():
    import time

    niv = 40000
    text = "1 {}\n{} {}\n1 1\n\n2 1 0 1 {} XOR\n".format(niv + 1, niv, " ".join(["1"] * niv), niv)
    start = time.perf_counter()
    pc = from_bristol(text, list(range(niv // 2)))
    assert pc.circuit.m == niv // 2 and time.perf_counter() - start < 3.0


def test_a_mand_line_counts_its_outputs_against_max_gates():
    k = 3
    text = "1 9\n2 3 3\n1 3\n{} {} 0 1 2 3 4 5 6 7 8 MAND\n".format(2 * k, k)
    assert from_bristol(text, [0], max_gates=3).circuit.n_out == 3
    with pytest.raises(FEValidationError, match="MAND line counts"):
        parse_bristol(text, max_gates=2)
