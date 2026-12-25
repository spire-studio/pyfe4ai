"""Import and export of circuits in Bristol Fashion, the text format of MPC circuits (Archer, Bogdanov, Lindell,
Smart and others, "Bristol Fashion" circuits; the successor of the older "Bristol format").

**The format** as this module reads and writes it::

    <number of gates> <number of wires>
    <niv> <bits of input value 1> ... <bits of input value niv>
    <nov> <bits of output value 1> ... <bits of output value nov>

    <gate> ...                       one gate per line, in topological order

A gate line is ``<number of inputs> <number of outputs> <input wires> <output wires> <type>``:

========  ======================================  ==================================================
type      line                                    meaning
========  ======================================  ==================================================
``XOR``   ``2 1 a b c XOR``                       ``c = a XOR b``
``AND``   ``2 1 a b c AND``                       ``c = a AND b``
``INV``   ``1 1 a c INV``                         ``c = NOT a``
``EQ``    ``1 1 v c EQ``                          ``c = v``, the constant ``v`` (0 or 1, not a wire)
``EQW``   ``1 1 a c EQW``                         ``c = a`` (a copy)
``MAND``  ``2k k a1..ak b1..bk c1..ck MAND``      ``c_i = a_i AND b_i`` for ``i = 1 .. k``
========  ======================================  ==================================================

The input wires are ``0 .. sum(bits of the inputs) - 1``, input value 1 first; the output wires are the last
``sum(bits of the outputs)`` wires, output value 1 first. Every wire is written once (by an input or a gate) and
read only after it is written.

**Key and data wires.** A circuit ``C(w, x)`` of :mod:`pyfe4ai.circuits` has key wires (``w``, fixed by a
functional key) and data wires (``x``, the encryptor's). Bristol Fashion does not say which inputs are which:
the caller marks them (:func:`from_bristol`, ``key_inputs``: the input values that are key wires; the others are
data wires). Key wires come first in the circuit, then data wires, each in the order of the Bristol inputs.

**Bit order.** The layouts of :mod:`pyfe4ai.circuits` read a value's bits least significant first. ``bit_order``
says how the wires of a Bristol value hold its bits: ``"lsb_first"`` (the first wire of the value is its least
significant bit) or ``"msb_first"`` (the first wire is the most significant bit). The format itself does not
fix it: check the convention of the file's source. It only changes how the integers of the layouts map to wires; the gates
are the same.

**What the import does to the gates.** The circuit is rebuilt through :class:`~pyfe4ai.circuits.builder.Builder`,
which folds constants (``EQ``) and copies (``EQW``) away and merges structurally equal gates; gates no output
depends on are dropped. The result computes the same function on every input; its gate list may be shorter.
``CIRC v1`` has no constant wires, so an output that is constant after folding is refused.

**Untrusted files.** The parser is strict and bounded: it reads one line at a time, checks the header first and
reads at most ``max_gates`` gates (a ``MAND`` line counting its outputs; :data:`DEFAULT_MAX_GATES`; memory about
200 bytes per gate, the builder's included, and about four times the length of the longest line); the header counts must match the gate lines, wire numbers
must be below the declared number of wires and below 2^26
(:data:`~pyfe4ai.circuits.circuit.MAX_CIRCUIT_WIRES`), a wire is written once and read after it is written, the
arity of a gate matches its type, and the text is ASCII of at most :data:`MAX_TEXT_BYTES` bytes
(:class:`~pyfe4ai.core.exceptions.FEValidationError` otherwise, naming the line). Alternatives not taken: reading
the old Bristol format (no input/output value lines; its files often use a different bit order), and an implicit
convention for key wires (such as "the first input is the key"), which would turn a caller's mistake into a key
that fixes the data.
"""

from __future__ import annotations

from typing import Sequence

from pyfe4ai.circuits.builder import Builder
from pyfe4ai.circuits.circuit import AND, INV, MAX_CIRCUIT_WIRES, XOR, Circuit
from pyfe4ai.circuits.layout import DataLayout, Field, KeyLayout, OutputLayout
from pyfe4ai.circuits.library import ParamCircuit
from pyfe4ai.core.exceptions import FEValidationError

#: The longest text :func:`from_bristol` reads (bytes): 1 GiB.
MAX_TEXT_BYTES = 1 << 30
#: The default cap on the gate lines (``max_gates``): 2^22, about 4 million gates (the largest library circuits
#: of the ML adapter have a few hundred thousand), about 1 GB of memory at most.
DEFAULT_MAX_GATES = 1 << 22
#: The gate types of Bristol Fashion.
GATE_TYPES = ("XOR", "AND", "INV", "EQ", "EQW", "MAND")
#: The two bit orders of a value's wires.
BIT_ORDERS = ("lsb_first", "msb_first")


def _int(token: str, what: str, line: int) -> int:
    if not token.isdigit() or not token.isascii():
        raise FEValidationError("Bristol line {}: {} must be a non-negative decimal integer".format(line, what))
    if len(token) > 12:
        raise FEValidationError("Bristol line {}: {} is too large".format(line, what))
    return int(token)


def _lines(text):
    """The non-empty lines of *text* as ``(line number, tokens)``, one at a time (nothing is split or kept ahead of
    the reader: the header is checked before the gate lines are read)."""
    if isinstance(text, (bytes, bytearray, memoryview)):
        data = bytes(text)
        if len(data) > MAX_TEXT_BYTES:
            raise FEValidationError("a Bristol circuit has at most {} bytes".format(MAX_TEXT_BYTES))
        try:
            text = data.decode("ascii")
        except UnicodeDecodeError:
            raise FEValidationError("a Bristol circuit is ASCII text") from None
    elif not isinstance(text, str):
        raise FEValidationError("a Bristol circuit is a str or bytes")
    elif len(text) > MAX_TEXT_BYTES or not text.isascii():
        raise FEValidationError("a Bristol circuit is ASCII text of at most {} bytes".format(MAX_TEXT_BYTES))
    return _tokens(text)


def _tokens(text: str):
    number, start, end = 0, 0, len(text)
    while start < end:
        stop = text.find("\n", start)
        if stop < 0:
            stop = end
        number += 1
        tokens = text[start:stop].split()
        start = stop + 1
        if tokens:
            yield number, tokens


class BristolCircuit:
    """A parsed Bristol Fashion circuit: its counts, value widths and gate lines (checked by :func:`parse_bristol`).

    Attributes:
        n_wires: The declared number of wires.
        inputs: The bits of each input value.
        outputs: The bits of each output value.
        gates: ``(type, inputs, outputs)`` per gate line; for ``EQ`` the one input is the constant.
    """

    __slots__ = ("n_wires", "inputs", "outputs", "gates")

    def __init__(self, n_wires: int, inputs: tuple, outputs: tuple, gates: tuple) -> None:
        self.n_wires, self.inputs, self.outputs, self.gates = n_wires, inputs, outputs, gates

    def __repr__(self) -> str:
        return "BristolCircuit({} gates, {} wires, inputs {}, outputs {})".format(
            len(self.gates), self.n_wires, list(self.inputs), list(self.outputs))

    def input_wires(self) -> list:
        """The wires of each input value, in order."""
        out, start = [], 0
        for bits in self.inputs:
            out.append(list(range(start, start + bits)))
            start += bits
        return out

    def output_wires(self) -> list:
        """The wires of each output value: the last ``sum(outputs)`` wires, in order."""
        out, start = [], self.n_wires - sum(self.outputs)
        for bits in self.outputs:
            out.append(list(range(start, start + bits)))
            start += bits
        return out

    def evaluate(self, inputs: Sequence[Sequence[int]]) -> list:
        """The output bits (one list per output value, in wire order) for the input bits *inputs* (one list per
        input value, in wire order): a direct evaluation of the gate lines, the reference of the import."""
        if len(inputs) != len(self.inputs) or any(len(v) != b for v, b in zip(inputs, self.inputs)):
            raise FEValidationError("the inputs must be {} values of {} bits".format(len(self.inputs),
                                                                                    list(self.inputs)))
        value = {}
        for wires, bits in zip(self.input_wires(), inputs):
            for wire, bit in zip(wires, bits):
                value[wire] = int(bit) & 1
        for kind, ins, outs in self.gates:
            if kind == "XOR":
                value[outs[0]] = value[ins[0]] ^ value[ins[1]]
            elif kind == "AND":
                value[outs[0]] = value[ins[0]] & value[ins[1]]
            elif kind == "INV":
                value[outs[0]] = 1 - value[ins[0]]
            elif kind == "EQ":
                value[outs[0]] = ins[0]
            elif kind == "EQW":
                value[outs[0]] = value[ins[0]]
            else:  # MAND
                k = len(outs)
                for i in range(k):
                    value[outs[i]] = value[ins[i]] & value[ins[k + i]]
        return [[value[w] for w in wires] for wires in self.output_wires()]


def parse_bristol(text, *, max_gates: int = DEFAULT_MAX_GATES) -> BristolCircuit:
    """Parse and check a Bristol Fashion circuit (see the module documentation for the rules).

    Args:
        max_gates: The most gates read, a MAND line counting its outputs (the header's count is checked before
            any gate line is read); raise it for a larger circuit you trust (the memory is about 200 bytes per
            gate, the builder's included).

    Raises:
        FEValidationError: For anything that breaks them; the message names the line.
    """
    if isinstance(max_gates, bool) or not isinstance(max_gates, int) or max_gates < 1:
        raise FEValidationError("max_gates must be a positive int")
    lines = _lines(text)
    header = []
    for item in lines:
        header.append(item)
        if len(header) == 3:
            break
    if len(header) < 3:
        raise FEValidationError("a Bristol circuit has a header of three lines")
    (n1, head), (n2, ins), (n3, outs) = header
    if len(head) != 2:
        raise FEValidationError("Bristol line {}: the first line is <number of gates> <number of wires>".format(n1))
    n_gates, n_wires = _int(head[0], "the number of gates", n1), _int(head[1], "the number of wires", n1)
    if n_gates > max_gates:
        raise FEValidationError("Bristol line {}: {} gates declared, more than max_gates = {}".format(
            n1, n_gates, max_gates))
    if n_wires >= MAX_CIRCUIT_WIRES:
        raise FEValidationError("Bristol line {}: at most 2^26 - 1 wires".format(n1))

    def values(number, tokens, what):
        count = _int(tokens[0], "the number of {} values".format(what), number)
        if count < 1 or len(tokens) != count + 1:
            raise FEValidationError("Bristol line {}: <count> then the bits of each of the {} values".format(
                number, what))
        widths = tuple(_int(t, "a width", number) for t in tokens[1:])
        if any(w < 1 for w in widths):
            raise FEValidationError("Bristol line {}: every {} value has at least one bit".format(number, what))
        return widths

    inputs, outputs = values(n2, ins, "input"), values(n3, outs, "output")
    n_in, n_out = sum(inputs), sum(outputs)
    if n_in + n_out > n_wires:
        raise FEValidationError("Bristol line {}: the inputs and outputs take more wires than declared".format(n1))
    written = bytearray(n_wires)
    for w in range(n_in):
        written[w] = 1
    gates = []
    ands = 0                                                             # gates counted against max_gates
    for number, tokens in lines:
        if len(gates) == n_gates:
            raise FEValidationError("Bristol line {}: {} gates declared, more gate lines".format(n1, n_gates))
        kind = tokens[-1]
        if kind not in GATE_TYPES or len(tokens) < 4:
            raise FEValidationError("Bristol line {}: a gate is <inputs> <outputs> <wires> <type>, the type one of "
                                    "{}".format(number, ", ".join(GATE_TYPES)))
        k_in, k_out = _int(tokens[0], "the number of gate inputs", number), _int(tokens[1], "the number of gate "
                                                                                 "outputs", number)
        if len(tokens) != 3 + k_in + k_out:
            raise FEValidationError("Bristol line {}: {} inputs and {} outputs need {} wire numbers".format(
                number, k_in, k_out, k_in + k_out))
        if kind in ("XOR", "AND"):
            ok = (k_in, k_out) == (2, 1)
        elif kind in ("INV", "EQ", "EQW"):
            ok = (k_in, k_out) == (1, 1)
        else:
            ok = k_out >= 1 and k_in == 2 * k_out
        if not ok:
            raise FEValidationError("Bristol line {}: a {} gate has another number of inputs and outputs".format(
                number, kind))
        ands += k_out                                                    # a MAND line is k_out gates
        if ands > max_gates:
            raise FEValidationError("Bristol line {}: more than max_gates = {} gates (a MAND line counts its "
                                    "outputs)".format(number, max_gates))
        wires_in = [_int(t, "a wire number", number) for t in tokens[2:2 + k_in]]
        wires_out = [_int(t, "a wire number", number) for t in tokens[2 + k_in:2 + k_in + k_out]]
        if kind == "EQ":
            if wires_in[0] not in (0, 1):
                raise FEValidationError("Bristol line {}: the input of EQ is the constant 0 or 1".format(number))
        else:
            for w in wires_in:
                if w >= n_wires or not written[w]:
                    raise FEValidationError("Bristol line {}: wire {} is read before it is written (or out of "
                                            "range)".format(number, w))
        for w in wires_out:
            if w >= n_wires:
                raise FEValidationError("Bristol line {}: wire {} is out of range".format(number, w))
            if written[w]:
                raise FEValidationError("Bristol line {}: wire {} is written twice".format(number, w))
            written[w] = 1
        gates.append((kind, tuple(wires_in), tuple(wires_out)))
    if len(gates) != n_gates:
        raise FEValidationError("Bristol line {}: {} gates declared, {} gate lines".format(n1, n_gates, len(gates)))
    for w in range(n_wires - n_out, n_wires):
        if not written[w]:
            raise FEValidationError("Bristol circuit: output wire {} is never written".format(w))
    return BristolCircuit(n_wires, inputs, outputs, tuple(gates))


def from_bristol(text, key_inputs: Sequence[int], *, bit_order: str = "lsb_first", name: str = "bristol",
                 max_gates: int = DEFAULT_MAX_GATES) -> ParamCircuit:
    """A circuit ``C(w, x)`` of a Bristol Fashion circuit, the input values *key_inputs* (0-based) as key wires and
    the other input values as data wires.

    The layouts: one unsigned key field ``in<i>`` per key input value ``i``, one unsigned data field ``in<i>`` per
    data input value, one unsigned output field ``out<j>`` per output value, each as wide as its value and read
    in *bit_order* (see the module documentation). The params of the :class:`~pyfe4ai.circuits.library.ParamCircuit`
    record the values' widths, the key inputs and the bit order.

    Raises:
        FEValidationError: For a circuit that breaks the format's rules, *key_inputs* that are not distinct
            indices of input values or are empty (``C`` needs a key bit), an unknown bit order, or an output that
            is constant after folding.
    """
    if bit_order not in BIT_ORDERS:
        raise FEValidationError("bit_order must be one of {}".format(", ".join(BIT_ORDERS)))
    parsed = parse_bristol(text, max_gates=max_gates)
    if isinstance(key_inputs, (str, bytes)) or not isinstance(key_inputs, Sequence):
        raise FEValidationError("key_inputs is a sequence of input value indices")
    keys = list(key_inputs)
    if not keys or len(set(keys)) != len(keys) or any(
            isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(parsed.inputs) for i in keys):
        raise FEValidationError("key_inputs must be distinct indices of the {} input values, at least one".format(
            len(parsed.inputs)))
    key_set = set(keys)
    data = [i for i in range(len(parsed.inputs)) if i not in key_set]
    keys = sorted(keys)

    def ordered(wires):
        return list(wires) if bit_order == "lsb_first" else list(reversed(wires))

    value_wires = parsed.input_wires()
    m = sum(parsed.inputs[i] for i in keys)
    n = sum(parsed.inputs[i] for i in data)
    b = Builder(m, n)
    handle = {}
    pos = 0
    for i in keys:
        for wire in ordered(value_wires[i]):
            handle[wire] = b.key(pos)
            pos += 1
    pos = 0
    for i in data:
        for wire in ordered(value_wires[i]):
            handle[wire] = b.data(pos)
            pos += 1
    for kind, ins, outs in parsed.gates:
        if kind == "XOR":
            handle[outs[0]] = b.xor(handle[ins[0]], handle[ins[1]])
        elif kind == "AND":
            handle[outs[0]] = b.and_(handle[ins[0]], handle[ins[1]])
        elif kind == "INV":
            handle[outs[0]] = b.inv(handle[ins[0]])
        elif kind == "EQ":
            handle[outs[0]] = b.const(ins[0])
        elif kind == "EQW":
            handle[outs[0]] = handle[ins[0]]
        else:
            k = len(outs)
            for j in range(k):
                handle[outs[j]] = b.and_(handle[ins[j]], handle[ins[k + j]])
    for j, wires in enumerate(parsed.output_wires()):
        for wire in ordered(wires):
            h = handle[wire]
            if b.is_const(h):
                raise FEValidationError("output value {} has a bit that is constant after folding (wire {}): "
                                        "CIRC v1 has no constant wires".format(j, wire))
            b.output(h)
    circuit = b.build()
    key_layout = KeyLayout([Field("in{}".format(i), 1, parsed.inputs[i], False) for i in keys])
    data_layout = DataLayout([Field("in{}".format(i), 1, parsed.inputs[i], False) for i in data])
    output_layout = OutputLayout([Field("out{}".format(j), 1, bits, False) for j, bits in enumerate(parsed.outputs)])
    params = {"inputs": list(parsed.inputs), "outputs": list(parsed.outputs), "key_inputs": keys,
              "bit_order": bit_order}
    return ParamCircuit(name, params, circuit, key_layout, data_layout, output_layout)


def to_bristol(circuit, *, bit_order: str = "lsb_first") -> str:
    """The Bristol Fashion text of a circuit (a :class:`~pyfe4ai.circuits.circuit.Circuit`, or the circuit of a
    :class:`~pyfe4ai.circuits.library.ParamCircuit`): input value 1 is the ``m`` key bits, input value 2 the ``n``
    data bits (absent if ``n = 0``), one output value of the ``n_out`` output bits. The gates keep their order
    and wire numbers; the outputs, which a Bristol circuit has on its last wires, are ``EQW`` copies at the end.
    With ``bit_order = "msb_first"`` each value's wires hold its bits most significant first.

    Raises:
        FEValidationError: For something that is not a circuit, or an unknown bit order.
    """
    if isinstance(circuit, ParamCircuit):
        circuit = circuit.circuit
    if not isinstance(circuit, Circuit):
        raise FEValidationError("to_bristol takes a Circuit or a ParamCircuit")
    if bit_order not in BIT_ORDERS:
        raise FEValidationError("bit_order must be one of {}".format(", ".join(BIT_ORDERS)))
    m, n, gates, outputs = circuit.m, circuit.n, circuit.gates, circuit.outputs
    base = m + n
    # our wire -> its Bristol wire: the inputs are renumbered within their values for msb_first
    if bit_order == "lsb_first":
        rename = list(range(base))
    else:
        rename = [m - 1 - i for i in range(m)] + [m + n - 1 - j for j in range(n)]
    rename += [base + i for i in range(len(gates))]
    first_out = base + len(gates)
    order = list(range(len(outputs))) if bit_order == "lsb_first" else list(reversed(range(len(outputs))))
    lines = ["{} {}".format(len(gates) + len(outputs), first_out + len(outputs)),
             "2 {} {}".format(m, n) if n else "1 {}".format(m), "1 {}".format(len(outputs)), ""]
    names = {XOR: "XOR", AND: "AND"}
    for i, (op, a, b) in enumerate(gates):
        out = rename[base + i]
        if op == INV:
            lines.append("1 1 {} {} INV".format(rename[a], out))
        else:
            lines.append("2 1 {} {} {} {}".format(rename[a], rename[b], out, names[op]))
    for k, j in enumerate(order):
        lines.append("1 1 {} {} EQW".format(rename[outputs[j]], first_out + k))
    return "\n".join(lines) + "\n"


__all__ = ["BIT_ORDERS", "BristolCircuit", "DEFAULT_MAX_GATES", "GATE_TYPES", "MAX_TEXT_BYTES", "from_bristol",
           "parse_bristol", "to_bristol"]
