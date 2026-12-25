"""The G1 decoding of the BLS12-381 extension and its kernels over encoded G1 points.

The extension decodes G1 points with a square root of its own (``decode_g1`` in ``rust/native/src/pairing.rs``),
which must accept exactly what arkworks accepts and give the same point. The Rust unit tests compare the two directly;
here a reference in Python (flags, a canonical x, the curve and ``[r] P = O`` by double-and-add) decides each input,
on the encodings of the stored records of every pairing scheme (``tests/compat/fixtures``), edits of them and random
bytes, and every element of those records decodes to its own encoding. Then ``pair_encoded``, ``miller_encoded``,
``miller_mul`` and ``miller_final`` against ``multi_pair``.
"""

import base64
import copy
import pickle
import random
import re
from pathlib import Path

import pytest

from pyfe4ai import backend as native_backend
from pyfe4ai.primitives.pairing import bls12_381 as B
from pyfe4ai.primitives.pairing import pairing_backend as PB

pytestmark = pytest.mark.skipif(not B.available(), reason="Rust extension not built")

P = 0x1A0111EA397FE69A4B1BA7B6434BACD764774B84F38512BF6730D2A0F6B0F6241EABFFFEB153FFFFB9FEFFFFFFFFAAAB
R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
H1 = 0x396C8C005555E1568C00AAAB0000AAAB          # the cofactor of G1: #E(Fq) = H1 R
FIXTURES = Path(__file__).resolve().parents[1] / "compat" / "fixtures"
LENGTHS = {B.G1: 48, B.G2: 96, B.GT: 576}
_ELEMENT = re.compile(r"(?<![A-Za-z0-9+/=])([123]):([A-Za-z0-9+/]+={0,2})(?![A-Za-z0-9+/=])")
INFINITY = (1, 1, 0)


# ---------------------------------------------------------------- E(Fq): y^2 = x^3 + 4, Jacobian coordinates

def _double(pt):
    X, Y, Z = pt
    if Z == 0 or Y == 0:
        return INFINITY
    A, B2 = X * X % P, Y * Y % P
    C = B2 * B2 % P
    D = 2 * ((X + B2) ** 2 - A - C) % P
    E = 3 * A % P
    X3 = (E * E - 2 * D) % P
    return X3, (E * (D - X3) - 8 * C) % P, 2 * Y * Z % P


def _add(pt, x, y):
    """pt + (x, y) for an affine point (x, y)."""
    X, Y, Z = pt
    if Z == 0:
        return x, y, 1
    Z2 = Z * Z % P
    H, S = (x * Z2 - X) % P, (y * Z2 * Z - Y) % P
    if H == 0:
        return _double(pt) if S == 0 else INFINITY
    H2 = H * H % P
    H3, V = H * H2 % P, X * H2 % P
    X3 = (S * S - H3 - 2 * V) % P
    return X3, (S * (V - X3) - Y * H3) % P, Z * H % P


def _mul(x, y, k):
    acc = INFINITY
    for bit in bin(k)[2:]:
        acc = _double(acc)
        if bit == "1":
            acc = _add(acc, x, y)
    return acc


def _affine(pt):
    X, Y, Z = pt
    if Z == 0:
        return None
    zi = pow(Z, P - 2, P)
    return X * zi * zi % P, Y * zi * zi * zi % P


def _sqrt(a):
    r = pow(a, (P + 1) // 4, P)
    return r if r * r % P == a % P else None


def _encode(point):
    if point is None:
        return bytes([0xC0]) + bytes(47)
    x, y = point
    raw = x.to_bytes(48, "big")
    return bytes([raw[0] | 0x80 | (0x20 if y > (P - 1) // 2 else 0)]) + raw[1:]


def _point(raw):
    """The affine point of a canonical encoding that is not the identity."""
    x = int.from_bytes(bytes([raw[0] & 0x1F]) + raw[1:], "big")
    y = _sqrt(x ** 3 + 4)
    return x, (max(y, P - y) if raw[0] & 0x20 else min(y, P - y))


def reference_point(raw: bytes):
    """What arkworks reads from *raw* without the subgroup check: ``None`` for no point (48 bytes, the flag of
    compression, not both the flags of infinity and of the larger y, x = 0 for the identity, else x < p on the
    curve), ``INFINITY`` or ``(x, y)`` with the root the flag of the larger y names."""
    if len(raw) != 48:
        return None
    compressed, infinity, largest = raw[0] & 0x80, raw[0] & 0x40, raw[0] & 0x20
    if not compressed or (infinity and largest):
        return None
    x = int.from_bytes(bytes([raw[0] & 0x1F]) + raw[1:], "big")
    if infinity:
        return INFINITY if x == 0 else None
    if x >= P:
        return None
    y = _sqrt(x ** 3 + 4)
    return None if y is None else (x, max(y, P - y) if largest else min(y, P - y))


def reference_accepts(raw: bytes) -> bool:
    """Whether 1.0 decodes *raw* as a G1 element: a point of :func:`reference_point` with [r] (x, y) = O."""
    point = reference_point(raw)
    return point is not None and (point == INFINITY or _mul(point[0], point[1], R)[2] == 0)


def _cofactor_point(rng):
    """A point of E(Fq) of order dividing the cofactor of G1, not the identity: [r] S for a curve point S."""
    while True:
        x = rng.randrange(P)
        y = _sqrt(x ** 3 + 4)
        if y is not None:
            t = _affine(_mul(x, y, R))
            if t is not None:
                return t


def _shifted(raw, t):
    """The encoding of Q + t for the point Q of *raw* (not the identity), off G1 if t is not the identity."""
    x, y = _point(raw)
    return _encode(_affine(_add((t[0], t[1], 1), x, y)))


# ---------------------------------------------------------------- the stored records

def _fixture_elements():
    """{(type, raw)} of every BLS12-381 element in the stored records, by file."""
    out = {}
    for path in sorted(FIXTURES.glob("*/*__*.json")):
        found = set()
        for tag, body in _ELEMENT.findall(path.read_text()):
            kind = int(tag)
            try:
                raw = base64.b64decode(body, validate=True)
            except ValueError:
                continue
            if len(raw) == LENGTHS[kind] and base64.b64encode(raw).decode("ascii") == body:
                found.add((kind, raw))
        if found:
            out["{}/{}".format(path.parent.name, path.name)] = sorted(found)
    return out


FIXTURE_ELEMENTS = _fixture_elements()


@pytest.fixture(scope="module")
def group():
    return B.PairingGroup("BLS12-381")


@pytest.fixture(params=[1, 2, 8])
def threads(request):
    count = native_backend.get_threads()
    native_backend.set_threads(request.param)
    yield request.param
    native_backend.set_threads(count)


def _decodes(raw) -> bool:
    try:
        element = B._kernels.deserialize(B.G1, raw)
    except ValueError:
        return False
    # an encoding that is accepted is canonical: the decoded point is the one of these bytes
    assert element.to_bytes() == raw
    return True


def test_the_reference_curve():
    # #E(Fq) = p + 1 - t with the trace t = x + 1 of BLS12-381 (x = -0xd201000000010000)
    assert P + 1 - H1 * R == -0xD201000000010000 + 1
    assert _mul(0, 2, 3)[2] == 0 and _mul(0, 2, 1)[2] != 0     # (0, 2) has order 3


def test_the_fixtures_hold_the_records_of_the_pairing_schemes():
    names = {name.split("/")[1] for name in FIXTURE_ELEMENTS}
    for scheme in ("sife__cp_ab_pairing", "sife__kp_ab_pairing", "sife__fh_ipe_pairing", "sife__part_fh_ipe_pairing",
                   "mife__fh_ipe_pairing", "mife__fh_multi_ipe_pairing", "mcfe__fh_multi_ipe_pairing",
                   "mcfe__fh_multi_ipe_pairing_decentralized", "quadratic__quad", "quadratic__sgp",
                   "quadratic__miqfe"):
        assert scheme + ".json" in names
    assert sum(kind == B.G1 for items in FIXTURE_ELEMENTS.values() for kind, _ in items) > 2000


@pytest.mark.parametrize("name", sorted(FIXTURE_ELEMENTS))
def test_every_stored_element_decodes_to_its_own_encoding(group, threads, name):
    items = FIXTURE_ELEMENTS[name]
    one_by_one = [B._kernels.deserialize(kind, raw) for kind, raw in items]
    assert [element.to_bytes() for element in one_by_one] == [raw for _, raw in items]
    texts = [group.serialize(element) for element in one_by_one]
    assert [element.to_bytes() for element in group.deserialize_many(texts)] == [raw for _, raw in items]


def _edits(raw):
    """The eight settings of the three flags, a changed last byte and a changed top bit of x."""
    out = [bytes([(raw[0] & 0x1F) | (flags << 5)]) + raw[1:] for flags in range(8)]
    out.append(raw[:-1] + bytes([raw[-1] ^ 1]))
    out.append(bytes([raw[0] ^ 0x10]) + raw[1:])
    return out


@pytest.mark.parametrize("name", sorted(n for n, items in FIXTURE_ELEMENTS.items() if any(k == B.G1 for k, _ in items)))
def test_decoding_of_stored_g1_encodings_and_their_edits_is_the_reference(name):
    g1 = [raw for kind, raw in FIXTURE_ELEMENTS[name] if kind == B.G1]
    sample = random.Random(name).sample(g1, min(6, len(g1)))
    for raw in sample:
        assert _decodes(raw) and reference_accepts(raw)
        for edited in _edits(raw):
            assert _decodes(edited) == reference_accepts(edited), edited.hex()


def test_decoding_of_random_and_special_inputs_is_the_reference(group):
    rng = random.Random(20261122)
    inputs = []
    for _ in range(12):
        raw = group.random(B.G1).to_bytes()
        inputs += [raw] + _edits(raw)
    t = _cofactor_point(rng)
    inputs += [_shifted(group.random(B.G1).to_bytes(), t) for _ in range(6)]       # on the curve, off G1
    inputs += [_encode(t)]
    for _ in range(150):
        raw = bytearray(rng.randbytes(48))
        if rng.random() < 0.7:
            raw[0] = (raw[0] | 0x80) & ~0x40        # compressed, not infinity: reaches x and the curve
        inputs.append(bytes(raw))
    for x in (P - 1, P, P + 1, 2 ** 381 - 1):
        raw = x.to_bytes(48, "big")
        inputs += [bytes([(raw[0] & 0x1F) | flags]) + raw[1:] for flags in (0x80, 0xA0)]
    for first, last in ((0xC0, 0), (0xC0, 1), (0xC1, 0), (0xDF, 0), (0xE0, 0), (0x40, 0), (0x00, 0), (0x80, 0)):
        inputs.append(bytes([first]) + bytes(46) + bytes([last]))
    accepted = 0
    for raw in inputs:
        ok = _decodes(raw)
        assert ok == reference_accepts(raw), raw.hex()
        accepted += ok
    assert accepted >= 12 * 3 + 1        # each point, its negation, the identity
    valid = group.random(B.G1).to_bytes()
    for raw in (b"", valid[:47], valid + b"\x00", bytes(47), bytes(49), valid * 2):
        assert not _decodes(raw)


def test_deserialize_many_refuses_what_deserialize_refuses(group, threads):
    rng = random.Random(7)
    valid = [group.random(B.G1) for _ in range(20)]
    texts = [group.serialize(e) for e in valid]
    off = _shifted(valid[0].to_bytes(), _cofactor_point(rng))
    for bad in (off, bytes([valid[1].to_bytes()[0] & 0x7F]) + valid[1].to_bytes()[1:], P.to_bytes(48, "big")):
        text = b"1:" + base64.b64encode(bad)
        with pytest.raises(ValueError):
            group.deserialize(text)
        with pytest.raises(ValueError):
            group.deserialize_many(texts + [text])
    assert group.deserialize_many(texts) == valid


# ---------------------------------------------------------------- pair_encoded, miller_*

def _rows(group, count, k):
    return [[group.random(B.G1) for _ in range(k)] for _ in range(count)]


def _raws(rows):
    return [[element.to_bytes() for element in row] for row in rows]


@pytest.mark.parametrize("k", [1, 5, 17])
def test_pair_encoded_is_multi_pair_prepared(group, threads, k):
    g2s, rows = [group.random(B.G2) for _ in range(k)], _rows(group, 5, k)
    prepared = PB.prepare_g2(g2s)
    expected = [PB.multi_pair(row, g2s) for row in rows]
    assert PB.pair_encoded(_raws(rows), prepared) == expected
    assert PB.pair_encoded(_raws(rows), prepared, check=False) == expected
    assert B.pair_encoded(_raws(rows), prepared) == expected
    assert PB.multi_pair_prepared(rows, prepared) == expected


def test_pair_encoded_with_masks(group, threads):
    k, m = 4, 3
    g2s, rows, masks = [group.random(B.G2) for _ in range(k + 1)], _rows(group, 6, k), _rows(group, 6, m)
    scalars = [group.random(B.ZR) for _ in range(m - 1)] + [12345]
    expected = [PB.multi_pair(row + [B.msm(mask, scalars)], g2s) for row, mask in zip(rows, masks)]
    prepared = PB.prepare_g2(g2s)
    assert PB.pair_encoded(_raws(rows), prepared, _raws(masks), scalars) == expected
    assert PB.pair_encoded(_raws(rows), prepared, _raws(masks), scalars, check=False) == expected


def test_pair_encoded_with_identities(group):
    g2s, rows = [group.random(B.G2) for _ in range(3)], _rows(group, 3, 3)
    rows[0][1] = group.init(B.G1)
    rows[1] = [group.init(B.G1)] * 3
    raws = _raws(rows)
    assert raws[1][0] == bytes([0xC0]) + bytes(47)
    assert PB.pair_encoded(raws, PB.prepare_g2(g2s)) == [PB.multi_pair(row, g2s) for row in rows]
    assert PB.pair_encoded(raws, PB.prepare_g2(g2s))[1] == group.init(B.GT)


def test_pair_encoded_without_the_subgroup_check_ignores_the_cofactor_part(group, threads):
    # e(Q + T, .) = e(Q, .) for T of order dividing the cofactor of G1: check=False gives the products of the points
    # without their parts T; check=True refuses them, with the row and the position (a mask counts after the row)
    rng = random.Random(3)
    k, m = 3, 2
    g2s, rows, masks = [group.random(B.G2) for _ in range(k + 1)], _rows(group, 4, k), _rows(group, 4, m)
    scalars = [group.random(B.ZR) for _ in range(m)]
    prepared = PB.prepare_g2(g2s)
    expected = PB.pair_encoded(_raws(rows), prepared, _raws(masks), scalars)
    t = _cofactor_point(rng)
    bad_rows = [[_shifted(raw, t) for raw in row] for row in _raws(rows)]
    bad_masks = [[_shifted(raw, t) for raw in row] for row in _raws(masks)]
    assert not reference_accepts(bad_rows[0][0])
    assert PB.pair_encoded(bad_rows, prepared, bad_masks, scalars, check=False) == expected
    with pytest.raises(ValueError) as info:
        PB.pair_encoded(bad_rows, prepared, _raws(masks), scalars)
    assert info.value.args[1:] == (0, 0)
    with pytest.raises(ValueError) as info:
        PB.pair_encoded(_raws(rows), prepared, [_raws(masks)[0]] + bad_masks[1:], scalars)
    assert info.value.args[1:] == (1, k)
    assert "row 1, position {}".format(k) in info.value.args[0]
    # without masks, through the Miller-loop shares too
    no_mask = PB.prepare_g2(g2s[:k])
    plain = PB.pair_encoded(_raws(rows), no_mask)
    assert PB.pair_encoded(bad_rows, no_mask, check=False) == plain
    assert PB.miller_final(PB.miller_encoded(bad_rows, no_mask, 0, check=False)) == plain
    with pytest.raises(ValueError):
        PB.miller_encoded(bad_rows, no_mask, 0)


def test_pair_encoded_unchecked_masks_on_the_pippenger_path(group):
    # 520 masks: curve_msm takes arkworks' Pippenger path (512 nonzero terms or more) with points off G1, half of them
    # with a part of large order dividing the cofactor, half of order 3 ((0, 2) is a point of order 3)
    rng = random.Random(512)
    k, m = 2, 520
    g2s = [group.random(B.G2) for _ in range(k + 1)]
    prepared = PB.prepare_g2(g2s)
    rows = _raws(_rows(group, 2, k))
    masks = _raws(_rows(group, 2, m))
    scalars = [group.random(B.ZR) for _ in range(m)]
    expected = PB.pair_encoded(rows, prepared, masks, scalars)
    ts = [_cofactor_point(rng), (0, 2)]
    bad_masks = [[_shifted(raw, ts[i % 2]) for i, raw in enumerate(row)] for row in masks]
    with pytest.raises(ValueError):
        PB.pair_encoded(rows, prepared, bad_masks, scalars)
    assert PB.pair_encoded(rows, prepared, bad_masks, scalars, check=False) == expected
    # masks of order 3 only: their product has order dividing 3, and the pairing removes it
    pure = [[_encode((0, 2))] * m for _ in rows]
    assert PB.pair_encoded(rows, prepared, pure, scalars, check=False) == PB.pair_encoded(rows, PB.prepare_g2(g2s[:k]))


def test_unchecked_kernels_refuse_what_is_no_curve_point(group):
    # check=False leaves out the subgroup check only: the flags, the canonical x and the curve are checked as before
    rng = random.Random(11)
    g2 = group.random(B.G2)
    one, two = PB.prepare_g2([g2]), PB.prepare_g2([g2, g2])
    inputs = []
    for _ in range(8):
        raw = group.random(B.G1).to_bytes()
        inputs += [raw] + _edits(raw)
    inputs += [_shifted(group.random(B.G1).to_bytes(), _cofactor_point(rng)), _encode((0, 2)), _encode((0, P - 2))]
    for _ in range(120):
        raw = bytearray(rng.randbytes(48))
        raw[0] = (raw[0] | 0x80) & ~0x40
        inputs.append(bytes(raw))
    for x in (P - 1, P, P + 1, 2 ** 381 - 1):
        inputs.append(bytes([x.to_bytes(48, "big")[0] & 0x1F | 0x80]) + x.to_bytes(48, "big")[1:])
    for first, last in ((0xC0, 0), (0xC0, 1), (0xC1, 0), (0xE0, 0), (0x40, 0)):
        inputs.append(bytes([first]) + bytes(46) + bytes([last]))
    on_curve = off_g1 = 0
    for raw in inputs:
        point = reference_point(raw)
        for call in (lambda: PB.miller_final(PB.miller_encoded([[raw]], one, 0, check=False)),
                     lambda: PB.pair_encoded([[raw]], one, check=False),
                     lambda: PB.pair_encoded([[]], one, [[raw]], [3], check=False)):
            if point is None:
                with pytest.raises(ValueError):
                    call()
            else:
                call()
        if point is not None:
            on_curve += 1
            off_g1 += not reference_accepts(raw)
            # the product is the one of its part in G1, [h1 (h1^-1 mod r)] Q
            part = None if point == INFINITY else _affine(_mul(point[0], point[1], H1 * pow(H1, -1, R)))
            other = group.random(B.G1).to_bytes()
            assert PB.pair_encoded([[raw, other]], two, check=False) == PB.pair_encoded([[_encode(part), other]], two)
    assert on_curve > 40 and off_g1 > 10


def test_pair_encoded_reports_the_first_bad_row(group, threads):
    g2s, rows = [group.random(B.G2) for _ in range(2)], _raws(_rows(group, 40, 2))
    rows[31][1] = rows[31][1][:-1] + bytes([rows[31][1][-1] ^ 1])
    rows[7][0] = bytes([rows[7][0][0] & 0x7F]) + rows[7][0][1:]         # not compressed
    rows[20][1] = rows[20][1][:47]
    with pytest.raises(ValueError) as info:
        PB.pair_encoded(rows, PB.prepare_g2(g2s))
    message, row, at = info.value.args
    assert (row, at) == (7, 0)
    assert message == "pair_encoded: row 7, position 0: invalid BLS12-381 encoding of a G1 element"


def test_pair_encoded_checks_its_shapes(group):
    g1, g2 = group.random(B.G1).to_bytes(), group.random(B.G2)
    prepared = PB.prepare_g2([g2, g2])
    with pytest.raises(ValueError, match="row 1 has 3 points, expected 2"):
        PB.pair_encoded([[g1, g1], [g1, g1, g1]], prepared)
    with pytest.raises(ValueError, match="row 0 has 3 points, expected 2"):
        PB.pair_encoded([[g1, g1]], prepared, [[g1]], [1])
    with pytest.raises(ValueError, match="masks and mask_scalars together"):
        PB.pair_encoded([[g1]], prepared, [[g1]])
    with pytest.raises(ValueError, match="masks and mask_scalars together"):
        PB.pair_encoded([[g1]], prepared, None, [1])
    with pytest.raises(ValueError, match="one row of masks per row"):
        PB.pair_encoded([[g1], [g1]], prepared, [[g1]], [1])
    with pytest.raises(ValueError, match="one mask per mask scalar"):
        PB.pair_encoded([[g1]], prepared, [[g1, g1]], [1])
    assert PB.pair_encoded([], prepared) == []
    with pytest.raises(TypeError):
        B._kernels._ext.bls_pair_encoded([[g1, g1]], [g2, g2])


def test_miller_shares_multiply_into_the_product(group, threads):
    k = 7
    g2s, rows = [group.random(B.G2) for _ in range(k)], _rows(group, 9, k)
    prepared = PB.prepare_g2(g2s)
    raws = _raws(rows)
    expected = PB.multi_pair_prepared(rows, prepared)
    shares = [PB.miller_encoded([row[a:b] for row in raws], prepared, a) for a, b in ((0, 3), (3, 4), (4, 7))]
    assert [len(share) for share in shares] == [9, 9, 9]
    assert PB.miller_final(PB.miller_mul(PB.miller_mul(shares[0], shares[1]), shares[2])) == expected
    assert PB.miller_final(PB.miller_encoded(raws, prepared, 0)) == expected
    assert B.miller_final(B.miller_encoded(raws, prepared, 0, check=False)) == expected
    # a share of no points is the neutral element
    empty = PB.miller_encoded([[] for _ in raws], prepared, k)
    assert PB.miller_final(PB.miller_mul(PB.miller_encoded(raws, prepared, 0), empty)) == expected
    assert PB.miller_final(PB.miller_encoded([], prepared, 0)) == []


def test_miller_shares_check_their_shapes(group):
    g1, g2 = group.random(B.G1).to_bytes(), group.random(B.G2)
    prepared = PB.prepare_g2([g2] * 3)
    with pytest.raises(ValueError, match="row 0 has 2 points from position 2, there are 3 prepared points"):
        PB.miller_encoded([[g1, g1]], prepared, 2)
    with pytest.raises(ValueError, match="from position 4"):
        PB.miller_encoded([[]], prepared, 4)
    with pytest.raises(OverflowError):
        PB.miller_encoded([[g1]], prepared, -1)
    with pytest.raises(ValueError, match="miller_mul: 1 rows and 2 rows"):
        PB.miller_mul(PB.miller_encoded([[g1]], prepared, 0), PB.miller_encoded([[g1], [g1]], prepared, 0))
    with pytest.raises(ValueError) as info:
        PB.miller_encoded([[g1], [g1[:-1] + bytes([g1[-1] ^ 1])]], prepared, 1)
    assert info.value.args[1:] == (1, 0)
    assert info.value.args[0].startswith("miller_encoded: row 1, position 0")


def test_miller_shares_are_opaque_and_not_copied(group):
    share = PB.miller_encoded([[group.random(B.G1).to_bytes()]], PB.prepare_g2([group.random(B.G2)]), 0)
    assert type(share).__repr__ is object.__repr__
    assert type(share).__str__ is object.__str__
    for clone in (copy.copy, copy.deepcopy):
        with pytest.raises(TypeError):
            clone(share)
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        with pytest.raises(TypeError):
            pickle.dumps(share, protocol)


def test_g1_encodings(group):
    elements = [group.random(B.G1) for _ in range(3)]
    texts = [group.serialize(e) for e in elements]
    assert PB.g1_encodings(texts) == [e.to_bytes() for e in elements]
    assert PB.g1_encodings([t.decode("ascii") for t in texts]) == [e.to_bytes() for e in elements]
    for bad, message in ((group.serialize(group.random(B.G2)), "not a serialised BLS12-381 G1 element"),
                         (b"1:" + base64.b64encode(bytes(47)), "not a serialised BLS12-381 G1 element"),
                         (b"9:AAAA", "invalid serialised BLS12-381 element"),
                         (texts[0][:-1] + b"*", "invalid serialised BLS12-381 element"),     # not base64
                         (b"1:" + base64.b64encode(bytes(47))[:-2] + b"B=",                  # dropped bits not 0
                          "invalid serialised BLS12-381 element"),
                         (None, "invalid serialised BLS12-381 element")):
        with pytest.raises(ValueError) as info:
            PB.g1_encodings(texts[:2] + [bad])
        assert info.value.args == (message, 2)


def test_encoded_pairing_is_bls12_381_only(group):
    assert PB.encoded_pairing(group)
    assert not PB.encoded_pairing(object())


@pytest.mark.skipif(not PB.pairing_available("MNT224"), reason="no charm-crypto")
def test_encoded_pairing_is_not_on_charm():
    assert not PB.encoded_pairing(PB.PairingGroup("MNT224"))
