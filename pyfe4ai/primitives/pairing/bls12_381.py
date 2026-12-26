"""The pairing group BLS12-381 on the Rust backend, with charm's interface.

:class:`PairingGroup` and :func:`pair` behave as charm-crypto's for the
operations the pairing-based schemes use, so the schemes run unchanged on
BLS12-381 (arkworks, in ``pyfe4ai._rust_native``, through the backend's
:meth:`~pyfe4ai.backend.interface.Backend.bls12_381` kernels): ``random(ZR | G1 | G2 |
GT)``, ``init(type, value)``, ``order()``, ``serialize`` / ``deserialize``
(``b"<type>:<base64 of the compressed encoding>"``; deserialisation accepts
only the canonical string -- a type tag ``0`` to ``3``, canonical base64 of
exactly the element's encoding -- and checks the encoding and subgroup
membership), ``hash(msg, G1 | G2)`` (RFC 9380 hash_to_curve, suites
``BLS12381G1_XMD:SHA-256_SSWU_RO_`` and ``BLS12381G2_XMD:SHA-256_SSWU_RO_``,
with the domain separation tags of :data:`HASH_DST` unless a ``dst`` is
given), ``ismember``, ``groupType``; elements
written multiplicatively (``*``, ``/``, ``**``), ZR elements with ``+ - * /
**`` and ``int()``. Products of pairings (:func:`multi_pair`) take one final
exponentiation, and :func:`multi_pair_prepared` takes one such product per row
over the lines :func:`prepare_g2` stores for fixed G2 points;
:func:`gt_dlog` is a bounded discrete logarithm in GT
(bounds up to :data:`MAX_DLOG_BOUND`) with a baby-step table cached per base
and bound (a few tables at most, least recently used evicted), or built for
one call for a base used once. Products of powers
(:func:`msm`) are one multi-scalar multiplication and powers of one base
(:func:`pow_many`) share one table. :meth:`PairingGroup.deserialize_many`,
:meth:`PairingGroup.serialize_many` and :func:`msm_many` handle a list in
one call, on :func:`pyfe4ai.backend.get_threads` threads.

BLS12-381 gives about 120-126 bits of security after the exTNFS attacks on
its 381-bit field (Barbulescu and Duquesne, J. Cryptol. 2019), below the
128-bit target of the ``standard`` profile, which therefore emits a
:class:`~pyfe4ai.core.exceptions.FESecurityWarning`. Not constant-time.
"""

from __future__ import annotations

import base64

ZR, G1, G2, GT = 0, 1, 2, 3
NAME = "BLS12-381"
#: Largest bound of :func:`gt_dlog` (``ValueError`` above).
MAX_DLOG_BOUND = 2 ** 48
_TAGS = {b"0": ZR, b"1": G1, b"2": G2, b"3": GT}
#: RFC 9380 domain separation tags of :meth:`PairingGroup.hash`.
HASH_DST = {
    G1: b"PYFE4AI-V01-CS01-with-BLS12381G1_XMD:SHA-256_SSWU_RO_",
    G2: b"PYFE4AI-V01-CS01-with-BLS12381G2_XMD:SHA-256_SSWU_RO_",
}

def _load():
    """The backend's BLS12-381 kernels (the extension's: there is no Python
    implementation, so both backends return them), or ``None`` if not built."""
    from pyfe4ai import backend

    return backend.ops().bls12_381()


_kernels = _load()


def available() -> bool:
    return _kernels is not None


def _require():
    if _kernels is None:
        raise ImportError(
            "BLS12-381 needs the Rust extension pyfe4ai._rust_native, which is in the binary wheels for Linux and "
            "macOS; elsewhere, install pyfe4ai from source with a Rust toolchain (cargo) on the PATH"
        )
    return _kernels


class PairingGroup:
    """BLS12-381 with the methods of charm's ``PairingGroup`` that the schemes use."""

    def __init__(self, name: str = NAME, *args, **kwargs) -> None:
        if name.upper().replace("_", "-") != NAME:
            raise ValueError("this backend implements {} only, got {!r}".format(NAME, name))
        self._k = _require()
        self.param = NAME

    def groupType(self) -> str:
        return NAME

    def order(self) -> int:
        return self._k.order()

    def random(self, kind=ZR, count: int = 1, seed=None):
        if seed is not None:
            raise ValueError("seeded random elements are not supported")
        if count != 1:
            return [self._k.random(kind) for _ in range(count)]
        return self._k.random(kind)

    def init(self, kind, value=None):
        """ZR(value), or the identity of G1 / G2 / GT (charm's ``init(GT, 1)``)."""
        if kind == ZR:
            return self._k.init(ZR, 0 if value is None else value)
        if value not in (None, 0, 1):
            raise ValueError("group elements are initialised to the identity only")
        return self._k.init(kind)

    def generator(self, kind):
        """The fixed generator of G1 or G2, or e(g1, g2) for GT."""
        return self._k.generator(kind)

    def serialize(self, element, compression: bool = True) -> bytes:
        return "{}:".format(element.type).encode("ascii") + base64.b64encode(element.to_bytes())

    def deserialize(self, data, compression: bool = True):
        try:
            return self._k.deserialize(*_split(data))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("invalid serialised BLS12-381 element") from exc

    def deserialize_many(self, items) -> list:
        """``[deserialize(x) for x in items]`` in one call; equal encodings are decoded once."""
        try:
            return self._k.deserialize_many([_split(data) for data in items])
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("invalid serialised BLS12-381 element") from exc

    def serialize_many(self, elements) -> list:
        """``[serialize(x) for x in elements]`` in one call."""
        elements = list(elements)
        return ["{}:".format(element.type).encode("ascii") + base64.b64encode(raw)
                for element, raw in zip(elements, self._k.serialize_many(elements))]

    def ismember(self, element) -> bool:
        return getattr(element, "type", None) in (ZR, G1, G2, GT)

    def hash(self, msg, kind=G1, dst=None):
        """H(msg) in G1 or G2; *msg* is bytes or a str (hashed as UTF-8).

        *dst* is the domain separation tag of RFC 9380, 1 to 255 bytes;
        ``None`` takes the one of :data:`HASH_DST` for *kind*.

        Raises:
            ValueError: For a *kind* other than G1 and G2, and a *dst* that is
                not bytes or has no or more than 255 bytes.
        """
        if kind not in HASH_DST:
            raise ValueError("BLS12-381 hashes into G1 or G2 only")
        if isinstance(msg, str):
            msg = msg.encode("utf-8")
        if dst is None:
            dst = HASH_DST[kind]
        elif not isinstance(dst, (bytes, bytearray)):
            raise ValueError("the dst must be bytes, got {}".format(type(dst).__name__))
        elif not 1 <= len(dst) <= 255:     # RFC 9380, Sec. 3.1: a DST of nonzero length, at most 255 bytes
            raise ValueError("the dst must be 1 to 255 bytes, got {} bytes".format(len(dst)))
        return self._k.hash(kind, bytes(msg), bytes(dst))


def _split(data) -> tuple:
    """``(type, encoding)`` of a serialised element ``b"<type>:<base64>"`` (bytes or str):
    the type one digit ``0`` to ``3``, the encoding canonical base64 (what
    :meth:`PairingGroup.serialize` writes); the extension checks its length."""
    if isinstance(data, str):
        data = data.encode("ascii")
    kind, _, body = bytes(data).partition(b":")
    if kind not in _TAGS:
        raise ValueError("invalid type tag of a serialised BLS12-381 element")
    raw = base64.b64decode(body, validate=True)
    if base64.b64encode(raw) != body:
        raise ValueError("non-canonical base64 in a serialised BLS12-381 element")
    return _TAGS[kind], raw


def pair(a, b):
    """e(a, b) for a in G1 and b in G2."""
    return _require().pair(a, b)


def multi_pair(lhs: list, rhs: list):
    """prod_i e(lhs[i], rhs[i]) with one final exponentiation; the Miller loops
    take :func:`~pyfe4ai.backend.get_threads` threads from 16 pairs on."""
    return _require().multi_pair(list(lhs), list(rhs))


def prepare_g2(points: list):
    """The lines of the Miller loops of the G2 *points*, for
    :func:`multi_pair_prepared`, on :func:`~pyfe4ai.backend.get_threads` threads
    from 16 points on. Opaque, with no text form: the points may come from a
    functional key.

    Raises:
        ValueError: Without points, or for an element that is not in G2.
    """
    return _require().prepare_g2(list(points))


def multi_pair_prepared(rows: list, prepared) -> list:
    """``[multi_pair(row, points) for row in rows]`` for the points of
    *prepared* (:func:`prepare_g2`), with the rows on
    :func:`~pyfe4ai.backend.get_threads` threads.

    Raises:
        ValueError: For a row without one G1 element per point.
    """
    return _require().multi_pair_prepared([list(row) for row in rows], prepared)


def g1_encodings(items) -> list:
    """The compressed encodings (48 bytes) of serialised G1 elements, for :func:`pair_encoded` and
    :func:`miller_encoded`: the text form is checked as ``PairingGroup.deserialize`` checks it (type tag ``1``,
    canonical base64), the point is not decoded.

    Raises:
        ValueError: For an item that is not the text form of a G1 element, with the item's position as the second
            argument.
    """
    out = []
    for at, data in enumerate(items):
        try:
            kind, raw = _split(data)
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("invalid serialised BLS12-381 element", at) from exc
        if kind != G1 or len(raw) != 48:
            raise ValueError("not a serialised BLS12-381 G1 element", at)
        out.append(raw)
    return out


def pair_encoded(rows: list, prepared, masks=None, mask_scalars=None, check: bool = True) -> list:
    """``[multi_pair(row + [msm(masks[r], mask_scalars)], points)]`` for rows of G1 encodings (:func:`g1_encodings`)
    and the points of *prepared*, decoded and paired in the extension, with the rows on
    :func:`~pyfe4ai.backend.get_threads` threads; no decoded point reaches Python. ``check=False`` leaves out the
    subgroup check of these points, which is sound only where they are used in this product alone, against checked
    points of G2 (see ``bls_pair_encoded`` in ``rust/native/src/pairing.rs``); their encodings are then not unique
    (anyone can add a point of order dividing the cofactor of G1 without changing the product), so nothing may hash,
    deduplicate or identify by these bytes.

    Raises:
        ValueError: For the first row with an encoding that is no point, with ``(message, row, position)`` as its
            arguments, and for rows of the wrong length.
    """
    return _require().pair_encoded(rows, prepared, masks, mask_scalars, bool(check))


def miller_encoded(rows: list, prepared, start: int, check: bool = True):
    """The Miller-loop values (opaque) of rows of G1 encodings over the prepared points ``start`` to
    ``start + len(row)``: one sender's share of products of pairings whose other pairs come later. Multiply shares
    with :func:`miller_mul` and finish with :func:`miller_final`. *check* and errors as for :func:`pair_encoded`."""
    return _require().miller_encoded(rows, prepared, int(start), bool(check))


def miller_mul(a, b):
    """The row-by-row products of two sets of Miller-loop values of the same length."""
    return _require().miller_mul(a, b)


def miller_final(products) -> list:
    """The elements of GT of Miller-loop values (one final exponentiation each)."""
    return _require().miller_final(products)


def msm(bases: list, scalars: list):
    """prod_i bases[i] ** scalars[i] for elements of one group (G1, G2 or GT)
    and int or ZR scalars, as one multi-scalar multiplication."""
    return _require().msm(list(bases), list(scalars))


def msm_many(bases: list, scalars: list) -> list:
    """``[msm(b, k) for b, k in zip(bases, scalars)]`` in one call; ``ValueError``
    without as many rows of scalars as rows of bases."""
    return _require().msm_many([list(row) for row in bases], [list(row) for row in scalars])


def pow_many(base, scalars: list) -> list:
    """``[base ** k for k in scalars]`` with one precomputation for *base*."""
    return _require().pow_many(base, list(scalars))


def gt_dlog(base, target, bound: int, cache: bool = True):
    """The ``x`` with ``base^x = target`` and ``|x| <= bound``, or None.

    With *cache* the baby-step table (about ``16 sqrt(2 bound + 1)`` steps) is
    kept for later calls with this base and bound; pass ``cache=False`` for a
    base used once (a table of about ``sqrt(2 bound + 1)`` steps, not kept).

    Raises:
        ValueError: If *bound* is negative or above :data:`MAX_DLOG_BOUND`.
    """
    bound = int(bound)
    if not 0 <= bound <= MAX_DLOG_BOUND:
        raise ValueError("dlog bound must be between 0 and 2^48, got {}".format(bound))
    return _require().gt_dlog(base, target, bound, bool(cache))


def is_element(obj) -> bool:
    """Whether *obj* is an element of this backend (not of charm)."""
    return _kernels is not None and isinstance(obj, _kernels.Element)
