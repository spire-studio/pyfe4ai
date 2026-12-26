"""Pairing groups for the pairing-based schemes.

``PairingGroup(name)`` returns BLS12-381 from the Rust extension
(:mod:`pyfe4ai.primitives.pairing.bls12_381`, arkworks) for ``name == "BLS12-381"``, the
default, and charm-crypto's group of that name otherwise (MNT224, BN254, ...).
charm is optional when the Rust extension is built; it is the fallback for
BLS12-381 only in the sense that every other curve still comes from charm.
``pair``, ``multi_pair``, ``multi_pair_prepared``, ``multiexp`` and
``pow_many`` dispatch on their arguments, and ``ZR``, ``G1``, ``G2``, ``GT``
are charm's type codes, which both backends share.
"""

from pyfe4ai.primitives.pairing import bls12_381 as _bls
from pyfe4ai.core.exceptions import FEValidationError

PAIRING_IMPORT_ERROR = None
ZR, G1, G2, GT = _bls.ZR, _bls.G1, _bls.G2, _bls.GT

try:
    from charm.toolbox.pairinggroup import PairingGroup as _CharmPairingGroup
    from charm.toolbox.pairinggroup import pair as _charm_pair
    from charm.toolbox.pairinggroup import ZR as _CZR, G1 as _CG1, G2 as _CG2, GT as _CGT
except ImportError as exc:  # pragma: no cover - depends on optional dependency
    _CharmPairingGroup = _charm_pair = None
    PAIRING_IMPORT_ERROR = exc
else:  # pragma: no cover - depends on optional dependency
    if (_CZR, _CG1, _CG2, _CGT) != (ZR, G1, G2, GT):
        raise ImportError("unexpected charm group type codes")

#: Default pairing group of every pairing-based scheme (asymmetric, type 3).
DEFAULT_PAIRING_GROUP = _bls.NAME
#: The curves the Rust extension implements.
NATIVE_PAIRING_GROUPS = (_bls.NAME,)

if _CharmPairingGroup is not None:

    class _CharmGroup(_CharmPairingGroup):
        """charm's ``PairingGroup`` with a serialisation fix for the G1 identity.

        charm's compressed encoding of the identity of G1 (on MNT224, BN254,
        ...) deserialises to a point outside the group, so a key or
        ciphertext component that happens to be the identity (e.g. ``g1^0``
        for a zero weight) was silently corrupted. The identity is written as
        ``b"1:identity"`` instead.
        """

        _G1_IDENTITY = b"1:identity"

        def serialize(self, obj, compression=True):
            if getattr(obj, "type", None) == G1 and obj == self.init(G1):
                return self._G1_IDENTITY
            return super().serialize(obj, compression)

        def deserialize(self, obj, compression=True):
            if obj == self._G1_IDENTITY:
                return self.init(G1)
            return super().deserialize(obj, compression)

else:  # pragma: no cover - depends on optional dependency
    _CharmGroup = None


def is_native_group(name) -> bool:
    """Whether the group *name* (or group object) is served by the Rust extension."""
    if isinstance(name, _bls.PairingGroup):
        return True
    return isinstance(name, str) and name.upper().replace("_", "-") in NATIVE_PAIRING_GROUPS


class _PairingGroupMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _bls.PairingGroup) or (_CharmGroup is not None and isinstance(obj, _CharmGroup))


class PairingGroup(metaclass=_PairingGroupMeta):
    """A pairing group by name: BLS12-381 natively, other curves from charm."""

    def __new__(cls, name=DEFAULT_PAIRING_GROUP, *args, **kwargs):
        if is_native_group(name):
            if not _bls.available():
                raise ImportError(
                    "{} needs the Rust extension pyfe4ai._rust_native, which is in the "
                    "binary wheels for Linux and macOS (elsewhere, install pyfe4ai from "
                    "source with a Rust toolchain); charm curves such as MNT224 "
                    "or BN254 work without it".format(_bls.NAME)
                )
            return _bls.PairingGroup(_bls.NAME)
        require_pairing_backend(name)
        return _CharmGroup(name, *args, **kwargs)


def pair(a, b):
    """The pairing e(a, b) on the backend the elements come from."""
    if _bls.is_element(a) or _bls.is_element(b):
        return _bls.pair(a, b)
    require_pairing_backend()
    return _charm_pair(a, b)


def multi_pair(lhs, rhs):
    """prod_i e(lhs[i], rhs[i]); one final exponentiation on BLS12-381."""
    lhs, rhs = list(lhs), list(rhs)
    if len(lhs) != len(rhs):
        raise ValueError("multi_pair needs as many G1 as G2 elements")
    if lhs and (_bls.is_element(lhs[0]) or _bls.is_element(rhs[0])):
        return _bls.multi_pair(lhs, rhs)
    out = None
    for a, b in zip(lhs, rhs):
        e = pair(a, b)
        out = e if out is None else out * e
    return out


def prepare_g2(points):
    """The G2 *points* in the form :func:`multi_pair_prepared` takes: their stored
    lines on BLS12-381, the list of the points on charm groups.

    Raises:
        ValueError: Without points, or, on BLS12-381, for an element that is
            not in G2.
    """
    points = list(points)
    if not points:
        raise ValueError("prepare_g2 needs at least one point")
    if _bls.is_element(points[0]):
        return _bls.prepare_g2(points)
    return points


def multi_pair_prepared(rows, prepared) -> list:
    """``[multi_pair(row, points) for row in rows]`` for the points given to
    :func:`prepare_g2`, one final exponentiation per row. BLS12-381 keeps the
    lines of the points from row to row, and takes the rows on
    :func:`~pyfe4ai.backend.get_threads` threads.

    Raises:
        ValueError: For a row without one G1 element per point.
    """
    rows = [list(row) for row in rows]
    if isinstance(prepared, list):
        return [multi_pair(row, prepared) for row in rows]
    return _bls.multi_pair_prepared(rows, prepared)


def encoded_pairing(group) -> bool:
    """Whether *group* pairs serialised G1 elements without decoding them in Python (:func:`pair_encoded`,
    :func:`miller_encoded`): BLS12-381 on the extension. The charm groups do not."""
    return isinstance(group, _bls.PairingGroup)


def g1_encodings(items) -> list:
    """The encodings of serialised G1 elements for :func:`pair_encoded` (BLS12-381 only); ``ValueError`` with the
    position of the first item that is not one."""
    return _bls.g1_encodings(items)


def pair_encoded(rows, prepared, masks=None, mask_scalars=None, check: bool = True) -> list:
    """:func:`multi_pair_prepared` for rows of encoded G1 elements (:func:`g1_encodings`), each completed with the
    product of the powers of its *masks* (one row of masks per row, the same *mask_scalars* for all), decoded and
    paired without leaving the extension (BLS12-381 only). *check* as in
    :func:`pyfe4ai.primitives.pairing.bls12_381.pair_encoded`."""
    return _bls.pair_encoded([list(row) for row in rows], prepared,
                             None if masks is None else [list(row) for row in masks],
                             None if mask_scalars is None else list(mask_scalars), check)


def miller_encoded(rows, prepared, start: int, check: bool = True):
    """The Miller-loop values of rows of encoded G1 elements over the prepared points from *start* (BLS12-381
    only); see :func:`pyfe4ai.primitives.pairing.bls12_381.miller_encoded`."""
    return _bls.miller_encoded([list(row) for row in rows], prepared, start, check)


def miller_mul(a, b):
    """Row-by-row products of Miller-loop values (BLS12-381 only)."""
    return _bls.miller_mul(a, b)


def miller_final(products) -> list:
    """The GT elements of Miller-loop values (BLS12-381 only)."""
    return _bls.miller_final(products)


def multiexp(bases, exps, group=None):
    """prod_i bases[i] ** exps[i] for elements of one group (G1, G2 or GT).

    One multi-scalar multiplication on BLS12-381; on charm groups the loop
    of exponentiations, with the exponents (ints or ZR elements) reduced mod
    the order of *group* (without *group* they must be non-negative ints).
    The result is the same group element either way.

    Raises:
        ValueError: If there are no bases, or not as many exponents as bases.
    """
    bases, exps = list(bases), list(exps)
    if not bases or len(bases) != len(exps):
        raise ValueError("multiexp needs as many exponents as bases, and at least one")
    if _bls.is_element(bases[0]):
        return _bls.msm(bases, exps)
    acc = bases[0] ** 0
    for b, e in zip(bases, exps):
        e = _charm_exponent(group, e)
        if e is not None:
            acc = acc * (b ** e)
    return acc


def multiexp_many(rows, exps, group=None) -> list:
    """``[multiexp(b, e, group) for b, e in zip(rows, exps)]``, in one call on BLS12-381.

    Raises:
        ValueError: Without as many rows of exponents as rows of bases, or for
            a row :func:`multiexp` refuses.
    """
    rows, exps = list(rows), list(exps)
    if len(rows) != len(exps):
        raise ValueError("multiexp_many needs as many rows of exponents as rows of bases")
    if rows and rows[0] and _bls.is_element(rows[0][0]):
        return _bls.msm_many(rows, exps)
    return [multiexp(row, row_exps, group) for row, row_exps in zip(rows, exps)]


def pow_many(base, exps, group=None) -> list:
    """``[base ** e for e in exps]``; on BLS12-381 with one precomputation for *base*.

    Exponents as for :func:`multiexp`.
    """
    exps = list(exps)
    if _bls.is_element(base):
        return _bls.pow_many(base, exps)
    out = []
    for e in exps:
        e = _charm_exponent(group, e)
        out.append(base ** (e if e is not None else 0))
    return out


def _charm_exponent(group, e):
    """ZR(e mod order) for *group*, or None for 0; the int itself without a group."""
    e = int(e)
    if group is None:
        if e < 0:
            raise ValueError("negative exponents on charm groups need the group")
        return e or None
    e %= int(group.order())
    return group.init(ZR, e) if e else None


def deserialize_many(group, items) -> list:
    """``[group.deserialize(x) for x in items]`` (str or bytes), in one call on BLS12-381."""
    if isinstance(group, _bls.PairingGroup):
        return group.deserialize_many(items)
    return [group.deserialize(x.encode("utf-8") if isinstance(x, str) else x) for x in items]


def serialize_many(group, items) -> list:
    """``[group.serialize(x) for x in items]``, in one call on BLS12-381."""
    if isinstance(group, _bls.PairingGroup):
        return group.serialize_many(items)
    return [group.serialize(x) for x in items]


def hash_to_g1(group, msg: bytes, dst: bytes):
    """``H(msg)`` in G1 under the domain separation tag *dst*.

    On BLS12-381 this is RFC 9380 ``hash_to_curve`` of the suite
    ``BLS12381G1_XMD:SHA-256_SSWU_RO_`` with *dst* as its DST, so that a known
    answer of the RFC can be reproduced. A charm group has no DST: it hashes
    ``dst || "|" || msg`` as a C string. The same *msg* under two tags gives
    unrelated points on either backend.

    Raises:
        FEValidationError: If *msg* or *dst* is not ``bytes``, or *dst* is
            empty or longer than 255 bytes (the DST of RFC 9380 has 1 to 255
            bytes; the limit is the same on every group). On a charm group
            also if *dst* contains ``|`` (the tag would blur into the message)
            or *dst* or *msg* contains a NUL byte (charm reads a C string and
            ignores what follows the first NUL, so two messages would collide).
    """
    if type(msg) is not bytes:
        raise FEValidationError("msg must be bytes, got {}".format(type(msg).__name__))
    if type(dst) is not bytes:
        raise FEValidationError("dst must be bytes, got {}".format(type(dst).__name__))
    if not 1 <= len(dst) <= 255:
        raise FEValidationError("dst must be 1 to 255 bytes, got {} bytes".format(len(dst)))
    if isinstance(group, _bls.PairingGroup):
        return group.hash(msg, G1, dst=dst)
    if b"|" in dst or b"\x00" in dst or b"\x00" in msg:
        raise FEValidationError(
            "on a charm group dst must not contain | or a NUL byte and msg must not contain a NUL byte"
        )
    return group.hash(dst + b"|" + msg, G1)


def require_pairing_backend(name=None) -> None:
    """Raise a clear error if no backend implements the pairing group *name*.

    Without *name*, only checks that some pairing backend is present (the
    Rust extension or charm); :func:`PairingGroup` checks the group itself.
    """
    if name is None and (_bls.available() or PAIRING_IMPORT_ERROR is None):
        return
    if name is not None and is_native_group(name):
        if _bls.available():
            return
        raise ImportError(
            "{} needs the Rust extension pyfe4ai._rust_native, which is in the binary wheels for Linux and macOS; elsewhere, "
            "install pyfe4ai from source with a Rust toolchain (cargo) on the PATH".format(_bls.NAME)
        )
    if PAIRING_IMPORT_ERROR is not None:
        raise ImportError(
            "Pairing groups other than {} require the optional dependency "
            "`charm-crypto-framework`. Install it with "
            "`pip install \"pyfe4ai[pairing]\"` "
            "and ensure any required system libraries are available.".format(_bls.NAME)
        ) from PAIRING_IMPORT_ERROR


def pairing_available(name=DEFAULT_PAIRING_GROUP) -> bool:
    """Whether :func:`PairingGroup` can build the group *name*."""
    try:
        require_pairing_backend(name)
    except ImportError:
        return False
    return True


def check_asymmetric(group) -> None:
    """Reject symmetric (type-1) pairing groups such as SS512.

    Every pairing-based scheme here assumes an asymmetric group (SXDH, or a
    generic asymmetric bilinear group); in a symmetric group ``G1 = G2`` and
    DDH is easy. A group is symmetric iff it pairs two ``G1`` elements.

    Args:
        group: A ``PairingGroup`` or a group name such as ``"BLS12-381"``.

    Raises:
        FEValidationError: If the group is symmetric.
    """
    if isinstance(group, str):
        require_pairing_backend(group)
        group = PairingGroup(group)
    try:
        pair(group.random(G1), group.random(G1))
    except ValueError:
        return
    raise FEValidationError(
        "{} is a symmetric pairing group, where SXDH does not hold; use an "
        "asymmetric group such as {} or BN254".format(group.groupType(), DEFAULT_PAIRING_GROUP)
    )
