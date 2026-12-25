"""Ed25519 signatures (RFC 8032, Sec. 5.1, "pure" Ed25519), reference implementation, with a strict verifier.

The authority of ``bcfe/gc_ristretto255`` signs every version of its slot list
with an Ed25519 key of the instance; an encryptor checks the signature with a
pinned verification key before it encrypts
(:mod:`pyfe4ai.schemes.bcfe.gc_ristretto255`, *The slot list is signed*).
The backend operations ``ed25519_public_key``, ``ed25519_sign`` and
``ed25519_verify`` (:mod:`pyfe4ai.backend`) run this module or the native
implementation, which give the same bytes: signing is deterministic.

* **Keys.** A secret key is a 32-byte seed ``k``. ``h = SHA-512(k)``; the
  scalar ``a`` is ``h[0:32]`` little-endian with bits 0, 1, 2 and 255
  cleared and bit 254 set; ``prefix = h[32:64]``; the public key is the
  encoding of ``A = [a] B`` (RFC 8032 Sec. 5.1.5).
* **Signing** (Sec. 5.1.6): ``r = SHA-512(prefix || M) mod L``, ``R = [r]
  B``, ``c = SHA-512(R || A || M) mod L``, ``S = (r + c a) mod L``; the
  signature is ``R || S`` (64 bytes, ``S`` little-endian).
* **Verification, strict** (Sec. 5.1.7 plus the checks below): the
  signature has 64 bytes and ``S < L``; ``A`` is a canonical encoding
  (``y < p``, and not ``x = 0`` with the sign bit set) of a curve point
  that is not of small order and lies in the prime-order subgroup
  (``[L] A`` is the identity); ``c = SHA-512(R || A || M) mod L``; and the
  encoding of ``[S] B - [c] A`` equals the 32 bytes ``R`` (so ``R`` is a
  canonical encoding of a point of the prime-order subgroup). This is the
  cofactorless equation, and every signature it accepts is one that every
  RFC 8032 verifier accepts; with the checks of ``S`` and of the
  encodings it gives strong unforgeability (SUF-CMA) and binding
  signatures, the strictest variant analysed by Brendel, Cremers, Jackson
  and Zhao, "The Provable Security of Ed25519: Theory and Practice"
  (IEEE S&P 2021; not in ``references/``). Alternative not taken: the
  cofactored equation ``[8][S] B = [8] R + [8][c] A`` (RFC 8032's
  "sufficient" check), which also accepts ``R`` with a small-order part --
  a second signature of the same message.

Points are edwards25519 points in the extended coordinates of
:mod:`pyfe4ai.primitives.groups.ristretto255` (the same curve and base
point; that module's *encodings* and its equality are those of ristretto255,
not of edwards25519, so this module has its own). Pure Python on Python
integers, **not constant time**: the secret scalar ``a`` and nonce ``r``
go through big-integer arithmetic that depends on them. The native
implementation (the extension, curve25519-dalek) is constant time for the
secret parts and wipes ``h``, ``a``, ``prefix`` and ``r`` (best effort:
temporaries on the stack and inside the curve library, and the seed's copies
on the Python side, are not wiped).
"""

from __future__ import annotations

import hashlib

from pyfe4ai.primitives.groups import ristretto255 as _r

#: Field modulus ``2^255 - 19`` and the order ``L`` of the base point.
P = _r.P
L = _r.L
#: The length of a seed (the secret key), in bytes.
SEED_BYTES = 32
#: The length of a public key, in bytes.
PUBLIC_KEY_BYTES = 32
#: The length of a signature, in bytes.
SIGNATURE_BYTES = 64

_IDENTITY = _r.IDENTITY


def _bytes(data, length: int, what: str) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("{} must be bytes, not {}".format(what, type(data).__name__))
    data = bytes(data)
    if len(data) != length:
        raise ValueError("{} must be {} bytes, got {}".format(what, length, len(data)))
    return data


def _message(msg) -> bytes:
    if not isinstance(msg, (bytes, bytearray, memoryview)):
        raise TypeError("the message must be bytes, not {}".format(type(msg).__name__))
    return bytes(msg)


def _is_identity(point) -> bool:
    """Whether *point* is the identity of edwards25519 (``x = 0``, ``y = 1``)."""
    x, y, z, _ = point
    return x % P == 0 and (y - z) % P == 0


def _mul_unreduced(point, k: int):
    """``[k] point`` for a non-negative integer *k*, not reduced mod ``L`` (double and add; public inputs only)."""
    acc = _IDENTITY
    for bit in bin(k)[2:]:
        acc = _r.double(acc)
        if bit == "1":
            acc = _r.add(acc, point)
    return acc


def encode_point(point) -> bytes:
    """RFC 8032 Sec. 5.1.2: ``y`` in 32 bytes little-endian, the low bit of ``x`` in bit 255."""
    x, y, z, _ = point
    zi = pow(z % P, P - 2, P)
    x, y = x * zi % P, y * zi % P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def decode_point(data) -> tuple:
    """RFC 8032 Sec. 5.1.3, canonical encodings only: the point of *data*.

    Raises:
        ValueError: For ``y >= p``, a ``y`` with no point on the curve, or ``x = 0`` with the sign bit set.
    """
    data = _bytes(data, 32, "a point encoding")
    value = int.from_bytes(data, "little")
    sign, y = value >> 255, value & ((1 << 255) - 1)
    if y >= P:
        raise ValueError("non-canonical point encoding (y >= p)")
    u = (y * y - 1) % P
    v = (_r.D * y * y + 1) % P
    was_square, x = _r.sqrt_ratio_m1(u, v)  # x = sqrt(u / v), the even root
    if not was_square:
        raise ValueError("not the encoding of a curve point")
    if x == 0 and sign:
        raise ValueError("non-canonical point encoding (x = 0 with the sign bit set)")
    if x & 1 != sign:
        x = P - x
    return (x, y, 1, x * y % P)


def _expand(seed: bytes) -> tuple:
    """``(a, prefix)`` of a seed (RFC 8032 Sec. 5.1.5)."""
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def public_key(seed) -> bytes:
    """The 32-byte public key of the 32-byte secret key *seed*.

    Raises:
        TypeError: For a seed that is not bytes.
        ValueError: For a seed of another length.
    """
    a, _ = _expand(_bytes(seed, SEED_BYTES, "the seed"))
    return encode_point(_r.mul_base(a))


def sign(seed, msg) -> bytes:
    """The 64-byte signature of *msg* under the secret key *seed* (deterministic, RFC 8032 Sec. 5.1.6).

    Raises:
        TypeError: For a seed or message that is not bytes.
        ValueError: For a seed of another length.
    """
    seed = _bytes(seed, SEED_BYTES, "the seed")
    msg = _message(msg)
    a, prefix = _expand(seed)
    big_a = encode_point(_r.mul_base(a))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % L
    big_r = encode_point(_r.mul_base(r))
    c = int.from_bytes(hashlib.sha512(big_r + big_a + msg).digest(), "little") % L
    s = (r + c * a) % L
    return big_r + s.to_bytes(32, "little")


def check_public_key(vk) -> tuple:
    """The point of a public key that the strict verifier accepts (see the module documentation).

    Raises:
        TypeError: For a key that is not bytes.
        ValueError: For a key of another length, a non-canonical encoding, a point of small order or one outside
            the prime-order subgroup.
    """
    point = decode_point(_bytes(vk, PUBLIC_KEY_BYTES, "the public key"))
    if _is_identity(_mul_unreduced(point, 8)):
        raise ValueError("the public key is a point of small order")
    if not _is_identity(_mul_unreduced(point, L)):
        raise ValueError("the public key is not in the prime-order subgroup")
    return point


def verify(vk, msg, signature) -> bool:
    """Whether *signature* is a valid signature of *msg* under the public key *vk* (strict, see the module
    documentation). Every malformed input of the right type is ``False``.

    Raises:
        TypeError: For inputs that are not bytes.
    """
    for value, what in ((vk, "the public key"), (signature, "the signature")):
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("{} must be bytes, not {}".format(what, type(value).__name__))
    msg = _message(msg)
    vk, signature = bytes(vk), bytes(signature)
    if len(signature) != SIGNATURE_BYTES:
        return False
    try:
        point = check_public_key(vk)
    except ValueError:
        return False
    big_r, s = signature[:32], int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    c = int.from_bytes(hashlib.sha512(big_r + vk + msg).digest(), "little") % L
    return encode_point(_r.sub(_r.mul_base(s), _r.mul(point, c))) == big_r
