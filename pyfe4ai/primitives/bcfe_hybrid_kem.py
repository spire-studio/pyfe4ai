"""The hybrid label KEM of ``bcfe/gc_mlkem``: hashed ElGamal over ristretto255 and ML-KEM-768, the reference.

``bcfe/gc_mlkem`` is ``bcfe/gc_ristretto255`` (:mod:`pyfe4ai.primitives.bcfe_kem`) with another label KEM: every
position ``(j, b)`` of a slot's table holds an *entry* ``P[j, b] || ek[j, b]``, a ristretto255 point (32 bytes) and
an ML-KEM-768 encapsulation key (1184 bytes, :mod:`pyfe4ai.primitives.mlkem`), and a key holds, per selected
position, a *secret* ``s || seed``: the scalar of the point (32 bytes) and the 64-byte seed ``d || z`` of the
ML-KEM key pair. A label ``L_j^b`` is encrypted as::

    c[j, b] = ct[j, b] || (L_j^b xor H_KH(pp_digest, ct_nonce, slot_id, j, b, R, r P[j, b], ct[j, b], K[j, b]))

with ``R = r B`` shared by the slot's labels (as in ``bcfe/gc_ristretto255``), ``(K[j, b], ct[j, b]) =
ML-KEM.Encaps_internal(ek[j, b], m[j, b])`` and ``m[j, b]`` derived from the component's seed
(:func:`encaps_randomness`), and ``H_KH = SHAKE-256("PYFE4AI-V06-BCFE-HYB-KEM" || pp_digest(32) || ct_nonce(16)
|| u64(slot_id) || u32(j) || u8(b) || R(32) || Z(32) || ct(1088) || K(32))[0:16]`` (:func:`hybrid_mask`). The
mask is a random oracle of both shared secrets: a label stays hidden if either the strong Diffie-Hellman
assumption in ristretto255 (the classical argument of ``bcfe/gc_ristretto255``) or ML-KEM-768 (Module-LWE,
post-quantum) holds -- the combiner of Giacon, Heuer and Poettering ("KEM Combiners", PKC 2018) in the classical
random oracle model, with the ciphertext in the hash as there (a quantum random-oracle argument is not written, so
the labels are not proved post-quantum).

**Unselected positions (h').** The point is ``H_P`` of ``bcfe/gc_ristretto255``; the encapsulation key is
:func:`~pyfe4ai.primitives.mlkem.uniform_encapsulation_key` of ``"PYFE4AI-V06-BCFE-HYB-UNSEL" ||
setup_digest(32) || u64(slot_id) || u32(j) || k(16)`` (:func:`unselected_entry`): a uniform ``t``, for which no
decapsulation key is known and against which an encapsulation hides its message under Module-LWE. So neither
half of an unselected position has a known secret.

**Randomness.** Issuance (h1, :func:`new_slot`): ``64 (m + 1)`` bytes for the scalars (as
:func:`pyfe4ai.primitives.bcfe_kem.new_slot`), then ``64 (m + 1)`` bytes of ML-KEM seeds, then the 16 bytes of
``k``. Encryption (:func:`encrypt_slot`): one 32-byte seed per (ciphertext, slot), expanded with the instance salt
into the garbling, ``r`` (as ``bcfe/gc_ristretto255``) and ``m[j, b] = SHAKE-256("PYFE4AI-V06-BCFE-HYB-ENCAPS" ||
salt(56) || seed(32) || u32(j) || u8(b))[0:32]``. The native implementation (the ``ml-kem`` crate) gives the same
bytes for the same randomness.

Sizes, per position: entry 1216 bytes, secret 96 bytes, label ciphertext 1104 bytes. This Python reference is
not constant time and cannot wipe its copies of secrets.
"""

from __future__ import annotations

import hashlib
import hmac

from pyfe4ai.primitives import bcfe_kem, garbling, mlkem
from pyfe4ai.primitives.bcfe_kem import (
    _as_bytes, _chunks, _cswap, _decode_point, _fixed, _key_bits, _uint, _u32, _u64, _xor16, guarded_key_bits,
    instance_salt,
)
from pyfe4ai.primitives.groups import ristretto255 as r255

#: The ``kem`` marker of ``bcfe/gc_mlkem``.
KEM = "ristretto255-mlkem768-hybrid-v1"
#: Domain-separation strings.
MASK_DST = b"PYFE4AI-V06-BCFE-HYB-KEM"
ENCAPS_DST = b"PYFE4AI-V06-BCFE-HYB-ENCAPS"
UNSELECTED_DST = b"PYFE4AI-V06-BCFE-HYB-UNSEL"
#: Sizes in bytes.
POINT_BYTES = bcfe_kem.POINT_BYTES
ENTRY_BYTES = POINT_BYTES + mlkem.EK_BYTES            # 1216
SECRET_BYTES = bcfe_kem.SCALAR_BYTES + mlkem.SEED_BYTES  # 96
LABEL_CT_BYTES = mlkem.CT_BYTES + bcfe_kem.LABEL_BYTES   # 1104
LABEL_BYTES = bcfe_kem.LABEL_BYTES


def hybrid_mask(pp_digest: bytes, ct_nonce: bytes, slot_id: int, j: int, b: int, R: bytes, Z: bytes, ct: bytes,
                shared: bytes) -> bytes:
    """``H_KH`` (see the module documentation): the 16-byte mask of label ``(j, b)``.

    Raises:
        TypeError, ValueError: For fields of another type, length or range.
    """
    j = _uint(j, 32, "j")
    if isinstance(b, bool) or not isinstance(b, int) or b not in (0, 1):
        raise ValueError("b must be 0 or 1")
    msg = (MASK_DST + _fixed(pp_digest, bcfe_kem.DIGEST_BYTES, "pp_digest")
           + _fixed(ct_nonce, bcfe_kem.NONCE_BYTES, "ct_nonce") + _u64(_uint(slot_id, 64, "slot_id")) + _u32(j)
           + bytes([b]) + _fixed(R, POINT_BYTES, "R") + _fixed(Z, POINT_BYTES, "Z")
           + _fixed(ct, mlkem.CT_BYTES, "the ML-KEM ciphertext") + _fixed(shared, mlkem.SS_BYTES, "the shared key"))
    return hashlib.shake_256(msg).digest(LABEL_BYTES)


def encaps_randomness(salt: bytes, seed: bytes, j: int, b: int) -> bytes:
    """``m[j, b]``: the 32 bytes of ML-KEM randomness of label ``(j, b)`` (secret)."""
    return hashlib.shake_256(ENCAPS_DST + _fixed(salt, 56, "salt") + _fixed(seed, bcfe_kem.SEED_BYTES, "seed")
                             + _u32(_uint(j, 32, "j")) + bytes([b])).digest(32)


def unselected_entry(setup_digest: bytes, slot_id: int, j: int, k: bytes) -> bytes:
    """The entry of the unselected position of key bit *j*: ``H_P(setup_digest, slot_id, j, k) || ek`` with the
    uniform ``ek`` of the module documentation. *k* is secret."""
    point = bcfe_kem.unselected_pk(setup_digest, slot_id, j, k)
    xof = (UNSELECTED_DST + _fixed(setup_digest, bcfe_kem.DIGEST_BYTES, "setup_digest")
           + _u64(_uint(slot_id, 64, "slot_id")) + _u32(_uint(j, 32, "j"))
           + _fixed(k, bcfe_kem.SLOT_KEY_BYTES, "k"))
    return point + mlkem.uniform_encapsulation_key(xof)


def entries_of(secrets: bytes) -> bytes:
    """The public entries of a sequence of secrets (``s || seed`` each): ``encode(s B) || ek(seed)`` each.

    Raises:
        TypeError: For bytes of another type.
        ValueError: For a length that is not a multiple of 96, or a scalar not below the group order.
    """
    secrets = _as_bytes(secrets, "secrets")
    if not secrets or len(secrets) % SECRET_BYTES:
        raise ValueError("secrets: a positive multiple of {} bytes".format(SECRET_BYTES))
    out = []
    for part in _chunks(secrets, SECRET_BYTES):
        s = bcfe_kem.decode_scalar(part[:32])
        ek, _ = mlkem.keygen_internal(part[32:])
        out.append(r255.encode(r255.mul_base(s)) + ek)
    return b"".join(out)


def check_entry(entry: bytes, what: str) -> tuple:
    """``(point, ek)`` of an entry whose point decodes and is not the identity and whose ``ek`` passes the
    modulus check of FIPS 203.

    Raises:
        ValueError: Otherwise.
    """
    point = _decode_point(entry[:POINT_BYTES], what)
    try:
        ek = mlkem.check_encapsulation_key(entry[POINT_BYTES:])
    except ValueError:
        raise ValueError("{}: its ML-KEM key fails the modulus check".format(what)) from None
    return point, ek


def _entries(data, count: int, what: str) -> list:
    data = _as_bytes(data, what)
    if len(data) != ENTRY_BYTES * count:
        raise ValueError("{}: expected {} entries of {} bytes, got {} bytes".format(
            what, count, ENTRY_BYTES, len(data)))
    return _chunks(data, ENTRY_BYTES)


def _table(setup_digest: bytes, slot_id: int, w: list, k: bytes, selected: list) -> bytes:
    m = len(w)
    out = []
    for j in range(m):
        e0, e1 = _cswap(w[j], selected[j], unselected_entry(setup_digest, slot_id, j, k))
        out.append(e0)
        out.append(e1)
    out.append(selected[m])
    return b"".join(out)


def new_slot(setup_digest: bytes, slot_id: int, w_bits, rand, m: int | None = None) -> dict:
    """h1: ``{"secrets": 96 B x (m + 1), "pks": 1216 B x (2m + 1), "k": 16 B}`` (see the module documentation for
    the randomness).

    Raises:
        TypeError, ValueError: As :func:`pyfe4ai.primitives.bcfe_kem.new_slot`.
    """
    setup_digest = _fixed(setup_digest, bcfe_kem.DIGEST_BYTES, "setup_digest")
    slot_id = _uint(slot_id, 64, "slot_id")
    w = _key_bits(w_bits, m)
    scalars = [bcfe_kem._draw_scalar(rand) for _ in range(len(w) + 1)]
    seeds = [bcfe_kem._draw(rand, mlkem.SEED_BYTES) for _ in range(len(w) + 1)]
    k = bcfe_kem._draw(rand, bcfe_kem.SLOT_KEY_BYTES)
    secrets = b"".join(bcfe_kem.encode_scalar(s) + d for s, d in zip(scalars, seeds))
    selected = _chunks(entries_of(secrets), ENTRY_BYTES)
    return {"secrets": secrets, "pks": _table(setup_digest, slot_id, w, k, selected), "k": k}


def place_slot(setup_digest: bytes, slot_id: int, w_bits, holder_pks: bytes, rand, m: int | None = None) -> dict:
    """h2: the holder's ``m + 1`` entries at ``(j, w_j)`` and ``(g, 0)`` (each checked by :func:`check_entry`), the
    unselected entries from a fresh ``k`` (16 bytes of ``rand``). ``{"pks", "k"}``.

    Raises:
        TypeError, ValueError: As :func:`pyfe4ai.primitives.bcfe_kem.place_slot`, for entries.
    """
    setup_digest = _fixed(setup_digest, bcfe_kem.DIGEST_BYTES, "setup_digest")
    slot_id = _uint(slot_id, 64, "slot_id")
    w = _key_bits(w_bits, m)
    holder = _entries(holder_pks, len(w) + 1, "holder_pks")
    for i, entry in enumerate(holder):
        check_entry(entry, "holder entry {}".format(i))
    k = bcfe_kem._draw(rand, bcfe_kem.SLOT_KEY_BYTES)
    return {"pks": _table(setup_digest, slot_id, w, k, holder), "k": k}


def unselected_ok(setup_digest: bytes, slot_id: int, w_bits, k: bytes, pks: bytes, m: int | None = None) -> bool:
    """The h' part of CheckAuth for the hybrid table (``False`` for a table of another length)."""
    setup_digest = _fixed(setup_digest, bcfe_kem.DIGEST_BYTES, "setup_digest")
    slot_id = _uint(slot_id, 64, "slot_id")
    k = _fixed(k, bcfe_kem.SLOT_KEY_BYTES, "k")
    w = _key_bits(w_bits, m)
    pks = _as_bytes(pks, "pks")
    if len(pks) != ENTRY_BYTES * (2 * len(w) + 1):
        return False
    table = _chunks(pks, ENTRY_BYTES)
    ok = True
    for j, bit in enumerate(w):
        _, unselected = _cswap(bit, table[2 * j], table[2 * j + 1])
        ok &= hmac.compare_digest(unselected, unselected_entry(setup_digest, slot_id, j, k))
    return ok


def encrypt_slot(circuit: bytes, mode: str, pp_digest: bytes, ct_nonce: bytes, slot_id: int, x_bits, pks: bytes,
                 seed: bytes) -> dict:
    """The component of one slot (as :func:`pyfe4ai.primitives.bcfe_kem.encrypt_slot`, with the hybrid label
    ciphertexts of 1104 bytes): ``{"R", "label_cts", "tables", "decode", "data_active"}``.

    Raises:
        TypeError, ValueError: As :func:`pyfe4ai.primitives.bcfe_kem.encrypt_slot`, for entries.
    """
    parsed = garbling.parse_circuit(circuit)
    m = guarded_key_bits(parsed)
    bcfe_kem._check_mode(mode)
    salt = instance_salt(pp_digest, ct_nonce, slot_id)
    table = [check_entry(e, "entry {} of the slot".format(i))
             for i, e in enumerate(_entries(pks, 2 * m + 1, "pks"))]
    seed = _fixed(seed, bcfe_kem.SEED_BYTES, "seed")
    r = bcfe_kem.ephemeral_scalar(salt, seed)
    big_r = r255.encode(r255.mul_base(r))
    garbled = garbling.garble(circuit, mode, salt, x_bits, seed)
    delta = garbled["delta"]
    key0 = _chunks(garbled["key0"], LABEL_BYTES)
    cts = []
    for i in range(2 * m + 1):
        j, b = i // 2, i % 2
        label = key0[j] if b == 0 else _xor16(key0[j], delta)
        point, ek = table[i]
        z = r255.encode(r255.mul(point, r))
        shared, ct = mlkem.encaps_internal(ek, encaps_randomness(salt, seed, j, b))
        cts.append(ct + _xor16(label, hybrid_mask(pp_digest, ct_nonce, slot_id, j, b, big_r, z, ct, shared)))
    return {"R": big_r, "label_cts": b"".join(cts), "tables": garbled["tables"], "decode": garbled["decode"],
            "data_active": garbled["data_active"]}


def recover_labels(pp_digest: bytes, ct_nonce: bytes, slot_id: int, R: bytes, label_cts: bytes, secrets: bytes,
                   w_bits, m: int | None = None) -> bytes:
    """The ``m + 1`` active key labels of the holder of *secrets* (``96 B x (m + 1)``) and *w_bits*."""
    w = _key_bits(w_bits, m)
    m = len(w)
    big_r = _fixed(R, POINT_BYTES, "R")
    point_r = _decode_point(big_r, "R")
    cts = _as_bytes(label_cts, "label_cts")
    if len(cts) != LABEL_CT_BYTES * (2 * m + 1):
        raise ValueError("label_cts: expected {} entries of {} bytes".format(2 * m + 1, LABEL_CT_BYTES))
    cts = _chunks(cts, LABEL_CT_BYTES)
    secret = _as_bytes(secrets, "secrets")
    if len(secret) != SECRET_BYTES * (m + 1):
        raise ValueError("secrets: expected {} secrets of {} bytes".format(m + 1, SECRET_BYTES))
    parts = _chunks(secret, SECRET_BYTES)
    out = []
    for j in range(m + 1):
        bit = w[j] if j < m else 0
        c = _cswap(bit, cts[2 * j], cts[2 * j + 1])[0] if j < m else cts[2 * m]
        s = bcfe_kem.decode_scalar(parts[j][:32])
        _, dk = mlkem.keygen_internal(parts[j][32:])
        z = r255.encode(r255.mul(point_r, s))
        ct, masked = c[:mlkem.CT_BYTES], c[mlkem.CT_BYTES:]
        shared = mlkem.decaps_internal(dk, ct)
        out.append(_xor16(masked, hybrid_mask(pp_digest, ct_nonce, slot_id, j, bit, big_r, z, ct, shared)))
    return b"".join(out)


def decrypt_slot(circuit: bytes, mode: str, pp_digest: bytes, ct_nonce: bytes, slot_id: int, R: bytes,
                 label_cts: bytes, tables: bytes, decode: bytes, data_active: bytes, secrets: bytes, w_bits) -> bytes:
    """As :func:`pyfe4ai.primitives.bcfe_kem.decrypt_slot`, with the hybrid label ciphertexts and secrets."""
    parsed = garbling.parse_circuit(circuit)
    m = guarded_key_bits(parsed)
    bcfe_kem._check_mode(mode)
    salt = instance_salt(pp_digest, ct_nonce, slot_id)
    key_active = recover_labels(pp_digest, ct_nonce, slot_id, R, label_cts, secrets, w_bits, m=m)
    return garbling.evaluate(circuit, mode, salt, tables, decode, key_active, data_active)
