"""The single-key instance of GVW12 Sec. 4.3 for ``bcfe/gvw12_ristretto255_adaptive``: the reference algorithm.

Gorbunov, Vaikuntanathan and Wee (CRYPTO 2012, GVW12) build a 1-AD-SIM single-key FE for circuits from a
decomposable randomized encoding ``U(kappa, x; R) = (U_0(x; R), U_1(kappa_1, x; R), ..)`` and, for every part, the
non-committing encryption of their Sec. 4.1 ("BasicFE"): every bit is encrypted twice, under the two public keys of
its position (sides 0 and 1), and a key for the part reveals a random bit ``r`` and the secret key of side ``r``.
The key bit ``j`` has one such encryption per value ``b`` (Sec. 4.2, "brute force"); a key opens the one of its value
``kappa_j``.

Here the randomized encoding is the half-gates garbling of ``G`` (:mod:`pyfe4ai.primitives.garbling`, ZRE15
Fig. 2): ``U_0`` = the table entries || the decoding bits || (mode ``"labels"``) the active data labels, as bits
least significant first; ``U_j(b)`` = the label ``L_j^b`` (128 bits). ``U_0`` does not depend on the key, so it
forms one Sec. 4.1 component by itself (two encryptions per bit).

**Positions.** The instance's table holds one public key per (bit, side): ``U_0`` bit ``p`` side ``s`` at ``2p +
s``; label bit ``p`` of key bit ``j`` for value ``b``, side ``s``, at ``2 |U_0| + ((2j + b) 128 + p) 2 + s``
(:func:`label_position`). ``|U_0| = 128 T + n_o (+ 128 n)``.

**Bit encryption.** Hashed ElGamal over ristretto255 with one ephemeral key ``R = r B`` per (ciphertext,
instance), shared by every position: ``c = bit xor lsb(H_N(pp_digest, ct_nonce, instance, position, R, r
P[position]))`` with ``H_N = SHAKE-256("PYFE4AI-BCFE-GVW12-NC" || pp_digest(32) || ct_nonce(16) || u32(instance) ||
u32(position) || R(32) || Z(32))[0]`` (:func:`nc_mask`). Decryption with the secret key ``s`` of the position: ``Z =
s R``.

**Randomness.** One 32-byte seed per (ciphertext, instance), expanded with the instance salt ``pp_digest || ct_nonce
|| u64(instance)`` exactly as the slots of ``bcfe/gc_ristretto255``: the garbling
(:func:`~pyfe4ai.primitives.garbling.expand_seed`) and ``r``
(:func:`~pyfe4ai.primitives.bcfe_kem.ephemeral_scalar`). :func:`encrypt_instance` takes it; the backend operation
``bcfe_nc_encrypt_instance`` draws it for every call. A fixed seed is for the tests only.

The scalar multiplications go through :mod:`pyfe4ai.primitives.groups.ec_group` (the native extension when it is
active). No constant-time claim; secrets (the seed, ``Delta``, the labels, ``r``, the opened bits) pass through
ordinary Python objects.
"""

from __future__ import annotations

import hashlib

from pyfe4ai.primitives import bcfe_kem, garbling
from pyfe4ai.primitives.groups import ec_group as eg
from pyfe4ai.primitives.groups import ristretto255 as r255

LABEL_BITS = 128
POINT_BYTES = 32
#: The encoding of the identity of ristretto255 (refused as a public key, as in :mod:`~pyfe4ai.primitives.bcfe_kem`).
IDENTITY = bytes(POINT_BYTES)
#: Domain-separation string of :func:`nc_mask`.
NC_DST = b"PYFE4AI-BCFE-GVW12-NC"


def _u32(v: int) -> bytes:
    return int(v).to_bytes(4, "little")


def u0_bits(circuit: bytes, mode: str) -> tuple:
    """``(|U_0|, T, n_o, n_labels)`` of the garbling of *circuit* in *mode*: the table entries ``T``, the output
    bits ``n_o``, the data labels sent (mode ``"labels"``: the data bits, else 0), ``|U_0| = 128 T + n_o + 128
    n_labels``."""
    parsed = garbling.parse_circuit(circuit)
    t = garbling.table_entries(parsed, mode)
    n_labels = parsed.n if mode == garbling.MODE_LABELS else 0
    return LABEL_BITS * t + parsed.n_out + LABEL_BITS * n_labels, t, parsed.n_out, n_labels


def label_position(n_u0: int, j: int, b: int, p: int, side: int) -> int:
    """The table position of side *side* of bit *p* of the label of key bit *j* for value *b*."""
    return 2 * n_u0 + ((2 * j + b) * LABEL_BITS + p) * 2 + side


def table_points(n_u0: int, m_key: int) -> int:
    """The public keys of an instance: ``2 |U_0| + 4 * 128 m'``."""
    return 2 * n_u0 + 4 * LABEL_BITS * m_key


def key_positions(n_u0: int, m_key: int, kappa, r_bits) -> list:
    """The positions a key for the key bits *kappa* with the random bits *r_bits* (``|U_0| + 128 m'``) reveals, in
    order: ``2p + r_p`` for every bit of ``U_0``, then for every key bit ``j`` and label bit ``p`` the position of
    side ``r`` of value ``kappa_j``."""
    out = [2 * p + r_bits[p] for p in range(n_u0)]
    for j in range(m_key):
        for p in range(LABEL_BITS):
            out.append(label_position(n_u0, j, kappa[j], p, r_bits[n_u0 + j * LABEL_BITS + p]))
    return out


def nc_mask(prefix: bytes, position: int, big_r: bytes, z: bytes) -> int:
    """``lsb(H_N)`` for *position*, *prefix* being ``NC_DST || pp_digest || ct_nonce || u32(instance)``."""
    return hashlib.shake_256(prefix + _u32(position) + big_r + z).digest(1)[0] & 1


def _prefix(pp_digest: bytes, ct_nonce: bytes, instance: int) -> bytes:
    return NC_DST + bcfe_kem.instance_salt(pp_digest, ct_nonce, instance)[:-8] + _u32(instance)


def _bits(data: bytes) -> list:
    return garbling.unpack_bits(data, 8 * len(data))


def encrypt_instance(circuit: bytes, mode: str, pp_digest: bytes, ct_nonce: bytes, instance: int, x: bytes,
                     table: bytes, seed: bytes) -> dict:
    """One instance's component: garble *circuit* (``G``, ``m'`` key wires) for the packed data bits *x*, derive
    ``r`` from the same *seed* and salt, and encrypt every bit of ``U_0`` and of both labels of every key wire under
    both sides of its position in *table*.

    Returns:
        ``{"R": 32 B, "u0": the 2 |U_0| encrypted bits packed, "labels": the 4 * 128 m' encrypted bits packed}``.

    Raises:
        TypeError, ValueError: For malformed inputs (those of :func:`~pyfe4ai.primitives.garbling.garble`), a table
            of another length than :func:`table_points` keys, or a key that is not a canonical encoding or is the
            identity.
    """
    salt = bcfe_kem.instance_salt(pp_digest, ct_nonce, instance)
    n_u0, _, n_o, _ = u0_bits(circuit, mode)
    m_key = garbling.parse_circuit(circuit).m
    if not isinstance(table, (bytes, bytearray)) or len(table) != POINT_BYTES * table_points(n_u0, m_key):
        raise ValueError("the table must hold {} keys".format(table_points(n_u0, m_key)))
    g = garbling.garble(circuit, mode, salt, x, seed)
    r = bcfe_kem.ephemeral_scalar(salt, seed)
    big_r = eg._b(eg.mul_base(r))
    prefix = _prefix(pp_digest, ct_nonce, instance)

    def enc(pos: int, bit: int) -> int:
        raw = bytes(table[POINT_BYTES * pos:POINT_BYTES * (pos + 1)])
        if raw == IDENTITY:
            raise ValueError("public key {} of the instance is the identity".format(pos))
        pk = eg._ops().r255_decode(raw)
        return bit ^ nc_mask(prefix, pos, big_r, eg._b(eg.mul(pk, r)))

    u0 = _bits(g["tables"]) + garbling.unpack_bits(g["decode"], n_o) + _bits(g["data_active"])
    u0_ct = [enc(2 * p + s, bit) for p, bit in enumerate(u0) for s in (0, 1)]
    delta = int.from_bytes(g["delta"], "little")
    lab_ct = []
    for j in range(m_key):
        zero = int.from_bytes(g["key0"][16 * j:16 * (j + 1)], "little")
        for b in (0, 1):
            label = zero ^ (delta if b else 0)
            for p in range(LABEL_BITS):
                bit = (label >> p) & 1
                lab_ct.extend(enc(label_position(n_u0, j, b, p, s), bit) for s in (0, 1))
    return {"R": big_r, "u0": garbling.pack_bits(u0_ct, len(u0_ct)), "labels": garbling.pack_bits(lab_ct, len(lab_ct))}


def decrypt_instance(circuit: bytes, mode: str, pp_digest: bytes, ct_nonce: bytes, instance: int, R: bytes,
                     u0_ct: bytes, labels_ct: bytes, kappa, r_bits, scalars) -> bytes:
    """Decrypt a component with an instance key (the key bits *kappa*, the random bits *r_bits*, one secret scalar
    per position of :func:`key_positions`): open the bits of ``U_0`` and the labels of ``kappa``, then evaluate the
    garbling. Returns the packed output bits of ``G``; unrelated bits for a component of another key or instance.

    Raises:
        ValueError: For malformed inputs, ``R`` not a canonical encoding or the identity.
    """
    n_u0, t, n_o, n_labels = u0_bits(circuit, mode)
    m_key = garbling.parse_circuit(circuit).m
    point_r = eg._ops().r255_decode(R)
    if r255.equal(eg._t(point_r), r255.IDENTITY):
        raise ValueError("R is the identity")
    n_u0_ct, n_lab = 2 * n_u0, 4 * LABEL_BITS * m_key
    c0 = garbling.unpack_bits(u0_ct, n_u0_ct)
    c1 = garbling.unpack_bits(labels_ct, n_lab)
    positions = key_positions(n_u0, m_key, kappa, r_bits)
    if len(scalars) != len(positions):
        raise ValueError("one scalar per revealed position")
    prefix = _prefix(pp_digest, ct_nonce, instance)
    bits = []
    for pos, s in zip(positions, scalars):
        c = c0[pos] if pos < n_u0_ct else c1[pos - n_u0_ct]
        bits.append(c ^ nc_mask(prefix, pos, R, eg._b(eg.mul(point_r, s))))
    tb = LABEL_BITS * t
    tables = garbling.pack_bits(bits[:tb], tb)
    decode = garbling.pack_bits(bits[tb:tb + n_o], n_o)
    data_active = garbling.pack_bits(bits[tb + n_o:n_u0], n_u0 - tb - n_o)
    labels = bits[n_u0:]
    key_active = b"".join(garbling.pack_bits(labels[j * LABEL_BITS:(j + 1) * LABEL_BITS], LABEL_BITS)
                          for j in range(m_key))
    salt = bcfe_kem.instance_salt(pp_digest, ct_nonce, instance)
    return garbling.evaluate(circuit, mode, salt, tables, decode, key_active, data_active)
