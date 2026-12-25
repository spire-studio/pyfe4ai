"""
Bounded-key functional encryption for boolean circuits with labels also under ML-KEM-768 (hybrid; not proved
post-quantum): ``bcfe/gc_ristretto255`` with a hybrid label KEM, hashed ElGamal over ristretto255 and ML-KEM-768
| From "Worry-Free Encryption: Functional Encryption with Public Keys" (SS10), ACM CCS 2010, Sec. 3.2 and 3.3
| With half-gates garbling (ZRE15) and ML-KEM (FIPS 203, August 2024)

* type:     public-key functional encryption for a public circuit ``C(w, x)``; a key fixes ``w``
* setting:  ristretto255 and ML-KEM-768 (the label KEM, ``kem = "ristretto255-mlkem768-hybrid-v1"``); SHAKE128
  gate hash

**Construction.** The scheme of :mod:`pyfe4ai.schemes.bcfe.gc_ristretto255` -- slots, issuance (h1, h2, h'),
deduplication, the cap, signed slot lists, the records and every check -- with one change: the label KEM
(:mod:`pyfe4ai.primitives.bcfe_hybrid_kem`). Every position of a slot's table holds a ristretto255 point *and* an
ML-KEM-768 encapsulation key; a key holds, per selected position, the scalar and the 64-byte ML-KEM seed; every
label is encrypted under both, its mask a random oracle of the two shared secrets (and of the ML-KEM ciphertext).
The unselected positions are hashed for both halves (h'): the point to the group, the ML-KEM key to a uniform
``t``, so neither half has a known secret key. Read the module documentation of ``bcfe/gc_ristretto255``: all of
it applies here, except the paragraph on quantum adversaries.

**What changes in the claims.** The labels stay hidden if *either* the strong Diffie-Hellman assumption in
ristretto255 *or* the security of ML-KEM-768 (Module-LWE) holds, so a quantum computer that breaks ristretto255
does not open a recorded ciphertext by that alone: the design addresses the harvest-now, decrypt-later threat of
``bcfe/gc_ristretto255``. It is not *proved* post-quantum: the argument is the project's own (the combiner of
Giacon, Heuer and Poettering, PKC 2018, and the uniform-``t`` step of the IND-CPA proof of K-PKE for the hashed
keys) in the *classical* random-oracle model; a quantum adversary queries the hashes in superposition, and a
quantum random-oracle argument is not written. Reviewed internally, not externally: status *experimental*. The
level is capped by the 128-bit labels and slot secrets: a quantum search (Grover) for a ciphertext's garbling
offset ``Delta`` takes about 2^64 steps (any key holder of the slot; with ``data_wires = "labels"`` anyone holding
the ciphertext), and one for a slot's ``k`` about 2^64 too (it would show ``w`` from the slot list): about
AES-128, not ML-KEM-768. What does not change: the slot list's signature (Ed25519: a quantum forger could sign a
forged slot list -- that needs a quantum computer at the time of the encryption, not later), the honest-encryptor
assumption, the key holder learning ``w``, keys before data, the bound ``max_keys``. The native code wipes its
copies of the secrets on a best-effort basis; the ``ml-kem`` crate does not wipe its internal copies, and its
interface with explicit randomness (``encapsulate_deterministic``, FIPS 203's internal functions) is used with
randomness derived from the component's seed. The crate (RustCrypto ``ml-kem`` 0.3.4) has not been independently
audited, as far as this project knows. The ML adapter takes the scheme from the public parameters: a data
owner gets these labels for sure only with the authority's key pinned.

**Cost.** Per position: an entry of 1216 bytes (32 + 1184) in the public parameters instead of 32, a label
ciphertext of 1104 bytes (an ML-KEM ciphertext and the masked label) instead of 16, a secret of 96 bytes in the
key instead of 32, and an ML-KEM encapsulation per label at encryption, a decapsulation per selected position at
decryption. For the 100-feature logistic regression with 16-bit words: about 4 MB of slot public keys and a
ciphertext component of about 4.6 MB per slot (``bcfe/gc_ristretto255``: 0.1 MB and 1.1 MB).

**Python and native.** The Python reference of ML-KEM-768 (:mod:`pyfe4ai.primitives.mlkem`, checked against
OpenSSL) and the native one (the ``ml-kem`` crate of RustCrypto) give the same bytes for the same randomness. The
Python reference is slow (milliseconds per ML-KEM operation) and not constant time: small circuits and tests.
"""

from __future__ import annotations

import os

from pyfe4ai import backend
from pyfe4ai.core import versions
from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.primitives import bcfe_hybrid_kem, bcfe_kem, mlkem
from pyfe4ai.schemes.bcfe import gc_ristretto255 as _base

#: The scheme id.
SCHEME_ID = "bcfe/gc_mlkem"
#: The label KEM marker (``kem``).
KEM = versions.BCFE_KEM_HYBRID


class HybridLabelKem(_base.LabelKem):
    """The label KEM of ``bcfe/gc_mlkem``: the backend operations ``bcfe_hybrid_*``."""

    def new_slot(self, setup_digest: bytes, slot_id: int, w: bytes, m: int) -> dict:
        return backend.ops().bcfe_hybrid_new_slot(setup_digest, slot_id, w, m=m)

    def place_slot(self, setup_digest: bytes, slot_id: int, w: bytes, holder: bytes, m: int) -> dict:
        return backend.ops().bcfe_hybrid_place_slot(setup_digest, slot_id, w, holder, m=m)

    def unselected_ok(self, setup_digest: bytes, slot_id: int, w: bytes, k: bytes, pks: bytes, m: int) -> bool:
        return backend.ops().bcfe_hybrid_unselected_ok(setup_digest, slot_id, w, k, pks, m=m)

    def encrypt_slot(self, *args) -> dict:
        return backend.ops().bcfe_hybrid_encrypt_slot(*args)

    def decrypt_slot(self, *args) -> bytes:
        return backend.ops().bcfe_hybrid_decrypt_slot(*args)

    def random_secret(self) -> bytes:
        """A fresh secret of one position: a scalar and a 64-byte ML-KEM seed, from the operating system."""
        return bcfe_kem.encode_scalar(_base._random_scalar()) + os.urandom(mlkem.SEED_BYTES)

    def entries(self, secrets: bytes) -> bytes:
        return backend.ops().bcfe_hybrid_entries(secrets)

    def pairwise_distinct(self, entries: list) -> bool:
        """The points pairwise distinct *and* the ML-KEM keys pairwise distinct: one repeated half at two selected
        positions would show ``w`` in the slot list, whatever the other half."""
        points = [e[:bcfe_hybrid_kem.POINT_BYTES] for e in entries]
        keys = [e[bcfe_hybrid_kem.POINT_BYTES:] for e in entries]
        return len(set(points)) == len(points) and len(set(keys)) == len(keys)

    def check_entry(self, entry: bytes, what: str) -> None:
        """A holder's entry: a point that decodes and is not the identity, and an ML-KEM-768 key that passes the
        modulus check of FIPS 203 (``FEValidationError`` otherwise)."""
        try:
            bcfe_hybrid_kem.check_entry(entry, what)
        except ValueError as exc:
            raise FEValidationError(str(exc)) from None


#: The label KEM of ``bcfe/gc_mlkem``.
MLKEM768_HYBRID_KEM = HybridLabelKem(SCHEME_ID, KEM, bcfe_hybrid_kem.ENTRY_BYTES, bcfe_hybrid_kem.SECRET_BYTES,
                                     bcfe_hybrid_kem.LABEL_CT_BYTES)


class BCFEGCMLKEMKeyGenerator(_base.BCFEGCRistretto255KeyGenerator):
    """The authority of ``bcfe/gc_mlkem``: as :class:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator`
    (options, issuance, the instance directory, the signed slot list), with the hybrid label KEM."""

    _KEM = MLKEM768_HYBRID_KEM


class BCFEGCMLKEMKeyHolder(_base.BCFEGCRistretto255KeyHolder):
    """The key holder of h2 for ``bcfe/gc_mlkem``: its secrets are a scalar and an ML-KEM-768 seed per position."""

    _KEM = MLKEM768_HYBRID_KEM


class BCFEGCMLKEM(_base.BCFEGCRistretto255):
    """Encryptor and decryptor of ``bcfe/gc_mlkem``: as :class:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255`
    (the crypto options ``authority_vk``, ``security_profile``, ``min_slot_list_version``), with the hybrid label
    KEM."""

    _KEM = MLKEM768_HYBRID_KEM
    _HOLDER = BCFEGCMLKEMKeyHolder
