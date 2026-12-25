"""Identities of the pairing identity-based IPFEs (``sife/ib_pairing_rom``, ``sife/ib_pairing``).

An identity is a ``str``. The key generator issues keys only for an identity
that the key centre of :mod:`pyfe4ai.ac` may add
(:func:`~pyfe4ai.ac.identity_directory.check_identity`: 1 to 256 characters,
NFC, no control, format, surrogate or unassigned code points); an encryptor
or a decryptor checks the weaker rule of :func:`identity_bytes` (a non-empty
``str`` of at most 256 characters with a UTF-8 form), which does not depend on
the Unicode database of the running Python. Both schemes put the identity in
their ciphertexts and keys, so a key of another identity is refused
(:func:`check_same_identity`) before any pairing.

The per-identity secrets of the key generators (the vector ``r_id`` of both
schemes) come from :func:`prf_scalars`: SHAKE-256 of a domain, the PRF key and
the identity, 64 bytes per scalar reduced mod the group order (statistical
distance at most ``count 2^-256`` from uniform per identity). Standard
library and :mod:`pyfe4ai.core.exceptions` only.
"""

from __future__ import annotations

import hashlib

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError

#: The longest identity, in characters (that of :mod:`pyfe4ai.ac.identity_directory`).
MAX_IDENTITY_LENGTH = 256
#: Bytes of a PRF key.
PRF_KEY_BYTES = 32


def identity_bytes(identity) -> bytes:
    """The UTF-8 bytes of *identity*, a ``str`` of 1 to :data:`MAX_IDENTITY_LENGTH` characters.

    Raises:
        FEValidationError: Otherwise (also for a ``str`` with a lone surrogate, which has no UTF-8 form).
    """
    if type(identity) is not str or not identity:
        raise FEValidationError("an identity is a non-empty str, got {}".format(type(identity).__name__))
    if len(identity) > MAX_IDENTITY_LENGTH:
        raise FEValidationError("an identity has at most {} characters".format(MAX_IDENTITY_LENGTH))
    try:
        return identity.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise FEValidationError("an identity must encode to UTF-8 (no lone surrogates)") from exc


def issuable_identity(identity) -> str:
    """*identity* if a key may be issued for it (the key centre's rule,
    :func:`~pyfe4ai.ac.identity_directory.check_identity`), else ``FEValidationError``."""
    from pyfe4ai.ac.identity_directory import check_identity  # pyfe4ai.ac imports the schemes: no cycle at import

    identity_bytes(identity)
    return check_identity(identity)


def length_prefixed(data: bytes) -> bytes:
    """``u32(len(data)) || data``, big-endian."""
    return len(data).to_bytes(4, "big") + data


def prf_scalars(domain: bytes, prf_key: bytes, identity: str, count: int, order: int) -> list[int]:
    """The *count* scalars mod *order* of ``SHAKE-256(domain || prf_key || u32(len) || identity)``, 64 bytes each.

    Raises:
        FEValidationError: For a PRF key that is not :data:`PRF_KEY_BYTES` bytes, or an identity
            :func:`identity_bytes` refuses.
    """
    if type(prf_key) is not bytes or len(prf_key) != PRF_KEY_BYTES:
        raise FEValidationError("a PRF key is {} bytes".format(PRF_KEY_BYTES))
    stream = hashlib.shake_256(domain + prf_key + length_prefixed(identity_bytes(identity))).digest(64 * count)
    return [int.from_bytes(stream[64 * i:64 * (i + 1)], "big") % order for i in range(count)]


def check_same_identity(ct_identity, key_identity) -> None:
    """Refuse a key of another identity than the ciphertext's.

    Raises:
        FEValidationError: If either identity is not a ``str``.
        FEKeyError: If they differ.
    """
    if type(ct_identity) is not str or type(key_identity) is not str:
        raise FEValidationError("the identities of a ciphertext and a key are str")
    if ct_identity != key_identity:
        raise FEKeyError("the functional key is for another identity than the ciphertext")
