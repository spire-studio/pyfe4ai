"""
Stateless bounded-collusion functional encryption for circuits of bounded data degree (adaptive, one ciphertext)
| From "Functional Encryption with Bounded Collusions via Multi-Party Computation"
| Published in: CRYPTO 2012 (ePrint 2012/521)
| By Sergey Gorbunov, Vinod Vaikuntanathan and Hoeteck Wee (GVW12), Sec. 5 over Sec. 4.1-4.3
| With the half-gates garbling of ZRE15 (EUROCRYPT 2015)

* type:     public-key functional encryption for a public circuit ``C(w, x)``; a key fixes ``w``
* setting:  ristretto255 hashed ElGamal on single bits (non-committing), SHAKE128 gate hash, shares in ``GF(2^k)``

**Construction.** GVW12 Sec. 5 as in ``bcfe/gvw12_ristretto255`` (see :mod:`pyfe4ai.schemes.bcfe._gvw12`), but every
instance is the single-key scheme of GVW12 Sec. 4.3: the *whole* randomized encoding of ``G`` -- the garbled tables,
the decoding bits and, for every key bit, the labels of both its values -- is encrypted with the non-committing
encryption of Sec. 4.1: every bit twice, under the two public keys of its position, and a key reveals a random bit
``r`` and the secret key of side ``r``. The labels of key bit ``j`` follow Sec. 4.2 (one such encryption per value;
a key opens the one of its value ``w_j``); the tables, which do not depend on the key, form one more component under
Sec. 4.1 directly (two encryptions per bit instead of four, the same proof). There is no guard bit: an instance that
never gets a key hides everything under encryption. The random bits ``r`` come from the PRF on ``w``, so the same
``w`` gets the same key.

**What is proved, and what is not.** GVW12 Sec. 4.3 is 1-AD-SIM (the proof is sketched on p. 16; read with the
simulator explaining the non-committing ciphertexts after the key query, the selective half-gates privacy is
enough), and Thm. 5.1 turns it into **(q, one)-AD-SIM** (with its hybrid reordered for keys after the
ciphertext: the printed simulator needs a key's function at ciphertext time); by Thm. A.2 and A.3 the scheme is
**(q, many)-AD-IND**:
keys may be issued before or after the ciphertexts, and a coalition of at most ``q`` keys cannot tell apart
ciphertexts of messages on which their functions agree (in the random oracle model, under the strong DH assumption
in ristretto255, except with probability ``2^-stat_param`` over the combinatorial events, per coalition as for
``bcfe/gvw12_ristretto255``). Simulation security for many ciphertexts with adaptive keys is impossible in general
(Boneh, Sahai and Waters, TCC 2011, in the standard model; GVW12 Fig. 1) and not claimed here. Not proved:
coalitions of more than ``q`` keys (as ``bcfe/gvw12_ristretto255``), malicious encryptors, side channels, quantum
adversaries. Status *experimental*, as ``bcfe/gvw12_ristretto255``.

Read before use: everything of ``bcfe/gvw12_ristretto255``, and

* **It is very large.** Every garbled-table bit costs two bit encryptions (one variable-base scalar multiplication
  each) and two public keys; every key bit 512 of each; a key holds one 32-byte secret key per revealed bit. Even the
  toy circuits of the tests need millions of scalar multiplications per ciphertext at stat_param 40;
  :meth:`~BCFEGVW12Ristretto255AdaptiveKeyGenerator.estimate` gives the numbers.
* **Outputs are not authenticated here either.** The bit encryption is malleable: flipping both side ciphertexts of a
  bit flips the bit whichever side a key opens, so anyone who can modify a ciphertext can flip outputs without an
  error.
"""

from __future__ import annotations

from pyfe4ai.core import versions
from pyfe4ai.schemes.bcfe import _gvw12 as core
from pyfe4ai.schemes.bcfe._gvw12_base import GVW12CryptoBase, GVW12KeyGeneratorBase

#: The scheme id.
SCHEME_ID = "bcfe/gvw12_ristretto255_adaptive"


class BCFEGVW12Ristretto255AdaptiveKeyGenerator(GVW12KeyGeneratorBase):
    """The stateless authority of ``bcfe/gvw12_ristretto255_adaptive`` (the options of
    :class:`~pyfe4ai.schemes.bcfe.gvw12_ristretto255.BCFEGVW12Ristretto255KeyGenerator`)."""

    SCHEME_ID = SCHEME_ID
    KIND = core.KIND_GVW12
    KEM = versions.GVW12_KEM_NC


class BCFEGVW12Ristretto255Adaptive(GVW12CryptoBase):
    """Encryptor and decryptor of ``bcfe/gvw12_ristretto255_adaptive``."""

    SCHEME_ID = SCHEME_ID
    KIND = core.KIND_GVW12
