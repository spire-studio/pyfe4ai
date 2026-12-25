"""
Stateless bounded-collusion functional encryption for circuits of bounded data degree (non-adaptive)
| From "Functional Encryption with Bounded Collusions via Multi-Party Computation"
| Published in: CRYPTO 2012 (ePrint 2012/521)
| By Sergey Gorbunov, Vinod Vaikuntanathan and Hoeteck Wee (GVW12), Sec. 5
| Over the single-key scheme of "Worry-Free Encryption: Functional Encryption with Public Keys"
| Published in: ACM CCS 2010
| By Amit Sahai and Hakan Seyalioglu (SS10), Sec. 3.3, with the half-gates garbling of ZRE15 (EUROCRYPT 2015)

* type:     public-key functional encryption for a public circuit ``C(w, x)``; a key fixes ``w``
* setting:  ristretto255 hashed ElGamal for the labels, SHAKE128 gate hash, shares in ``GF(2^k)``

**Construction.** GVW12 Sec. 5 ("BdFE", see :mod:`pyfe4ai.schemes.bcfe._gvw12`): ``N`` single-key instances, each
the single-key scheme of SS10 Sec. 3.3 exactly as a slot of ``bcfe/gc_ristretto255`` (``guard(G)`` garbled with
half-gates, the key-wire labels under hashed ElGamal, the guard bit of SS10 Sec. 3.2), but with both secret keys of
every position derived from the authority's master seed and every table fixed at setup. A key for ``w`` is the
single-key key of ``D t + 1`` instances (the set ``Gamma``) for ``G_{w,Delta}``; a ciphertext of ``x`` encrypts
polynomial shares of ``x`` (degree ``t``) and of zero (degree ``D t``) to all ``N`` instances; the key holder
interpolates ``C(w, x)``. ``Gamma``, ``Delta`` and the key are a deterministic function of ``w`` (a PRF keyed by the
authority), so the same ``w`` gets the same key (GVW12 Sec. 5.2, p. 18). The authority keeps no state after setup.

**What is proved, and what is not.** GVW12 Thm. 5.1 turns a 1-NA-SIM single-key scheme into a q-NA-SIM scheme for
functions of bounded degree; Thm. A.1 extends NA-SIM to many ciphertexts. The instance is 1-NA-SIM by a lemma of
our own that adapts the argument of ``bcfe/gc_ristretto255`` (random oracle model, the strong DH assumption in
ristretto255, the half-gates privacy with garbler-known data bits) to tables fixed at setup: one hybrid per table
position, so the bound grows with ``N (2m' + 1)``, unlike that scheme's. So the scheme is **(q, many)-NA-SIM**: a
coalition of at most ``q`` keys, **all issued before the first challenge ciphertext**, learns nothing beyond
``C(w_j, x)``, except with probability ``2^-stat_param`` over the combinatorial events (our bounds replace GVW12's
Lemma B.1, whose Chernoff step assumes the pairwise intersections mutually independent). The probability is per
coalition, chosen independently of the key sets of keys outside it (see *Read before use*). Not proved: keys issued after a ciphertext -- such a key
**does** decrypt the older ciphertext, but nothing is claimed for that ciphertext (the garbled tables are in the
clear; for adaptive security use ``bcfe/gvw12_ristretto255_adaptive``); coalitions of more than ``q`` keys (a
coalition of ``q + 1`` may recover ``x``: two keys in one instance reveal its garbling offset and so its shares,
and ``t + 1`` such instances give ``x``; the tests show it); malicious encryptors; side channels; quantum
adversaries. Status *experimental*: GVW12 Sec. 5 as written, with our parameter bounds, the multi-output extension
and the binary-field arithmetization; reviewed internally, not by outside reviewers.

Read before use:

* **Bounded-degree circuits only.** ``C`` is evaluated on shares in ``GF(2^k)``; its formal degree ``D`` in the data
  bits must be at most 16 and sets ``|Gamma| = D t + 1`` and the number of instances. Every library circuit
  (:mod:`pyfe4ai.circuits.library`) is far above (adders: degree 32 already for two 2-bit features); they are
  refused. General circuits need GVW12 Sec. 6, which is not implemented.
* **Sizes grow steeply with q.** ``N`` instances (at most ``O(D^2 q^4 sigma)`` as in GVW12; with our bounds about
  ``2.4 q^2 sigma`` for ``D = 1``), each with about ``1.8 q sigma`` zero-sharings; q = 2, D = 1: 45 instances at
  stat_param 40, 133 at 128. Every ciphertext holds one component per instance; ciphertexts grow faster than q^4 up to
  about q = 6. :meth:`~BCFEGVW12Ristretto255KeyGenerator.estimate` gives the exact numbers; the constructor refuses
  settings above ``max_bytes`` / ``max_group_ops``.
* **Keep the key sets and the PRF key secret.** The bound ``2^-stat_param`` holds for a coalition whose members are
  not chosen by looking at the key sets ``Gamma`` of other keys. An adversary who sees the ``Gamma`` of ``U`` keys
  (in their records, or in which components a decryptor fetches) and then corrupts ``q`` of them has a margin of
  about ``stat_param - log2 C(U, q)`` bits only; whoever holds the PRF key alone can search ``w`` offline for keys
  with colliding sets. Treat the PRF key as the master seed, and do not expose ``Gamma``.
* **Outputs are not authenticated.** Anyone who can modify a ciphertext can flip any output bit of every key holder
  without an error (here the decoding bits are in the clear); authenticate ciphertexts if that matters.
* **The key holder learns w** (as ``bcfe/gc_ristretto255``).
* **Classical security only** (harvest-now-decrypt-later), **honest encryptor** (as ``bcfe/gc_ristretto255``).
* **The master key opens everything.** ``msk.json`` holds the seed of every instance key and the PRF key.
"""

from __future__ import annotations

from pyfe4ai.schemes.bcfe import _gvw12 as core
from pyfe4ai.schemes.bcfe._gvw12_base import GVW12CryptoBase, GVW12KeyGeneratorBase

#: The scheme id.
SCHEME_ID = "bcfe/gvw12_ristretto255"


class BCFEGVW12Ristretto255KeyGenerator(GVW12KeyGeneratorBase):
    """The stateless authority of ``bcfe/gvw12_ristretto255``.

    Args:
        config: ``circuit`` (a :class:`~pyfe4ai.circuits.library.ParamCircuit` of data degree at most 16, required),
            ``q`` (the collusion bound, default 2), ``stat_param`` (default 40 under ``toy``, at least 128 under
            ``standard``), ``data_wires`` (``"hardwired"`` or ``"labels"``), ``max_bytes``, ``max_group_ops``,
            ``cache_dir``.

    Raises:
        FEConfigError: Without a circuit.
        FEValidationError: For an option out of range, a circuit of data degree above 16, or sizes above the limits.
    """

    SCHEME_ID = SCHEME_ID
    KIND = core.KIND_SS10
    KEM = "ristretto255-hashed-elgamal-v1"


class BCFEGVW12Ristretto255(GVW12CryptoBase):
    """Encryptor and decryptor of ``bcfe/gvw12_ristretto255``: ``BCFEGVW12Ristretto255({"keys": {"pp": pp}})``."""

    SCHEME_ID = SCHEME_ID
    KIND = core.KIND_SS10
