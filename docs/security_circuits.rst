Circuit FE in detail
====================

The security arguments of the ``bcfe`` schemes, with their bounds and every
condition of use. The conclusions are on :doc:`security`
(:ref:`bcfe-security`, :ref:`bounded-collusion-fe-gvw12`); all four schemes are
*experimental*.

.. _bcfe-details:

Bounded-key schemes: gc_ristretto255 and gc_mlkem
-------------------------------------------------

``bcfe/gc_ristretto255`` (:doc:`api/bcfe`) is **experimental** and
**adapted**. It follows the single-key scheme of Sahai and Seyalioglu (SS10,
ACM CCS 2010, Sec. 3.2 and 3.3) with the half-gates garbling of Zahur,
Rosulek and Evans (ZRE15, EUROCRYPT 2015, Fig. 2), with changes of its own:
one instance (*slot*) per issued function, the data bits folded into the
garbling by default (``data_wires = "hardwired"``), the public keys of the
unselected positions hashed to the group, and an instance salt in the gate
hash. Its security argument is the project's own, written for this scheme
and reviewed internally twice; no external review.

*What is claimed.* IND security in the random-oracle model -- for the gate
hash, the hash that masks the labels and the hash to the group -- under the
strong Diffie-Hellman assumption in ristretto255 (Abdalla, Bellare and
Rogaway, CT-RSA 2001). The adversary chooses the functions of the keys
adaptively, corrupts key holders, registers public keys of its own as a key
holder of ``key_mode = "h2"`` and sees any number of challenge ciphertexts;
it cannot tell which of two inputs ``x0``, ``x1`` was encrypted as long as
every key it holds gives the same result on both, ``C(w, x0) = C(w, x1)``,
for every challenge encrypted to that key's slot. A slot made after a
ciphertext has no component in it, so its key puts no condition on that
ciphertext. Both data-wire modes are covered: ``"labels"`` is SS10's form,
to which the half-gates argument of ZRE15 applies directly; the default
``"hardwired"`` rests on a lemma of the project's own argument, for gates with
one input the garbler knows.

*The concrete bound.* The advantage is at most ``(1 + max_keys)`` times that
of strong DH, plus about ``q / 2^127`` for an adversary of ``q`` hash
queries (the chance that one of them hits a label offset of the garbling),
plus negligible terms (an ephemeral key guessed in advance, two ciphertexts
with one nonce). The main term grows with neither the circuit nor the
number of ciphertexts. Under the usual estimates
-- strong DH as hard as in the generic group of order about ``2^252``, and
running time equal to the number of hash queries -- a 16-bit linear model
with ``2^30`` ciphertexts and 64 slots comes to a bound of about ``2^-61``
for an adversary of ``2^64`` operations and about ``2^-45`` for one of
``2^80``. The limit is the 128-bit label itself (127 random bits of the
offset), whatever the circuit and the ciphertexts. These are estimates in
the models above, not a theorem, and the scheme is not called "128-bit
secure". Longer labels would tighten the bound, at the cost of larger
tables; ``label_bits`` takes 128 only.

*Read before use:*

* **Total issuance bounded by** ``max_keys``. Every distinct (requester,
  function) takes a slot, up to ``max_keys`` slots, and a ciphertext holds
  one component per slot it is encrypted to. This is a bound on the keys
  issued in all, *not* the collusion-bounded notion of Gorbunov,
  Vaikuntanathan and Wee (GVW12, CRYPTO 2012) or of Ananth and
  Vaikuntanathan (AV19, TCC 2019): any number of the issued keys may collude.
* **Keys decrypt only ciphertexts made after their slot existed.** A key
  issued later has no component in an earlier ciphertext
  (:class:`~pyfe4ai.core.exceptions.FEKeyError`, saying so); the data must be
  encrypted again under the new public parameters.
* **The key holder learns its own** ``w``: no function privacy. The key
  carries ``w``, and the authority sees it at issuance. The scheme hides
  ``x`` from the key holders (they learn ``C(w, x)``) and ``w`` from the
  encryptors (the slot list does not show it).
* **Classical security only: harvest now, decrypt later** (``bcfe/gc_ristretto255``).
  The labels are encrypted with hashed ElGamal over ristretto255: a ciphertext
  recorded today gives ``x`` up to a future quantum computer.
  ``bcfe/gc_mlkem`` encrypts every label under ristretto255 *and*
  ML-KEM-768 (FIPS 203), the mask a random oracle of both shared secrets: the
  labels stay hidden if either strong Diffie-Hellman or ML-KEM-768 holds (the
  combiner of Giacon, Heuer and Poettering, PKC 2018, in the random-oracle
  model; the unselected ML-KEM keys have a uniform ``t``, against which an
  encapsulation hides its message under Module-LWE). That argument is the
  project's own and is in the *classical* random-oracle model: against a
  quantum adversary, which can query the hashes in superposition, a
  quantum random-oracle argument would be needed, and it is not written. So
  ``bcfe/gc_mlkem`` is designed against harvest now, decrypt later, not
  proved post-quantum. What stays classical in both schemes: the slot list's
  signature (Ed25519; a forgery needs a quantum computer while encryptors
  still accept the key, not later). And the labels are 128 bits: a quantum
  search (Grover) for a ciphertext's garbling offset ``Delta`` takes about
  2^64 steps, open to any key holder of the slot and, with ``data_wires =
  "labels"``, to anyone holding the ciphertext (the data labels are in it),
  and one for the slot secret ``k`` (128 bits) about 2^64 steps too, which
  would show ``w`` from the public slot list. The post-quantum level of
  ``bcfe/gc_mlkem`` is therefore about that of AES-128, not of ML-KEM-768.
  The price is size: about four times the ciphertext and forty times the slot
  public keys.
* **Honest encryptor assumed.** A malicious encryptor can (1) garble another
  circuit, so that a key holder's result is any function of ``w`` it likes,
  which leaks ``w`` once the result is published or returned to it; (2)
  cause a selective failure, a bad label at one position, and learn a bit of
  ``w`` from whether the decryption works; (3) use a different ``x`` for each
  slot, so that the results of the key holders disagree. In particular the
  results are **not authenticated**: an encryptor can make a key holder's
  result any value it likes (a constant function of ``w``: it sets the
  output gates' tables and decoding bits), with no error, so a decision
  computed from a ciphertext (a credit approval, a classification) is only
  as good as the encryptor's honesty -- do not use one against the
  encryptor's interest unless the encryptor is trusted. The library
  reports every failure inside a component as one error
  (:class:`~pyfe4ai.core.exceptions.FESchemeError` with
  :data:`~pyfe4ai.schemes.bcfe.gc_ristretto255.DECRYPTION_FAILED`, whatever
  the cause). Do not send results, or whether a decryption worked, back to
  an encryptor, and do not publish raw results; take ciphertexts from
  encryptors you trust. Nothing detects (3).
* **The library cannot authenticate requester ids.** The deduplication is
  per ``requester``: the same requester asking again for the same ``w`` gets
  the same key (h1, with ``keep_issued_keys``) or, for the same request, the
  same grant (h2),
  another requester a slot of its own, and once ``max_keys`` slots exist
  every request gets the same error, so that the deduplication tells nothing
  about the functions of others. This holds only if callers pass an id that
  they have authenticated: with an id anyone can claim, a requester takes
  another's key (h1, with ``keep_issued_keys``) or tests whether another
  requester holds a key for a given ``w``.
* **The issuance policy is the authority's decision, not cryptographic
  access control.** ``issuance_policy`` is evaluated by the authority on the
  attributes the caller passes, before any slot is taken. The public slot
  record carries the digest of the policy; the digest of the attribute set
  stays in the authority's private record for its audit (unsalted, a public
  copy would let anyone test guesses of a requester's attributes). It
  decides whom the authority builds a slot for; it is as good as the
  authority and the attributes it is given. The cryptography enforces only
  that a key computes ``C(w, .)``; no ciphertext carries a policy.
* **Pin the authority's key: the slot list is signed.** An encryptor
  encrypts to every slot of the slot list it holds (or to those it selects,
  ``encrypt(x, slots=...)``), so a forged slot list, with a slot whose
  secret keys the forger knows, would give ``x`` to the forger. The
  authority signs every version of its slot list with an Ed25519 key of the
  instance (RFC 8032, strict verification; records of ``bcfe_version`` 2),
  binding the setup, the version and the pp digest, which covers every slot
  in order. An encryptor that pins the authority's key
  (``config["authority_vk"]``, the key generator's ``verification_key``,
  obtained once over a channel it trusts) refuses a slot list that is
  unsigned, signed by another key, changed, reordered, cut or added to, older
  than one it already encrypted to (rolled back), or not an extension of it
  (the authority's state forked). Without a pinned key the signature is
  checked against the key the public parameters carry, which a forger
  replaces along with the list: under ``security_profile = "standard"`` the
  encryptor refuses, under ``toy`` it warns
  (:class:`~pyfe4ai.core.exceptions.FESecurityWarning`). A genuine older list
  replayed to a fresh encryptor lists only genuine slots (later key holders
  cannot decrypt; nobody else gains ``x``): set ``min_slot_list_version``
  where that matters (it binds only with a pinned key). The rolled-back and
  forked checks are against the object's own history: a fresh encryptor, or
  one in another process, has none. The signature authenticates the
  authority's list against whoever stores or carries it, not against
  whoever holds the signing key: the authority, or anyone with a copy or a
  backup of its directory, can sign a slot whose every secret key it knows,
  and then reads every ``x`` encrypted to that list. Keep ``signing.json``
  like the master key; it cannot be rotated within an instance (after a
  compromise, set up a new instance and pin its key). Unsigned lists of the first version
  (``bcfe_version`` 1) are still read; an encryption to one is refused under
  ``standard`` or with a pinned key, and warns under ``toy``. Ed25519 is not
  post-quantum, but a forgery only helps while encryptors still accept the
  key.
* **The authority.** With h1 it keeps every key it issued by default
  (``keep_issued_keys``) and can decrypt those slots; its directory holds
  them and the slot secrets: keep it as a master key. With h2 it never sees
  the holder's secret keys and cannot decrypt the holder's slot on its own.
  No secret key of an unselected position exists in either mode, so for a
  slot made by the issuance the authority and a key holder together cannot
  open a second set of labels; the authority can still make slots for any
  ``w`` it likes, up to ``max_keys`` and to the slots the encryptors select,
  and whoever holds its signing key can sign a slot of its own (see above).
* **One copy of the authority's directory in use.** The bound on the keys
  issued holds per directory: two copies of it (a second host, a backup
  restored while the original goes on) each issue up to ``max_keys`` slots
  and hand out the same slot ids again. Each slot list still holds at most
  ``max_keys`` slots and each slot one key, so what a ciphertext reveals is
  bounded as before, but the count of keys issued in all is not. Issue from
  one copy only, and keep the directory free of macOS ACLs (the library reads
  the mode bits only; see :doc:`api/bcfe`, "Issuance").
* **Not constant-time.** The Python backend makes no constant-time claim and
  cannot wipe its copies of secrets. The native implementation selects by
  the bits of ``w`` and ``x`` with masks, draws its randomness from the
  operating system and wipes ``Delta``, the seeds, ``r`` and the labels
  (``bcfe/gc_mlkem``'s ML-KEM half: best effort, the ``ml-kem`` crate does
  not wipe its internal copies, and the timing measurements below cover the
  classical code only). Its
  timing was measured on an Apple M4 Max (:ref:`side-channels`): the garbling with
  ``x`` or the seed secret, by the core's harness, and the slot tables chosen
  by ``w``, the label encryption and the decryption, from Python; no mean
  differed beyond the control or the A/A twin. Without the processor's
  data-independent-timing mode, the shape of the garbling's time
  distribution depended on the seed secret (its means within the control);
  the native garbling sets that mode where the processor has it (DIT, on
  aarch64), and with it the same tests on that machine were clean (an Apple
  M2 Max was clean without it). On an x86-64 server, which has no such mode,
  one of three seed pairs flagged in the same tests, its means within the
  control. The mechanism was not found, and whether the dependence could be exploited was not evaluated
  (see :ref:`side-channels`).
  That is evidence for these paths, not a guarantee; the scalar
  multiplications of curve25519-dalek were not checked here.

* **The ML inference adapter** (:mod:`pyfe4ai.ml.circuit_inference`:
  ``CircuitModel``, ``issue_model_key``, ``encrypt_model_input``,
  ``predict``) adds no cryptography: it builds the circuit of a small model
  and rounds float weights and features to fixed point. Its claims are the
  scheme's: a key holder learns ``C(w, x)`` for the ``w`` of each of its keys
  and each ciphertext encrypted to that slot, and nothing more about the
  features than those values determine. That is "only the prediction" only
  for a genuine model: the circuit fixes the architecture, not the weights.
  Crafted weights read features out (one key of a linear classifier over 256
  classes can return a feature exactly), and one requester may hold one slot
  per distinct ``w`` up to ``max_keys``, each giving its own value on every
  ciphertext encrypted to it. The data owner cannot see ``w``; only the
  authority can vet the weights it issues (the issuance policy sees
  attributes, not ``w``), and the data owner should encrypt to the slots it
  accepts only (``slots=``, by slot id, with the ``pp_digest`` pinned). The
  data owner learns nothing about the weights. The authority sees the
  quantized weights at issuance (both modes) and can always obtain the
  predictions: with h1 it made the key (``keep_issued_keys=False`` is a
  promise), with h2 it can issue itself a slot of the same ``w``, which a
  ciphertext encrypted to every slot (the default) also reaches. The
  predictions are not authenticated (see *Honest encryptor assumed*): a data
  owner can force any class. ``ModelInputEncryptor`` keeps the slot list's
  history across encryptions; ``encrypt_model_input`` builds a fresh
  encryptor per call (only ``min_slot_list_version`` carries over). The sizes rule out large models
  (about 295 MB per slot for 784-128-10 with 8-bit words). It is **not for federated
  aggregation**: a ciphertext is one data owner's ``x``, nothing aggregates
  across ciphertexts, and a key must exist before the data it opens
  (:class:`~pyfe4ai.ml.FESchemeWrapper` refuses ``bcfe`` for that reason).

Not covered by the argument: simulation security, the secrecy of ``w`` from
its key holder, a malicious encryptor, side channels and quantum adversaries
(``bcfe/gc_mlkem``: the labels' hybrid encryption with ML-KEM-768 is designed
against them, but its argument is in the classical random-oracle model only;
see *Classical security only* above).
The argument assumes the true slot list at the encryptor; the signed slot
list with a pinned key is how the encryptor gets it (its security is that
of Ed25519, outside the argument).

.. _gvw12-details:

Bounded-collusion schemes: GVW12
--------------------------------

``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive``
(:doc:`api/bcfe`) are **experimental** and **adapted** reference prototypes of
the bounded-collusion FE of Gorbunov, Vaikuntanathan and Wee ("Functional
Encryption with Bounded Collusions via Multi-Party Computation", CRYPTO 2012,
GVW12), Sec. 5: ``N`` single-key instances; a key for ``w`` is the single-key
key of ``D t + 1`` of them (the set ``Gamma``) for ``C(w, .)`` plus a
re-randomizing sum of zero-sharings (the set ``Delta``); a ciphertext encrypts
polynomial shares of ``x`` to all ``N``. The authority keeps no state after
setup (a master seed and a PRF key), issues any number of keys, and issues the
same key for the same ``w`` (GVW12 Sec. 5.2: a PRF on the function).

*What is claimed.* A coalition of at most ``q`` keys (the option ``q``)
learns nothing beyond the outputs ``C(w_j, x)`` of its keys, except with
probability ``2^-stat_param`` over the choice of the key sets, in the
random-oracle model under the strong Diffie-Hellman assumption in
ristretto255. The probability is per coalition: it holds for a coalition whose
members are not chosen by looking at the key sets of other keys (see *Not
covered*).

* ``bcfe/gvw12_ristretto255`` -- single-key instances of Sahai and Seyalioglu
  (SS10 Sec. 3.3, the slot of ``bcfe/gc_ristretto255`` with its guard bit),
  which are 1-NA-SIM by an adaptation of the argument of
  :ref:`bcfe-details` to tables fixed at setup (both secret keys of every
  position exist before the key query, so the reduction goes one table
  position at a time and the bound grows with ``N (2m' + 1)``, ``m' = m + S``
  the key bits of an instance, unlike that scheme's). GVW12 Thm. 5.1
  makes the scheme q-NA-SIM and Thm. A.1 extends it to many ciphertexts:
  **(q, many)-NA-SIM**, with **every key issued before the first challenge
  ciphertext**. A key issued later decrypts older ciphertexts as well (the
  instance tables are fixed at setup), but nothing is claimed for those
  ciphertexts: their garbled tables are in the clear.
* ``bcfe/gvw12_ristretto255_adaptive`` -- single-key instances of GVW12
  Sec. 4.3: the whole randomized encoding (garbled tables, decoding bits, the
  labels of both values of every key bit) under the non-committing encryption
  of Sec. 4.1 (every bit encrypted under two public keys; a key reveals a
  random side and its secret key). Sec. 4.3 is 1-AD-SIM, so Thm. 5.1 gives
  **(q, one)-AD-SIM** -- with its hybrid reordered for keys after the
  ciphertext, since the printed simulator and its first game need a key's
  function at ciphertext time -- and Thm. A.2 and A.3 give
  **(q, many)-AD-IND**: keys may come before or after the ciphertexts.
  Simulation security with keys after many ciphertexts is impossible in
  general (Boneh, Sahai and Waters, TCC 2011, in the standard model) and not
  claimed here.

*What is the project's own.* The parameters: GVW12 sets ``t = Theta(q^2 kappa)``, ``N =
Theta(D^2 q^2 t)`` asymptotically and proves the bound on the pairwise
intersections of the key sets (Lemma B.1) by treating the intersections as
independent, which they are not; the schemes take the smallest ``N`` that an
exact bound reaches (the hypergeometric tail for ``q = 2``; for larger ``q`` a
Chernoff bound over the key sets added one by one, each intersection
dominated by a binomial in the convex order), and for the zero-sharings the
exact union bound of the condition the simulator uses (each ``Delta_j`` has
an element of none of the earlier ones). The arithmetization: ``C`` is a
boolean circuit evaluated on shares in ``GF(2^k)`` (XOR is ``+``, AND is
``*``); ``D`` is its formal degree in the data bits. Several outputs share
``Gamma`` and ``Delta`` with separate zero-sharings. In the adaptive scheme the
part of the encoding that does not depend on the key forms one more Sec. 4.1
component (two bit encryptions per bit, where GVW12's decomposition into
Sec. 4.2 components needs four). The construction note with every step and
whether it was checked is the project's own; the schemes were reviewed
internally, not externally.

*Not covered:* coalitions of more than ``q`` keys -- two keys in one
instance reveal its garbling offset and so its shares, and ``t + 1`` such
instances give ``x`` (``tests/bcfe/test_gvw12.py`` recovers ``x`` with more
than ``q`` keys); circuits of data degree above 16 (refused; general circuits
need GVW12 Sec. 6, constant-degree randomized encodings, not implemented);
malicious encryptors (as :ref:`bcfe-details`); the secrecy of ``w`` from
its key holder; side channels; quantum adversaries. The master key (the seed
of every instance key) decrypts everything. A coalition chosen after seeing
the key sets ``Gamma`` of other keys: from ``U`` keys whose sets it sees, an
adversary corrupting ``q`` has a margin of about ``stat_param - log2 C(U, q)``
bits only (``q = 2``, ``stat_param = 40``: 21 bits at ``U = 2^10``, 1 bit at
``2^20``; at 128: 109 and 89 bits) -- the sets are in the key records and in
which components a decryptor fetches, so keep them confidential; whoever
holds the PRF key alone can search ``w`` offline for keys with colliding sets,
so the PRF key is as sensitive as the master seed. Integrity: outputs are not
authenticated, and anyone who can modify a ciphertext can flip any output bit
of every key holder without an error (a random corruption is caught only when
the interpolated value is not a bit); authenticate ciphertexts if that
matters.

.. list-table:: The three bounded schemes of the family
   :header-rows: 1
   :widths: 22 26 26 26

   * -
     - ``bcfe/gc_ristretto255``
     - ``bcfe/gvw12_ristretto255``
     - ``bcfe/gvw12_ristretto255_adaptive``
   * - Bound
     - keys issued in all (``max_keys``); any number may collude
     - coalitions of at most ``q`` keys; any number issued
     - coalitions of at most ``q`` keys; any number issued
   * - Authority state
     - slot list, deduplication, cap (stateful)
     - master seed and PRF key only (stateless)
     - master seed and PRF key only (stateless)
   * - Keys after a ciphertext
     - cannot decrypt it (no component)
     - decrypt it, no claim for it
     - decrypt it, covered (AD-IND)
   * - Notion
     - IND, many ciphertexts, adaptive keys
     - (q, many)-NA-SIM
     - (q, one)-AD-SIM, (q, many)-AD-IND
   * - Circuits
     - any (library circuits)
     - data degree at most 16
     - data degree at most 16
   * - Ciphertext
     - one slot per issued key
     - ``N`` instances (at most ``O(D^2 q^4 stat_param)`` as in GVW12; with the project's bounds about ``2.4 q^2 stat_param`` for ``D = 1``), each with about ``1.8 q stat_param`` zero-sharings
     - as the non-adaptive one, each instance about 256 times larger
   * - Logistic regression, 100 features, 16 bits
     - 1.29 MB per slot
     - refused (data degree above ``10^9``)
     - refused

*Not recommended for federated learning.* Neither scheme has an ML adapter.
The functions of federated learning are inner products (aggregation) or
models of high degree in the data (a logistic-regression decision already has
a formal degree above ``10^9``, and the 2-feature, 2-bit library circuit
32), so they are either served better by the inner-product schemes (unbounded
collusions, small ciphertexts) or out of the reach of GVW12 Sec. 5. The sizes
grow faster than ``q^4`` up to about ``q = 6``: a parity of two bits takes 0.28 MB per ciphertext at
``q = 2`` and 9.8 MB at ``q = 3`` (``stat_param = 40``; 45 and 420
instances), 2.9 MB and 111 MB at ``stat_param = 128``. And the issuance pattern of ML -- a key
per model, per round or per client, issued for months -- makes the number of
keys that might collude grow without a bound that one could fix at setup.
The schemes are kept as the library's reference implementation of the
bounded-collusion notion, and to measure what it costs.
