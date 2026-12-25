Threat model
============

Who is trusted, what each family reveals by design, and what is out of
scope, for every scheme of the library. The next section is the library's list
of trust assumptions. The rest gathers what :doc:`security`, :doc:`choosing`
and the registry notes (:func:`~pyfe4ai.core.status.get_scheme_status`) say in
detail. Where the two differ on a scheme, :doc:`security` takes precedence.

PyFE4AI is a research library and has not been externally audited.

.. _threat-model-in-brief:

In brief
--------

What every scheme assumes, whatever its family:

* **The key authority is trusted.** The key generator holds the master secret key
  and, in the multi-input and multi-client schemes, every client's encryption
  key. This holds for the decentralized schemes too, whose setup one key
  generator runs in one process, the pairwise zero-sum secrets included; for the
  dealer of the threshold key issuance (once, before it discards everything); and
  for the authority of the ``bcfe`` schemes.
* **Functional encryption reveals function values by design.** The holder of
  a key for ``y`` learns ``<x, y>`` (or ``x^T F y``, or ``C(w, x)``); keys
  for several ``y`` and one ``x`` give the projection of ``x`` on the span of
  those ``y``. Which keys to issue is the deployment's decision.
* **Records are not authenticated.** Ciphertexts are malleable, and
  ``pp_binding`` and ``pp_digest`` are digests, not signatures. The integrity and
  authenticity of keys, ciphertexts and public parameters, and authenticated,
  confidential channels between parties, are the application's. Exception: the
  slot list of ``bcfe/gc_ristretto255`` and ``bcfe/gc_mlkem`` is signed by its
  authority (Ed25519), and an encryptor that pins the authority's key encrypts
  only to a slot list signed under it.
* **Servers are honest-but-curious, or corrupted below their threshold.**
  Fewer than ``t`` decryption servers learn nothing beyond the result, but a
  partial decryption carries no proof of correctness, so one deviating server can
  change the result unnoticed. The threshold key issuance assumes fewer than its
  threshold of key servers corrupted, chosen in advance.
* **Callers keep the one-time rules.** A client encrypts one input per label, and
  under a label whose ciphertexts a key decrypts, every client with a nonzero
  weight in that key encrypts (:ref:`complete-labels`). A precomputation is used
  once. The ``bcfe`` schemes assume an honest encryptor. Most scheme classes do
  not check the first two rules (the servers of ``mcfe/ring_lwe_threshold``
  check the second); the ML adapter's default policy checks both.
* **One copy of a stateful authority.** An authority that keeps state (the slot
  list of the bounded-key ``bcfe`` schemes, the records of the key servers, the
  identities of the identity directory's key centre) and the dealer of the
  threshold key issuance run from one copy at a time. The key servers, the dealer
  and the key centre refuse ``copy``, ``deepcopy`` and pickle, but a child forked
  from the dealer's or the key centre's process holds a second copy that goes on
  by itself (a key server's copy refuses to issue): keep one object, in one
  process.
* **Parameters.** The default ``toy`` profile is not secure; ``standard``
  aims at 128 bits of classical security (the pairing schemes on BLS12-381
  at about 120 to 126).
* **Side channels.** Only the native paths listed in :ref:`side-channels`
  were checked; the Python layer and the BLS12-381 scalar multiplication are
  not constant-time.
* **The ML adapter plays every role in one trust domain**, for experiments
  only.
* **Not covered:** chosen-ciphertext attacks and tampering, malicious
  authorities, side channels, pickles from untrusted sources, and quantum
  adversaries for every scheme that is not built on LWE or Ring-LWE
  (`Out of scope for the whole library`_).

Roles
-----

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Role
     - In the library
     - Secrets held
   * - Key authority
     - a key generator object (``*KeyGenerator``), its ``setup()``
     - the master secret key; in MIFE and MCFE every client's encryption
       key; in the threshold schemes the whole functional key before it is
       shared
   * - Encryptor (client)
     - a crypto object with ``sk``; in the public-key schemes anyone with the
       public parameters
     - its plaintext, its encryption key (MIFE, MCFE), the randomness of the
       encryption
   * - Key holder (decryptor)
     - a crypto object with a functional key
     - the functional key
   * - Decryption server (threshold)
     - the caller of ``share_decrypt``
     - one share of a functional key
   * - Combiner (threshold), key combiner (decentralized)
     - the callers of ``combine_decrypt`` and
       ``combine_function_decryption_key_share``
     - none (a combiner of key shares holds the combined key and becomes a
       key holder)
   * - Parameter cache
     - the files under ``cache_dir``
     - no secret (the DCR moduli of ``standard`` are not cached), but its
       integrity matters
   * - Storage and network
     - the application
     - none; it sees every record

Assumptions
-----------

The guarantees below hold only while all of these hold.

.. list-table::
   :header-rows: 1
   :widths: 8 92

   * - No.
     - Assumption
   * - A-1
     - The operating system's random source is available and unpredictable
       (``os.urandom``, ``getentropy``; the native ChaCha20 generator draws
       a seed from it for every call).
   * - A-2
     - Only trusted parties can write to the parameter cache directory.
   * - A-3
     - The key authority runs the setup honestly and keeps the master secret
       key.
   * - A-4
     - Callers keep the usage rules: one ciphertext per client and label;
       under a label that a key opens, a ciphertext of every client with a
       nonzero weight in the key (:ref:`complete-labels`); one use per
       precomputation. The encryptors of the ``bcfe`` schemes are honest.
   * - A-5
     - The application keeps records intact in storage and in transit (the
       library authenticates neither ciphertexts nor keys).
   * - A-6
     - ``security_profile="standard"`` is used; ``toy`` is for functional and
       performance experiments.
   * - A-7
     - In a threshold deployment the servers run in separate trust domains,
       and fewer than ``t`` of them are corrupted.
   * - A-8
     - A stateful authority (the slot list of ``bcfe/gc_ristretto255`` and
       ``bcfe/gc_mlkem``, the key servers and the dealer of the threshold key issuance, the key
       centre of the identity directory) runs from one copy of its state at a
       time: never two copies issuing at once (a forked child is a second
       copy), and after a backup is restored only that copy goes on.

Out of scope for the whole library
----------------------------------

* **Integrity under active attack:** chosen-ciphertext attacks, tampered
  ciphertexts, forged records.
* **Malicious key authorities and malicious threshold servers** (a partial
  decryption carries no proof of correctness).
* **Side channels** beyond the paths of :ref:`side-channels`: the Python
  layer (CPython integers, gmpy2), the BLS12-381 scalar multiplication, the
  length of the decimal encodings of records; power, electromagnetic and
  fault attacks.
* **Denial of service:** input validation reduces crashes, but no resource
  bound is promised.
* **Pickles from untrusted sources:** a pickle can run any code, and pickles
  are not compatible across versions (:doc:`compatibility`).
* **Erasing keys from memory:** Python objects cannot be wiped reliably; the
  native core overwrites some copies of secrets, which is not a promise.
* **Quantum adversaries**, except for the ``lwe`` and ``ring_lwe`` variants
  (and ``mcfe/lwe_decentralized`` derives its keys under a DCR modulus, which
  is not post-quantum). ``bcfe/gc_mlkem`` encrypts its labels under
  ML-KEM-768 as well, but its argument is in the classical random-oracle
  model only and its 128-bit labels cap a quantum search at about 2^64 steps:
  designed against them, not proved.
* **Dependencies and the supply chain:** defects of gmpy2, numpy, arkworks,
  curve25519-dalek or PyO3.
* **What function values let one infer**, for instance from keys with
  different weights on the same data.

By family
---------

*Leaks by design* is what a scheme's function itself hands out; *out of
scope* lists what is particular to the family (the list above holds for all).
Each scheme is *stable* unless marked otherwise (:doc:`compatibility`).

Single-input inner-product FE (public key)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``sife/ddh``, ``sife/ddh_dynamic``, ``sife/damgard``,
``sife/paillier``, ``sife/lwe``, ``sife/ring_lwe``,
``sife/fullysec_ring_lwe``, ``sife/fullysec_lwe``;
``sife/ddh_ristretto255`` (*unreviewed*).

* **Trusted:** the key authority. Encryptors use the public parameters only.
* **Leaks by design:** a key for ``y`` gives ``<x, y>``; ``y`` is public
  (the keys do not hide the function). ``sife/ddh_dynamic`` treats a short
  vector as zero-padded and truncates its ciphertext, so the ciphertext
  shows the vector's length.
* **Security notion:** selective for ``sife/ddh``, ``sife/lwe`` and
  ``sife/ring_lwe``; adaptive for ``sife/fullysec_ring_lwe``,
  ``sife/damgard`` and ``sife/paillier``; ``sife/fullysec_lwe`` is adaptive,
  but ``standard`` refuses it. A ``sife/ring_lwe`` ciphertext of several
  vectors is covered since 1.0, by the project's own derivation of the
  packed case (:ref:`packed-ring-lwe`).
* **Out of scope:** colluding keys give the projection of ``x`` on the span
  of their ``y``. The packed layout of ``sife/fullysec_ring_lwe``
  (``ndarray_layout="packed"``) is experimental and rests on the project's
  own argument.

Identity-based inner-product FE (lattice, toy only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Scheme: ``sife/ib_lwe`` (*experimental*: ACGU20 Sec. 4 with parameters of
the project's own estimate, a derived ``Z_id`` and a computational trapdoor;
toy parameters only, ``standard`` refuses it).

* **Trusted:** the key centre, which holds the trapdoor and derives every
  identity's keys (key escrow, as in any identity-based encryption).
  Encryptors need the public parameters only, not a per-identity entry.
* **Leaks by design:** a key for ``(id, y)`` gives ``<x, y>`` of the
  ciphertexts made for ``id``; ``y`` and ``id`` are public in the key. A
  ciphertext records its identity unless the encryptor sets
  ``anonymous=True``; then it hides the identity from whoever holds no key of
  it (a holder of a key of ``id`` recognises the ciphertexts made for
  ``id``).
* **Security notion:** AD-IND in the random-oracle model under LWE
  (ACGU20 Thm. 4.10, with a loss of ``Q^2`` in the oracle queries that the
  parameters do not count); the classical random-oracle model, not the
  quantum one.
* **Out of scope:** any security at the toy parameters, which have none (the
  toy trapdoor is recovered from the public key by lattice reduction in
  about 30 seconds); side channels: the Python reference is not constant-time, and
  the native samplers, though without branches, memory accesses or divisions
  on secret values, take a time that depends slightly on the values drawn on
  an Apple M4 Max (:ref:`side-channels`).

Identity-based inner-product FE over pairings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``sife/ib_pairing`` (*experimental*: ET25 Sec. 3 over ACGU20
Sec. 3.2 with the encoding of App. C.1, as ET25 states it; the condition of
the composition checked by the project), ``sife/ib_pairing_rom`` (*experimental*: ET25 Sec. 5, moved from the
paper's symmetric pairing to BLS12-381, which needs an asymmetric DBDH
assumption of the project's own reading, DBDH-a12).

* **Trusted:** the key generator, which holds the master key and derives
  every identity's keys (key escrow, as in any identity-based encryption); it
  must issue a key for an identity only to that identity's authenticated
  owner. Encryptors need the public parameters and the identity string only.
* **Leaks by design:** a key for ``(id, y)`` gives ``<x, y>`` of the
  ciphertexts made for ``id``, and keys of one identity combine linearly
  (their ``y`` span what they reveal); ``y``, ``id`` and a scalar (``t``,
  ``kappa``) are public in the key. A ciphertext names its identity (not
  anonymous), and its elements depend on it, so keys of other identities do
  not decrypt it.
* **Security notion:** AD-SIM (adaptive simulation security: one challenge
  ciphertext, keys asked before and after it, identities chosen adaptively);
  several ciphertexts in the indistinguishability sense for challenges of one
  identity, with the loss of a hybrid argument. ``sife/ib_pairing``: in the
  standard model from SXDH, a PRF and a collision-resistant map of the
  identities to ``Z_p``, with a loss linear in the keys (ET25 Thm. 1 over ACGU20 Thm. 3.6, with
  the form of ACGU20 Def. 3.5 that the composition needs checked by the
  project). ``sife/ib_pairing_rom``: in the classical random-oracle model,
  with a tight reduction to DBDH-a12 and a PRF (ET25 Thm. 3, carried over to
  the type-3 placement step by step).
* **Out of scope:** modified or replayed ciphertexts (malleable, not
  authenticated: CPA only); hiding the identity of a ciphertext; the quantum
  random-oracle model; post-quantum security; side channels (not constant-time). Ciphertexts hold ``2 + 3 (eta
  + 1)`` elements of G1 (``sife/ib_pairing``) or ``eta + 1`` elements of GT
  (576 bytes each, ``sife/ib_pairing_rom``): for feature vectors of moderate
  length, not for gradients.

Identity-based unbounded inner-product FE (lattice, toy only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Scheme: ``sife/ib_unbounded_lwe`` (*experimental*: CT26 Sec. 5, a preprint,
with explicit constants of the project's own; toy parameters only,
``standard`` refuses it).

* **Trusted:** the key centre, which holds the trapdoors of ``A`` and ``B``
  and derives every identity's keys (key escrow).
* **Leaks by design:** a key for ``(id, y)`` gives ``<x, y>`` of the
  ciphertexts made for ``id`` whose length is that of ``y`` (strict); ``y``,
  ``id`` and the length are public in keys and ciphertexts. Every key of a
  length carries the same ``k_{j,l}``.
* **Security notion:** none proven. CT26 claims adaptive IND security from
  LWE in the standard model (Thm. 7); the published security argument does
  not cover this construction as printed, and the authors were notified on
  2026-12-21 (:ref:`ib-unbounded-lwe`). No attack on
  this implementation is known beyond ``2^128`` collisions of its identity hash.
* **Out of scope:** any security at the toy parameters; side channels (the
  Python reference is not constant-time).

Key-policy attribute-based inner-product FE (lattice, toy only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Scheme: ``sife/kp_ab_lwe`` (*experimental*: PD21 Sec. 4, LATINCRYPT 2021, with
the
evaluation algorithms of BGG+14 and explicit constants of the project's own;
toy parameters only, ``standard`` refuses it).

* **Trusted:** the key centre, which holds the trapdoor of ``A`` and derives
  every key; it fixes the universe of labels at setup.
* **Leaks by design:** a key for ``(P, y)`` gives ``<x, y>`` of the
  ciphertexts whose labels satisfy ``P``; ``P``, ``y`` and a ciphertext's
  labels are public. Every key of a policy uses the same key matrix, so keys
  of one policy are linear in ``y``.
* **Security notion:** co-selective IND from LWE for **one** policy that
  accepts the challenge labels, named with them before the public
  parameters, with any number of its keys (vectors orthogonal to ``x0 -
  x1``) and any keys of policies that reject those labels (the notion of
  PD21 Thm. 6; the published security argument does not cover the
  construction as printed, and the argument here is the project's own,
  :ref:`kp-ab-lwe`). A policy is one compiled circuit
  (equivalent spellings count apart). Keys of two or more policies that
  accept the same labels are outside the proof and not safe to issue.
  Ciphertexts are malleable, and their labels are claims, not
  authenticated.
* **Out of scope:** any security at the toy parameters; more than one
  accepting policy per set of labels; side channels (the Python reference is
  not constant-time).

Function-hiding inner-product FE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``sife/fh_ipe_pairing``, ``sife/part_fh_ipe_pairing``,
``mife/fh_ipe_pairing``, ``mife/fh_multi_ipe_pairing``,
``mcfe/fh_multi_ipe_pairing``; the threshold and decentralized variants are
below.

* **Trusted:** the key authority, and **the encryptor**: in
  ``sife/fh_ipe_pairing`` the encryption key is equivalent to the master
  secret key.
* **Leaks by design:** ``<x, y>``; ``y`` is hidden, except in
  ``sife/part_fh_ipe_pairing``, which hides it only in part: the public
  matrix ``M`` and ``V^T M`` are published, keys reveal ``M^T y``, and for a
  small ``eta - subspace_dim`` that often determines a bounded ``y``.
* **Security notion:** ``sife/fh_ipe_pairing`` in the generic bilinear group
  model (KLMMRW18); the others as in their references.
* **Out of scope:** the pairing groups give about 120 to 126 bits under
  ``standard``; the BLS12-381 scalar multiplication is not constant-time.

Multi-input inner-product FE (no labels)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``mife/ddh``, ``mife/damgard``, ``mife/paillier``, ``mife/lwe``,
``mife/ring_lwe``, ``mife/fullysec_lwe``, and the two function-hiding
schemes above; ``mife/ddh_ristretto255`` (*unreviewed*); the quadratic
``quadratic/miqfe`` alike (below).

* **Trusted:** the key authority, which also makes every slot's encryption
  key.
* **Leaks by design:** ``sum_i <x_i, y_i>``. **There are no labels:** within
  one key epoch any ciphertext of a slot combines with any ciphertexts of
  the other slots, so a client that encrypts several inputs leaks their
  differences. In the schemes with the pads of ACFGU18 Fig. 4, every slot
  with a nonzero weight in a key must have a ciphertext
  (:ref:`complete-labels`).
* **Security notion:** ``mife/ddh``, ``mife/lwe``, ``mife/ddh_threshold`` and
  ``mife/ddh_ristretto255`` put the selectively secure ABDP15 scheme in every
  slot, and ``mife/ring_lwe`` the selectively secure IPFE of BMMS21 Sec. 4,
  so what holds is the selective analogue of ACFGU18 Thm. 3, which no paper
  states; for ciphertexts of several vectors in ``mife/ring_lwe``, with the
  project's own derivation of the packed case (:ref:`packed-ring-lwe`).
  ``mife/damgard`` and ``mife/paillier`` are adaptive (ACFGU18 Thm. 3
  with ALS16).
* **Out of scope:** repeated rounds (gradient aggregation, for instance):
  use MCFE.

Multi-client FE (labels)
~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``mcfe/ddh``, ``mcfe/damgard``, ``mcfe/paillier``, ``mcfe/lwe``,
``mcfe/fullysec_lwe``, ``mcfe/ring_lwe``, ``mcfe/fh_multi_ipe_pairing``;
``mcfe/ddh_ristretto255`` (*unreviewed*).

* **Trusted:** the key authority, which makes every client's encryption key
  and issues the functional keys.
* **Leaks by design:** ``sum_i <x_i, y_i>`` per label; ciphertexts of
  different labels do not combine.
* **Caller's duty:** **one ciphertext per client and label.** Two
  ciphertexts under one label leak the difference of their plaintexts; the
  scheme classes do not check this, the ML adapter encrypts once per client
  and label. A decryption needs the ciphertexts of all ``n`` clients under
  the label. **Every client with a nonzero weight in a key encrypts under
  the label**, in the schemes that :ref:`complete-labels` lists (for
  ``mcfe/ring_lwe`` the key's label, for the others every label whose
  ciphertexts the key holder gets): otherwise two keys that give a silent
  client the same weight give the other clients' partial inner product. The
  scheme classes do not check this either; the ML adapter's default policy
  does.
* **Out of scope:** who chooses the labels and whether one repeats is the
  deployment's. ``mcfe/ring_lwe`` is identity-based (one functional key per
  label).

Threshold decryption
~~~~~~~~~~~~~~~~~~~~

A functional key is shared among ``s`` servers, and ``t`` of them decrypt
together. Schemes: ``mife/ddh_threshold``, ``mcfe/ddh_threshold``;
``mife/lwe_threshold`` (*experimental*, refused by ``standard``),
``mcfe/lwe_threshold`` (*experimental*), ``mcfe/ring_lwe_threshold``
(*experimental*), ``mcfe/fh_multi_ipe_pairing_threshold`` (*experimental*).
The threshold layers of the experimental schemes are the project's own,
without a published proof.

* **Trusted:** the key authority, which as the dealer sees the whole
  functional key; the servers are honest-but-curious, fewer than ``t`` of
  them corrupted at once (A-7).
* **Security notion:** the threshold layer of ``mife/ddh_threshold`` and
  ``mcfe/ddh_threshold`` rests on the standard simulation of partial
  decryptions from the combined value and the corrupted shares (static
  corruption of fewer than ``t`` servers, honest-but-curious); the theorem of
  TAPFed, whose setting they follow, is about another construction.
* **Leaks by design:** the result. The flooding noise in partial
  decryptions protects the shares, accounted one sample per partial
  decryption; ``flooding_accounting="kl"`` needs
  ``max_partial_decryptions``, a bound on their number.
* **Integrity:** a partial decryption carries no proof of correctness, so
  one deviating server changes the result unnoticed. ``combine_decrypt``
  raises when the results of several server sets disagree, and when the
  partial decryptions of one set were made for different ciphertexts.
* **Caller's duty:** **store and transmit the** ``sharing_id`` with every key
  share and partial decryption; without it, partial decryptions of two
  sharings can combine to a wrong value without an error. The servers of
  tMIFE-LWE, tMCFE-Ring-LWE and tMCFE-FH-Multi-IPE decrypt only ciphertexts
  that carry their clients' MAC tags.
* **Out of scope:** partial decryptions carry no digest of the public
  parameters, so a combiner given those of another deployment is not warned
  (it holds no secret). For ``t < s`` the LWE threshold layers use
  replicated sharing by default, since Shamir shares there let partial
  decryptions reveal the decryption noise modulo small integers; an explicit
  ``"shamir"`` with ``t < s`` draws a warning under ``toy``, and servers
  refuse such key shares unless created with ``legacy_shamir = "warn"``.

Decentralized multi-client FE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The clients derive shares of each functional key, and the decryptor combines
them. Schemes: ``mcfe/ring_lwe_decentralized``,
``mcfe/paillier_decentralized`` (refused by ``standard``),
``mcfe/fh_multi_ipe_pairing_decentralized``; ``mcfe/ddh_decentralized``
(*experimental*: its carry mask is the project's own);
``mcfe/lwe_decentralized`` (*experimental*: the same carry mask, on the
uniform part of its keys);
``mcfe/uipfe_pairing_decentralized`` (*experimental*: dynamic decentralized,
DMPT25 Sec. 7.1; the parties' pairwise seeds come from a Diffie-Hellman NIKE
over their published keys, but their keys are made by the one setup as for
the others; the published security argument does not cover the construction
as printed, see :doc:`security`).

* **Trusted:** **the setup is still trusted**: one key generator makes every
  client's keys in one process, the pairwise zero-sum secrets included. A
  deployment without a trusted party needs a distributed setup (pairwise key
  exchange, for instance), which the library does not provide. After the
  setup, functional keys need no authority.
* **Leaks by design:** as multi-client FE; a combined functional key is an
  ordinary functional key.
* **Security notion:** static corruption only (ABMPSW20 Thm. 38 of the HAL
  version for the schemes of its Fig. 14; ``mcfe/lwe_decentralized`` with the
  selective parameters of ``mcfe/lwe``).
* **Out of scope:** a distributed setup; clients that deviate in their key
  shares. ``mcfe/paillier_decentralized`` is refused by ``standard`` (its key
  shares are combined under a DCR modulus of more than 15000 bits).

Attribute-based inner-product FE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``sife/cp_ab_pairing``, ``sife/kp_ab_pairing``;
``sife/cp_ab_pairing_adaptive`` (*experimental*), ``mife/cp_ab_pairing``
(*experimental*) and ``sife/kp_ab_pairing_adaptive`` (*experimental*);
``mcfe/kp_ab_pairing`` (*known-insecure*) and
``mcfe/kp_ab_pairing_per_client`` (*known-insecure*), both refused by
``standard``; ``mcfe/ab_uipfe_pairing`` (*experimental*) and
``mife/ab_uipfe_pairing`` (*experimental*, no labels: not for FL).

* **Trusted:** the key authority, which issues keys with attributes or with
  policies; in ``mife/cp_ab_pairing`` it also holds every slot's encryption
  key and refuses a key whose attributes fail a slot's policy.
* **Leaks by design:** a key whose policy fits gives ``<x, y>``. **Policies
  and attribute sets are public:** a key carries its policy (key-policy) or
  its attributes (ciphertext-policy) in the clear, and a ciphertext its
  attributes or its policy.
* **Security notion:** ``sife/cp_ab_pairing`` selective simulation security
  for one challenge ciphertext (ACGU20 Thm. 3.2); ``sife/kp_ab_pairing`` is
  the selective version of NPP22 Fig. 1, whose paper proves only the adaptive
  version, so **the version implemented has no proof of its own**;
  ``sife/cp_ab_pairing_adaptive`` adaptive IND for one challenge ciphertext
  (ACGU20 Thm. 3.6; a defect of the published construction is known, not
  in the library's version);
  ``mife/cp_ab_pairing`` selective IND (Thm. 6.3 over Thm. 3.2) only when
  every honest slot of a key has a ciphertext, **without labels**: a key
  opens every combination of its slots' ciphertexts, so it is not for
  federated aggregation;
  ``sife/kp_ab_pairing_adaptive`` adaptive IND-CPA for one challenge
  ciphertext (NPP22 Thm. 7, the boxed components of Fig. 1);
  ``mcfe/ab_uipfe_pairing`` selective IND with static corruption (DMPT25
  Thm. 8); the published security argument does not cover the construction
  as printed (:doc:`security`).
* **Out of scope:** ciphertexts are malleable and not authenticated. The two
  NPP22 multi-client schemes are known to be insecure (:doc:`security`). In
  ``mcfe/ab_uipfe_pairing`` every client's attributes must satisfy the key,
  and every client must
  encrypt (the masks cancel over all clients), once under a label; inputs
  chosen after the key are not covered (selective).

Multi-authority attribute-based inner-product FE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Scheme: ``sife/ma_ab_pairing`` (*experimental*): DP23 Sec. 5 with the repair
of Wang (ePrint 2026/2642, a preprint); DP23 as published is broken.

* **Trusted:** no central authority and no trusted setup (the global
  parameters hold no secret). Each attribute has an authority of its own,
  which must issue keys for a GID only to its authenticated owner; the
  encryptor must hold authentic public keys of the authorities its policies
  name. Any set of authorities may be corrupted, as long as their attributes
  alone do not satisfy the policy.
* **Leaks by design:** a set of keys of one identity ``(gid, u)`` whose
  attributes satisfy the policy gives ``<v, u>``. The policy of a ciphertext
  and the ``gid``, ``u`` and attribute of a key are public. Keys of different
  identities (another ``gid``, or the same ``gid`` with another ``u``) do not
  combine.
* **Security notion:** static IND-CPA in the random oracle model from
  asymmetric DBDH (Wan26 Thm. 4): the corrupted authorities and their public
  keys, the policy, the challenge vectors and every key request are fixed
  before any honest public key, key or ciphertext is seen.
* **Out of scope:** keys requested after a ciphertext, adaptive corruption,
  policies chosen after keys exist or after the authorities' public keys are
  published (every encryption of a usual deployment); malleable,
  unauthenticated ciphertexts;
  long vectors (a ciphertext holds ``eta (1 + rows d)`` GT elements: not for
  federated learning).

Quadratic FE
~~~~~~~~~~~~

Schemes: ``quadratic/sgp``, ``quadratic/quad``, ``quadratic/miqfe``.

* **Trusted:** the key authority.
* **Leaks by design:** ``x^T F y`` with a public ``F``. ``quadratic/miqfe``
  is multi-input without labels, with the same combining issue as above.
* **Security notion:** ``quadratic/quad`` CPA (Gay20);
  ``quadratic/sgp`` in the generic bilinear group model (DSGPP18);
  ``quadratic/miqfe`` as in AGT22 Sec. 5.

ristretto255 variants
~~~~~~~~~~~~~~~~~~~~~

Schemes: ``sife/ddh_ristretto255`` (*unreviewed*), ``mife/ddh_ristretto255``
(*unreviewed*), ``mcfe/ddh_ristretto255`` (*unreviewed*). Trust and leaks are
those of the DDH scheme of the family; the group gives about 126 bits. With
the native extension the group arithmetic is curve25519-dalek's (secret
scalars take its constant-time multiplication), without it pure Python,
which is not constant-time. They are in the experimental tier of the
compatibility promise (:doc:`compatibility`).

ML adapter (``pyfe4ai.ml``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~pyfe4ai.ml.FESchemeWrapper` runs the key generator itself, so it
holds the master secret key and plays the clients, the key authority and the
decryptor in one trust domain; for the threshold and decentralized MCFE
with the capability ``ml_servers`` (experimental) it also runs the decryption
servers or the clients' key derivation, where the threshold or the
decentralization then adds no protection. **Use it for experiments, not as a
deployment.** A deployment runs each party in its own trust domain, with the
scheme classes or, for ``mcfe/ring_lwe_threshold``, the separate steps
(:func:`~pyfe4ai.ml.partial_decrypt_gradients`,
:func:`~pyfe4ai.ml.combine_partial_decryptions`).
:class:`~pyfe4ai.ml.MultiAuthorityInference`, for
``sife/ma_ab_pairing`` (*experimental*), is not the wrapper: it holds public
material only, each party makes its own, and each authority keeps its secret
in its own scheme object; the trust is that of the scheme
(`Multi-authority attribute-based inner-product FE`_).

Bounded-key circuit FE
~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``bcfe/gc_ristretto255`` (*experimental*; its security argument is
the project's own, reviewed internally, not externally) and ``bcfe/gc_mlkem``
(*experimental*; the same with the labels also under ML-KEM-768, a hybrid:
they stay hidden if either strong Diffie-Hellman or ML-KEM-768 holds). Every
statement below holds for both, except that a quantum computer that breaks
ristretto255 does not open ``bcfe/gc_mlkem``'s labels by that alone (designed
against harvest now, decrypt later; the argument is classical random-oracle
only, and the 128-bit labels cap a quantum search at about 2^64 steps).

* **Trusted:** the authority. **The encryptor is assumed honest.** The
  authority's verification key reaches each encryptor once over a channel
  it trusts, and the encryptor pins it (``authority_vk``); the slot list
  itself may then travel over any channel: it is signed (Ed25519), and a
  pinned encryptor refuses one that is forged or changed, and one older than
  or diverging from a list the same encryptor object already used (a fresh
  object has no such history: ``min_slot_list_version``); without a pin:
  refused under ``standard``, a warning under ``toy``. The signing key
  (``signing.json``) is part of the authority's directory: whoever holds it
  can sign a slot of its own and read every ``x`` encrypted to that list.
  The authority's directory
  holds the slot secrets (and, by default, the keys it issued): it is kept
  like a master key, and one copy of it is in use (A-8). The library cannot
  authenticate requester ids: the caller does.
* **Leaks by design:** a key holder learns ``C(w, x)`` and its own ``w``
  (no function privacy). A key decrypts only ciphertexts made after its slot
  existed. The slot list shows the number of slots, their public keys and its
  version; a ciphertext grows with the slots it covers. Every decryption
  failure is reported as one error.
* **Security notion:** IND security in the random-oracle model under strong
  Diffie-Hellman in ristretto255, not simulation security. The bound is on
  the keys issued in all (``max_keys``), not the collusion bound of GVW12 or
  AV19: any number of the issued keys may collude.
* **Mitigated:** forged slot lists, the threat of a slot added by someone
  who knows its secret keys, are refused by an encryptor with a pinned key
  (the signature of every slot list version; a replayed older list that
  the authority did sign lists genuine slots only, and
  ``min_slot_list_version`` refuses it). Unsigned lists of ``bcfe_version`` 1
  are not protected (refused under ``standard``).
* **Out of scope:** malicious encryptors (another circuit, selective
  failures, a different ``x`` per slot); a malicious authority, or a thief
  of its signing key (either can sign a slot whose secret keys it knows);
  rotation of the signing key within an instance; function privacy;
  quantum adversaries (the labels are encrypted with hashed ElGamal);
  revocation and key rotation; timing attacks on the native garbling, whose
  time distribution changed shape with the seed secret without the
  processor's data-independent-timing mode (means within the control,
  mechanism not found, exploitability not evaluated); it sets that mode
  where the processor has it (DIT, on aarch64; see :ref:`side-channels`).

Bounded-collusion circuit FE
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Schemes: ``bcfe/gvw12_ristretto255`` (*experimental*) and
``bcfe/gvw12_ristretto255_adaptive`` (*experimental*): GVW12 Sec. 5 over
single-key instances; the parameter bounds, the multi-output extension and the
binary-field arithmetization are the project's own, reviewed internally, not
externally.

* **Trusted:** the authority and its master key (``msk.json``: the seed of
  every instance key and the PRF key), which opens every ciphertext. **The
  encryptor is assumed honest.** The public parameters reach encryptors over an
  authenticated channel. The authority keeps no other state.
* **Leaks by design:** a key holder learns ``C(w, x)`` and its own ``w``; keys
  are deterministic in ``w`` (the same ``w`` gets the same key). A ciphertext
  holds one component per instance, whatever the keys issued.
* **Security notion:** a coalition of at most ``q`` keys learns only its
  outputs, except with probability ``2^-stat_param`` over the key sets, for a
  coalition not chosen by looking at the key sets of other keys (keep the key
  sets and the PRF key confidential).
  ``bcfe/gvw12_ristretto255``: (q, many)-NA-SIM, keys before the first
  challenge ciphertext (a later key decrypts older ciphertexts, with no claim
  for them). ``bcfe/gvw12_ristretto255_adaptive``: (q, one)-AD-SIM and
  (q, many)-AD-IND. Random-oracle model, strong Diffie-Hellman in
  ristretto255. Outputs are not authenticated: whoever can modify a
  ciphertext can flip outputs without an error.
* **Out of scope:** coalitions of more than ``q`` keys (``q + 1`` keys may
  recover ``x``); circuits of data degree above 16 (refused); malicious
  encryptors; function privacy; side channels; quantum adversaries.


Threshold key issuance and identity directory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both are *experimental*; the scheme underneath each is unchanged.

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * -
     - Threshold key issuance of ``sife/cp_ab_pairing``
       (``distributed_keygen``)
     - Identity directory (``pyfe4ai.ac``)
   * - Trusted
     - the dealer, which runs once and discards every secret after
       delivering the shares; fewer than ``t`` key servers corrupted, chosen
       before setup (static corruption); **mutually authenticated,
       confidential channels** (mTLS or an equivalent), with the requester's
       identity taken from the transport; an approval rule that decides on
       the weights too
     - the key centre, which holds every identity's master key (key escrow)
       and gives an identity's keys to that identity only; encryptors obtain
       the directory's digest (``expected_digest``) over a trusted channel;
       mapping people to identities is the application's
   * - Leaks by design
     - every server sees the whole request; a repeated request gets the same
       partial key; a failed combination does not tell which server
       cheated; the combined key leaks what any key of the scheme leaks
     - ciphertexts name their identity (no anonymity); the directory lists
       every identity and its keys; the identity fields of ciphertexts and
       keys are claims, not authenticated
   * - Security notion
     - threshold selective simulation security under static corruption, by
       the project's own argument (reduced to ACGU20 Thm. 3.2); the scheme
       itself stays SEL-SIM
     - instances share the parameter record and draw their secrets
       independently, so an attack on one identity reduces to an attack on
       one instance of ``sife/fullysec_ring_lwe``
   * - Out of scope
     - adaptive corruption, share refresh, a dealerless key generation,
       malicious dealers, identifying a cheating server, request privacy,
       channels that are not authenticated or not confidential, denial of
       service
     - revocation and key rotation, anonymity, chosen-ciphertext attacks,
       signed directories, authentication of requesters by the key centre

The threshold key issuance of ``sife/kp_ab_pairing_adaptive``
(``distributed_keygen``, *experimental*) has the rows of the first column,
with these differences: at most ``tau`` key servers corrupted and ``2 tau + 1``
of them per request (``s >= 3 tau + 1`` to issue while ``tau`` are down); the
security notion is the scheme's adaptive IND (NPP22 Thm. 7) under static
corruption of servers and of users, by the project's own argument; and a
corrupted server can also
shift the randomness of a user's key without being noticed (the key still
decrypts correctly).

Beyond ``sife/ma_ab_pairing`` (multi-authority, pairings) and
``sife/kp_ab_lwe`` (lattices, toy parameters only), both described above, the
library provides no multi-authority or lattice-based attribute-policy
inner-product FE (:doc:`security`, section "Further IPFE constructions not
provided").

Security notions checked against the papers
-------------------------------------------

Before 1.0 the security notions that the documentation names were compared,
scheme by scheme, with the theorems of the cited papers. The notion named is
the one its theorem states, except where a row says otherwise:

.. list-table::
   :header-rows: 1
   :widths: 36 40 24

   * - Scheme
     - Notion named in the documentation
     - Theorem
   * - ``sife/cp_ab_pairing``
     - SEL-SIM, one challenge ciphertext; SEL-IND for several by a hybrid
     - ACGU20 Thm. 3.2
   * - ``sife/kp_ab_pairing``
     - the selective version implemented has no proof of its own; the
       theorem is for the adaptive version
     - NPP22 Thm. 7
   * - ``sife/cp_ab_pairing_adaptive``
     - AD-IND, one challenge ciphertext; several by a hybrid; a defect of the
       published construction is known, not in the library's version
     - ACGU20 Thm. 3.6
   * - ``sife/kp_ab_pairing_adaptive``
     - adaptive IND-CPA, one challenge ciphertext; several by a hybrid
     - NPP22 Thm. 7
   * - ``mife/cp_ab_pairing``
     - SEL-IND in the game of Def. 6.2 when every honest slot of a key has a
       ciphertext (the paper writes out the adaptive proof only)
     - ACGU20 Thm. 6.3 with Thm. 3.2
   * - ``mcfe/kp_ab_pairing``, ``mcfe/kp_ab_pairing_per_client``
     - the claims do not hold (known-insecure)
     - NPP22 Thm. 14, Cor. 15; Thm. 25
   * - ``sife/ma_ab_pairing``
     - static IND-CPA, random oracles, asymmetric DBDH (the repair of a broken
       scheme, in a preprint; re-derived here)
     - Wan26 Thm. 4 (DP23 Thm. 5.1 fails)
   * - ``sife/ib_pairing``
     - AD-SIM, one challenge ciphertext, standard model, SXDH, loss linear in
       the keys (the composition and the form of Def. 3.5 it needs checked by
       the project)
     - ET25 Thm. 1 with ACGU20 Thm. 3.6
   * - ``sife/ib_pairing_rom``
     - AD-SIM, one challenge ciphertext, random oracles, tight; in the type-3
       group under DBDH-a12 (the paper's group is symmetric, its assumption
       DBDH; the port checked again here)
     - ET25 Thm. 3
   * - ``sife/ib_lwe``
     - AD-IND in the classical random-oracle model under LWE, with a loss of
       ``Q^2`` in the oracle queries; toy parameters only, by the project's
       own estimate
     - ACGU20 Thm. 4.10
   * - ``sife/ib_unbounded_lwe``
     - none: the published security argument does not cover the construction
       as printed, and no other proof is known; toy parameters only
     - CT26 Thm. 7 (claimed)
   * - ``sife/kp_ab_lwe``
     - co-selective IND for one policy that accepts the challenge labels, by
       the project's own argument; the published security argument does not
       cover the construction as printed; toy parameters only
     - PD21 Thm. 6 (claimed)
   * - ``mife/ab_uipfe_pairing``
     - selective IND against legitimate keys; the published security
       argument does not cover the construction as printed
     - DMPT25 Thm. 10
   * - ``mcfe/uipfe_pairing_decentralized``
     - selective symmetric IND, random oracles; the published security
       argument does not cover the construction as printed; keys issued
       first not covered by the project's check
     - DMPT25 Thm. 9
   * - ``mcfe/ab_uipfe_pairing``
     - selective IND, one challenge label, static corruption; the published
       security argument does not cover the construction as printed
     - DMPT25 Thm. 8
   * - ``sife/lwe``, ``mife/lwe``
     - selective IND-CPA, by the proof of the full version (``mife/lwe``:
       its selective analogue of ACFGU18 Thm. 3)
     - ABDP15 (ePrint 2015/017) Thm. 4.4, 6.6, 6.7
   * - ``sife/damgard``, ``sife/paillier``, ``sife/fullysec_lwe``
     - adaptive
     - ALS16 Thm. 1, 5, 2 and 3
   * - ``sife/ring_lwe``
     - selective
     - BMMS21 Thm. 3
   * - ``sife/fullysec_ring_lwe``
     - adaptive (with ``m >= 5``, a deviation stated in its note)
     - BMMS21 Thm. 4
   * - ``sife/fh_ipe_pairing``
     - generic bilinear group model
     - KLMMRW18 Thm. 3.1
   * - ``sife/part_fh_ipe_pairing``, ``quadratic/quad``
     - CPA
     - Gay20 Thm. 2, Thm. 1
   * - ``mife/fh_multi_ipe_pairing``
     - every slot needs a ciphertext (no secret-key layer of Remark B.1)
     - DOT18 Thm. 3.1
   * - ``mcfe/lwe``, ``mcfe/fullysec_lwe``
     - selective and adaptive parameters
     - ABMPSW20 Thm. 12 (HAL version; Thm. 3.8 of ePrint 2020/788)
   * - ``mcfe/fh_multi_ipe_pairing_decentralized``
     - selective FH-DMCFE
     - NPS24 Fig. 1
   * - ``quadratic/sgp``
     - generic bilinear group model
     - DSGPP18 Thm. 2
   * - ``quadratic/miqfe``
     - pos-security
     - AGT22 Thm. 5.1
   * - ``bcfe/gc_ristretto255``
     - IND in the random-oracle model, strong DH; not SIM
     - the project's own argument
   * - ``bcfe/gc_mlkem``
     - the same, with the labels hidden if either strong DH or ML-KEM-768
       holds; classical random-oracle model only
     - the project's own argument
   * - ``bcfe/gvw12_ristretto255``
     - (q, many)-NA-SIM: keys before the ciphertexts; random-oracle model, strong DH
     - GVW12 Thm. 5.1 and Thm. A.1 over the project's lemma for the SS10 instance (one hybrid per table position)
   * - ``bcfe/gvw12_ristretto255_adaptive``
     - (q, one)-AD-SIM, (q, many)-AD-IND; random-oracle model, strong DH
     - GVW12 Thm. 5.1 (hybrid reordered for keys after the ciphertext), Sec. 4.3, Thm. A.2, A.3
   * - threshold key issuance; identity directory
     - threshold SEL-SIM under static corruption; one instance of BMMS21
       Sec. 5 per identity
     - the project's own argument; BMMS21 Thm. 4

A second pass compared the remaining schemes: none of their documentation
names a stronger notion than the papers prove, and most name only a
construction. Where the cited theorem is about another construction (the
threshold layer of ``mife/ddh_threshold`` and ``mcfe/ddh_threshold``) or
needs a stronger component (the selective IPFE in the slots of the MIFE
schemes above), the registry notes say so; the figure and theorem numbers of
ABMPSW20 are those of its HAL version. The project's own threshold layers
and carry masks have no published proof to compare with.
