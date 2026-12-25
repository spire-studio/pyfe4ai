Choosing a scheme
=================

A scheme is named ``"family/variant"``: the family says who encrypts and
who decrypts, the variant which hardness assumption and construction it
uses. This page explains the families and variants, what the registry
records about each scheme, and which scheme fits which task. The registry
answers the same questions at runtime:

.. code-block:: python

   import pyfe4ai

   pyfe4ai.list_schemes("mcfe", capabilities="labels", status="reviewed")
   pyfe4ai.list_schemes(kind="ring_lwe")
   scheme = pyfe4ai.get_scheme("mcfe/ring_lwe_threshold")
   print(scheme.status.status, sorted(scheme.capabilities), scheme.refused or "accepted under standard")

Families
--------

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Family
     - Who encrypts, who decrypts
     - Use it for
   * - ``sife`` -- single-input
     - one encryptor; a key holder learns ``<x, y>`` for the weights ``y``
       of its functional key
     - one party's vector scored by another party's linear model
   * - ``mife`` -- multi-input
     - ``n`` clients each encrypt a slot; the key holder learns
       ``sum_i <x_i, y_i>``. No labels: any ciphertext of a slot combines
       with any of the others under one key
     - one-shot joint inputs; **not** for repeated rounds such as gradients
       (see :doc:`security`)
   * - ``mcfe`` -- multi-client
     - ``n`` clients encrypt under a shared label; ciphertexts of one label
       combine, those of different labels do not
     - federated aggregation, one label per round
   * - ``mcfe/*_decentralized``
     - as MCFE, but functional keys need no authority: the clients derive
       shares of each functional key, and the decryptor combines them. The
       setup is still trusted: in this library one key generator samples
       every client's keys, including the pairwise zero-sum secrets, in
       process; a deployment without a trusted party needs a distributed
       setup (e.g. pairwise key exchange), which the library does not
       provide
     - aggregation without a key authority for functional keys (trusted
       setup)
   * - ``mife/*_threshold``, ``mcfe/*_threshold``
     - the functional key is shared among ``s`` decryption servers; any
       ``t`` of them decrypt together, fewer learn nothing beyond the result
       (honest-but-curious servers)
     - no single party able to decrypt; see :doc:`threshold_ml`
   * - ``*_fh_*`` -- function-hiding
     - functional keys also hide the weights ``y``
     - private models
   * - ``quadratic``
     - the key holder learns ``x^T F y`` (``sgp``, ``quad``), or the
       cross-user quadratic terms of several clients (``miqfe``)
     - quadratic scores, e.g. a bilinear model
   * - ``bcfe`` -- circuits (*experimental*)
     - one encryptor; a key holder learns ``C(w, x)`` for a public boolean
       circuit ``C`` (:mod:`pyfe4ai.circuits`) and the ``w`` of its key. In
       the ``gc_*`` schemes there are at most ``max_keys`` keys in all, a key
       opens only ciphertexts made after it was issued, and a ciphertext
       grows with the keys it is encrypted to. The ``gvw12_*`` schemes issue
       any number of keys and are secure against a coalition of at most ``q``
       of them (:doc:`api/bcfe`)
     - a non-linear function of one party's data -- a linear decision or
       score, a small network -- for small models and few keys (a few to a
       few dozen), issued before the data is encrypted; encrypted inference
       of a small classifier through :class:`pyfe4ai.ml.CircuitModel`;
       ``bcfe/gc_mlkem`` for labels also encrypted under ML-KEM-768, designed
       against harvest now, decrypt later but not proved post-quantum (about
       four times the size). The
       key holder learns its own ``w``, and the encryptor is trusted
       (:doc:`security`). Not for federated aggregation: nothing aggregates
       across ciphertexts

Assumptions
-----------

The variant names the hardness assumption; the registry's *kind* groups
the schemes by how the security profiles size them
(:data:`~pyfe4ai.core.registry.KINDS`).

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Kind
     - Variants
     - Properties
   * - ``dl``
     - ``ddh``, ``ddh_dynamic``, ``damgard`` and the threshold and
       decentralized DDH variants
     - 3072-bit groups under ``standard``; decryption solves a discrete log,
       so results must be small (``dlog_bound``)
   * - ``ec``
     - ``ddh_ristretto255`` and the ``bcfe`` schemes
     - the ristretto255 group (about 126-bit, fixed size). The
       ``ddh_ristretto255`` schemes, *unreviewed*, have small ciphertexts and
       are fast with the Rust extension; the ``bcfe`` schemes use the group
       to encrypt the labels of their garbled circuits
   * - ``dcr``
     - ``paillier``, ``paillier_decentralized``
     - Paillier moduli of 3072 bits under ``standard``, generated for every
       key generator; no discrete log at decryption
   * - ``lwe``
     - the MCFE ``lwe``, ``fullysec_lwe``, ``lwe_threshold``,
       ``lwe_decentralized``
     - dense LWE without a public matrix (ABMPSW20); a label is hashed per
       element, so it suits short vectors
   * - ``lwe_abdp15``
     - ``sife/lwe``, ``mife/lwe``, ``mife/lwe_threshold``
     - LWE with a seeded public matrix; large public keys and slow key
       generation under ``standard``; ``mife/lwe_threshold`` is refused
       there
   * - ``lwe_matrix``
     - ``sife/fullysec_lwe``, ``mife/fullysec_lwe`` (ALS16); ``sife/ib_lwe``,
       ``sife/ib_unbounded_lwe``, ``sife/kp_ab_lwe``
     - all refused under ``standard``: no usable parameters. For adaptive
       security use ``sife/fullysec_ring_lwe``; the identity-based and
       attribute-based ones are toy only, for experiments
   * - ``ring_lwe``
     - ``ring_lwe`` in every family, its threshold and decentralized MCFE,
       ``sife/fullysec_ring_lwe``
     - one ciphertext carries many values (packed tensors), and the Rust
       extension makes it the fastest choice for large vectors and
       gradients; post-quantum assumption
   * - ``pairing``
     - the function-hiding and quadratic schemes; the attribute-based ones
       but ``sife/kp_ab_lwe``; the identity-based ``sife/ib_pairing`` and
       ``sife/ib_pairing_rom``; ``mcfe/uipfe_pairing_decentralized``
     - BLS12-381, about 120 to 126-bit security (below the 128-bit target);
       needs the Rust extension (or charm-crypto for other curves)

Capabilities
------------

Each scheme lists its capabilities
(:data:`~pyfe4ai.core.registry.CAPABILITIES`):

* ``labels`` -- ciphertexts are bound to a label (the MCFE family); the
  scheme states whether its functional keys are too;
* ``threshold`` -- the functional key is shared among ``s`` servers, and
  ``t`` partial decryptions decrypt (``share_decrypt``,
  ``combine_decrypt``);
* ``decentralized`` -- the clients derive shares of each functional key
  (``derive_function_decryption_key_share``,
  ``combine_function_decryption_key_share``);
* ``pairing`` -- runs over a pairing group (``pairing_group_param``);
* ``ml_servers`` -- the ML adapter runs the parties of the protocol in one
  process, which then holds every party's secrets (experimental, also for the
  reviewed schemes that have it; for experiments only): the
  decryption servers of ``mcfe/ring_lwe_threshold``, ``mcfe/ddh_threshold``,
  ``mcfe/lwe_threshold`` and ``mcfe/fh_multi_ipe_pairing_threshold``, the
  clients' key derivation of the decentralized MCFE but
  ``mcfe/uipfe_pairing_decentralized`` (:doc:`api/ml`);
* ``binary_ct`` -- binary ciphertexts (``ct_format="binary"``, about a third
  of the JSON size);
* ``rns`` -- an RNS modulus, a product of NTT primes
  (``ring_modulus="rns"``);
* ``access_control`` -- the ciphertext or the key carries an access policy
  or an attribute set (:mod:`pyfe4ai.policy`), and decryption succeeds only
  if the attributes satisfy the policy, within the security proof of the
  scheme. In a ciphertext-policy scheme such as ``sife/cp_ab_pairing`` the
  ciphertext carries the policy (``encrypt(..., policy=...)``) and the key the
  attributes; in a key-policy scheme such as ``sife/kp_ab_pairing`` the key
  carries the policy (``credentials={"fusion_weight": y, "policy": ...}``) and
  the ciphertext the attributes (``encrypt(..., attributes=...)``). See
  `Attribute-based schemes`_;
* ``identity`` -- a ciphertext is made for an identity, a string, from the
  public parameters alone (``encrypt(..., identity=...)``), and a key issued
  for an identity decrypts that identity's ciphertexts only. The key
  generator can issue every identity's keys (key escrow)
  (``sife/ib_pairing``, ``sife/ib_pairing_rom``);
* ``bounded_keys`` -- the key generator is stateful: every distinct function
  it issues gets a slot of its own, up to ``max_keys`` slots in all, and a
  ciphertext is encrypted to the slots that exist when it is made, so a key
  decrypts only ciphertexts made after its slot (``bcfe/gc_ristretto255``,
  ``bcfe/gc_mlkem``);
* ``bounded_collusion`` -- the key generator is stateless and issues any
  number of keys, and security holds for a coalition of at most ``q`` keys
  (the option ``q``); a coalition with more keys may recover the data
  (``bcfe/gvw12_ristretto255``, ``bcfe/gvw12_ristretto255_adaptive``);
* ``distributed_keygen`` -- functional keys are issued jointly by ``t`` of
  ``s`` key servers, none of which holds the master key after setup when
  ``t >= 2`` (with ``t = 1`` every server's share is the master key)
  (``sife/cp_ab_pairing``, :mod:`pyfe4ai.schemes.sife.cp_ab_pairing_keyissue`),
  or by ``2 tau + 1`` of ``s >= 2 tau + 1`` key servers, ``tau`` of them
  corrupted at most (``sife/kp_ab_pairing_adaptive``,
  :mod:`pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue`); experimental,
  and secure only with authenticated, confidential channels between the
  requester and the servers, see :doc:`security`.

.. _review-status:

Review status
-------------

Every scheme carries a review status; the full table, with the reason for
each, is on :doc:`security`.

* *reviewed* (|n_reviewed| schemes): checked against its paper, *faithful* or
  *adapted* with the deviations listed.
* *experimental* (|n_experimental|): implemented and checked here, but either
  not covered by a published security argument as it stands (the construction
  or a step of the argument is the project's own, the published argument does
  not cover the construction as printed, the parameters are the project's
  own, or the paper is a preprint), or published and proved with new code
  that was checked only within the project (``sife/kp_ab_pairing_adaptive``).
  All ``bcfe`` schemes are experimental, and most of the threshold,
  attribute-based and identity-based ones.
* *unreviewed* (|n_unreviewed|): not yet checked, the ``ddh_ristretto255``
  schemes.
* *known-insecure* (|n_known_insecure|): a concrete privacy defect is known.
  They are ``mcfe/kp_ab_pairing`` (NPP22 Sec. 5.2) and
  ``mcfe/kp_ab_pairing_per_client``, the version in which each client has an
  attribute set of its own (Sec. 5.4). The defect is in the published
  construction; the authors were notified on 2026-12-21. Both warn when built
  and the ``standard`` profile refuses them. Use them for functionality and
  performance experiments only; the ML adapter takes the first and not the
  second.

A status says how far the implementation was checked against published work,
not how strong the proof is: ``sife/kp_ab_pairing`` is *reviewed* although the
selective version it implements has no proof of its own. The scheme's row on
:doc:`security` says what is proved.

Which scheme for which task
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Task
     - Schemes
   * - Aggregate the gradients of many clients at one aggregator
     - ``mcfe/ring_lwe`` (fast with the Rust extension, packed tensors);
       ``mcfe/ddh`` or ``mcfe/ddh_ristretto255`` for short vectors;
       through :mod:`pyfe4ai.ml` (:doc:`threshold_ml`)
   * - The same without a key authority for functional keys (the setup is
       still trusted)
     - ``mcfe/ring_lwe_decentralized`` (reviewed); ``mcfe/lwe_decentralized``
       or ``mcfe/ddh_decentralized`` (experimental: carry masks of the project's own)
   * - The same without a single decryptor
     - ``mcfe/ddh_threshold`` (reviewed; its threshold layer rests on the
       standard simulation of partial decryptions, with honest-but-curious
       servers, fewer than ``t`` statically corrupted, and no proof of
       correctness); ``mcfe/ring_lwe_threshold``
       (experimental); the ML adapter runs the servers of both in one
       process (``ml_servers``, experimental); see
       :doc:`threshold_ml`
   * - Score one party's features with another party's linear model
     - ``sife/ddh`` (short vectors), ``sife/ring_lwe`` (many vectors per
       ciphertext), ``sife/paillier`` (large values); through
       :func:`~pyfe4ai.ml.encrypt_features` and
       :func:`~pyfe4ai.ml.compute_linear` (:doc:`api/ml`)
   * - Reveal the decision of a small model instead of a score
     - ``bcfe/gc_ristretto255`` (experimental; at most ``max_keys`` keys, an
       honest encryptor, results not authenticated: :ref:`bcfe-security`),
       through :class:`~pyfe4ai.ml.CircuitModel` (:doc:`api/ml`, *Circuit FE
       inference*)
   * - Adaptive (not only selective) security
     - ``sife/fullysec_ring_lwe``; ``sife/damgard`` and ``sife/paillier``
       (ALS16); ``mife/damgard`` and ``mife/paillier`` (ACFGU18 Thm. 3 with
       ALS16); ``mcfe/damgard``, ``mcfe/paillier`` and ``mcfe/fullysec_lwe``
       (ABMPSW20, one-IND in the random-oracle model)
   * - Hide the model weights too
     - ``sife/fh_ipe_pairing``, ``mife/fh_ipe_pairing``,
       ``mcfe/fh_multi_ipe_pairing`` and its threshold and decentralized
       variants
   * - Quadratic functions ``x^T F y``
     - ``quadratic/sgp`` or ``quadratic/quad`` (``x^T F x`` of one party's
       features through :func:`~pyfe4ai.ml.encrypt_features` and
       :func:`~pyfe4ai.ml.compute_quadratic`); across several users
       ``quadratic/miqfe``
   * - Post-quantum assumptions
     - the ``lwe`` and ``ring_lwe`` variants (the decentralized
       ``lwe_decentralized`` derives its keys under a DCR modulus, which is
       not post-quantum)
   * - Decrypt only for keys whose attributes satisfy an access policy
       chosen at encryption
     - ``sife/cp_ab_pairing`` (selective security for one
       challenge ciphertext, and ciphertexts are malleable, so authenticate
       them where tampering matters; policies of ``and``, ``or`` and
       threshold gates over attribute labels, see :doc:`api/policy`)
   * - Decrypt only for one named identity (or one of several), with
       post-quantum assumptions
     - the identity directory :mod:`pyfe4ai.ac.identity_directory`
       (experimental): one ``sife/fullysec_ring_lwe`` instance per identity,
       the key centre holds every identity's master key, ciphertexts name
       their identity; no "and" of identities, no attribute policies on
       lattices (:doc:`security`). For experiments with true identity-based
       encryption on lattices (no per-identity entry, optionally anonymous
       ciphertexts), ``sife/ib_lwe`` (experimental, toy parameters only,
       refused by ``standard``); for vectors of varying length per identity,
       ``sife/ib_unbounded_lwe`` (experimental, a preprint's scheme without
       a security proof, toy parameters only)
   * - Decrypt only for one named identity, with nothing registered per
       identity (an encryptor needs the public parameters and the identity
       string)
     - ``sife/ib_pairing`` (experimental: ET25 Sec. 3 over ACGU20 Sec. 3.2,
       AD-SIM in the standard model from SXDH; ciphertexts of ``2 + 3 (eta +
       1)`` G1 elements; a discrete log with a new base per decryption) or
       ``sife/ib_pairing_rom`` (experimental: ET25 Sec. 5 on BLS12-381, AD-SIM
       in the random-oracle model under an asymmetric DBDH assumption of the
       project's own reading; ciphertexts of ``eta + 1`` GT elements, 576 bytes each; a
       cached discrete log, so faster decryption). Both name the identity in
       their ciphertexts; key escrow; not post-quantum; see
       :ref:`ib-pairing`
   * - Give a key a policy that decides which ciphertexts it opens, for one
       encryptor and without a secret encryption key
     - ``sife/kp_ab_pairing`` (selective version, without a proof of its
       own; any label, no universe; ``sife/kp_ab_pairing_adaptive`` is the
       version the paper proves, for small ``eta``). On lattices, for experiments only, ``sife/kp_ab_lwe``
       (experimental, toy parameters only, refused by ``standard``; a fixed
       universe, and the project's argument covers one policy that accepts a
       ciphertext's labels)
   * - Release the sum of small vectors or statistics only for a key whose
       policy the clients' attributes satisfy
     - no secure choice: ``mcfe/kp_ab_pairing`` (one set of attributes for all
       clients of a label; through :mod:`pyfe4ai.ml` with ``attributes=`` and
       ``policy=``, see :doc:`api/ml`) does this, but it is *known-insecure*
       (:doc:`security`). For experiments only.

``mcfe/kp_ab_pairing`` is known-insecure (above), and is for aggregates of up
to about 10^3 elements, not for the gradients of a large model. Every element
is a ciphertext of its own, of a few kilobytes, and the aggregator pairs
several group elements per client and element. The Ring-LWE MCFE
(``mcfe/ring_lwe``, 10^4 elements, three clients, ``standard`` profile, native
backend, one thread, binary ciphertexts) takes the client 15.0 ms and the
aggregator 4.41 ms on an Apple M4 Pro, at 24.6 B per element
(``benchmarks/PERFORMANCE.md``): use ``mcfe/ring_lwe`` when there is no policy to enforce.

Attribute-based schemes
-----------------------

Eleven schemes tie a decryption to an access policy. Four are compared in
the table: ``sife/cp_ab_pairing`` (Abdalla, Catalano, Gay and Ursu, ACGU20)
and the three of Nguyen, Phan and Pointcheval (NPP22). They differ in three
things, and in how far their papers' proofs go (:doc:`security`). The three
experimental ACGU20 and NPP22 schemes and ``mcfe/ab_uipfe_pairing`` (DMPT25)
follow the table, and ``sife/ma_ab_pairing``, which has no central key
authority, is under *One authority or several*, below;
``mife/ab_uipfe_pairing`` (DMPT25 App. A.1, without labels) and the lattice
key-policy scheme ``sife/kp_ab_lwe`` (toy parameters only) are described in
:doc:`security`.

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20 20

   * -
     - ``sife/cp_ab_pairing``
     - ``sife/kp_ab_pairing``
     - ``mcfe/kp_ab_pairing``
     - ``mcfe/kp_ab_pairing_per_client``
   * - Where the policy sits
     - the ciphertext (CP); the key holds the attributes
     - the key (KP); the ciphertext holds the attributes
     - the key (KP)
     - the key (KP)
   * - Attribute labels
     - a *small universe*: the labels, and the copies of each, are fixed at
       setup (``universe``, ``max_copies``) and the public parameters grow
       with them; a label outside it is refused
     - a *large universe*: any label of up to 1024 characters, hashed to
       ``Z_q``; no universe, only ``max_attributes`` per ciphertext and
       ``max_rows`` per policy
     - as ``sife/kp_ab_pairing``
     - as ``sife/kp_ab_pairing``
   * - Who encrypts, with what key
     - one party, *public-key*: the public parameters are enough
     - one party, *public-key*: the public parameters are enough
     - ``n`` clients, *private-key*: each holds a secret encryption key and
       encrypts one scalar per tag, and a decryption needs all ``n``
     - as ``mcfe/kp_ab_pairing``, each client for a set of attributes of its own
   * - Proof in the paper
     - selective (ACGU20 Thm. 3.2)
     - adaptive for the version with the boxed components (NPP22 Thm. 7);
       this is the selective one, without a proof of its own
     - adaptive, random-oracle model (NPP22 Thm. 14, Cor. 15); known-insecure
     - one-time, NPP22 Thm. 25 (proof only sketched); known-insecure
   * - Status
     - reviewed
     - reviewed
     - known-insecure
     - known-insecure

Two *experimental* schemes of ACGU20 extend the table (:doc:`security`).
``sife/cp_ab_pairing_adaptive`` (Sec. 3.2 with App. C.4; a defect of the
published construction is known, which the library's version does not have,
see :ref:`ab-adaptive-security`) has what
``sife/cp_ab_pairing`` offers with an adaptive proof (AD-IND) instead of a
selective one, at a price: its ciphertexts hold ``2 + 3 eta (rows + 1)``
group elements instead of ``eta + 2 rows + 2``, its public parameters grow
with ``eta (max_columns + universe slots)``, and the discrete log of each
decryption is computed afresh. Consider it, as an experimental scheme, for
short vectors (tens of entries) when the policy or the data may be chosen
after keys are seen.
``mife/cp_ab_pairing`` (Sec. 6 over Sec. 3.1) sums the vectors of
several slots, each encrypted under its own fixed policy with its own key; it
has no labels, so it is not for federated rounds. ``sife/kp_ab_pairing_adaptive``
is ``sife/kp_ab_pairing`` with the dual bases of NPP22's proof (Thm. 7, adaptive):
the same use, a proof that covers it, and ciphertexts, keys and decryption
about ``(eta + 7) / 8`` times larger per label and per row.

*Ciphertext-policy or key-policy.* Take ``sife/cp_ab_pairing`` when the party
that encrypts decides who may read, and each reader's key states what it holds
(a role, an organisation). Take a key-policy scheme when the party that issues
keys decides what each key may open, and the data is described by the
attributes of its ciphertext (a purpose, a region): a key for
``and(purpose:research, region:EU)`` opens only ciphertexts made for both
labels.

*Identity equality.* A policy of one leaf, such as ``id:alice``, gives the
functionality of identity-based IPFE: ``<x, y>`` when the identities match and
nothing otherwise. With ``sife/cp_ab_pairing`` the ciphertext is under the
policy ``id:alice`` and the key for the attributes ``["id:alice"]`` opens it;
with ``sife/kp_ab_pairing`` the ciphertext is for the attributes
``["id:alice"]`` and the key for the policy ``id:alice`` opens it. A key for
another identity (in the ciphertext-policy scheme also one for no attribute)
is refused with :class:`~pyfe4ai.core.exceptions.FEKeyError`. This is the
general scheme with a policy of one leaf, and the identity is a label like any
other (one of the ``universe`` in ``sife/cp_ab_pairing``). It is *not* the
identity-based IPFE of ACGU20 App. C.1, which ``sife/ib_pairing`` builds on:
that is a function encoding of its own (``EncCt(x, id)``, ``EncKey(y, id')``),
not a monotone span program (:ref:`ib-pairing`).

*Small or large universe.* ``sife/cp_ab_pairing`` suits a vocabulary of labels
that is fixed and small: every label and copy adds a pair of G1 and a pair of
G2 elements to the public parameters, and a pair of G2 elements to each key
that holds the label. The key-policy schemes take any label, with no
registration: a ciphertext holds eight G1 elements per attribute and a key
eight G2 elements per row of its policy (in the MCFE schemes a key holds them
for every client, and a ciphertext is that of one client).

*Public or private key.* With ``sife/cp_ab_pairing`` and ``sife/kp_ab_pairing``
anyone who holds the public parameters encrypts, so a data owner needs no
secret. ``mcfe/kp_ab_pairing`` is the multi-client scheme: every client holds a
secret key, the sum over the clients is released by a key whose policy the
clients' attributes satisfy, and one client missing, also one of weight 0,
means no result. It is *known-insecure* (:doc:`security`), so its policy should not be relied on.
The ML adapter aggregates through it with a policy (:doc:`api/ml`), for
experiments. ``mcfe/kp_ab_pairing_per_client`` lets the clients hold
different sets, and is *known-insecure* too. Neither is a choice for
protecting data.

``mcfe/ab_uipfe_pairing`` (Dutta, Mitrokotsa, Pal and Tomy, DMPT25 Sec. 6.1)
is the multi-client key-policy scheme of the standard model
(SXDH): each client encrypts a vector of any length for a set of attributes of
its own, a key weights any indices of each client's vector, and it opens the
sum only when every client's set satisfies its policy; a client encrypts once
under a label. It is *experimental*: its theorem is selective, and the
published security argument does not cover the construction as printed
(:doc:`security`). It costs 41
group elements per coordinate in a ciphertext and in a key, so it suits small
statistics, not whole models.

*One authority or several.* In the schemes above one key authority issues
every key. ``sife/ma_ab_pairing`` (*experimental*) gives each attribute
an authority of its own, anyone can set one up, and there is no trusted setup:
a user collects the keys of its identity ``(gid, u)`` from the authorities of
its attributes, and keys of different identities do not combine. It is the
small-universe scheme of DP23 (Datta and Pal, PKC 2023) with the repair of
Wang (ePrint 2026/2642, a preprint): DP23 as published is broken. Its
security is static only (the policy and every key request fixed before the
authorities' public keys are seen), each
authority occurs once in a policy, and a ciphertext holds ``eta (1 + rows d)``
GT elements, so it suits short vectors and is not for federated learning
(:doc:`security`, *Multi-authority attribute-based IPFE*).

The two single-input schemes of the table are *reviewed* (checked against
their papers) and the two multi-client ones are *known-insecure*. Ciphertexts are malleable and carry their policy or
attributes in the clear, and none is constant-time: :doc:`security` lists what
each paper proves and what it does not.

The registered schemes
----------------------

Classes, kind, capabilities and whether the ``standard`` profile accepts
each scheme, from the registry (:mod:`pyfe4ai.core.registry`):

.. scheme-registry-table::

The ML adapter takes the family and the variant as two arguments
(``FESchemeWrapper("mcfe", "ring_lwe", config)``), not the id. Its
federated helpers accept the labelled schemes (MCFE; SIFE for one client),
not MIFE, and of the threshold and decentralized variants those with the
capability ``ml_servers`` (every one but ``mcfe/uipfe_pairing_decentralized``
and the threshold MIFE), whose servers or clients' key derivation it runs in
one process (experimental, :doc:`api/ml`); the others are used through their
scheme classes. ``python benchmarks/run.py fl-coverage`` in a
source checkout lists, scheme by scheme, whether the federated path works.
