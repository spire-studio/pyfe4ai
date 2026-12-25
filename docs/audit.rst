Audit package
=============

PyFE4AI has **not been externally audited**. This page is the entry point
for an external audit: what to audit first, where the material is, and the
questions the project would like answered. It is not an audit and claims nothing that
:doc:`security` and :doc:`threat_model` do not.

* The package is published with the release, like the rest of the
  documentation, so that anyone can check the library with it.
* The results of an external audit will be published, here and in
  ``SECURITY.md``, with the fixes they lead to.
* Of the project's internal reviews, the conclusions and the fixes are
  published (`Internal reviews`_); the working material is not.
* A finding that should not be public yet goes through the reporting channel
  of ``SECURITY.md``, not through this page.

Scope
-----

The audit covers the *stable* tier of the compatibility promise
(:doc:`compatibility`) first, by priority. Every registered scheme is in one
of the groups below (the test ``tests/api/test_audit_package.py`` keeps them
in step with the registry).

* **A1** -- ``sife/ring_lwe``, ``sife/fullysec_ring_lwe``, ``mife/ring_lwe``,
  ``mcfe/ring_lwe``, ``mcfe/ring_lwe_decentralized``, ``sife/cp_ab_pairing``,
  ``sife/kp_ab_pairing``, ``mife/ddh_threshold``, ``mcfe/ddh_threshold``.
  The Ring-LWE schemes carry the ML adapter (gradient aggregation) and the
  largest part of the native core (NTT, RNS moduli, packing); their widths are
  derived by the project from the constraints of BMMS21 Sec. 4.2 (with a
  packing factor of its own derivation for ``sife/ring_lwe`` and
  ``mife/ring_lwe``), and
  ``sife/fullysec_ring_lwe`` uses ``m >= 5`` key polynomials instead of the
  paper's 3. The attribute-based schemes are new in 0.5 (the version of
  ``sife/kp_ab_pairing`` implemented has no proof of its own), with a new
  policy compiler. The two DDH threshold schemes are the only threshold
  schemes of the stable tier.
* **A2** -- ``sife/lwe``, ``mife/lwe``, ``mcfe/lwe``, ``mcfe/fullysec_lwe``,
  ``sife/paillier``, ``mife/paillier``, ``mcfe/paillier``. Dense-LWE
  parameters and the exact Gaussian sampler (FACCT); the DCR moduli, which
  ``standard`` does not cache, and the rounded Gaussian of the DCR schemes.
* **A3** -- ``sife/ddh``, ``sife/ddh_dynamic``, ``sife/damgard``,
  ``mife/ddh``, ``mife/damgard``, ``mcfe/ddh``, ``mcfe/damgard``,
  ``sife/fh_ipe_pairing``, ``sife/part_fh_ipe_pairing``,
  ``mife/fh_ipe_pairing``, ``mife/fh_multi_ipe_pairing``,
  ``mcfe/fh_multi_ipe_pairing``, ``mcfe/fh_multi_ipe_pairing_decentralized``,
  ``quadratic/quad``, ``quadratic/sgp``, ``quadratic/miqfe``. Safe-prime
  groups and discrete logarithms (the oldest and most reviewed code), and
  standard constructions over pairings (BLS12-381 arithmetic from arkworks).
* **A, formats and correctness only** -- ``sife/fullysec_lwe``,
  ``mife/fullysec_lwe``, ``mcfe/paillier_decentralized``. Stable, but
  ``standard`` refuses them (their sizes are not practical), so only their
  formats and correctness under ``toy`` matter.
* **B (optional, later)** -- ``mife/lwe_threshold``, ``mcfe/lwe_threshold``,
  ``mcfe/ring_lwe_threshold``, ``mcfe/fh_multi_ipe_pairing_threshold``,
  ``mcfe/ddh_decentralized``, ``mcfe/lwe_decentralized``, ``bcfe/gc_ristretto255``, ``bcfe/gc_mlkem``,
  ``bcfe/gvw12_ristretto255``, ``bcfe/gvw12_ristretto255_adaptive``,
  ``sife/ddh_ristretto255``, ``mife/ddh_ristretto255``,
  ``mcfe/ddh_ristretto255``, ``sife/cp_ab_pairing_adaptive``,
  ``mife/cp_ab_pairing``, ``sife/kp_ab_pairing_adaptive``,
  ``sife/ma_ab_pairing``, ``mcfe/ab_uipfe_pairing``, ``mife/ab_uipfe_pairing``,
  ``mcfe/uipfe_pairing_decentralized``, ``sife/ib_lwe``,
  ``sife/ib_unbounded_lwe``, ``sife/kp_ab_lwe``, ``sife/ib_pairing``,
  ``sife/ib_pairing_rom``; with
  them the threshold key issuance of ``sife/cp_ab_pairing`` and of
  ``sife/kp_ab_pairing_adaptive``, and the identity directory. The
  experimental tier: constructions and arguments of the project's own,
  unreviewed variants, published or preprint constructions whose published
  arguments do not cover them as printed, or whose parameters or steps are
  the project's own (the ACGU20, NPP22, DMPT25 and lattice schemes), a repair whose
  proof is in a preprint (``sife/ma_ab_pairing``), a published composition
  whose condition the papers do not state (``sife/ib_pairing``, ET25 Sec. 3
  over ACGU20 Sec. 3.2), and a published scheme moved to another kind of pairing group under an
  assumption of the project's own reading (``sife/ib_pairing_rom``, ET25 Sec. 5 in a
  type-3 group), to be audited once their protocols have been stable for a
  release. The
  lattice schemes have toy parameters only; for them the questions are the
  constructions and the project's arguments, not concrete security.
* **Not in scope** -- ``mcfe/kp_ab_pairing``, ``mcfe/kp_ab_pairing_per_client``:
  known to be insecure (:doc:`security`).

Besides the schemes:

* **The native core** (``rust/core``, ``rust/native``): bit-for-bit agreement
  with the Python reference (the existing agreement tests); memory safety at
  the PyO3 boundary, the ``unsafe`` blocks, the overwriting of copies of
  secrets; constant time on the paths of :ref:`side-channels`, and the paths
  stated not to be constant-time. Added last in 1.0: the G1
  square root and the kernels over encoded G1 points (Q24), the optional
  stable-ABI build (Q25), Ed25519 (Q22), ML-KEM-768 (the ``ml-kem`` crate)
  with the hybrid label KEM of ``bcfe/gc_mlkem`` (Q31), and the MP12 trapdoor
  sampling with the arbitrary-centre Gaussian (Q26).
* **Parameters**: the ``standard`` floors and presets
  (``pyfe4ai/core/profiles.py``), the lattice-estimator scripts of
  ``tools/params/`` and their output, the DCR and DL sizes.
* **Sampling**: the exact discrete Gaussian (FACCT) and the rounded one, the
  rules choosing between them, the flooding noise; the arbitrary-centre
  Gaussian of the lattice trapdoor samplers.
* **Hashing**: the label hashes, the domain separation of ``hash_to_curve``
  (also the three hash functions of ``sife/ma_ab_pairing`` and the hash of
  the identity of ``sife/ib_pairing_rom``), the SHAKE
  expansions.
* **Parsing and checks**: the strict parsing of records, ``pp_binding``, the
  MAC tags.
* **The parameter cache**: its trust model and the regeneration of records
  that do not match.
* **The compatibility rules** (:doc:`compatibility`): whether any path lets a
  record known to be insecure be accepted again.

Not in scope: ``benchmarks/``, ``examples/`` and the site; the ML adapter as a
deployment (it plays every role in one trust domain); side channels of the
Python layer.

Material
--------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - What
     - Where
   * - A fixed commit and tag, reproducible build
     - the release; ``docker/`` for the images of the test matrix
   * - Threat model
     - :doc:`threat_model`
   * - Every scheme: reference, fidelity, deviations, status
     - the registry (:func:`~pyfe4ai.core.status.get_scheme_status`), the
       README status table, :doc:`security`, the module docstrings
   * - What the papers prove, and the notions checked against them
     - :doc:`security`; :doc:`threat_model` (section "Security notions
       checked against the papers")
   * - Arguments of the project's own
     - :doc:`security` (threshold layers, bounded-key and bounded-collusion
       FE, both threshold key issuances, identity directory, the ABDP15 LWE
       proof used, the project's arguments for the ACGU20, NPP22, DMPT25 and
       lattice schemes, the checks of Wang's repair of DP23), with the
       details on :doc:`security_access_control`, :doc:`security_circuits`
       and :doc:`security_lattice_toy`; :doc:`rns_modulus`; the module
       docstrings
   * - Compatibility rules and deprecations
     - :doc:`compatibility`, :doc:`deprecations`,
       :mod:`pyfe4ai.core.stability`
   * - Known and fixed issues
     - :doc:`security`, :doc:`threat_model`, ``SECURITY.md``,
       ``CHANGELOG.md``
   * - Parameter derivation
     - ``tools/params/`` (lattice-estimator), :doc:`configuration`
   * - Regression tests of reviews and attacks
     - ``tests/security/``, ``tests/hardening/`` (strict parsing, format
       mutations), ``tests/compat/`` (record fixtures), the agreement tests
       of the native backend
   * - Side channels
     - :ref:`side-channels`, :ref:`side-channel-measurements`; the harness ``rust/core/examples/ct_dudect/``
       (``main.rs`` and the generated ``data.rs``)
   * - Dependencies
     - ``pyproject.toml``, ``rust/*/Cargo.toml`` and ``Cargo.lock``: gmpy2,
       numpy, arkworks, curve25519-dalek, ml-kem, PyO3; ``LICENSE-THIRD-PARTY``
       (the crates linked into the extension, regenerated by
       ``tools/third_party_licenses.py``)

Questions for the auditors
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 6 74 20

   * - No.
     - Question
     - Scope
   * - Q1
     - The Ring-LWE widths and moduli, derived from BMMS21 Sec. 4.2 with the
       smoothing conditions its Table 1 leaves out: do they meet every
       condition of the paper's proofs? Does the project's derivation of the
       packed case (:ref:`packed-ring-lwe`) hold?
     - A1
   * - Q2
     - ``sife/fullysec_ring_lwe`` uses ``m >= 5`` key polynomials, since
       ``m = 3`` admits no modulus under the constraints of App. C.1: is the
       reasoning right, and is the scheme secure with it?
     - A1
   * - Q3
     - ``sife/kp_ab_pairing`` implements the selective version of NPP22 Fig. 1;
       the paper proves only the version with the boxed components (Thm. 7),
       which is ``sife/kp_ab_pairing_adaptive``. Is there an acceptable
       argument for the selective version, and are the boxed components used
       only in the proof?
     - A1
   * - Q4
     - Do the changes of ``sife/cp_ab_pairing`` to ACGU20 (``a = (1, a2)``,
       the rows of attributes outside the policy omitted, the decoding of
       App. B.2 with its sign corrected) keep Thm. 3.2?
     - A1
   * - Q5
     - Threshold DDH: do the Shamir shares and partial decryptions reveal no
       more than the result to honest-but-curious servers, and are the
       consistency checks of the combination sufficient?
     - A1
   * - Q6
     - The native FACCT sampler agrees with the Python reference bit for bit
       and defers to the exact threshold in a band of 2^-100: does that add
       a measurable bias or timing difference? Is the constant-time
       acceptance test and exponential right?
     - A2
   * - Q7
     - The constant-time results: the paths measured, the method, the
       thresholds and the list of exceptions. Please look first at the
       garbling with the seed secret: on an Apple M4 Max, without the
       processor's data-independent-timing mode (DIT) the shape of its time
       distribution depends on the seed (fresh seeds in both classes were
       clean in three runs, two fixed seeds against each other flagged in
       eight of nine runs (three pairs, three runs each)), and with DIT set, as
       the garbling does since 1.0, the same pairs were clean in nine runs
       (three each), while every mean stayed within the control; on an Apple
       M2 Max the pairs were clean without DIT (see *Cropped tests* in
       :doc:`security_side_channels`). The mechanism was not found, and whether this could
       be exploited was not evaluated. Is setting DIT
       around the garbling alone (not the label encryption) the right
       remedy?
     - native core
   * - Q8
     - The compatibility rules and their security exception: can a record
       known to be insecure be accepted again?
     - all
   * - Q9
     - The trust model of the parameter cache: is local write access the
       only premise needed?
     - all
   * - Q10
     - The label hashes and the domain separation of ``hash_to_curve``.
     - all
   * - Q11
     - The flooding noise of the threshold layers, accounted one sample per
       partial decryption; replicated sharing and its seeded variant.
     - B
   * - Q12
     - The stateful issuance of ``bcfe/gc_ristretto255`` and the threshold
       key issuance of ``sife/cp_ab_pairing`` and of
       ``sife/kp_ab_pairing_adaptive`` (PRSS coins, local products of degree
       ``2 tau``, the combiner's pairing check).
     - B
   * - Q13
     - The timing method: both classes run the same code on one buffer drawn
       from a seed, and a result is judged by its effect size against a
       SHAKE-256 control. Is it adequate, can it stand in for a formal
       check, and how should cropped tests that flag with the means within
       the control be read? For the garbling with the seed secret (Q7), an
       A/A test with fresh seeds and two fixed seeds against each other
       separated the method from the secret.
     - native core
   * - Q14
     - FACCT is a rejection sampler, whose time follows the number of
       candidates and the order of its decisions, neither of which depends on
       the values returned. Is replaying one sample's decisions with other
       values (``facct_values``, ``facct_values_cond``) the right test that
       the time does not depend on the values, and is preparing the same cache
       state for both classes enough (a first version, which did not, showed
       differences between identical values)?
     - A2
   * - Q15
     - The garbling of ``bcfe/gc_ristretto255`` selects by the bits of ``x``
       with masks, and its label KEM by the bits of ``w``. The garbling was
       timed by the core's harness, the KEM only from Python (a resolution of
       25 to 110 ns per call): is that enough, and what would a finer
       measurement of the KEM need?
     - B
   * - Q16
     - The threshold key issuance (both schemes) leaves mutually
       authenticated, confidential channels to the application and does not
       encrypt partial keys itself: is that division acceptable?
     - B
   * - Q17
     - ``sife/cp_ab_pairing_adaptive`` (ACGU20 Sec. 3.2 with App. C.4) uses
       a function encoding that an exact rank test shows satisfies Def. 3.5
       in the strong form the proof needs (with ``w0`` public). Does Thm.
       3.6 hold with it?
     - B
   * - Q18
     - ``sife/kp_ab_pairing_adaptive`` gives each occurrence of a label on
       several rows of a policy a copy attribute of its own (``max_copies``,
       default 1: a repeated label is refused unless configured). Does NPP22
       Thm. 7 hold for the scheme as implemented?
     - B
   * - Q19
     - ``mife/cp_ab_pairing`` (ACGU20 Sec. 6) requires that every honest
       slot of a key has a ciphertext. Does SEL-IND hold under this
       restriction, and is the check in the scheme enough?
     - B
   * - Q20
     - ``mcfe/ab_uipfe_pairing``, ``mife/ab_uipfe_pairing`` and
       ``mcfe/uipfe_pairing_decentralized`` (DMPT25): can a proof be given
       for the three schemes as implemented, and is there an attack on them?
       Is the rule of one ciphertext per client (party) and label, which
       every labelled MCFE needs, enforced well enough by the client's crypto
       object?
     - B
   * - Q21
     - GVW12 Sec. 5 over single-key instances of the SS10 kind
       (``bcfe/gvw12_ristretto255``) needs a lemma of its own (a hybrid over
       the table positions); for ``bcfe/gvw12_ristretto255_adaptive`` the
       hybrid of GVW12 Thm. 5.1 is reordered for keys after the ciphertext,
       since the printed simulator needs a key's function at ciphertext time;
       the bound ``2^-sigma`` is per coalition, so the key sets and the PRF key
       must stay secret. Do these three points hold?
     - B
   * - Q22
     - The slot lists of the bcfe schemes are signed with the project's own
       Ed25519 (RFC 8032 with the strictest verification rules; the Python
       reference and the native code agree byte for byte and pass the RFC
       vectors). Is the implementation correct, is the verification as strict
       as stated, and is signing, which uses the authority's secret key,
       constant-time?
     - B, native core
   * - Q23
     - The parser of the Bristol Fashion import is strict and bounded; the
       results of the bcfe schemes are not authenticated, so a dishonest
       encryptor can make a key holder decrypt any value. Is the parser sound,
       and does the documentation say enough about the unauthenticated
       results?
     - B
   * - Q24
     - G1 decoding takes a sliding-window square root (the exponent
       ``(p + 1) / 4`` fixed at compile time) and keeps the subgroup check;
       the new kernel ``bls_pair_encoded`` makes the subgroup check optional
       (no caller in 1.0 passes ``check=False``). Is the set of accepted
       encodings really unchanged?
     - native core
   * - Q25
     - The optional stable-ABI build holds borrowed references across the
       PyO3 boundary (``gather``) and relies on CPython details, such as
       one-character ``str`` objects being shared. Is that safe on CPython
       3.10 to 3.13?
     - native core
   * - Q26
     - ``sife/ib_lwe`` (ACGU20 Sec. 4, toy parameters only): ``Z_id`` is a
       function of the identity, the widths and the min-entropy condition
       follow the project's own estimate, and the trapdoor is the
       computational one of MP12. Does Thm. 4.10 hold for the scheme as
       implemented? Does SamplePre with the arbitrary-centre Gaussian
       (Falcon's ``SamplerZ``, about ``2^-120`` from its target, in Python and
       natively) sample the right distribution, and how should the small
       dependence of its time on the values drawn (:ref:`side-channels`) be
       judged?
     - B, native core
   * - Q27
     - ``sife/ib_unbounded_lwe`` (CT26 Sec. 5, a preprint, toy parameters
       only) has no proof. Is there an attack on the scheme as implemented,
       and can a proof be given?
     - B
   * - Q28
     - ``sife/kp_ab_lwe`` (PD21 Sec. 4, LATINCRYPT 2021, toy parameters only):
       the project's argument covers one policy that accepts the challenge
       labels, with any number of its keys. Is the guidance (keys of at most
       one policy that accepts each label set) adequate? Does the project's
       argument hold for the scheme as implemented, and is there an attack on
       it?
     - B
   * - Q29
     - The threshold key issuance of ``sife/kp_ab_pairing_adaptive`` (``2 tau
       + 1`` of ``s`` servers, Shamir shares of the basis vectors, PRSS coins
       and zero-sum masks named by row, a request digest that covers the
       quorum, no messages between servers) reduces its security to NPP22
       Thm. 7 with a PRF, a collision-resistant digest and a statistical term
       (the project's argument, reviewed and checked again). Is the reduction
       right, and is static corruption of servers and users an acceptable
       model?
     - B
   * - Q30
     - ``sife/ma_ab_pairing`` implements Wang's repair (ePrint 2026/2642, a
       preprint) of DP23 Sec. 5. Do Wan26 Thm. 4 (static security, random
       oracles, asymmetric DBDH) and its extension to several ``u`` per gid,
       with the index list as an input of H3 (a deviation of the library),
       hold? Are the hash encodings (length-prefixed inputs, RFC 9380, three
       DSTs) and the gid rule right?
     - B
   * - Q31
     - ``bcfe/gc_mlkem`` masks each label with a random oracle of both the
       ristretto255 and the ML-KEM-768 shared secrets, so that the labels stay
       hidden if either assumption holds. Its argument is classical (random
       oracle model), its slot list is still signed with Ed25519, and its
       128-bit labels and slot secrets cap a quantum search at about
       ``2^64``. Is the combiner sound, and are these claims worded
       correctly?
     - B, native core
   * - Q32
     - ``sife/ib_pairing_rom`` moves ET25 Sec. 5 from a symmetric pairing to
       BLS12-381 with ``H(id)``, ``h2`` and the keys in G1 and ``g2^s``,
       ``h1`` in G2. Does ET25 Thm. 3 carry over, step by step, to that
       placement under DBDH-a12 (given ``g1, g2, g1^a, g2^a, g1^b, g2^c``,
       ``e(g1, g2)^(abc)`` is pseudorandom), and is DBDH-a12 an acceptable
       assumption on BLS12-381? Is the hash of the identity right (one RFC
       9380 ``hash_to_curve`` per coordinate, inputs length-prefixed after the
       ``pp_binding``)?
     - B
   * - Q33
     - ``sife/ib_pairing`` applies the transformation of ET25 Sec. 3 to ACGU20
       Fig. 7 with the identity encoding of App. C.1 in dimension ``eta + 1``.
       The composition needs Def. 3.5 for every vector of ``Z_p^(eta+1)`` with
       ``w0`` revealed (every key of Fig. 7 holds ``k3 = [W_0 k1]_2``), which
       the project checked by an exact rank argument; ET25 Thm. 1 is used for
       challenges of one identity only (Fig. 7 does not hide identities). Is
       that the form Thm. 3.6 needs, and does ET25 Thm. 1 apply to an IBIPFE
       that computes inner products in the exponent and decrypts a bounded
       discrete log? Is the map of identities to ``Z_p`` (SHAKE-256 of the
       ``pp_binding`` and the identity) adequate?
     - B

Internal reviews
----------------

The project reviews its own changes (a separate review of each change that
touches security, with tests that reproduce every finding, then a second check
of the fixes). These are not external audits. Their conclusions and fixes:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Area
     - Conclusion and fix
   * - Threshold LWE layers (v0.3.0)
     - Shamir sharing with ``t < s`` let partial decryptions reveal the
       decryption noise modulo small integers. Fixed in v0.4.0 by replicated
       sharing, the default for ``t < s`` (``SECURITY.md``, "Fixed Issues").
   * - Parameters and samplers (v0.3.0)
     - Samplers short of their budgets, Ring-LWE widths for norm ``X``
       instead of ``3X``, ABDP15 dimensions read at the wrong width, key
       shares not bound to their parameters, a race in the ML adapter. Fixed
       in v0.4.0 (``SECURITY.md``, ``CHANGELOG.md``).
   * - ABDP15 over LWE
     - The simulation of Thm. 2 of the PKC 2015 paper does not cover noisy
       LWE keys; the library relies on the proof of the full version (ePrint 2015/017) and sizes
       the parameters by it (:doc:`security`).
   * - NPP22 multi-client schemes (0.5)
     - ``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client``: a privacy
       defect of the published construction is known; the authors were
       notified on 2026-12-21. Both registered as
       known-insecure and refused by ``standard`` (:doc:`security`).
   * - Native kernels after ``fork``
     - Forked children could crash on macOS after multi-threaded native
       calls. Fixed: native calls in a forked child run single-threaded
       (``CHANGELOG.md``).
   * - Bounded-key FE (1.0)
     - The security argument was reviewed twice; it holds as stated in
       :doc:`security` after fixes, with the honest encryptor and the other
       conditions listed there.
   * - Threshold key issuance and identity directory (1.0)
     - The issuance argument was reviewed, revised and checked again; the
       conditions stated in :doc:`security` came out of it (only ``True``
       approves a request, the requester comes from the transport, partial
       keys are secret). The directory's identity rule was made independent
       of the reader's Unicode version.
   * - Public claims and compatibility (1.0)
     - The security claims of the documentation were checked against the
       registry and the papers (:doc:`threat_model`), and the compatibility
       promise against the record formats; the wording was corrected where
       it said too much or too little.
   * - Native FACCT timing (1.0)
     - The acceptance test and the exponential depended on the values drawn:
       replaying one sample's decisions with other values moved the time by
       about 4 %. Fixed in 1.0: both are branch-free, with the same samples
       bit for bit, and the same replay (corrected for a cache artefact of its
       first version) shows no difference (:ref:`side-channels`).
       Tests of whole seeds with the same counts could not separate the
       values from the order of the decisions.
   * - ACGU20 adaptive and multi-input, NPP22 adaptive KP (1.0)
     - A defect of the published construction of the adaptive CP scheme is
       known; the library's version does not have it. In the multi-input scheme every honest slot of a key must have a
       ciphertext.
       The adaptive KP
       scheme gives a repeated label copy attributes (``max_copies``). Sound
       after the fixes.
   * - Threshold key issuance of the adaptive KP-AB-IPFE (1.0)
     - The argument was reviewed and checked again: it holds. The coins must be
       named by row, not by label (two copies of one label sharing them let a
       lone requester forge rows); the request digest covers the quorum.
   * - Multi-authority attribute-based IPFE (1.0)
     - DP23 and DKW21b are broken, as Wang showed (ePrint 2026/2642); the
       authors' errata confirm it. Wang's repair of DP23 Sec. 5 was re-derived independently
       and holds with conditions (the index list in H3, length-prefixed
       hashing, full zero sharings); the code review found Low issues only,
       all fixed.
   * - DMPT25 (1.0)
     - The published security arguments do not cover the constructions as
       printed; the details will be published once the authors have been
       notified. Registered as experimental.
   * - Bounded-collusion FE, GVW12 (1.0)
     - The SS10 single-key instances of the non-adaptive scheme need a lemma
       of their own; for the adaptive scheme the hybrid of Thm. 5.1 is
       reordered for keys after the ciphertext. Sound after the fixes.
   * - Signed slot lists and hybrid ML-KEM-768 labels of bcfe (1.0)
     - With the authority's key pinned by the encryptor, tampered, reordered
       and truncated slot lists are refused, and rolled-back and forked ones
       against the history of the same encryptor object (a fresh encryptor,
       or one in another process, has none). Results are
       not authenticated (documented). The hybrid label KEM was reviewed with
       fixes; its claim is classical, not a post-quantum proof.
   * - Lattice identity-based and attribute-based IPFE (1.0, toy only)
     - ``sife/ib_lwe``: ``Z_id`` derived per identity and parameters by the
       project's own estimate; the toy trapdoor is recovered by lattice
       reduction (toy parameters have no security).
       ``sife/ib_unbounded_lwe``: no proof (the published security argument
       does not cover the construction as printed). ``sife/kp_ab_lwe``: the
       published security argument does not cover the construction as
       printed; keys of several accepting policies are outside the proof
       (documented; the library cannot prevent it). RD25's unbounded schemes are not
       implemented (a defect of its uIPFE #1 as published is known).
   * - Packed Ring-LWE ciphertexts (1.0)
     - Up to 0.5.0 the widths of ``sife/ring_lwe`` and
       ``mife/ring_lwe`` covered one plaintext difference per ciphertext,
       although a ciphertext packs up to ``ring_n`` vectors. Fixed in 1.0 by
       a packing factor on ``sigma1`` from the project's derivation of the
       packed case, reviewed with fixes (:ref:`packed-ring-lwe`). The MCFE
       family needs none, given at most one ciphertext per client and label
       and, under a key's label, a ciphertext of every client with a nonzero
       weight in the key.
