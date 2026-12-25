Toy lattice schemes in detail
=============================

Three lattice schemes run with toy parameters only: they have no security, and
the ``standard`` profile refuses them. This page has their constructions,
parameters and the state of their arguments; the conclusions are on
:doc:`security` (:ref:`ib-lwe`, :ref:`ib-unbounded-lwe`, :ref:`kp-ab-lwe`).

.. _ib-lwe-details:

Identity-based: sife/ib_lwe
---------------------------

``sife/ib_lwe`` (:mod:`pyfe4ai.schemes.sife.ib_lwe`) is the lattice
identity-based IPFE of ACGU20 Sec. 4 (Fig. 11): GPV identity-based
encryption with the ALS inner-product scheme (the WFL19 variant of the
paper's App. A). The public key is a trapdoored matrix ``A``; an identity is
hashed to ``U_id``; the key for ``(id, y)`` is ``Z_id y`` with ``A Z_id =
U_id``; a ciphertext for ``(id, x)`` decrypts only with keys of ``id``.
Encryptors need the public parameters and nothing per identity.

* **Security.** AD-IND in the random-oracle model under LWE (ACGU20
  Thm. 4.10). The reduction loses a factor ``Q^2`` in the oracle queries,
  which the parameters do not count, and the model is the classical random
  oracle, not the quantum one.
* **The implementation**, of the project's own, which is why the status is
  *experimental*:

  - ``Z_id`` is a function of the identity: its preimages are sampled with
    bits from SHAKE-256 keyed by a PRF key of the master key, so every key of
    an identity uses the same ``Z_id``.
  - The widths and the min-entropy condition follow the project's own
    estimate (a Gaussian parameter of ``Z_id`` of at least ``10 |x1 - x0| <=
    20 X sqrt(eta)``, Lemma A.4; ``log2 theta(|x'| / rho)`` bits of
    min-entropy per coordinate, which holds for ``m = n (k + 2)``).
  - The trapdoor is the computational one of MP12 Sec. 5.2 (``A = [I | Ahat
    | G - Abar R]`` with ternary ``R``), ``q`` is prime, inputs are signed
    (``|x_i| <= X``, ``|y_i| <= Y``) with centred decoding.

* **Toy only.** At 128-bit parameters (the lattice estimator's table, the
  statistical MP12 trapdoor) the block ``G - Abar R`` of the public key, which
  no seed can replace, has 4.2 to 18 GB, a ciphertext 3.8 to 11 MB and a key
  1 to 3.3 MB (``eta = 10`` to ``1000``, ``X = Y = 16`` to ``255``;
  :func:`~pyfe4ai.primitives.lattice.ib_lwe_params.ib_lwe_standard_point`).
  ``standard`` refuses the scheme and the ML adapter refuses it too. The toy
  parameters have **no security**: at the default ``lwe_n = 64`` the trapdoor
  ``R`` is recovered from the public key by one LLL reduction and Babai's
  nearest plane in about 30 seconds (the block ``G - Abar R`` is an LWE instance
  with ternary secret and error and a modulus of about 2^56), after which
  every identity's keys can be made; the ciphertexts' LWE is weak as well.
* **Identity in the ciphertext.** By default a ciphertext names its identity,
  so a key of another identity is refused (``FESchemeError``). With
  ``anonymous=True`` it does not, and the ciphertext hides its identity from
  whoever holds no key of it (Case 2 of the proof). A holder of a key of the
  identity recognises the ciphertexts made for it (they decrypt close to a
  multiple of the scaling), and a key of another identity decrypts a
  ciphertext to an unrelated value in range, rarely ``None``, never an error. The identity field is a claim, not
  authenticated; like ``sife/fullysec_lwe`` the scheme is malleable and has
  no CCA security.
* **The key centre** holds the trapdoor and derives every identity's keys
  (key escrow, as in any identity-based encryption), and it authenticates
  nobody. It applies the identity rule of the identity directory when it
  issues a key. Copies of a key generator (``fork``, ``pickle``) derive the
  same ``Z_id`` and so issue consistent keys; its master key (the seed of
  ``R`` and the PRF key) is to be kept like any master key.
* **Samplers.** The preimages use :mod:`pyfe4ai.primitives.lattice.trapdoor`
  and the arbitrary-centre Gaussian of
  :mod:`pyfe4ai.primitives.sampling_center` (see :ref:`gaussian-sampling` and
  :ref:`side-channels`).

.. list-table:: ``sife/ib_lwe`` and the identity directory
   :header-rows: 1
   :widths: 24 38 38

   * -
     - ``sife/ib_lwe``
     - identity directory (:mod:`pyfe4ai.ac`)
   * - Encryptor needs
     - the public parameters only (identity-based encryption)
     - the directory entry of the identity, checked against a digest
   * - Identity hidden in the ciphertext
     - with ``anonymous=True``
     - no
   * - Security argument
     - ACGU20 Thm. 4.10, with parameters by the project's own estimate
       (experimental)
     - the reviewed ``sife/fullysec_ring_lwe`` per instance; the directory is
       the project's own (experimental)
   * - Parameters
     - toy only
     - ``standard`` available
   * - Key escrow
     - yes
     - yes

ET25 (Edamura and Takayasu, PKC 2025, Sec. 4) gives a lattice
identity-based IPFE modulo ``p`` with a tight proof in the quantum
random-oracle model, and with its Sec. 3 a simulation-secure one. The library
does not implement it: a defect of the published construction is known; the
authors were notified on 2026-12-21.

.. _ib-unbounded-lwe-details:

Identity-based, unbounded: sife/ib_unbounded_lwe
------------------------------------------------

``sife/ib_unbounded_lwe`` (:mod:`pyfe4ai.schemes.sife.ib_unbounded_lwe`) is
the identity-based unbounded IPFE of CT26 Sec. 5 (``Pi_3``, strict), a
preprint (Cini and Tairi, ePrint 2026/062 of 2026-01-16). Vectors have any length up to
``max_length``; a key decrypts only ciphertexts of its identity and of its
length. The public key holds two MP12 trapdoored matrices ``A``, ``B`` and
uniform ``W``, ``Y``, ``v``, ``A_1 .. A_256``; an identity is hashed to 256
bits ``b`` and ``A_id = G + sum_i b_i A_i`` (CT26 takes identities as bit
strings; two identity strings with the same bits share ``A_id``, which takes
``2^128`` work to find). A key for ``(id, y)`` of length ``l`` holds
``k_{j,l}``, a short preimage of ``v`` under ``[B | W + j G | Y + l G]`` that
every key of length ``l`` shares, and ``T_{l,id} y`` with ``[A | A_id]
T_{l,id} = D_l``. The coins of each key come from a PRF of the master key. A
ciphertext has ``2 m`` values plus ``3 m + 1`` per coordinate, ``m`` above
``(n + 1) log2 q``.

* **No security proof.** CT26 Thm. 7 claims adaptive IND security from LWE
  in the standard model. The published security argument does not cover
  this construction as printed; the authors were notified on 2026-12-21. No
  other proof is known. The version without
  identities (Sec. 3, not provided) was read, not checked step by step. No
  attack on this implementation is known beyond the generic one on the
  identity hash.
* **Parameters**
  (:func:`~pyfe4ai.primitives.lattice.ib_unbounded_lwe_params.derive_ib_unbounded_lwe_parameters`):
  explicit constants for the paper's ``O(.)`` and ``lambda^omega(1)``:
  flooding at ``2^-stat_param`` (``chi'`` for ``e_2 W~``, ``chi''`` for
  ``<[e_2|e_3|e_4], k>``), ``m`` at the bound of the generalized leftover
  hash lemma, ``tau1`` at the width that the SampleRight step of the proof
  needs with ``W~`` and ``Y~`` as trapdoors, ``tau2`` with ACGU20's Lemma
  A.4 and min-entropy conditions for ``max_length``, ``q`` prime with the
  library's tail factor 12. ``stat_param`` defaults to the toy value 16. The
  trapdoors are MP12's computational ones, so the TrapGen steps of the proof
  become computational (LWE with ternary secrets), and its leftover-hash
  steps apply to the structured ``B`` (an argument of this project, not
  written out).
* **Toy only.** With flooding at ``2^-128`` the LWE problem of the proof
  (``H_{3,k,7}``, ``q / chi`` of about ``2^357`` to ``2^370``) needs a
  dimension beyond the estimator table (``n > 6144``). At ``n = 6144``, a
  lower bound, ``q`` has 373 to 386 bits, the trapdoor blocks of ``A`` and
  ``B``, which no seed can replace, 1.3 to 1.4 TB, a ciphertext 215 to 230 MB
  plus 322 to 345 MB per coordinate and a key 17 to 18 MB per coordinate
  (``max_length`` 4 to 100, ``X = Y`` 4 to 16;
  :func:`~pyfe4ai.primitives.lattice.ib_unbounded_lwe_params.ib_unbounded_lwe_standard_point`).
  Even with flooding at ``2^-40`` it takes ``n`` of about 6000, 377 to 508 GB
  of trapdoor blocks and 94 to 125 MB per coordinate. ``standard`` refuses
  the scheme; the toy parameters (``lwe_n = 16``) have no security.
* **Not for federated learning**, for the same reasons as ``sife/ib_lwe``:
  no ndarray helpers, and the ML adapter refuses it.
* **Compared with** ``sife/ib_lwe``: the standard model instead of the random
  oracle, any length up to ``max_length`` instead of a fixed ``eta``, larger
  ciphertexts, no anonymity claim (ciphertexts name their identity), and no
  proof instead of ACGU20's.

.. _kp-ab-lwe-details:

Attribute-based: sife/kp_ab_lwe
-------------------------------

``sife/kp_ab_lwe`` (:mod:`pyfe4ai.schemes.sife.kp_ab_lwe`) is the key-policy
attribute-based IPFE of PD21 Sec. 4 (Pal and Dutta, LATINCRYPT 2021; the
library follows ePrint 2021/178 of 2021-02-21), built from the attribute-based
encryption of BGG+14
(EUROCRYPT 2014) and the LWE IPFE of ALS16. The key centre fixes a universe
of at most 64 attribute labels; a ciphertext is for a set of them, and a key
for a policy ``P`` (a monotone formula of :mod:`pyfe4ai.policy`) and weights
``y`` decrypts ``<x, y>`` when the ciphertext's labels satisfy ``P``. The
public key holds ``A`` (an MP12 trapdoor, padded with uniform columns), one
uniform ``B_i`` per label and ``D``. ``P`` is compiled to a circuit, ``f =
not P``, and ``B_f`` is its homomorphic evaluation (BGG+14 Sec. 4); a key is
``R_f y`` with ``[A | B_f] R_f = D``. A ciphertext has ``m`` values per label
of the universe, plus ``m + eta``.

* **What the proof covers.** PD21 Thm. 6 claims co-selective IND security
  from LWE. The published security argument does not cover this
  construction as printed; the authors were notified on 2026-12-21. The
  project's own argument (below) gives co-selective
  IND security from LWE for **one** policy that accepts the challenge labels,
  named with those labels before the public parameters, with any number of
  keys for that policy whose vectors are orthogonal to ``x0 - x1``, and any
  keys of policies that reject the challenge labels. A policy here is one
  compiled circuit, one ``B_f``: logically equivalent spellings
  (``and(a, b)`` and ``and(b, a)``, ``a`` and ``and(a, a)``) are different
  policies.
* **Keys of several accepting policies.** Keys of two or more policies that
  accept the same labels are outside the proof and are not safe to issue.
  The library cannot check this condition, since it does not know which
  ciphertexts matter: where it matters, issue keys of at most one policy
  that accepts each set of labels you encrypt under.
* **Policies.** Monotone formulas with ``and``, ``or`` and threshold gates
  (threshold gates rewritten to ``and`` / ``or`` first), compiled to gates of
  fan-in 2, the two shallowest operands first. The circuit's multiplicative
  depth must be at most ``max_depth`` (default 2; ``q`` grows by about
  ``log2(4 n k m)`` bits per level). The paper allows any circuit of bounded
  depth; :mod:`pyfe4ai.primitives.lattice.bgg_eval` also evaluates ``xor``,
  ``nand`` and ``not``, which the scheme does not expose.
* **Parameters**
  (:func:`~pyfe4ai.primitives.lattice.kp_ab_lwe_params.derive_kp_ab_lwe_parameters`):
  ``gamma_S``, the bound on ``s1(S_f)`` at depth ``max_depth``: ``20
  sqrt(m)`` for the ``S_i`` (BGG+14 Lemma 2.5) times ``2 + 2 sqrt(n k m)``
  per level; ``rho`` at least the widths of ``A``'s trapdoor and of
  SampleLeft with ``S_f``, with ACGU20's Lemma A.4 and min-entropy
  conditions; ``tau``, the width of ``e3``, floods the ``eta`` values
  ``Z^T (e1 | e_f*)`` at ``2^-stat_param`` (a factor ``sqrt(eta)`` and a tail
  factor of at least 12 that grows with ``stat_param``), which fits the
  subexponential LWE of the paper's informal Thm. 1; ``q`` prime with the
  library's tail factor 12. ``stat_param`` defaults to the toy value 16. The
  coins of column ``j`` of ``R_f`` come from the PRF key, the digest of
  ``B_f`` and ``j``.
* **The project's argument.** ``B_i = A S_i - a*_i G`` and ``A S_f - f(a*) G
  = B_f``, as in BGG+14. With MP12's computational trapdoor the games are
  reordered: ``D`` is programmed, the ``B_i`` are replaced (the generalized
  leftover-hash lemma on ``m_pad = (n + 1) log2 q + 2 stat_param + log2 n +
  2 log2(64 m)`` uniform columns of ``A``: the leakage ``S_i^T e1`` counted
  as one value mod ``q`` per column, and the last term for the union over the
  at most ``64 m`` columns of the ``S_i``) and the keys of rejecting policies
  are made with ``S_f`` before ``A`` is switched to a uniform matrix. The
  last step uses the conditions of ACGU20 App. A (the width of its Lemma A.4
  and the min-entropy over the ``m`` rows of ``Z1``). This argument was
  checked by the independent review of this implementation, not externally.
* **Toy only.** With flooding at ``2^-128`` the LWE problem of the last step
  needs ``n`` of 5952 to 6144, the end of the estimator table, at depth 0
  with small bounds (``eta X Y`` of a few dozen at most), and a dimension beyond the
  table (``n > 6144``) with larger bounds (the toy defaults among them) and
  from depth 1. There, as lower bounds, ``q``
  has 210 to 600 bits (``max_depth`` 0 to 8), the trapdoor block of ``A`` (no
  seed can replace it) more than 200 GB and a ciphertext more than 60 MB per
  label of the universe
  (:func:`~pyfe4ai.primitives.lattice.kp_ab_lwe_params.kp_ab_lwe_standard_point`).
  ``standard`` refuses the scheme; at the toy defaults the computational
  trapdoor has no security.
* **Labels are claims.** A ciphertext carries its labels in the clear; with
  other labels written in, a key still decrypts only noise, but ciphertexts
  are malleable and not authenticated.
* **Not for federated learning**: no ndarray helpers, and the ML adapter
  refuses it.
* **Compared with** ``sife/kp_ab_pairing`` (reviewed; the selective version
  of NPP22, for which the paper gives no proof): post-quantum assumptions,
  but a fixed universe instead of any label, ciphertexts of ``m`` values per
  label, and an argument of the project's own for one accepting policy
  only.
