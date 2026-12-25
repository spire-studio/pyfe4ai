Security & status
=================

PyFE4AI is a research library and has not been externally audited. This page
lists the review status of every scheme, the parameter presets, and what each
family's security depends on.

.. warning::

   * Treat every scheme as unprotected against timing attacks: nothing in
     PyFE4AI is guaranteed to be constant-time (`Side channels`_).
   * The default parameters are toy values and **not secure**. Set
     ``security_profile="standard"`` (`Security profiles`_).

Report a vulnerability privately, not in a public issue: see `SECURITY.md
<https://github.com/spire-studio/pyfe4ai/blob/main/SECURITY.md#reporting-a-vulnerability>`__.

Details have pages of their own:

* :doc:`security_access_control`: the checks of the DMPT25 schemes and of the
  pairing identity-based schemes.
* :doc:`security_circuits`: the arguments and conditions of the ``bcfe`` schemes.
* :doc:`security_lattice_toy`: the lattice schemes with toy parameters only.
* :doc:`security_side_channels`: how timing was measured, with every number.
* :doc:`rns_modulus`: why the Ring-LWE schemes may use a product of primes.

The README adds the parameters of each profile with their measured costs
(`Security Profiles
<https://github.com/spire-studio/pyfe4ai#security-profiles>`__).

.. toctree::
   :hidden:
   :maxdepth: 1

   security_access_control
   security_circuits
   security_lattice_toy
   security_side_channels
   rns_modulus

Trust assumptions in brief
--------------------------

:ref:`The threat model <threat-model-in-brief>` lists what every scheme assumes: a trusted key
authority, records that are not authenticated, honest-but-curious servers,
one-time rules that callers keep, one copy of a stateful authority, and what is
not covered. The sections below add what each family assumes on top.

Scheme status
-------------

|n_schemes| registered schemes: |n_reviewed| reviewed, |n_experimental|
experimental, |n_unreviewed| unreviewed and |n_known_insecure|
known-insecure. :ref:`review-status` defines the statuses. A status says how
far the implementation was checked against published work, not how strong the
proof is. The experimental schemes, by the reason for their status:

* **Constructions or arguments of the project's own** on top of published
  schemes, with no published proof: the threshold layers of tMIFE-LWE,
  tMCFE-LWE, tMCFE-Ring-LWE and tMCFE-FH-Multi-IPE; the carry masks of
  dMCFE-DDH and dMCFE-LWE; the bounded-key schemes ``bcfe/gc_ristretto255``
  and ``bcfe/gc_mlkem`` (:ref:`bcfe-security`); the bounded-collusion schemes
  ``bcfe/gvw12_ristretto255``, with a lemma of the project's own for its SS10
  single-key instances, and ``bcfe/gvw12_ristretto255_adaptive``, with the
  hybrid of GVW12 Thm. 5.1 reordered (:ref:`bounded-collusion-fe-gvw12`).
* **A published argument with a step of the project's own:**
  ``sife/cp_ab_pairing_adaptive`` (a defect of the published construction is
  known, which the library's version does not have) and ``mife/cp_ab_pairing``
  (the selective case of ACGU20 Thm. 6.3, which the paper does not write out),
  see `Adaptive attribute-based schemes (ACGU20, NPP22)`_; ``sife/ib_pairing``,
  ET25's Sec. 3 transformation over ACGU20 Sec. 3.2 with App. C.1, which ET25
  states, with a condition of the composition checked by the project
  (:ref:`ib-pairing`).
* **A published argument that does not cover the construction as printed:**
  the DMPT25 schemes ``mcfe/ab_uipfe_pairing``, ``mife/ab_uipfe_pairing`` and
  ``mcfe/uipfe_pairing_decentralized`` (`Attribute-based schemes`_), and the
  lattice schemes ``sife/ib_unbounded_lwe`` and ``sife/kp_ab_lwe``, with toy
  parameters only (:ref:`ib-unbounded-lwe`, :ref:`kp-ab-lwe`).
* **Parameters or an assumption of the project's own:** ``sife/ib_lwe``, with
  toy parameters only (:ref:`ib-lwe`), and ``sife/ib_pairing_rom``, ET25
  Sec. 5 moved from a symmetric pairing to BLS12-381 under an asymmetric DBDH
  assumption of the project's own reading (:ref:`ib-pairing`).
* **A proof in a preprint:** ``sife/ma_ab_pairing``, Wang's repair of DP23
  (`Multi-authority attribute-based IPFE`_).
* **New code of a published and proved construction, checked only within the
  project:** ``sife/kp_ab_pairing_adaptive``, the version of NPP22 Sec. 4 that
  Thm. 7 proves (`Adaptive attribute-based schemes (ACGU20, NPP22)`_).

The known-insecure ones are ``mcfe/kp_ab_pairing`` (NPP22 Sec. 5.2) and
``mcfe/kp_ab_pairing_per_client`` (Sec. 5.4, an attribute set for each
client): a privacy defect of the published construction is known, and the
authors were notified on 2026-12-21. They are kept for functionality and
performance experiments.

Query a scheme at runtime with
:func:`pyfe4ai.get_scheme_status(family, variant)
<pyfe4ai.core.status.get_scheme_status>` (or ``"family/variant"``) or
:attr:`FESchemeWrapper(...).status <pyfe4ai.ml.FESchemeWrapper.status>`;
the key generator and crypto objects of a known-insecure scheme emit
:class:`~pyfe4ai.core.exceptions.FESecurityWarning`, and the ``standard``
security profile refuses it (``FEValidationError``, as it refuses any scheme
with a ``refused`` reason). The table is rendered
from :data:`~pyfe4ai.core.status.SCHEME_STATUS`, which is derived from the
scheme registry (:mod:`pyfe4ai.core.registry`); the fidelity values are
defined with :class:`~pyfe4ai.core.registry.SchemeStatus`.

The *tier* is each scheme's tier in the 1.x compatibility policy
(:doc:`compatibility`, :mod:`pyfe4ai.core.stability`): it follows from the
status, and a stable scheme's experimental options or capabilities are named
next to it.

.. scheme-status-table::

.. _published-issues:

Issues in published constructions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The project found issues in published constructions when it reviewed them
for this library. This is the project's reading of the papers; corrections
from the authors are welcome. The authors of the five papers in the table were
notified on 2026-12-21. For two more, ACGU20 (Sec. 3.2 with App. C.4) and
DMPT25, the details will be published once the authors have been notified
(:ref:`ab-adaptive-security`, `Attribute-based schemes`_). This page gives the
conclusion and what the library does, not the technical details.

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Paper
     - Conclusion
     - In the library
   * - NPP22 (ASIACRYPT 2022), Sec. 5.2 Fig. 3 and Sec. 5.4
     - a privacy defect of the published construction
     - ``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client`` are
       *known-insecure*: they warn when built, the ``standard`` profile
       refuses them, and they are kept for functionality and performance
       experiments only (`Known-insecure: mcfe/kp_ab_pairing and
       mcfe/kp_ab_pairing_per_client`_). ``sife/kp_ab_pairing`` is not
       affected.
   * - ET25 (PKC 2025), Sec. 4
     - a defect of the published construction
     - not implemented (:ref:`ib-lwe`); the pairing schemes of its Secs. 3
       and 5 are provided (:ref:`ib-pairing`)
   * - RD25 (ePrint 2025/2232), uIPFE #1 (Sec. 4)
     - a defect of the published construction
     - not implemented (`Further IPFE constructions not provided`_)
   * - CT26 (ePrint 2026/062), Sec. 5
     - the published security argument does not cover the construction as
       printed
     - ``sife/ib_unbounded_lwe``: *experimental*, toy parameters only, no
       security proof; the ``standard`` profile refuses it
       (:ref:`ib-unbounded-lwe`)
   * - PD21 (LATINCRYPT 2021), Sec. 4
     - the published security argument does not cover the construction as
       printed
     - ``sife/kp_ab_lwe``: *experimental*, toy parameters only, with the
       project's own argument for one policy that accepts the challenge
       labels; the ``standard`` profile refuses it (:ref:`kp-ab-lwe`)

.. _security-profiles:

Security profiles
-----------------

The ``security_profile`` entry of a key generator's config selects its
parameters: ``"toy"`` (the default) is fast and **not secure**;
``"standard"`` aims at 128-bit classical security and refuses explicit
values below it. Its exceptions: the pairing-based schemes run on
BLS12-381, about 120-126-bit after the exTNFS attacks (with a
:class:`~pyfe4ai.core.exceptions.FESecurityWarning`),
and |n_refused| schemes are refused. |n_refused_size| of them have no parameter
set that is both secure and usable (|refused_size|); the others are
known-insecure (|refused_insecure|).
:mod:`pyfe4ai.core.profiles` below gives the parameters per family,
including ``matrix_mode`` for the ABDP15 LWE schemes; :doc:`configuration`
lists every option with its default under each profile, and the option
combinations that are refused.

The pairing backends differ in how they treat a serialised group element. The
default BLS12-381 backend checks the encoding and the subgroup of every group
element it deserializes and is not affected by what follows. For the groups
that charm provides (MNT224, BN254, ...) two things have been observed: its
deserializer may hang on a malformed G2 string, and it accepts junk under a
valid type tag. Keys and public parameters for the charm groups must
therefore come from a trusted source. Ciphertexts come from outside: the
attribute-based schemes (``sife/cp_ab_pairing``, ``sife/kp_ab_pairing``,
``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client``) hold only G1
elements in them, refuse any other type tag before charm reads a string, and
refuse a string that is not the one its element serialises to. charm ignores
bytes after an element, and strings cut short have decoded to the honest
element, which suggests that it reads past the end of its buffer; that check
runs after the read, and the other pairing schemes do not make it. Prefer
BLS12-381 for ciphertexts from parties you do not trust. A charm group has no
domain separation tag either: there the key-policy MCFE schemes hash a tag to
G1 by hashing the domain separation tag, a bar and the message as one C string
(see :func:`~pyfe4ai.primitives.pairing.pairing_backend.hash_to_g1`), and only
on BLS12-381 is that hash the RFC 9380 one that the schemes' random-oracle
argument takes.

For the ABDP15 LWE schemes (``sife/lwe``, ``mife/lwe``) the 128 bits are
those of the LWE problem that their security proof reduces to. The
lattice-estimator table is read at the error width
``sigma' = sigma / (1 + B sqrt(eta))`` of that problem (``B = 2 X``, or
``4 X`` per slot of ``mife/lwe``), not at the wider ``sigma`` of the public
key. That makes the dimension 17 to 67 percent larger for
``8 <= X = Y <= 1000``, and up to about twice as large at ``X = Y = 1``.

The proof is the ABDP15 full version (ePrint 2015/017, Oct. 2015), Thm. 4.4
with Thms. 6.6 and 6.7 (Construction 6.5, Sec. 6.2), written out in
F. Bourse's PhD thesis (ENS 2017), Thm. 4.3.5 with Thms. 8.2.2, 8.2.3,
8.3.2. It is not Theorem 2 of the PKC 2015 paper, whose simulation does not
cover noisy LWE keys. The width ``sigma'`` is the condition derived in the
proof of Thm. 6.6 (= Bourse, Thm. 8.2.2); the full version's Sec. 6.2
parameter list states the stronger, sufficient ``(l B + 1) sigma'``.

Hypotheses of the papers that the library meets differently:

- The literal ``p > l B^2`` of Thm. 4.4 / Sec. 6.2 is not needed for the
  Regev instance. The change of basis acts on secret keys mod the LWE prime
  ``q``. The library decodes the integer inner product (``p > 2 eta X Y +
  1``), so admissible keys are orthogonal to ``x1 - x0`` over ``Z``.
- The ``4 X`` per slot of ``mife/lwe`` is the library's ACFGU18 composition,
  covered by neither text.
- The thesis's LWE hardness bound (an absolute width above ``2 sqrt(n)``;
  not stated in the full version) is met under ``standard``:
  ``sigma' >= 2^16``, the table's smallest width.

``mife/lwe_threshold`` is refused, like the ALS16 schemes. Once its modulus
is enlarged for flooding (``stat_param = 128``), it needs a dimension at the
very end of the table at that width (5888 to 6144, with a public matrix of
6.5 to 7.8 * 10^9 entries) for a few small bounds, e.g. ``X = Y`` in
{1, 2, 3, 8, 10} at ``eta = 1``, and beyond it for most others (``X = Y`` =
4 to 6, ``X = Y >= 12``, most ``eta >= 2``).

The opt-in KL-divergence accounting of the flooding noise
(:mod:`pyfe4ai.schemes.threshold.kl`) would bring it to about 4864 for
two clients, ``s = t = 3`` and ``2^40`` flooded values. It applies only with
``flooding_accounting = "kl"``, ``t = s`` and an explicit
``max_partial_decryptions`` budget; the public matrix would still have
4.1 * 10^9 entries (``"stream"`` mode), and the guarantee is weaker and
holds only for the first ``max_partial_decryptions`` partial decryptions of
every server: about ``stat_param - 6.85`` bits in the bit-security sense of
Micciancio and Walter, a total statistical distance of about ``2^-65`` at
``stat_param = 128``. The refusal under ``standard`` holds with either
accounting; ``"kl"`` applies to ``mife/lwe_threshold`` under ``toy``.

.. _packed-ring-lwe:

Packed Ring-LWE ciphertexts
---------------------------

A ciphertext of ``sife/ring_lwe`` and ``mife/ring_lwe`` holds up to
``ring_n`` vectors, one per coefficient (BMMS21 Remark 1; the ML adapter puts
one in each). BMMS21 Sec. 4 proves selective security for one plaintext
difference per ciphertext, and Remark 1 gives no parameters for several.
Since 1.0 the parameters cover packed ciphertexts, by the project's own
derivation of the packed case from the game sequence of BMMS21 Sec. 4
(reviewed within the project, not externally):

* Step G3 -> G4 (Lemma 1) rewrites the keys along a matrix ``B`` whose
  columns span the challenge differences ``x^1_k - x^0_k`` of the packed
  vectors, and the last game needs every difference to be an integer
  combination of the columns modulo ``q`` (it then needs no inverse modulo
  ``q``). Lemma 1 holds for ``sigma1 >= sqrt(2) ||B|| sigma'``. One
  difference per ciphertext has ``||B|| <= 2 X sqrt(eta)``, the width of
  earlier versions.
* Prime ``q`` (``sife/ring_lwe``; ``mife/ring_lwe`` by default): ``B`` is a
  basis of the challenge differences chosen modulo the prime ``q``, ``d`` of
  the differences (``d`` their rank) whose coefficients in the lattice of all
  differences form a matrix invertible modulo ``q``. One exists for every
  prime, and the reduction chooses it after the challenge, ``q`` being public
  and fixed before it. Then ``||B|| <= 2 X sqrt(eta) sqrt(d)``.
* RNS ``q`` (``mife/ring_lwe`` with ``ring_modulus="rns"``), where no single
  choice of differences may work: ``B`` is an integer basis of the lattice
  ``span(differences) ∩ Z^eta``, built from ``d`` independent differences as
  in Micciancio and Goldwasser (*Complexity of Lattice Problems*, 2002,
  Lemma 7.1), with ``||B||^2 <= (2 X sqrt(eta))^2 F(d)`` and
  ``F(d) = sum_{j <= d} max(1, j/4)``.
* ``d = eta`` leaves ``y = 0`` as the only legal key and needs only
  ``B = I``, so ``d <= D* = min(eta - 1, ring_n)``.

So ``sigma1`` is multiplied by ``sqrt(D*)`` in ``sife/ring_lwe`` (1 for
``eta <= 2``), and in ``mife/ring_lwe`` (``3X`` per slot, derived for
``n eta``, which already holds ``sqrt(n)``) by ``sqrt(max(1, D* / n))`` for a
prime and ``sqrt(max(1, F(D*) / n))`` for an RNS ``q``
(:func:`~pyfe4ai.primitives.lattice.ring_lwe_utils.bmms21_packing_factor`);
``sigma2``, ``sigma3`` and ``q`` follow from ``sigma1`` as before, and
``ring_n="auto"`` takes the factor of each candidate. Under ``standard`` this
costs a few bits of ``q``, sometimes a larger ``ring_n``: ``eta = 31``,
``X = 1500``, ``Y = 132`` has 121 instead of 116 bits at ``ring_n = 8192``,
``eta = 65``, ``X = 16``, ``Y = 2683`` needs ``ring_n = 8192`` (115 bits)
instead of 4096. An RNS ``q`` of ``mife/ring_lwe`` that two factors below
``2^62`` cannot hold has three or more. The advantage bound grows with the
number of columns of ``B`` (one RLWE instance each, at most
``min(eta, ring_n)``: ``d = eta`` takes ``B = I``) and, as
without packing, with the number of challenge ciphertexts (for the MIFE,
``n`` times those of a slot); the 128-bit table of ``standard`` is about the
RLWE problem and leaves these factors out.

Versions 0.5.0 and earlier derived ``sigma1`` for one vector per ciphertext,
so their packed ciphertexts with ``eta >= 3`` (``mife/ring_lwe``: where the
factor above exceeds 1) were outside the proof; no attack is known. Their
parameter records are regenerated (with an ``FEWarning``); public parameters
they made under ``standard``, and those of versions <= 0.3.0, which record no
profile, encrypt one vector per ciphertext only (``FEKeyError`` for more),
and ciphertexts made with them still decrypt. The check compares ``sigma1``
with this version's derivation, up to a relative ``1e-9``.

The MCFE family (``mcfe/ring_lwe``, ``mcfe/ring_lwe_threshold``,
``mcfe/ring_lwe_decentralized``) keeps its parameters. Its security assumes
that every client encrypts at most once per label and that, for every label
under which keys are derived, every client with a nonzero weight in a key
has encrypted under that label (`Every client of a key encrypts`_). Then the
label pads (a random oracle) make the values the slots encrypt uniform and a
key reveals only what the inner products determine, so the argument of the
MCFE layer does not use this condition on ``sigma1``, packed or not.

.. _complete-labels:

Every client of a key encrypts
------------------------------

The multi-client schemes over Ring-LWE ``mcfe/ring_lwe`` and
``mcfe/ring_lwe_decentralized``, whose keys are bound to a label, are secure
**only when every client encrypts at most once per label and, for every
label under which keys are derived, every client with a nonzero weight in a
key has encrypted under that label**. The scheme classes check neither.
Without the second condition, if a client never encrypts under a label and
two keys of that label give it the same nonzero weight, the difference of
the two keys cancels its pad: with the other clients' ciphertexts under the
label it gives their inner product with the difference of the weights (for
weights that differ in one client ``i`` only, ``<x_i, y_i - y_i'>``),
although no decryption of the scheme runs. ``mcfe/ring_lwe_threshold``
enforces the second condition: its servers decrypt only with a ciphertext of
every client of the key, and its ciphertexts carry the clients' MAC tags, so
a server takes no ciphertext that a client did not make.

The same holds, with keys of any round and under every label, in the MCFE
schemes whose functional key is the aggregate ``sum_i y_i s_i`` of the
clients' secrets, not bound to a label: ``mcfe/ddh``, ``mcfe/ddh_ristretto255``,
``mcfe/damgard``, ``mcfe/paillier``, ``mcfe/lwe``, ``mcfe/fullysec_lwe``, and
the decentralized ``mcfe/ddh_decentralized`` and ``mcfe/lwe_decentralized``,
whose combined key is that aggregate, and the threshold ``mcfe/ddh_threshold``
and ``mcfe/lwe_threshold``, whose servers share it. There, every client with
a nonzero weight in a key must encrypt under every label whose ciphertexts
the key holder gets. In the MIFE schemes with the pads of ACFGU18 Fig. 4
(``mife/ddh``, ``mife/ddh_ristretto255``, ``mife/damgard``,
``mife/paillier``, ``mife/lwe``, ``mife/fullysec_lwe``, ``mife/ring_lwe``,
and the threshold ``mife/ddh_threshold``), which have no labels, every slot
with a nonzero weight in a key must have a ciphertext, as for
``mife/cp_ab_pairing`` (`Adaptive attribute-based schemes (ACGU20, NPP22)`_).
The threshold layers of ``mcfe/ddh_threshold``, ``mcfe/lwe_threshold`` and
``mife/ddh_threshold`` do not authenticate ciphertexts: a ciphertext that no
client made stands in for a silent one, so whatever their servers check
about the ciphertexts they are given does not enforce the condition.

When it aggregates, the ML adapter's default policy enforces both conditions,
and one weight vector per label: one ciphertext per client and label, and a
ciphertext and a nonzero weight of every enrolled client
(:doc:`threshold_ml`). Callers of the scheme classes must ensure them
themselves.

Threshold trust model
---------------------

The decryption servers of the threshold schemes (tMIFE, tMCFE) are
honest-but-curious: fewer than ``t`` of them learn nothing beyond the result,
but a partial decryption carries no proof of correctness, so one deviating
server changes the result unnoticed. ``combine_decrypt`` accepts partial
decryptions for several enrolled sets and raises if they disagree (see
:func:`~pyfe4ai.schemes.threshold.roles.combine_consistently`); it also
raises (:class:`~pyfe4ai.core.exceptions.FESchemeError`, for one value and
for an ndarray element alike) when the partial decryptions of one set were
computed for different ciphertexts. In
tMIFE-LWE, tMCFE-Ring-LWE and tMCFE-FH-Multi-IPE, servers only decrypt
ciphertexts carrying their clients' MAC tags. With the binary ciphertexts of
tMCFE-Ring-LWE (``ct_format="binary"``, its default; ``"json"`` selects the
format of earlier versions) the tags also cover the digest of the public
parameters, and the encoding is unique (values strictly below ``q``), so that
the flooding noise, seeded with the ciphertexts' bytes, cannot be redrawn by
re-encoding a ciphertext. Its key shares are split by default: a server keeps
its share of the label-independent part of the key once per weights and
receives the shares of the round's label terms per round; a linear sharing
reused with fresh sharings of the label terms is a sharing of each round's
key, the shares of ``t - 1`` servers stay independent of the keys, and the
noise is seeded as for a whole key share (``key_shares="full"`` issues whole
key shares). A server refuses a label part without the weight part of the
same weights and share set, and key shares and ciphertexts of another format
or other public parameters; a combiner refuses partial decryptions of another
format, and partial decryptions of different sharings of one key: every
sharing the key generator issues has a random ``sharing_id`` that the
partials carry, since partials of two sharings (a label shared again after it
left the key generator's cache, ``LABEL_PARTS_KEPT``) would decode to a wrong
value inside the decoding bound rather than fail. A second sharing reveals
nothing: one server's answers under the two sharings differ by its share of
a sharing of zero, which ``t - 1`` servers compute from their own parts.
**Store and transmit the** ``sharing_id`` **with every key share and partial
decryption**: partials without one (as from key shares of earlier versions)
combine only with each other, so a storage or transport layer that drops the
id on every side would let partials of two sharings combine to a wrong value
unnoticed.
Partial decryptions carry no digest of the public parameters, so a
combiner given those of another deployment of the same format is not warned
(it holds no secret; under the honest-but-curious model above the servers
send the partials of its deployment).

.. _attribute-based-security:

Attribute-based schemes
-----------------------

Eleven schemes release a result only to a key whose policy and attributes fit
(for ``mife/ab_uipfe_pairing``, with the limits of its weak notion below).
In ``sife/cp_ab_pairing``, ``sife/cp_ab_pairing_adaptive`` and
``mife/cp_ab_pairing`` the policy is in the ciphertext and the attributes are
in the key (ciphertext-policy); in ``sife/kp_ab_pairing``,
``sife/kp_ab_pairing_adaptive``, ``mcfe/kp_ab_pairing``,
``mcfe/kp_ab_pairing_per_client``, ``mcfe/ab_uipfe_pairing``,
``mife/ab_uipfe_pairing`` and ``sife/kp_ab_lwe`` the policy is in the key and
the attributes are in the ciphertext (key-policy);
``sife/ma_ab_pairing`` is ciphertext-policy with an authority of its own for
each attribute and is *experimental* (`Multi-authority attribute-based
IPFE`_). All but ``sife/kp_ab_lwe``, which runs on lattices with toy
parameters only and is experimental (:ref:`kp-ab-lwe`), run over pairings.
``sife/cp_ab_pairing`` and ``sife/kp_ab_pairing`` were checked
against their papers (status *reviewed*: checked against the cited
construction, no security defect known, not a security audit);
``sife/cp_ab_pairing_adaptive``, ``mife/cp_ab_pairing`` and
``sife/kp_ab_pairing_adaptive`` are *experimental* (see
`Adaptive attribute-based schemes (ACGU20, NPP22)`_);
``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client`` are
known-insecure (below); ``mcfe/ab_uipfe_pairing`` and
``mife/ab_uipfe_pairing`` are *experimental*: the published security
arguments do not cover these constructions as printed, and the details will
be published once the authors have been notified (below).
The pairing constructions are those of Abdalla, Catalano, Gay and Ursu (ACGU20,
ASIACRYPT 2020, ePrint 2020/577), of Nguyen, Phan and Pointcheval (NPP22,
ASIACRYPT 2022, ePrint 2022/215, revision of 2022-09-18) and of Dutta,
Mitrokotsa, Pal and Tomy (DMPT25, ePrint 2025/423, version of 2025-03-05) with
the slotted IPFE of Lin and Luo (LL20, EUROCRYPT 2020, ePrint 2020/318); the
module documentation of each scheme lists how the library differs from its
paper, and :doc:`choosing` compares them.

What the papers prove, scheme by scheme:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Scheme
     - Proof in the paper, and what it does not cover
   * - ``sife/cp_ab_pairing``
     - ACGU20 Sec. 3.1 Fig. 1, Thm. 3.2: selective simulation security
       (SEL-SIM) from DDH in G1 and G2 (here: SXDH) for a secure predicate
       encoding. Selective means that the policy and the plaintext of the
       challenge are chosen before the public parameters are seen, and the
       theorem is for one challenge ciphertext; several ciphertexts give
       SEL-IND by a hybrid argument. No adaptive security.
   * - ``sife/cp_ab_pairing_adaptive``
     - ACGU20 Sec. 3.2 Fig. 7, Thm. 3.6: adaptive indistinguishability
       (AD-IND) from DDH in G1 and G2 (SXDH), ``Adv <= Adv_DDH(G1) + 4 Q
       Adv_DDH(G2)`` for ``Q`` keys, for any secure function encoding
       (Def. 3.5). The adversary sees the public parameters and keys before
       it chooses the challenge, one policy and two plaintexts with
       ``<x0, y> = <x1, y>`` for every key whose attributes satisfy the policy,
       and asks for keys after it; one challenge ciphertext, several by a
       hybrid argument (public key, with a loss of their number). No
       simulation security, adaptive or selective. A defect of the published
       construction is known, and the details will be published once the
       authors have been notified; the library's version does not have it
       (checked within the project, not externally). The theorem is applied
       to the function encoding the library uses, checked within the project;
       see :ref:`ab-adaptive-security`.
   * - ``mife/cp_ab_pairing``
     - ACGU20 Sec. 6 Fig. 13, Thm. 6.3: the transformation is AD-IND (resp.
       SEL-IND) when the single-input scheme is, ``Adv <= n Adv(FE') +
       negl``, in the game of Def. 6.2 (slots can be corrupted, the challenge
       pairs must agree on corrupted slots and give equal results for every
       key over every combination of the challenge ciphertexts). Over
       ``sife/cp_ab_pairing`` (SEL-SIM, hence SEL-IND) the guarantee is
       **SEL-IND**, the queries fixed before setup; the paper writes out the
       adaptive proof only. The guarantee holds only when every honest slot
       of a key has a challenge ciphertext. Sec. 3.2 cannot be used inside:
       its decryption base ``e(c1, k3)`` differs from ciphertext to
       ciphertext and it has no public ``Add`` (Sec. 6.2, properties 2 and
       3). **No labels**: a key
       opens every combination of its slots' ciphertexts, so two ciphertexts
       of one slot give ``<x - x', y_j>``.
   * - ``sife/kp_ab_pairing``
     - NPP22 Sec. 4 Fig. 1. The library implements the selective version,
       without the boxed components of the figure. Thm. 7 proves the version
       *with* the boxed components adaptively IND-CPA secure from SXDH, for one
       challenge ciphertext and any number of keys; the paper says that the
       selective version can be proved with similar techniques and does not
       prove it. The scheme as implemented has no proof of its own.
   * - ``sife/kp_ab_pairing_adaptive``
     - NPP22 Sec. 4 Fig. 1 *with* the boxed components, Thm. 7: adaptive
       IND-CPA from SXDH, ``Adv <= (2 eta K (P (6P + 3) + 2) + 5)
       Adv_SXDH`` for ``K`` keys and policies of at most ``P`` attributes, for
       one challenge ciphertext and any number of keys asked before and after
       it; several ciphertexts by a hybrid argument. The boxed components only
       enlarge the dual bases (``eta + 7`` and ``eta + 3`` dimensions), whose
       added vectors stay hidden: the computed vectors are those of the
       selective version. The library draws only the three rows of each basis
       that it uses, with their joint distribution in a random dual pair.
       A label on several rows of a policy takes one copy per row, each an
       attribute of its own, up to ``max_copies`` (default 1). The bound's
       ``P`` is that of
       App. B.3, the most attributes in a queried policy.
   * - ``mcfe/kp_ab_pairing``
     - NPP22 Sec. 5.2 Fig. 3, Thm. 14 and Cor. 15: adaptive IND security
       from SXDH in the random-oracle model, in the game of Def. 12 and
       Fig. 2. The adversary may corrupt clients (the oracle ``Corrupt`` gives
       it their encryption keys), ask for functional keys and for ciphertexts
       under tags other than the challenge tag. The random oracle is the hash
       of the tag and the set of attributes to G1; the library takes RFC 9380
       ``hash_to_curve`` under its own domain separation tag for it.
       Admissibility (Def. 9) and Remark 10 restrict the adversary: no client
       encrypts twice under one tag, and every honest client has a challenge
       ciphertext. The notion does not cover a partial set of challenge
       ciphertexts (an all-or-nothing layer would, the paper says; the library
       has none), so a decryption needs the ciphertexts of all ``n`` clients,
       also of one whose weight is 0.
       Remark 11: all clients of a tag use one set of attributes, which the
       tag hash enforces. The scheme is known-insecure: see
       `Known-insecure: mcfe/kp_ab_pairing and mcfe/kp_ab_pairing_per_client`_.
   * - ``mcfe/kp_ab_pairing_per_client``
     - NPP22 Sec. 5.4, Thm. 25 (App. B.5): one-time IND security from SXDH,
       with a proof that the paper only sketches, as changes to the proof of
       Thm. 14. The scheme is known-insecure: see
       `Known-insecure: mcfe/kp_ab_pairing and mcfe/kp_ab_pairing_per_client`_.
   * - ``mcfe/ab_uipfe_pairing``
     - DMPT25 Sec. 6.1, Thm. 8: selective IND security (Def. 16: the
       ciphertexts of one challenge label and the corruptions before any key;
       static corruption) from the selective function hiding of the
       AB-sUIPFE (Thm. 7, from that of the esUIPFE, Thm. 6, and of LL20's
       slotted IPFE, LL20 Thm. 53) and MDDH; here ``k = 1``: SXDH, standard
       model. The published security argument does not cover the
       construction as printed. See `mcfe/ab_uipfe_pairing: the proof,
       checked`_.
   * - ``mife/ab_uipfe_pairing``
     - DMPT25 App. A.1, Thm. 10: selective function hiding against
       *legitimate* keys (Def. 23), with a proof sketch that refers to the
       proof of Thm. 8. The published security argument does not cover the
       construction as printed; see `mife/ab_uipfe_pairing and
       mcfe/uipfe_pairing_decentralized: checked`_.
   * - ``sife/kp_ab_lwe``
     - PD21 Sec. 4, Thm. 6: co-selective IND security from LWE. The
       published security argument does not cover the construction as
       printed; the project's own argument covers one policy that accepts the
       challenge attributes (named with them before the public parameters)
       and any number of its keys (:ref:`kp-ab-lwe`).

``mcfe/ab_uipfe_pairing``: the proof, checked
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The scheme stays *experimental*: the published security argument does not cover
this construction as printed; the details will be published once the authors
have been notified. The project read the construction and the proofs and searched
for attacks in the exponent model (:ref:`dmpt25-mcfe-details`). Three limits
matter in use:

* **One ciphertext per client and label.** A crypto object refuses a label it has
  used; a copy, a fork or another object of the same client does not know of it.
* **Selective.** The theorem covers inputs fixed before the key is issued. In
  federated learning the key comes first, and it says nothing of inputs chosen
  after the key.
* **Small vectors only.** A ciphertext has 41 elements of ``G1`` per coordinate:
  use it for statistics, not for whole models.

.. _dmpt25-other-security:

``mife/ab_uipfe_pairing`` and ``mcfe/uipfe_pairing_decentralized``: checked
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both are *experimental*: the published security arguments do not cover these
constructions as printed; the details will be published once the authors have
been notified (:ref:`dmpt25-other-details`).

* ``mife/ab_uipfe_pairing`` has **no labels**: a key decrypts any combination of
  one ciphertext per slot, so with two rounds its holder reads the change of
  every client's input. It is **not for federated learning**. Its notion holds
  against *legitimate* keys only, which cannot be checked at issuance: issue a
  key only for slots that will all have ciphertexts it can decrypt.
* ``mcfe/uipfe_pairing_decentralized`` opens key shares and ciphertexts only when
  every party of the user set contributed for the same function or label. A party
  encrypts once under a user set and label. The project's check covers inputs
  fixed before any key, not keys issued first, as in federated learning. The
  setup is a trusted dealer that makes every party's keys. The user set, the
  label and the weights are public.

Limits shared by the attribute-based schemes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

What none of the proofs covers, and what the schemes share:

* **Ciphertexts are malleable and not authenticated.** The games let the
  adversary look, not change a ciphertext and ask for a decryption. Anyone
  can multiply one ``t_i`` (or ``c3[i]``) of a ciphertext by ``g1``, which adds
  ``y_i`` to what every key for ``y`` opens, or multiply two ciphertexts of one
  policy or attribute set, which adds their inner products. In
  ``sife/cp_ab_pairing_adaptive`` ``x`` is multiplied by the encryption
  randomness, so this addition has no counterpart, but a power of a ciphertext
  is another ciphertext of the same plaintext; its ciphertexts are not
  authenticated either. Authenticate ciphertexts where tampering matters.
* **The policy and the attribute set are public.** A functional key carries
  its policy (key-policy) or its list of attributes (ciphertext-policy) in the
  clear, and a ciphertext carries its list of attributes or its policy. None
  of these schemes hides them. The key-policy schemes hash a label to ``Z_q``
  with a public hash.
* **A client encrypts once under a tag** in ``mcfe/kp_ab_pairing`` and
  ``mcfe/kp_ab_pairing_per_client``. Two
  ciphertexts of one client under one tag (and one set of attributes in
  ``mcfe/kp_ab_pairing``) have the same hash points, and give away the
  difference of the two plaintexts: in ``mcfe/kp_ab_pairing`` the points hash
  the tag and the set, in ``mcfe/kp_ab_pairing_per_client`` the tag alone, so
  there any two of them do, whatever their sets. The scheme classes do not
  check it, as with the other labelled schemes; the ML adapter reserves each
  ``(client, label)`` pair.
* **Keys are trusted input.** The ``pp_binding`` of a key, a ciphertext or a
  record is a digest of the public parameters. It tells the objects of two
  setups apart and is not a signature.
* **The claims of a ciphertext.** The ``label`` and the ``attributes_digest``
  of a ciphertext of ``mcfe/kp_ab_pairing`` are claims of its client. The
  encryption key of a client can check the claims of its own ciphertext (the
  check also recovers its plaintext) and the master key those of all of them;
  an aggregator that holds neither cannot. A decryption does not check them
  against the points, and a key opens every tag, so whoever holds the ciphertexts of a whole
  round, an aggregator with no key among them, can write another label into
  all of them, with no client taking part, and they decrypt, silently, to the
  value of the round in which they were made. This is a matter of integrity,
  not of confidentiality. A deployment that needs the claims checked has each
  client sign or MAC the label together with the record, and the decryptor
  verifies it before it decrypts. A MAC needs a key that each client shares
  with the decryptor and does not protect against the decryptor itself; a
  signature does, and anyone can verify it. What a decryption
  does and does not catch is on :doc:`api/ml` and in the module documentation.
* **Reviewed against the papers, not audited, not constant-time.**
  ``sife/cp_ab_pairing`` and ``sife/kp_ab_pairing`` were checked against
  their papers (status *reviewed*, with the limits above and the fidelity of
  the status table); that is not a security audit. ``mcfe/kp_ab_pairing`` and
  ``mcfe/kp_ab_pairing_per_client`` are known-insecure (below). None of the
  four is constant-time (:ref:`side-channels`, :ref:`offline-online`,
  :ref:`kp-encrypt-timing`).

.. _ab-adaptive-security:

Adaptive attribute-based schemes (ACGU20, NPP22)
------------------------------------------------

This section covers two constructions of ACGU20 (ePrint 2020/577),
*experimental* schemes with an AD-IND and a SEL-IND guarantee, and, after
them, the adaptive version of NPP22 Sec. 4.

``sife/cp_ab_pairing_adaptive`` (Sec. 3.2 Fig. 7 with App. C.4). A defect
of the published construction is known; the details will be published once
the authors have been notified. The library's version does not have this
defect; this was checked within the project, not externally. Its keys hold
two elements of G2 per slot of the key and five more, whatever ``eta``; its ciphertexts ``2 + 3 eta (rows +
1)`` elements of G1 and its public parameters ``3 eta (max_columns +
universe slots) + 5``: for small ``eta``. The discrete log of a decryption
has a base of its own (``e(c1, k3)``), so no table is kept and ``eta bound_x
bound_y`` is limited to ``2^36``. Threshold key issuance is not available for
it.

The function encoding of ``sife/cp_ab_pairing_adaptive`` was checked within
the project to be correct and to satisfy Def. 3.5, also in the stronger form
that the proof uses, with the variable ``w0`` revealed (every key of Fig. 7
holds ``k3 = [W_0 k1]_2``, so step H_1.q-1.2 needs Def. 3.5 with ``w0``
given). An exact rank check over the field confirms both forms on six
read-once formulas over four attributes, every attribute subset and ``eta =
1`` to ``4``, and a separate check repeated it on 40 random formulas with
repeated labels. With it, Thm. 3.6 gives AD-IND. The encoding was reviewed
within the project, not externally.

``sife/kp_ab_pairing_adaptive`` (NPP22 Sec. 4 Fig. 1 with the boxed
components) is the version of Fig. 1 that the paper proves (Thm. 7, adaptive
IND-CPA from SXDH); the stable ``sife/kp_ab_pairing`` is the selective version,
which it does not prove. A label on several rows of a policy takes one copy
per row, an attribute of its own, and a ciphertext carries every copy
(``max_copies``, default 1, so that a repeated label is refused unless
configured). A
ciphertext of ``m`` labels holds ``m c (eta + 7) + 2 eta + 3`` elements of G1
(``c = max_copies``), a key for ``r`` rows ``r (eta + 7) + eta + 3`` of G2, and
a decryption about ``r (eta + 7) + eta + 4`` pairings in one product: for
small ``eta``. A decryption decodes and checks the whole ciphertext first, up
to ``max_attributes c (eta + 7) + 2 eta + 3`` elements: keep the limits small
where ciphertexts come from untrusted parties. Its
ciphertexts are malleable as those of ``sife/kp_ab_pairing``. Several key
servers can issue its keys jointly (`Threshold key issuance of the adaptive
KP-AB-IPFE (experimental)`_).

``mife/cp_ab_pairing`` (Sec. 6 Fig. 13 over ``sife/cp_ab_pairing``). Each slot
has a policy fixed at setup and an encryption key of its own (a pad ``u_j``);
a key for the slots ``S`` is issued only if each slot's attributes satisfy its
policy (Fig. 13), and holds one ``sife/cp_ab_pairing`` key per slot and
``z = sum_j <y_j, u_j>``. The slots share ``g1`` and ``g2``, so their
decryption targets multiply. The guarantee is SEL-IND (Thm. 6.3 with
Thm. 3.2), with a loss of ``n`` times the ciphertexts per slot, and **only when
every honest slot of a key has a ciphertext** that the adversary sees. Issue
keys only for slots that all contribute ciphertexts. The scheme has no labels,
like every MIFE: a key opens every combination of its slots' ciphertexts, and
two ciphertexts of one slot under one key give the difference of their inner
products. It is therefore not for
federated aggregation, and the ML adapter refuses MIFE for it; a new setup per
round keeps rounds apart, provided every slot of each key then produces a
ciphertext (see above). NPP22 (Table 1) counts ``n (n + 2d + 2)`` elements of
ciphertext for this transformation over Sec. 3.1 (``n`` slots of dimension
``n``, policies of ``d`` attributes); here the ciphertexts of ``n`` slots of
dimension ``eta`` hold ``n (eta + 2 rows + 2)`` elements of G1 in all.

Known-insecure: mcfe/kp_ab_pairing and mcfe/kp_ab_pairing_per_client
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A privacy defect of the published construction of NPP22 (Nguyen, Phan and
Pointcheval, ePrint 2022/215, revision of 2022-09-18; ASIACRYPT 2022), Sec.
5.2 Fig. 3 and Sec. 5.4, is known. The authors were notified on 2026-12-21.
The defect is in the construction, not in the
implementation. ``sife/kp_ab_pairing`` (Sec. 4) is not affected.

*In the library.* Both schemes are kept for functionality and performance
experiments. Their status is *known-insecure*; their key generators and
crypto objects emit a :class:`~pyfe4ai.core.exceptions.FESecurityWarning`
that names the issue, and the ``standard`` profile refuses them
(``FEValidationError``). The policy of a key should not be relied on: the ML
adapter's policy-gated aggregation runs on ``mcfe/kp_ab_pairing`` and is for
experiments only, and the ML adapter does not take
``mcfe/kp_ab_pairing_per_client``. No repair is implemented.

The fixed-tag MIFE variant of NPP22 (Remark 16) is not provided. The
multi-input scheme with access control that the library provides is
``mife/cp_ab_pairing`` (ACGU20 Sec. 6, a policy per slot; see its row
above).

Threshold key issuance (experimental)
-------------------------------------

:mod:`pyfe4ai.schemes.sife.cp_ab_pairing_keyissue` issues the functional
keys of ``sife/cp_ab_pairing`` jointly: a trusted dealer runs the setup,
Shamir-shares the master key ``U`` among ``s`` key servers and hands each
its share once; any ``t`` of them answer a request with masked partial keys,
whose product the requester checks against the public parameters and keeps
as an ordinary key of the scheme. The public parameters, ciphertexts and
decryption do not change, nor does the scheme's own security (SEL-SIM, one
challenge ciphertext). The protocol and its security argument are this
project's own; the argument (static corruption of fewer than ``t`` servers,
any number of corrupted users, honest users; a reduction to ACGU20 Thm. 3.2
that uses the key oracle once per request every honest server of the
request accepted) was reviewed, revised and checked again within the project;
it is not published and not externally reviewed. With ``t = 1`` there is no
threshold: every server's share is the master key itself.

It holds only under conditions the library does not provide:

* **Mutually authenticated, confidential channels** (mTLS or an
  equivalent) between the requester and each server. A partial key is
  determined by the request, so anyone who can replay a user's request or read
  the ``t`` partial keys of one gets that user's key.
  ``issue(request, authenticated_requester)`` takes the peer identity the
  transport authenticated, never a value read from the request, and refuses
  a request for another ``sid``.
* **Partial keys are secret**: any ``t`` of one request are the requester's
  key. Send them to the authenticated requester only; do not log or store
  them (the library logs none).
* **The approval rule decides on the weights too.** ``approve(request,
  requester, history)`` sees the whole request and the requests this server
  accepted before, as read-only views; only a return value of ``True``
  approves, and a rule that raises refuses. A rule that checks the
  attributes only lets an approved user take ``eta`` keys of unit vectors and
  recover every plaintext its attributes open. With ``t - 1`` corrupted
  servers, keys are as safe as the most permissive honest server's rule.
* **The dealer is trusted** and deletes ``U``, the shares and the PRF keys
  after delivering them (the dealer object drops each share it delivers;
  Python cannot wipe memory, so run it in a process that ends).
* **Exceptions reach the secrets.** Every exception that a key server's or
  the dealer's methods raise, an ordinary refusal included, references
  through its traceback that object, with its share (the dealer: every
  undelivered share) and PRF keys; a refusal by the approval rule also chains
  the rule's own exception. An exception in the middle of computing a partial
  key or of the dealer's ``setup()`` (a backend failure, ``MemoryError``,
  ``KeyboardInterrupt``) has the mask keys shared with the other servers, or
  ``U`` and every share, in the local variables of its frames. Do not keep
  these exceptions, and do not run error reporters that capture local
  variables (such as ``traceback.TracebackException(capture_locals=True)``)
  in the processes of the dealer and the key servers. The same holds for the
  requester: an exception of ``combine`` references the partial keys it was
  given.
* Fewer than ``t`` servers are corrupted, chosen before setup; there is no
  share refresh (a new sharing draws new PRF keys).
* **One object per server and per dealer.** A key server keeps its records
  (request digests and contents, request ids, the approval history) in memory
  only, and the library defines no format to persist them: a restarted server
  starts with none, approves earlier requests afresh, and gives a stateful
  rule an empty history (keep such state, e.g. counters, in the rule). A
  server issues in the process that made it only, and refuses the usual ways
  of copying it (``copy.copy``, ``copy.deepcopy`` and pickle raise
  ``TypeError``); so does a dealer. A forked child's copy of a dealer holds
  the same undelivered shares, so keep one dealer object, in one process.

A corrupted server can make an issuance fail, not hand out a wrong key: the
combiner checks every component with pairings, and any key that passes
decrypts correctly. It cannot tell which server cheated; retry with other
servers. Servers refuse a request digest used before for other content, and a
request id that the same ``sid`` used before for other content; a repeat of an
accepted request gets the same partial key without a new approval. Every server sees the requester, the attributes and the weights.

Threshold key issuance of the adaptive KP-AB-IPFE (experimental)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:mod:`pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue` issues the keys
of ``sife/kp_ab_pairing_adaptive`` jointly, with the same roles, records and
server rules as above, but **2 tau + 1 of s servers, not t of s**. A key row of
NPP22 is the product of a random value and secret basis vectors. A linear
issuance in which a server holds the basis vectors' exponents is broken
(whoever holds them moves any key row to another attribute), as is one in
which the randomness is known (whoever knows the ratio of two rows'
randomness forges rows); the other linear designs examined have no security
argument, so none is offered. The servers instead hold Shamir
shares, of degree ``tau``, of the basis vectors, derive shares of each key's
randomness by pseudorandom secret sharing (PRSS) from the request digest,
and multiply them locally; the products have degree ``2 tau``, which
``2 tau + 1`` servers interpolate. There are no messages between servers.

The argument is this project's own (reviewed and checked again within the
project, not published, not externally reviewed): with at most ``tau``
servers corrupted before setup, which may deviate arbitrarily, any number of
corrupted users (also chosen before setup: corruption of users is static
too), and honest users, the adversary's view is simulated from the
scheme's key oracle, one query per request that every honest server of its
quorum accepted; so the scheme's adaptive IND security (NPP22 Thm. 7, SXDH) is
inherited. Every key is approved by at least ``tau + 1`` honest servers. The
conditions of the issuance above hold here too (authenticated confidential
channels, secret partial keys, an approval rule that decides on the policy and
the weights, a trusted dealer, exceptions that reach the secrets, one object
per server and per dealer), and:

* **Secrecy and availability differ.** At most ``tau`` corrupted servers
  are tolerated for secrecy, but every one of the ``2 tau + 1`` servers of a
  request must answer correctly. To issue keys while ``tau`` servers are down
  or cheating, run ``s >= 3 tau + 1`` servers and retry with a new request to
  another quorum; a failed check does not tell which server cheated.
* ``tau + 1`` corrupted servers can issue, and relabel, every key.
* Each server holds ``C(s - 1, tau)`` PRSS keys; ``s`` is at most 10.
* A corrupted server can make an issuance fail, or shift the randomness of
  the user's key by randomness of keys the adversary holds; any key that
  passes the combiner's check decrypts every ciphertext whose attributes
  satisfy its policy correctly.

No threshold issuance is offered for the selective ``sife/kp_ab_pairing``.

.. _ma-ab-security:

Multi-authority attribute-based IPFE
------------------------------------

``sife/ma_ab_pairing`` (*experimental*) is the decentralized multi-authority
attribute-based IPFE of Datta and Pal (DP23, PKC 2023, ePrint 2023/565),
Sec. 5, the small-universe scheme, with the repair of Wang (Wan26, ePrint
2026/2642, a single-author preprint, not peer reviewed). **DP23 as published
is broken** (Wan26 App. A.2; the authors' erratum confirms it). Wang published
a repair (Wan26 App. A.3); the library implements only the repaired scheme. Anyone can be
an authority (:class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority`):
it controls one attribute and issues its keys; the global parameters hold no
secret. The keys of one identity whose attributes satisfy the policy open
``<v, u>``.

What the proof covers (Wan26 Thm. 4, App. A.4): static IND-CPA in the random
oracle model (three hash functions into G2, RFC 9380 ``hash_to_curve`` under
three domain separation tags) from DBDH in the asymmetric form ``(g1^a, g1^c,
g2^a, g2^b, e(g1, g2)^abc)``, so a type-3 pairing such as BLS12-381 fits; any
set of corrupted authorities, whose public keys (any group elements) are
fixed with the other static choices, as long as their attributes alone do
not satisfy the policy. The proof was
re-derived independently for this library, component by component and with
numerical checks, and no gap was found; that is not a peer review.

What it does not cover:

* **Static security only.** The corrupted authorities and their public keys,
  the honest authorities, the policy, the two challenge vectors and *every*
  key request are fixed before any honest public key, key or ciphertext is
  seen. Only hash evaluations may come later: by lazy sampling, as Wang shows
  for the DKW21b repair; for Thm. 4 the independent review derived it. Keys
  requested after a ciphertext, authorities corrupted later, and policies
  chosen after keys exist or after the authorities' public keys are published
  (every encryption of a usual deployment) are not covered. Wang notes for
  the DKW21b repair that its static proof does not extend to adaptive key
  requests, and the proof of Thm. 4 is of the same kind.
* **One key tuple per identity.** Wang's model allows one key tuple
  ``(gid, attributes, u, I)`` per GID. The hash H3 that binds a key to its GID
  takes ``u`` as well, so keys of one GID for different ``u`` are separate
  identities and do not combine, and the proof of Thm. 4 carries over to any
  number of vectors ``u`` per GID, with ``(gid, u)`` as the identity (checked
  in the independent review, not in the paper). The paper's H3 does not take
  the index list ``I``, so two index lists for one ``(gid, u)`` are outside
  the proof; here ``I`` is fixed, ``(1, ..., eta)``, and H3 takes it anyway,
  for a later version with other index lists.
* **GIDs must be authenticated.** A key of an attribute for someone else's
  GID makes its holder part of a collusion: each authority must check that
  the requester owns the GID. A gid is hashed as its UTF-8 bytes. An
  authority issues keys only for a gid in NFC (other forms are refused, not
  converted) without control, format, unassigned, private-use, separator or
  invisible code points; that rule depends on the Unicode version of the
  running Python, so it is applied when a key is issued, and a reader of a
  key checks its bytes only.
* **Authority public keys must be authentic.** A public key that does not
  come from the authority of its attribute makes that authority corrupted.
* **Each authority occurs once in a policy** (DP23's small universe). Wang's
  repair of the large-universe scheme (Thm. 5, under an augmented L-DBDH
  assumption, a q-type assumption with a generic-group argument only) is not
  implemented.
* **Malleable, not authenticated, no policy hiding**, as for the other
  attribute-based schemes above; ``|<v, u>| <= eta bound_x bound_y``.

**Not for federated learning.** A ciphertext holds ``eta (1 + l d)`` elements
of GT (576 bytes each) and ``l d`` of G1, for a policy of ``l`` rows and the
width ``d = max_columns``, and encryption takes about ``l d eta``
exponentiations in GT. With 5 authorities, ``d = 5`` and ``eta = 4`` that is
about 61 KB of group elements (81 KB as JSON), and on an Apple M2 Max (one
thread) encryption takes about 0.05 s (the first one of a crypto object also
computes the authorities' fixed pairings, about 0.17 s) and decryption about
0.03 s; at
``eta = 10^5`` a ciphertext would be about 1.5 GB.

The repair is covered by a regression test.

Further IPFE constructions not provided
---------------------------------------

Further attribute-based, identity-based and unbounded IPFE constructions were
read for this library and are not implemented (DP23 only in Wang's repair,
above), for these reasons:

* **DP23** (Datta and Pal, PKC 2023; ePrint 2023/565): two decentralized
  multi-authority schemes (Secs. 5 and 6). Both are broken as published.
  Wang found this and published a repair with
  static-security proofs (ePrint 2026/2642, a preprint); the authors' erratum in
  the ePrint revision of 2026-11-04 confirms it. The project confirmed it too.
  The repair of Sec. 5 is implemented as ``sife/ma_ab_pairing``
  (`Multi-authority attribute-based IPFE`_). The schemes as published, and the
  repair of Sec. 6 (a q-type assumption with a generic-group argument only),
  are not.
* **DKW21b** (Datta, Komargodski and Waters; ePrint 2021/1325), the
  DBDH/CBDH multi-authority ABE that DP23 builds on, is broken in the same way;
  the authors' erratum of 2026-11-03 cites Wang (ePrint 2026/2642) for the attack
  and a repair. It is ABE, not IPFE, and is not implemented.
* **AGT21b** Sec. 3 (Agrawal, Goyal and Tomida, TCC 2021; Sec. 5 of the full
  version, ePrint 2020/1266): multi-authority ABE composed with IPFE over
  composite-order groups (``N = p1 p2 p3``), for which the library has no
  backend. Theorem 5.2 (four subgroup-decision assumptions, random oracle,
  selective security with static corruption) has a proof whose reductions
  are sketched by reference to LW11. The paper gives no prime-order
  construction, only a remark that one exists in the generic group model.
  A generic (linear) attack search over 309 random colluding configurations
  found no attack.
* **ACGU20** Sec. 5 (identity-based IPFE from LWE in the standard model): at
  one point, ``n = 4096``, this project estimates ciphertexts of about 180 MB.
  Sec. 4 is provided with toy parameters only, as ``sife/ib_lwe``
  (:ref:`ib-lwe`): with the project's parameters its 128-bit public key holds
  a trapdoor block of 4.2 to 18 GB that cannot be expanded from a seed.
  Identity-based access control on lattices at real parameters is offered as
  a directory of per-identity instances (below).
* **RD25** (Roy and Dutta, ePrint 2025/2232, version of 2025-11-06): two
  unbounded IPFE schemes from LWE in the random-oracle model in that paper,
  its own uIPFE #1 (Sec. 4) and the uIPFE of Dutta, Dutta and Mukhopadhyay
  as RD25 gives it (Sec. 2.4; the original papers were not checked). A
  defect of uIPFE #1 as published is known; the authors were notified on
  2026-12-21. The scheme of Sec. 2.4 is not provided either: its original
  paper was not checked.
* **CT26** (Cini and Tairi, ePrint 2026/062, preprint of 2026-01-16), its
  Secs. 3, 4 and 6: unbounded IPFE from LWE (strict, permissive) and its
  attribute version. The identity-based Sec. 5 is provided with toy
  parameters (:ref:`ib-unbounded-lwe`); Sec. 3 is the same construction
  without identities. The proofs flood noise twice with superpolynomial
  ratios (``q = K_l P lambda1^10 = V P^2 lambda1^11``, its Eq. (2)); this
  project's estimate of the sizes is in :ref:`ib-unbounded-lwe`. The
  attribute version (Sec. 6, circuit policies) is not provided either: its
  security admits one key in total that decrypts the challenge ciphertext.
* **PD21** (Pal and Dutta, LATINCRYPT 2021; ePrint 2021/178): key-policy
  attribute-based IPFE from LWE with circuit policies of bounded depth. Its
  Sec. 4 is provided with toy parameters only (:ref:`kp-ab-lwe`); its
  multi-input version (Sec. 5) is not. The lattice attribute-based IPFE
  constructions read for this library bound the keys that may decrypt the
  challenge: one key in CT26 Sec. 6; for ``sife/kp_ab_lwe`` the project's
  argument covers the keys of one policy.

Identity directory (experimental)
---------------------------------

:mod:`pyfe4ai.ac.identity_directory` provides identity-based access control
on lattices without a new scheme. A key centre
(:class:`~pyfe4ai.ac.identity_directory.IdentityKeyCentre`) runs one instance
of ``sife/fullysec_ring_lwe`` per identity (reviewed in its default
element-wise layout; with ``ndarray_layout="packed"`` the directory runs the
packed layout, which is experimental) and publishes a directory of the
identities' encryption keys; an encryptor
(:class:`~pyfe4ai.ac.identity_directory.IdentityDirectory`) encrypts for an
identity, and only keys of that identity's instance decrypt it.

* The instances share the parameter record (``a``, ``q``, the widths) and
  draw their secrets independently, so an attack on one identity's instance,
  with any keys of the other identities, reduces to an attack on that
  instance alone; several challenge ciphertexts cost a hybrid over the
  ciphertexts. Encrypting one vector for several identities gives an "or" of
  identities; there is no "and".
* The key centre holds every identity's master key (key escrow, as in
  identity-based encryption), and it authenticates nobody: whoever calls
  ``get_decryption_keys`` decides who the identity is.
* Ciphertexts name their identity in the clear (no anonymity).
* The library checks that a directory is consistent and, given the digest
  the encryptor obtained over a trusted channel (``expected_digest``), that
  it is that directory. Without ``expected_digest`` a directory published by
  an attacker passes.
* Ciphertexts and keys carry the identity and the digest of its entry;
  decryption refuses (``FEKeyError``) unless they agree with each other and
  with the directory. These fields are claims, not authenticated: they catch
  a wrong key or a wrong directory, not tampering. A ciphertext whose fields
  are rewritten to another identity's is decrypted by that identity's key to
  a wrong value without an error: like the scheme underneath, the directory
  has no ciphertext integrity and no CCA security. Sign or MAC ciphertexts
  where integrity matters. Adding identities keeps earlier ciphertexts and
  keys valid. There is no revocation.
* The key centre applies the identity rule when it adds an identity, under
  its own Python's Unicode database: NFC, no control, format, surrogate or
  unassigned code points, at most 256 characters, case-sensitive, nothing
  normalised silently. Readers only check that an identity is a string of 1 to
  256 characters that encodes to UTF-8, so a directory loads the same under
  every Python. The rule
  does not catch confusable identities (a Cyrillic ``а`` for a Latin ``a``) or
  spaces: mapping people to identities is the application's.
* Keep one key centre object. It refuses ``copy.copy``, ``copy.deepcopy``
  and pickle (``TypeError``); a forked child's copy keeps working and adds identities of its own, so parent and
  child can publish two directories with different instances under one
  identity.
* The directory, its checks and its records are experimental; the scheme
  underneath is unchanged.

.. _ib-pairing:

Identity-based IPFE over pairings (experimental)
------------------------------------------------

Two identity-based IPFEs of ET25 (Edamura and Takayasu, PKC 2025). In both
an encryptor needs the public parameters and an identity string; a
functional key for ``(id, y)``, issued by the key generator, decrypts ``<x,
y>`` of the ciphertexts made for ``id`` and of no other identity. Unlike the
identity directory, nothing is registered per identity and the public
parameters do not grow with the identities. Both are AD-SIM: simulation
security for one challenge ciphertext, with keys asked before and after it
and identities chosen adaptively; several ciphertexts are covered in the
indistinguishability sense with the loss of a hybrid argument, for challenges
of one identity (AD-SIM implies AD-IND only there; the identity-hiding case of
ET25 Def. 2 does not hold, as ciphertexts name their identity).

* ``sife/ib_pairing``: ET25 Sec. 3 over ACGU20 Sec. 3.2 with App. C.1, in the
  standard model from SXDH, with a loss linear in the keys. ET25 states this
  scheme but not a condition it needs; the project checked that the two theorems
  compose.
* ``sife/ib_pairing_rom``: ET25 Sec. 5 moved from a symmetric pairing to
  BLS12-381, with random oracles and a tight reduction. The asymmetric assumption
  it needs, DBDH-a12, is the project's own, not the paper's; this, not a defect, is why the
  status is *experimental*.
* **What a key reveals.** The keys of an identity reveal ``<x, y>`` for every
  ``y`` in their span, as in any IPFE.
* **Not covered.** Ciphertexts are malleable and not authenticated (CPA only),
  and they name their identity. The key generator holds the master key (key
  escrow) and must authenticate whom it issues keys to. Pairings are not
  post-quantum, and neither path is constant-time.
* **Federated learning.** A key gives one identity's ``<x, y>``, never a sum over
  clients. The ML adapter serves both schemes for identity-gated inference, not
  for gradient aggregation.

:ref:`ib-pairing-details` compares the two and has the constructions, the checks
and the costs.

.. _ib-lwe:

Identity-based IPFE from LWE (experimental, toy only)
-----------------------------------------------------

``sife/ib_lwe`` (:mod:`pyfe4ai.schemes.sife.ib_lwe`) is the lattice
identity-based IPFE of ACGU20 Sec. 4 (Fig. 11). Encryptors need the public
parameters and an identity, and nothing per identity.

* **Toy only.** The toy parameters have **no security**: one LLL reduction
  recovers the trapdoor from the public key in about 30 seconds, after which every
  identity's keys can be made. At 128-bit parameters the public key would hold a
  block of 4.2 to 18 GB, so ``standard`` refuses the scheme, and so does the ML
  adapter.
* **Security argument.** AD-IND in the classical random-oracle model under LWE
  (ACGU20 Thm. 4.10). The parameters are the project's own estimate, which is why
  the status is *experimental*.
* **Conditions.** The key centre derives every identity's keys (key escrow) and
  authenticates nobody. The identity field of a ciphertext is a claim; the scheme
  is malleable and has no CCA security. ``anonymous=True`` leaves the identity
  out of the ciphertext.

:ref:`ib-lwe-details` has the construction, the parameters and a comparison with
the identity directory, which has ``standard`` parameters.

The lattice identity-based IPFE of ET25 (PKC 2025, Sec. 4) is not implemented: a
defect of the published construction is known; the authors were notified on
2026-12-21.

.. _ib-unbounded-lwe:

Identity-based unbounded IPFE from LWE (experimental, toy only)
---------------------------------------------------------------

``sife/ib_unbounded_lwe`` (:mod:`pyfe4ai.schemes.sife.ib_unbounded_lwe`) is
the identity-based unbounded IPFE of CT26 Sec. 5, a preprint (Cini and Tairi,
ePrint 2026/062). Vectors have any length up to ``max_length``, and a key
decrypts only ciphertexts of its identity and its length.

* **No security proof.** The published security argument does not cover this
  construction as printed; the authors were notified on 2026-12-21. No other
  proof is known. No attack on this implementation is known beyond the generic
  one on the identity hash.
* **Toy only.** The toy parameters (``lwe_n = 16``) have no security. The
  parameters of the paper's argument would need more than 1 TB of trapdoor
  blocks and more than 300 MB of ciphertext per coordinate, so ``standard``
  refuses the scheme.
* **Not for federated learning**: the ML adapter refuses it.

:ref:`ib-unbounded-lwe-details` has the construction and the parameters.

.. _kp-ab-lwe:

Attribute-based IPFE from LWE (experimental, toy only)
------------------------------------------------------

``sife/kp_ab_lwe`` (:mod:`pyfe4ai.schemes.sife.kp_ab_lwe`) is the key-policy
attribute-based IPFE of PD21 Sec. 4 (Pal and Dutta, LATINCRYPT 2021). A
ciphertext carries labels from a fixed universe of at most 64, and a key for a
monotone policy and weights ``y`` decrypts ``<x, y>`` when the labels satisfy
the policy.

* **What the argument covers.** The published security argument does not cover
  this construction as printed; the authors were notified on 2026-12-21. The
  project's own argument, reviewed internally, gives co-selective IND security
  from LWE for **one** policy that accepts the challenge labels, with any number
  of its keys, and any keys of policies that reject them.
* **Issue keys of at most one policy that accepts each set of labels you encrypt
  under.** Keys of two or more such policies are outside the argument and are not
  safe to issue. The library cannot check this. Logically equal spellings, such
  as ``and(a, b)`` and ``and(b, a)``, are different policies.
* **Toy only.** The toy defaults have no security, and ``standard`` refuses the
  scheme: the parameters of the argument lie at or beyond the end of the
  estimator's table.
* **Labels are claims**, ciphertexts are malleable and not authenticated, and the
  ML adapter refuses the scheme.

:ref:`kp-ab-lwe-details` has the construction, the parameters and the argument.

.. _offline-online:

Offline / online encryption
---------------------------

``precompute`` of ``sife/cp_ab_pairing`` computes a ciphertext under a policy
but for its plaintext term, and ``encrypt(x, precomputed=...)`` multiplies that
term in. The precomputation opens the ciphertext without a key, so it is kept
like a key and used once: a second use of its randomness gives ``x - x'`` to
anyone.

Like every exponentiation of this library neither path is constant-time. Both
take ``|x_i|`` as the exponent, not ``x_i`` modulo the group order: the online
phase raises ``g1`` to it and divides for a negative ``x_i``, and ``encrypt``
takes the inverse of ``g1`` as the base of a negative ``x_i``. So the time of
both hardly shows the signs: at ``eta = 1000`` the share of negative coordinates
moved either by less than the noise of one measurement. The plaintext is all the
online phase works on: one measurement of it still tells roughly how large the
``x_i`` are and how many of them are zero, and its table reads depend on ``x``.
``encrypt`` depends on ``x`` as well, but the term of the random ``s`` takes
about 95 percent of its time and adds noise of its own. So one timed call shows
the sizes and the zeros better on the online phase, and the signs hardly on
either.

.. _kp-encrypt-timing:

Timing of ``encrypt`` in the key-policy schemes
-----------------------------------------------

The key-policy schemes have no offline phase. The ``encrypt`` of
``sife/kp_ab_pairing`` and of ``mcfe/kp_ab_pairing`` (which
``mcfe/kp_ab_pairing_per_client`` takes over) does the same as that of
``sife/cp_ab_pairing`` above: it takes ``|x_i|`` as the exponent, with the
inverse of ``g1`` as the base of a negative ``x_i``. In ``sife/kp_ab_pairing``
at ``eta = 1000`` all-negative plaintexts took 4.2 sigma of one call longer than
all-positive ones with ``x_i`` modulo the group order, and 0.1 sigma with
``|x_i|``. Neither is constant-time: the sizes of the ``x_i`` and the zeros
still show in their time, and in the multi-client scheme every element of a
vector is a call of its own.

ML adapter
----------

:class:`~pyfe4ai.ml.FESchemeWrapper` runs the key generator
itself, so it holds the master secret key and plays clients, key authority
and decryptor in one trust domain: use it for experiments, not as a
deployment (see :mod:`pyfe4ai.ml`). For the threshold and decentralized
MCFE with the capability ``ml_servers`` it also runs the decryption servers
or the clients' key derivation, so neither the threshold nor the
decentralization adds protection there (:doc:`api/ml`, *Multi-party MCFE in
one process*); for ``mcfe/ring_lwe_threshold`` the separate steps
(:func:`~pyfe4ai.ml.partial_decrypt_gradients`,
:func:`~pyfe4ai.ml.combine_partial_decryptions`) show the
messages of a deployment, whose servers run in their own trust domains.

In vertical inference (:ref:`vertical-inference`) a functional key of most
of the MCFE schemes opens every label, so one key gives the score of every
sample encrypted in the setup, and keys for as many independent weight
vectors as there are features give the features themselves. The per-party
terms are not protected either: keys for two weight vectors that differ in
one party's slice give that party's term by the difference of the scores,
and so the others'. The adapter's refusal of a party with zero weights is a
guard against accidents in one call, not against a key holder; the key
authority must vet the set of weight vectors it issues keys for. That
section lists what leaks to whom.

.. _side-channels:

Side channels
-------------

**Treat every scheme as unprotected against timing attacks.** Nothing in
PyFE4AI is guaranteed to be constant-time. The Python layer is not: CPython and
gmpy2 integers, the modular exponentiations of the DDH, Damgård and Paillier
schemes, the decimal encoding of keys in their records, and the pure-Python
ristretto255 fallback. Nor is the BLS12-381 group of the native extension
(arkworks), whose scalar multiplications are variable-time, also for secret
scalars.

Some paths of the native core (``rust/core``) and the garbling and label KEM of
``bcfe/gc_ristretto255`` were checked before 1.0. The code of the release build
was read for branches, memory accesses and instructions that depend on secret
values, and statistical timing tests in the style of dudect compared fixed with
random secrets, on an Apple M4 Max and an x86-64 server.
:doc:`security_side_channels` has the method and every number.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Path
     - Result
   * - reduction of signed values mod ``q``, uniform flooding noise of
       ``mcfe/ring_lwe_threshold``, Montgomery products, NTT, MCFE Ring-LWE
       encryption, Shamir sharing
     - mean times within the control
   * - comparisons with ``q`` when a binary key share is read and when the
       values of a sharing are drawn (256-bit words)
     - no test flagged; for the drawing, a difference of about 1.4 ns per 1024
       values on x86-64 is not ruled out
   * - garbling and label KEM of ``bcfe/gc_ristretto255``
     - mean times within the control. Without the processor's
       data-independent-timing mode, the shape of the garbling's time
       distribution depended on its secret seed. The native garbling sets that
       mode where the processor has it (aarch64; not x86-64). The mechanism was
       not found, and whether it could be exploited was not evaluated
   * - exact Gaussian sampler (FACCT)
     - no difference by the values drawn. The time follows the number and the
       order of the sampler's decisions, which do not depend on the values
       returned
   * - the same for wide widths (``standard`` tMCFE)
     - mean times within the control by effect size; the test cannot tell the
       values from the order of the decisions
   * - arbitrary-centre Gaussian of the trapdoor samplers (``sife/ib_lwe``, toy
       only)
     - **not within the control** on the M4 Max: the time depends slightly on
       the values drawn

This is evidence for these paths on these machines and compilers, not a
guarantee. Versions 0.4.0 to 0.5.0 had measurable differences that depended on
secret values in the reduction of signed 256-bit words, the flooding noise, the
comparisons with ``q`` and the exact Gaussian sampler; with the changes of
1.0 the same tests no longer flag them, within the limits stated in the
table.

Not checked yet, in the native core: the RNS products and the CRT
(``rns.rs``, used by default by the lattice MIFE, MCFE, dMCFE and tMCFE
schemes; since 1.0 the conditional subtractions of the residues and of the
CRT do not branch, but they were not timed), the dealing of replicated key
shares (``replicated.rs``), the dense-LWE encryption and key terms, the rest
of the arithmetic of 256-bit words (above, the signed reduction, the flooding
noise and the comparisons with ``q``), decryption, and the rest of the
threshold partial decryptions.
Outside it, only the label KEM of ``bcfe/gc_ristretto255`` was measured
(above, from Python); in the native ristretto255 code the scalar
multiplications are curve25519-dalek's,
which is designed to be constant-time (not checked here), the encoding of a
plaintext branches on its sign, and decryption's bounded discrete logarithm
(baby-step giant-step) takes a time that depends on the result.

.. _gaussian-sampling:

Gaussian sampling
-----------------

The lattice and DCR proofs sample secrets and noise from the discrete
Gaussian ``D_{Z,sigma}``. There are two samplers, and a third for the
trapdoor schemes.

``sife/ib_lwe`` also needs one-dimensional Gaussians whose centre is a
secret real number (Klein's algorithm, the rounding of the perturbation):
:func:`~pyfe4ai.primitives.sampling_center.discrete_gaussian_center` samples
``D_{Z,sigma,c}`` for widths 2.25 to 6.25 and centres with 64 fractional
bits, with the isochronous rejection sampler of Falcon's ``SamplerZ``. Its
specification is integer arithmetic, so the native kernel returns the same
samples; one sample is within about ``2^-120`` of ``D_{Z,sigma,c}`` (the exact
output distribution of the integer algorithm, computed in the tests; a
fixed-point exponential with an error below ``2^-110`` and an exponent within
about ``2^-117``), and the rejection rate does not depend on the width or the
centre. It serves the toy-only lattice schemes.

``"facct"`` (:func:`~pyfe4ai.primitives.sampling.discrete_gaussian_facct`)
samples ``D_{Z,sigma}`` exactly, to about 2^-185 per sample, for every width
(natively below ``2^448``). It is the default of these schemes, which record
their sampler as ``gaussian_sampler`` in their public parameters: the
Ring-LWE MIFE / MCFE family (``sife``, ``mife``, ``mcfe`` ``ring_lwe``, the
decentralized and threshold MCFE), the dense-LWE MCFE keys ``t``
(``mcfe/lwe``, ``fullysec_lwe``, ``lwe_threshold``, ``lwe_decentralized``),
``sife/fullysec_ring_lwe`` and, under ``standard``, the noise ``E`` of the
ABDP15 public keys (``sife/lwe`` and ``mife/lwe``; ``mife/lwe_threshold``,
whose MIFE layer would do the same, is refused under ``standard``). For
them, in this order: the
``gaussian_sampler`` of the key generator's or crypto object's config; else
the one the public parameters record; else, under the ``toy`` profile only
and not for ``sife/fullysec_ring_lwe``, the one a ``gaussian_sampler()``
block selects; else ``"facct"``. The process-wide choice
(``set_gaussian_sampler``, ``PYFE4AI_GAUSSIAN_SAMPLER``) does not apply to
them. The ``standard`` profile refuses ``"rounded"`` for them, and a crypto
object whose config overrides a recorded ``"facct"`` with ``"rounded"``
warns (``FESecurityWarning``; refused under ``standard``).

ABDP15 under ``toy`` takes the ``gaussian_sampler`` of its key generator's
config, else the library-wide choice below, and records it as well.

``"rounded"`` rounds a continuous Gaussian. It is the library-wide default,
and so the sampler of the other lattice and DCR schemes unless chosen
otherwise: ALS16 (``sife`` / ``mife`` ``fullysec_lwe``), the DCR schemes and,
under ``toy``, ABDP15 SIFE / MIFE LWE (and the keys of tMIFE-LWE); the
schemes above can select it under ``toy`` (``gaussian_sampler =
"rounded"``). The *ideal* rounded Gaussian (exact uniforms and arithmetic) is
a mixture of centred discrete Gaussians, about ``0.02 / sigma^2`` from
``D_{Z,sigma}`` per sample: 2^-9 at ``sigma = 3.2``, about 2^-33 per sample at
the Ring-LWE ``sigma1`` -- about 2^-18 for one MIFE key of ``eta ring_n``
samples. Its implementations add their own terms (measured in October
2026):

* the double-precision path
  (:func:`~pyfe4ai.primitives.sampling.discrete_gaussian_matrix` and the
  native kernels, widths up to ``2^40``): the two outputs of a Box-Muller pair
  share one radius (rings that show in the tail), exact half-integer ties
  round to even (about ``2^-53.8 sigma`` per sample), and no value exceeds
  about ``8.57 sigma`` (the largest radius 53-bit uniforms give). One
  ciphertext's noise is about 2^-12..2^-4 and one key about 2^-25..2^-15 from
  i.i.d. ``D_{Z,sigma}``, against budgets of 2^-128: use it for toy parameters
  and benchmarks, not where a proof needs ``D_{Z,sigma}``;
* the MPFR path (:func:`~pyfe4ai.primitives.sampling.discrete_gaussian_bigint`,
  wider widths: the DCR keys and masks, all threshold flooding) differs from
  the ideal rounded Gaussian only by its arithmetic, at ``bits(sigma) + 320``
  bits (``BIGINT_GUARD_BITS``: ``bits(sigma) + stat_param + ceil(log2 N) +
  8`` for every accepted ``stat_param``, at most 256, and up to 2^56 samples
  per key). At the earlier ``bits(sigma) + 128`` it was 2 to 19 bits short
  of the budgets. The threshold schemes' Gaussian flooding always uses it
  (``FLOODING_SAMPLER``, recorded in their decryption keys), whatever the
  sampler selected elsewhere; the default uniform flooding of
  ``mcfe/ring_lwe_threshold`` uses no Gaussian sampler.

The library-wide choice -- which applies to the other schemes and to ABDP15
under ``toy`` only -- is
made per call (``sampler=``), per context or per process:

.. code-block:: python

   from pyfe4ai.primitives.sampling import gaussian_sampler, set_gaussian_sampler

   with gaussian_sampler("facct"):     # this context
       ...
   set_gaussian_sampler("facct")       # the whole process

or ``PYFE4AI_GAUSSIAN_SAMPLER=facct`` in the environment. ``"facct"``
costs 0.5 to 3 microseconds per sample natively (several in CPython). Its
algorithm needs no secret-dependent branches, but CPython and big-integer
arithmetic are not constant-time, so neither sampler resists timing side
channels. For a given bit source its output is the same on every platform
and on both backends, so it comes with known-answer tests. Parties that
derive noise from a shared seed (the Gaussian flooding noise of the
threshold LWE schemes, and of ``mcfe/ring_lwe_threshold`` with
``flooding="gaussian"``) must use the same sampler; the default
``flooding="uniform"`` of ``mcfe/ring_lwe_threshold`` draws its noise
without a Gaussian sampler (uniform on ``[-2^tau, 2^tau)`` from the seeded
SHAKE-256 stream, the same statistical distance per coefficient, see the
module).

The key generator of a scheme that records its sampler publishes it in
``pp`` as the encryptors' default; public parameters without it (earlier
versions) mean ``"facct"``, and decryption does not depend on it. With the rounded
sampler, ``sife/fullysec_ring_lwe``'s keys are ``0.02 / sigma1^2`` per
sample, over ``m n eta`` key samples, from ``D_{Z,sigma1}`` for the ideal
rounded Gaussian -- in the standard configurations about 2^-47 (elementwise
``eta = 1``, ``X = 100``), 2^-44.5 (packed ``eta = 1``) and 2^-40.5 (``eta =
4``, ``X = Y = 4``) -- and about 2^-12 at ``eta = 1`` with the
double-precision path's artifacts, terms its adaptive proof does not budget.

.. _bcfe-security:

Bounded-key FE
--------------

``bcfe/gc_ristretto255`` and ``bcfe/gc_mlkem`` (:doc:`api/bcfe`) are
**experimental** and **adapted**: garbled circuits after Sahai and Seyalioglu
(SS10) and Zahur, Rosulek and Evans (ZRE15), with one instance, a *slot*, per
issued function. The security argument is the project's own, reviewed internally,
not externally; :ref:`bcfe-details` has the argument, its bound and the full
conditions.

*What is claimed.* IND security in the random-oracle model under the strong
Diffie-Hellman assumption in ristretto255. Whoever holds any number of the
issued keys cannot tell which of two inputs was encrypted, as long as every key
it holds gives the same result on both. The bound is limited by the 128-bit
labels, and the schemes are not called "128-bit secure".

*Read before use:*

* **There are at most** ``max_keys`` **keys in all**, one slot for every distinct
  requester and function. Any number of the issued keys may collude, so this is
  not the collusion bound of GVW12.
* **A key opens only ciphertexts made after its slot existed.** Older data must
  be encrypted again.
* **The key holder learns its own** ``w``, and the authority sees it at issuance.
  The encryptors do not.
* **The encryptor is assumed honest, and results are not authenticated.** A
  malicious encryptor can set a key holder's result to any value without an
  error, and can learn about ``w`` from a result or from whether a decryption
  worked. Take ciphertexts from encryptors you trust, send neither results nor
  failures back to them, do not publish raw results, and do not base a decision
  against the encryptor's interest on one.
* **Authenticate the requesters yourself.** With an id that anyone can claim, a
  requester takes another's key (``key_mode`` h1 with ``keep_issued_keys``) or
  tests whether another one holds a key for a given ``w``.
* **The issuance policy is the authority's decision**, not cryptographic access
  control.
* **Pin the authority's key** (``config["authority_vk"]``). The slot list is
  signed with Ed25519. An encryptor that pins the key refuses a forged, changed
  or rolled-back list. Without a pinned key a forger replaces the key together
  with the list and can read ``x``: ``standard`` refuses to encrypt, ``toy``
  warns.
* **Keep the authority's directory like a master key, in one copy.** It holds the
  signing key, the slot secrets and, with h1, the issued keys. Whoever has the
  signing key can sign a slot of its own and read every ``x`` encrypted to that
  list; two copies in use together issue more than ``max_keys`` keys.
* **Harvest now, decrypt later.** ``bcfe/gc_ristretto255`` is classical: a
  ciphertext recorded today gives ``x`` to a future quantum computer.
  ``bcfe/gc_mlkem`` encrypts its labels under ML-KEM-768 as well. It is designed
  against this, not proved post-quantum: its argument is in the classical
  random-oracle model, and its 128-bit labels put it at about the level of
  AES-128.
* **Not constant-time** (`Side channels`_). The timing measurements do not cover
  the ML-KEM half of ``bcfe/gc_mlkem``.
* **The ML inference adapter** (:mod:`pyfe4ai.ml.circuit_inference`) adds no
  cryptography. A key holder learns the model's output for the weights of each of
  its keys, and crafted weights can read features out. The data owner cannot see
  the weights; only the authority can vet them. The schemes are **not for
  federated aggregation**: nothing aggregates across ciphertexts.

Not covered by the argument: simulation security, the secrecy of ``w`` from
its key holder, a malicious encryptor, side channels and quantum adversaries. It
assumes that the encryptor has the true slot list, which the signature and the
pinned key provide.

.. _bounded-collusion-fe-gvw12:

Bounded-collusion FE (GVW12)
----------------------------

``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive``
(:doc:`api/bcfe`) are **experimental** and **adapted** reference prototypes of
the scheme of Gorbunov, Vaikuntanathan and Wee (CRYPTO 2012, GVW12), Sec. 5. The
authority keeps no state after setup and issues any number of keys.
:ref:`gvw12-details` has the arguments, the parameters and a comparison with the
bounded-key schemes.

*What is claimed.* A coalition of at most ``q`` keys (the option ``q``) learns
nothing beyond the outputs ``C(w_j, x)`` of its keys, except with probability
``2^-stat_param`` over the choice of the key sets, in the random-oracle model
under the strong Diffie-Hellman assumption in ristretto255.

* ``bcfe/gvw12_ristretto255`` is (q, many)-NA-SIM: **every key must be issued
  before the first ciphertext**. A key issued later also decrypts older
  ciphertexts, and nothing is claimed for those.
* ``bcfe/gvw12_ristretto255_adaptive`` is (q, one)-AD-SIM and (q, many)-AD-IND:
  keys may come before or after the ciphertexts.

The project's own parts are the lemma for the single-key instances of the first
scheme, the reordered hybrid of the second, the parameters and the arithmetic
form of the circuits. They were reviewed internally, not externally.

*Read before use:*

* **More than** ``q`` **colluding keys may recover** ``x``.
* **The bound is for a coalition chosen without looking at the key sets of other
  keys.** Keep the key sets confidential, and the PRF key as safe as the master
  seed, which decrypts everything.
* **Circuits have data degree at most 16**; others are refused.
* **Outputs are not authenticated.** Whoever can change a ciphertext can flip
  output bits without an error.
* **Not covered:** malicious encryptors, the secrecy of ``w`` from its key
  holder, side channels and quantum adversaries.

They are not recommended for federated learning and have no ML adapter.

Status API
----------

:class:`~pyfe4ai.core.registry.SchemeStatus`, which this module re-exports,
is documented with the scheme registry (:mod:`pyfe4ai.core.registry`).

.. automodule:: pyfe4ai.core.status
   :members:
   :undoc-members:
   :exclude-members: SchemeStatus

Profiles API
------------

.. automodule:: pyfe4ai.core.profiles
   :members:
   :undoc-members:
