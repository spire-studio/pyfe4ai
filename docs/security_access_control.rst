Attribute-based and identity-based schemes in detail
====================================================

What was checked for the schemes of DMPT25 and for the pairing identity-based
schemes of ET25, all *experimental*. The conclusions are on :doc:`security`
(:ref:`attribute-based-security`, :ref:`ib-pairing`).

.. _dmpt25-mcfe-details:

mcfe/ab_uipfe_pairing: the proof, checked
-----------------------------------------

The construction and the proofs of DMPT25 Sec. 4 to 6 and the slotted IPFE of
LL20 App. A were read in full, attacks were searched for in the exponent model
(every linear and pairing combination of what an adversary holds, with the
slotted IPFE taken as function hiding, and with controls that the search finds
a planted defect), and the steps were checked. Each client has an AB-sUIPFE
of its own (two LL20 instances), so a corrupted client's encryption key, the
master key of its instances, opens its own component of every functional key
(its weights and ``[alpha]_2``) and nothing of the other clients.

* **One ciphertext per client and label.** A crypto object of a client
  refuses a label it has encrypted under (its ndarray helpers give every
  element a label of its own); a copy, a pickle, a forked process or another
  object of the same client does not know of the labels used, so the rule is
  the client's to keep across objects. The ML adapter also reserves each
  ``(client, label)`` pair per wrapper.
* **Selective.** The theorem covers inputs fixed before the key is issued. In
  federated learning the key comes first, and the aggregator's model shapes
  the next inputs: the theorem says nothing of inputs chosen after the key.
  Several labels (rounds) follow from one label by a hybrid over the labels.
* **What a key shows.** Keys of the slotted IPFE show their public slot in
  ``G2``: the weights, and each client's shares ``a_row z`` and ``a0 z``. The
  paper's notion keeps them public, and the decryption checks the weights and
  the index and attribute of every vector the record names against them.
* **Cost.** 41 elements of ``G1`` per coordinate and 15 per attribute in a
  ciphertext, 41 of ``G2`` per weighted index and 15 per policy row and client
  in a key, and ``sum_k (41 |I_k| + 15 rows_k)`` pairings per decryption: the
  scheme is for small vectors and statistics, not for whole models.
* **The published argument.** The published security argument does not
  cover this construction as printed; the details will be published once
  the authors have been notified. The scheme stays *experimental*. LL20
  Thm. 53 (function hiding of the slotted IPFE from MDDH) was checked in its
  structure, not in every reduction.

.. _dmpt25-other-details:

mife/ab_uipfe_pairing and mcfe/uipfe_pairing_decentralized: checked
-------------------------------------------------------------------

The two other constructions of DMPT25 were checked in the same way (attack
search in the exponent model with controls, the proofs read).

* ``mife/ab_uipfe_pairing`` (App. A.1, weak multi-input) has **no labels**:
  the holder of a key decrypts any combination of one ciphertext per slot, so
  with two rounds it reads the change of every client's input. The
  multi-input notion releases that; it is why the scheme is **not for
  federated learning** (the ML adapter refuses multi-input schemes). The
  published security argument (Thm. 10, against *legitimate* keys, Def. 23,
  with a proof sketch) does not cover this construction as printed; the
  details will be published once the authors have been notified. Legitimacy
  cannot be checked when a key is issued: issue a key only for slots that
  will all have ciphertexts it can decrypt. Security against any keys
  (App. A.2, with a ciphertext-policy ABE) is not implemented.
* ``mcfe/uipfe_pairing_decentralized`` (Sec. 7.1, dynamic decentralized):
  every party of a user set issues its share of a functional key and an
  all-or-nothing encapsulation (CDSGPP20 Sec. 5.2: DBDH, random oracle) opens
  key shares and ciphertexts only when every party of the set contributed for
  the same function or label. The published security argument (Thm. 9) does
  not cover this construction as printed; the details will be published once
  the authors have been notified. A party encrypts once under a user set and
  label (a party object refuses a second one; another object or a fork of the
  same party does not know of it). The project's check covers every
  ciphertext, and which user sets will be complete, fixed before any key:
  keys issued first, as in federated learning, are outside it. Every AoNE
  share is checked as a signature of its party on the record's tag, so a
  record's user set, label and function are the ones it was made for; the
  payloads are otherwise malleable. The setup is a trusted dealer that makes
  every party's keys; there is no authority for functional keys. The user
  set, the label and the weights are public. It is the library's only
  *dynamic* decentralized scheme: unlike ``mcfe/ddh_decentralized`` and
  ``mcfe/ring_lwe_decentralized`` (a fixed set of clients, every one of them
  in every decryption), a key and a round may name any subset of the
  registered parties, and vectors have any length; it costs 20 group elements
  per coordinate, where those cost one or a fraction of one.

.. _ib-pairing-details:

Identity-based IPFE over pairings
---------------------------------

The two identity-based IPFEs of ET25 (Edamura and Takayasu, PKC 2025), their
security notions and their conditions of use are summarised under
:ref:`ib-pairing`. This section compares them and gives the constructions, the
checks and the costs.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * -
     - ``sife/ib_pairing``
     - ``sife/ib_pairing_rom``
   * - Construction
     - ET25 Sec. 3 over ACGU20 Sec. 3.2 Fig. 7 with App. C.1
     - ET25 Sec. 5 (``Pi_DBDH``), moved to a type-3 group
   * - Model and assumption
     - standard model; SXDH, a PRF and a collision-resistant map of the
       identities to ``Z_p``; loss linear in the keys
     - random oracles; DBDH-a12 (the project's own, below) and a PRF; tight
   * - Groups
     - any asymmetric group (default BLS12-381)
     - BLS12-381 only
   * - Ciphertext (BLS12-381)
     - ``2 + 3 (eta + 1)`` elements of G1 (about 14.6 KB at ``eta = 100``)
     - one element of G2 and ``eta + 1`` of GT (about 58 KB)
   * - Key
     - seven elements of G2, ``y`` and ``t``
     - one element of G1, ``y`` and ``kappa``
   * - Public parameters
     - ``2 + 3 (2 eta + 3)`` elements of G1
     - two elements of G1 and two of G2
   * - Decryption
     - a discrete log in a base new for every ciphertext and key (no table
       kept; ``eta bound_x bound_y`` at most ``2^36``)
     - one pairing and a discrete log in a fixed base with a cached table
       (at most ``2^48``)

``sife/ib_pairing`` (:mod:`pyfe4ai.schemes.sife.ib_pairing`):

* **The scheme.** ACGU20 Fig. 7 (adaptively IND-secure from SXDH for any
  function encoding that meets its Def. 3.5, Thm. 3.6) with the identity
  encoding of its App. C.1 in dimension ``eta + 1``: a ciphertext of ``(x^,
  id)`` encodes ``w0 x^ + w1 + id w2``, a key of ``(y^, id')`` encodes
  ``y^^T (w1 + id' w2)``, and ``Decode = (y^, -1)`` when ``id = id'``. ET25
  Sec. 3 turns it into a simulation-secure scheme of dimension ``eta``:
  encrypt ``(x, 0)``, and give the key of ``(id, y)`` for ``y^ = (y, t)``
  with ``t = <r_id, y> mod p``, ``r_id`` from a PRF of the master key (so all
  keys of an identity use the same ``r_id``). An identity is mapped to
  ``Z_p`` by SHAKE-256.
* **The condition of the composition.** ET25 states this scheme (Sec. 1.2 and
  the row "Section 3 + ACGU20" of its Table 1) but only asserts that the
  ACGU20 scheme computes inner products modulo ``p``. Its Thm. 1 needs the
  inner scheme over all of ``Z_p`` (its simulator encrypts ``(x^, 1)`` with
  ``x^`` anywhere in ``Z_p^eta``, and ``t`` is any element of ``Z_p``);
  App. C.1 of ACGU20 states its function family for bounded vectors, and the
  proof of Thm. 3.6 also reveals
  ``w0`` to the adversary (every key holds ``k3 = [W_0 k1]_2``). App. C.1
  meets Def. 3.5 in that form (an exact row-space argument; the tests check
  every case for ``p = 3`` and samples for larger primes, with a control).
  Thm. 1 asks for AD-IND as ET25 Def. 2 defines it, which includes challenges
  of two identities (anonymity) that Fig. 7 does not give; its proof uses
  AD-IND for one identity only, which ACGU20 Thm. 3.6 covers. So the two
  theorems compose. Identities are strings mapped to ``Z_p`` by SHAKE-256;
  two identities of one scalar would share their keys, so the bound is
  ``Adv <= Adv_PRF + Adv_CR + Adv_DDH(G1) + 4 Q Adv_DDH(G2) + (Q + 2) / p``
  for ``Q`` keys (``Adv_CR`` that of finding such a collision, about
  ``2^127`` work). The tests also run the simulator of Thm. 1 on real
  elements through the library's decryption. App. C.1 has two printed slips,
  read as intended (one column of ``K``, not ``n + 1``; ``Decode`` for ``id =
  id'``).
* **Costs.** Decryption ends with a discrete log in the base ``e(c1, k3)``,
  new for every ciphertext and key. On one core of an Apple M4 Max at ``eta =
  100`` a decryption took 17 ms for ``eta bound_x bound_y`` of about
  ``2^15`` and 62 ms for about ``2^27`` (every element of the ciphertext and
  the key is read and checked), against 11 to 12 ms for
  ``sife/ib_pairing_rom``.

``sife/ib_pairing_rom`` (:mod:`pyfe4ai.schemes.sife.ib_pairing_rom`):

* **The scheme.** Public parameters ``g1, g2, h1 = g2^a, h2 = g1^b``; master
  key ``a`` and a PRF key. ``H(id)`` is ``eta`` points of G1, one RFC 9380
  ``hash_to_curve`` each. A ciphertext is ``C = g2^s``, ``D = e(h2, h1)^s``
  and ``E_l = e(g1, g2)^(x_l) e(H(id)_l, h1)^s``; a key is ``y``, ``sigma =
  prod_l (H(id)_l h2^(-r_l))^(a y_l)`` in G1 and ``kappa = <r_id, y>``, with
  ``r_id`` from the PRF; decryption is a discrete log of ``prod_l E_l^(y_l) /
  (e(sigma, C) D^kappa)`` in the fixed base ``e(g1, g2)``.
* **Security notion.** AD-SIM in the classical random-oracle model; the
  reduction is tight (ET25 Thm. 3: up to negligible terms, the advantage is at
  most that against the PRF plus that against the pairing assumption). ET25
  proves only its lattice scheme (Sec. 4) in the quantum random-oracle model.
* **The assumption is the project's own.** ET25 works in a symmetric group under DBDH;
  BLS12-381 is asymmetric. The equations of the scheme only say that ``C``
  and ``h1`` lie in one group and ``h2``, ``H(id)`` and ``sigma`` in the
  other; the library puts the second set in G1 (smaller keys, faster key
  generation). The proof of Thm. 3 then goes through step by step under the
  assumption called DBDH-a12 here: given ``(g1, g2, g1^a, g2^a, g1^b, g2^c)``,
  the element ``e(g1, g2)^(abc)`` is indistinguishable from a uniform element
  of GT. The exponent ``a`` must be given in both groups: the reduction answers
  key queries with ``(g1^a)^(<t_id, y>)`` in G1 and builds ``h1 = g2^a`` and
  the challenge in G2. DBDH-a12 is implied by the DBDH problem with every
  exponent in both groups and is hard in the generic bilinear group model,
  but it is an assumption of this port, not of the paper; this, not a defect,
  is why the status is *experimental*. The test suite runs the reduction of
  the game DBDH-a12 is used in and the simulator of the last game on real
  BLS12-381 elements.
* **Hashing the identity.** Every coordinate of ``H(id)`` is its own random
  oracle query (its index is part of the input; inputs are length-prefixed and
  start with the ``pp_binding``, so each setup has an oracle of its own).
  Coordinates related by known exponents would break the scheme without any
  key: with ``H(id)_2 = H(id)_1^2``, ``E_1^2 / E_2 = e(g1, g2)^(2 x_1 - x_2)``.
* **Costs.** The first encryption for an identity computes ``eta`` hashes
  and pairings (kept for a few identities per object); after that an
  encryption costs ``eta + 1`` exponentiations in GT. Keys are deterministic
  in the identity and ``y``.

Common to both:

* **What a key reveals.** ``y`` and a scalar (``t``, ``kappa``) are public in
  a key. All keys of an identity use the same ``r_id`` (the proofs need it),
  so they combine linearly: the keys of an identity reveal ``<x, y>`` for
  every ``y`` in their span, as in any IPFE.
* **Not covered.** Ciphertexts are not authenticated (CPA only): they can be
  re-randomised and mauled (in ``sife/ib_pairing_rom``, multiplying ``E_l``
  by ``e(g1, g2)^d`` adds ``d y_l`` to the result). They name their identity
  (no anonymity); a ciphertext whose identity field is rewritten does not
  decrypt, and a key of another identity is refused (``FEKeyError``). The key
  generator holds the master key (key escrow) and must authenticate whom it
  issues keys to. Pairings are not post-quantum, and neither path is
  constant-time.
* **Federated learning.** Both are single-input: a key gives one identity's
  ``<x, y>``, never a sum over clients. The ML adapter serves them for
  identity-gated inference (``encrypt_features(..., identity=)``,
  ``compute_linear(..., identity=)``), not for gradient aggregation, which
  stays with the MCFE schemes.
