ML adapter
==========

:mod:`pyfe4ai.ml` runs SIFE and MCFE schemes for encrypted linear inference,
vertical (feature-partitioned) inference across parties and federated
gradient aggregation behind one wrapper, the single-input quadratic schemes
for encrypted quadratic inference (`Quadratic inference`_), the
multi-authority ``sife/ma_ab_pairing`` for linear inference without one
(`Multi-authority inference`_), and small models (logistic regressions,
linear classifiers, one-hidden-layer networks) for encrypted inference with
circuit FE (`Circuit FE inference`_):

.. code-block:: python

   from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient

The functions and classes below are importable from :mod:`pyfe4ai.ml`; they
are defined in its submodules ``wrapper`` (the wrapper; its schemes are
those of :mod:`pyfe4ai.core.registry`), ``serialization`` (the encrypted containers), ``gradients``
(federated aggregation), ``threshold`` (the decryption servers of the
threshold MCFE), ``inference`` (encrypted linear inference, also
multi-authority, and quadratic inference), ``vertical`` (`Vertical
inference`_) and
``circuit_inference`` (encrypted inference of small models with
``bcfe/gc_ristretto255``). The wrapper holds the master key and plays every
party, so it is for experiments (:doc:`../security`).

.. list-table::
   :header-rows: 1
   :widths: 58 42

   * - To
     - Read
   * - score encrypted features with a linear model
     - `Batch inference`_
   * - do the same only under a policy, for an identity, or with several
       authorities
     - `Policy-gated inference`_, `Identity-gated inference`_,
       `Multi-authority inference`_
   * - score features that several parties hold parts of
     - `Vertical inference`_
   * - score with a quadratic model
     - `Quadratic inference`_
   * - reveal a decision only, not a score
     - `Circuit FE inference`_
   * - sum the gradients of many clients
     - :doc:`../threshold_ml`; every party in one process: `Multi-party MCFE in
       one process`_, `Threshold MCFE`_, `Policy-gated aggregation`_
   * - see what each registered scheme can be used for
     - `Every registered scheme in machine learning`_, `Schemes the adapter does
       not serve, and why`_

Multi-party MCFE in one process
-------------------------------

For the threshold and decentralized MCFE schemes with the capability
``ml_servers`` the wrapper runs the parties of the protocol itself, so that
:func:`~pyfe4ai.ml.encrypt_gradient`, :func:`~pyfe4ai.ml.prepare_aggregation`
and :func:`~pyfe4ai.ml.aggregate_gradients` take them as they take the other
MCFE schemes:

* the ``s`` decryption servers of ``mcfe/ring_lwe_threshold``,
  ``mcfe/ddh_threshold``, ``mcfe/lwe_threshold`` and
  ``mcfe/fh_multi_ipe_pairing_threshold``: the two functions take
  ``servers=`` (default: the first ``t`` servers of ``lst_sid``), give each
  enrolled server its key share, have it decrypt partially and combine the
  partial decryptions at ``sid``;
* the clients' key derivation of ``mcfe/ddh_decentralized``,
  ``mcfe/lwe_decentralized``, ``mcfe/ring_lwe_decentralized``,
  ``mcfe/paillier_decentralized`` and
  ``mcfe/fh_multi_ipe_pairing_decentralized``: every enrolled client's crypto
  object gives its key share for the weights
  (``derive_function_decryption_key_share``; a client without a weight
  contributes zero), and the decryptor ``sid`` combines the shares into the
  functional key (``combine_function_decryption_key_share``).

.. warning::

   In one process means that one object holds the secrets of every party:
   the key generator's master key, every client's encryption key with its
   pairwise masks or zero-sum keys, and every server's key share (with its
   noise key in the LWE schemes). Neither the threshold ``t`` nor the absence of a key authority
   keeps anything from the holder of the wrapper, of a pickled copy of it or
   of a :class:`~pyfe4ai.ml.PreparedAggregation`. The adapter shows what
   these protocols compute and what they cost, not their threshold or
   decentralization guarantee: it is for experiments. A deployment gives
   each party its own object of the scheme class (:doc:`/threshold_ml`).
   Each scheme keeps its review status and its security note
   (:doc:`/security`); running it here claims nothing beyond them. The
   capability ``ml_servers`` is experimental (:doc:`/compatibility`), also
   for the reviewed schemes among them: the stable tier does not cover this
   path.

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient, prepare_aggregation

   nids = ["c0", "c1", "c2"]
   weights = {"c0": 1, "c1": 2, "c2": 1}
   grads = {nid: np.round(np.random.default_rng(i).uniform(-2, 2, (2, 3)), 1) for i, nid in enumerate(nids)}

   # threshold: the wrapper runs the servers s0, s1 and s2, and two of them decrypt
   threshold = FESchemeWrapper("mcfe", "ddh_threshold",
                               {"n": 3, "lst_nid": nids, "s": 3, "t": 2, "lst_sid": ["s0", "s1", "s2"]},
                               precision=1)
   enc = {nid: encrypt_gradient(grads[nid], threshold, nid=nid, label="round-1") for nid in nids}
   total = aggregate_gradients(enc, threshold, weights, label="round-1", servers=["s0", "s2"])

   # decentralized: the wrapper derives the key as the three clients, before the round
   decentralized = FESchemeWrapper("mcfe", "lwe_decentralized",
                                   {"n": 3, "lst_nid": nids, "bound_x": 50, "bound_y": 2}, precision=1)
   prepared = prepare_aggregation(decentralized, weights, shape=(2, 3), label="round-1")
   enc = {nid: encrypt_gradient(grads[nid], decentralized, nid=nid, label="round-1") for nid in nids}
   total_d = aggregate_gradients(enc, decentralized, label="round-1", prepared=prepared)

The policy is that of the other MCFE schemes (one ciphertext per client and
label; a ciphertext and a non-zero weight for every enrolled client unless
``allow_partial=True``; a label aggregated with one weight vector), with
these differences:

* ``servers=`` is for the threshold schemes; the decentralized ones refuse
  it (``ValueError``).
* The separate server steps :func:`~pyfe4ai.ml.partial_decrypt_gradients`
  and :func:`~pyfe4ai.ml.combine_partial_decryptions`, with the wire form
  :class:`~pyfe4ai.ml.ThresholdPartial`, are for ``mcfe/ring_lwe_threshold``
  only (`Threshold MCFE`_; ``NotImplementedError`` for the others): the
  partial decryptions of the other threshold schemes stay inside
  :func:`~pyfe4ai.ml.aggregate_gradients`.
* ``mcfe/ring_lwe_decentralized`` derives the key for the label and the
  packed chunks of the round, to which its keys are bound, as are those of
  ``mcfe/ring_lwe_threshold``. The keys of the other schemes are not bound to
  a label: a key issued or prepared for one round opens the ciphertexts of
  every round of the same clients (see `Policy-gated aggregation`_ for what
  two weight vectors then give).
* ``mcfe/fh_multi_ipe_pairing_decentralized`` derives every key under a
  fresh function tag, as its proof allows one key per client and tag. For it
  and ``mcfe/fh_multi_ipe_pairing_threshold`` the adapter derives the key
  from the weights it is given, so the function hiding keeps nothing from
  its caller.
* Ciphertexts aggregated under another label than their own:
  ``mcfe/ring_lwe_threshold``, ``mcfe/ddh_threshold`` and
  ``mcfe/fh_multi_ipe_pairing_threshold`` refuse them at the servers
  (``FESchemeError``), ``mcfe/ddh_decentralized`` and
  ``mcfe/paillier_decentralized`` fail to decode (``FESchemeError``), and
  ``mcfe/lwe_threshold``, ``mcfe/lwe_decentralized`` and
  ``mcfe/ring_lwe_decentralized``, as ``mcfe/lwe`` and ``mcfe/ring_lwe``,
  return a wrong value, not an error. The decryption of
  ``mcfe/fh_multi_ipe_pairing_decentralized``, as of
  ``mcfe/fh_multi_ipe_pairing``, does not depend on the label, so the
  wrapper keeps the label under which a key was first issued for each
  encrypted gradient and refuses another (``ValueError``; `Policy-gated
  aggregation`_ says what it guards against and what it does not).
* ``mcfe/fh_multi_ipe_pairing_threshold``, ``mcfe/ring_lwe_decentralized``
  and ``mcfe/fh_multi_ipe_pairing_decentralized`` need a weight of every
  enrolled client: with ``allow_partial=True`` a weight 0 (with the client's
  ciphertext) is accepted and a subset of the clients is refused
  (``ValueError``).
* ``mcfe/ddh_threshold`` ends with a discrete logarithm within its crypto
  option ``dlog_bound`` (default ``10 ** (precision + 2)``, of the quantised
  weighted sum; ``crypto_options={"dlog_bound": ...}`` raises it); an element
  beyond it is refused (``FESchemeError``). The ``standard`` profile refuses
  ``mcfe/paillier_decentralized``.

The decentralized ``mcfe/uipfe_pairing_decentralized`` is not run by the
adapter (`Schemes the adapter does not serve, and why`_).

Threshold MCFE
--------------

For ``mcfe/ring_lwe_threshold`` the wrapper also runs the decryption servers
(one trust domain, for experiments: `Multi-party MCFE in one process`_).
:func:`~pyfe4ai.ml.prepare_aggregation`
and :func:`~pyfe4ai.ml.aggregate_gradients` take ``servers=``
(default: the first ``t`` of the public parameters' ``lst_sid``) and give each
enrolled server its label key share for the round and, once per weights, its
weight key share. A label is tied to the weights of one call; the section
"Policy-gated aggregation" below describes the tie, and what happens to the
key shares of the call that loses a race for a label. The messages of a
deployment are those of the separate
steps: :func:`~pyfe4ai.ml.partial_decrypt_gradients` at each
server and :func:`~pyfe4ai.ml.combine_partial_decryptions` at
the combiner, exchanging :class:`~pyfe4ai.ml.ThresholdPartial`
objects:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import (EncryptedGradient, FESchemeWrapper, ThresholdPartial, combine_partial_decryptions,
                           encrypt_gradient, partial_decrypt_gradients, prepare_aggregation)

   nids, sids = ["nid_0", "nid_1", "nid_2"], ["sid_0", "sid_1", "sid_2"]
   wrapper = FESchemeWrapper("mcfe", "ring_lwe_threshold",
                             {"n": 3, "lst_nid": nids, "s": 3, "t": 2, "lst_sid": sids,
                              "bound_x": 50, "bound_y": 2, "security_profile": "standard"},
                             precision=1)
   weights = {"nid_0": 1, "nid_1": 2, "nid_2": 1}
   grad = {nid: np.round(np.random.default_rng(i).uniform(-2, 2, (3, 7)), 1) for i, nid in enumerate(nids)}

   # the key shares of the round, before the gradients exist
   prepared = prepare_aggregation(wrapper, weights, shape=(3, 7), label="round-a",
                                  servers=["sid_1", "sid_2"])
   # what each client sends: its encrypted gradient as a dict (JSON-serialisable)
   client_messages = {nid: encrypt_gradient(grad[nid], wrapper, nid=nid, label="round-a").to_dict()
                      for nid in nids}
   received = {nid: EncryptedGradient.from_dict(d) for nid, d in client_messages.items()}
   wire = {sid: partial_decrypt_gradients(received, wrapper, prepared, server=sid).to_dict()
           for sid in prepared.servers}
   total = combine_partial_decryptions(
       {sid: ThresholdPartial.from_dict(d) for sid, d in wire.items()}, wrapper, prepared)

Every partial decryption carries the ``sharing_id`` of the server's key
share. Keep it when partials (or key shares) are stored or transmitted by
other means: the combiner refuses partials of two sharings of one key
(:class:`~pyfe4ai.core.versions.MixedSharingsError`; prepare
the round again), but partials without an id combine only with each other,
so dropping it on every side would let two sharings be mixed unnoticed.
``examples/mcfe_ring_lwe_threshold_demo.py`` in the repository runs both the
scheme classes and
the adapter.

Policy-gated aggregation
------------------------

.. warning::

   ``mcfe/kp_ab_pairing`` is *known-insecure*: its policy should not be relied
   on (:doc:`../security`). The scheme warns when built and the
   ``standard`` profile refuses it. Use this section for experiments, not to
   protect data.

``mcfe/kp_ab_pairing`` releases an aggregate only for a policy that the
clients' attributes satisfy. Each client encrypts its gradient for a set of
attributes (``encrypt_gradient(..., attributes=...)``, the same set for all
clients of a round, written as a set or a list in any order), and the key
that :func:`~pyfe4ai.ml.aggregate_gradients` (or
:func:`~pyfe4ai.ml.prepare_aggregation`) issues is for a policy, a
:class:`~pyfe4ai.policy.formula.Formula` or its text:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient

   nids = ["c0", "c1", "c2"]
   grad = {"c0": np.array([0.5, -1.2]), "c1": np.array([1.0, 0.3]), "c2": np.array([-0.4, 2.1])}
   wrapper = FESchemeWrapper("mcfe", "kp_ab_pairing",
                             {"n": 3, "lst_nid": nids, "bound_x": 1000, "bound_y": 10}, precision=1)
   attributes = {"purpose:research", "region:EU"}
   encrypted = {nid: encrypt_gradient(grad[nid], wrapper, nid=nid, label="round-1", attributes=attributes)
                for nid in nids}
   total = aggregate_gradients(encrypted, wrapper, {"c0": 1, "c1": 2, "c2": 3}, label="round-1",
                               policy="and(purpose:research, region:EU)")

The aggregation is refused before a key is issued and before any pairing is
computed when the scheme's own checks of the ciphertexts refuse them
(``ValueError``, naming the layer and the element, the client and the layer for
the shape of an array, or the clients and the counts for other numbers of
layers: records that are malformed or of other parameters,
ciphertexts that claim another label, arrays of other shapes or with other
numbers of layers, clients that encrypted for different sets of attributes),
when the set of attributes does not satisfy the policy
(:class:`~pyfe4ai.core.exceptions.FEKeyError`), when a client is missing, and
for ``allow_partial=True`` (``ValueError``: the shares of the clients' keys add
up to 1, so a result opens only with the ciphertexts of every enrolled client,
also those of weight 0).

``mcfe/kp_ab_pairing_per_client`` (NPP22 Sec. 5.4, known-insecure), where each
client encrypts for a set of attributes of its own, has the capability too, and
the adapter refuses it (``NotImplementedError``, at the first line of the
aggregation entry points ``encrypt_gradient``, ``precompute_gradient``,
``prepare_aggregation`` and ``aggregate_gradients``): the clients of one label
may hold different sets, which the adapter does not aggregate. The scheme
warns when it is built (``FESecurityWarning``; see :doc:`/security`). Use the scheme classes
(:mod:`pyfe4ai.schemes.mcfe.kp_ab_pairing_per_client`) directly.

``mcfe/ab_uipfe_pairing`` (DMPT25 Sec. 6.1, experimental, standard model) takes
the same two arguments, with a set of attributes per client:
``encrypt_gradient(..., attributes=...)`` with each client's own set, and
``aggregate_gradients(..., policy=...)`` refuses before a key is issued unless
every client's set satisfies the policy (``FEKeyError`` naming the client). All
elements of one client are for its one set. Each element is a ciphertext of a
vector of length 1 under a label of its own, ``41 + 15 |S_k|`` elements of
``G1`` (about 3.4 KB for two attributes); the key is one vector of 41 elements
of ``G2`` and 15 per policy row for each client, and an aggregation pairs
``sum_k (41 + 15 rows_k)`` per element (``examples/ml_fl_aggregation_policy_uipfe.py``).
That is for small vectors and statistics, up to about 10^3 elements, not for
the updates of a whole model: ``mcfe/ring_lwe`` aggregates those, without a
policy. The theorem is selective, and a client encrypts once under a label
(the adapter reserves each ``(client, label)`` pair); see :doc:`/security`.

What the checks cannot see. The ``label`` and the attributes of a ciphertext are
claims of its client: the points they were hashed to are inside ``t`` and
``c_ipfe``, and a decryption does not hash them again. The encryption key of a
client can check the claims of its own ciphertext (``t`` divided by the points
of the claimed tag and set, taken to the powers ``s_i`` and ``u_i`` of the key,
is a small power of ``g1`` only if the claims are right; the check also
recovers the plaintext), and the master key can check all of them. An
aggregator that holds neither cannot. A client whose points differ from its
claim gives no value (a
:class:`~pyfe4ai.core.exceptions.FESchemeError` at the discrete logarithm,
after the key is issued), and ciphertexts that disagree on the label are
refused; but whoever holds the ciphertexts of a whole round (an aggregator, a
store, a relay) can write another label into all of them, with no key and no
client taking part, and they are aggregated, silently, under that label: what
decrypts is the value of the round in which the ciphertexts were made. This is
a matter of integrity, not of confidentiality. Attributes that all clients
change alike give ``FEKeyError`` or no value, never a wrong one (an attribute
that no row of the policy reads can be renamed without effect, and the value is
the right one, if it keeps its place in the sorted list; a list out of order is
refused). A deployment that must know that ciphertexts belong to a round has
each client sign or MAC the label together with the record, and the decryptor
verifies it before it decrypts. A MAC needs a key that each client shares with
the decryptor and does not protect against the decryptor itself; a signature
does. An
item that has the
type tag of a group element and is none is found when it is decoded. These
are found, if at all, after the key is issued; the label is then tied to the
weights of that call, and a second try under it needs the same weights. A
request that the key generator refuses (weights beyond ``bound_y``, a policy
it does not take) issues no key and leaves the label free. Of two calls that
pass the check at once with other weights for one label, the first to tie it
keeps the label and the other is refused (``ValueError``) only after it has
obtained its key; in the threshold MCFE that the wrapper runs, the losing call
has already obtained key shares from the servers (its weight key share is added
to the wrapper's server objects where they lack it), and these shares never
reach the caller.

A functional key of ``mcfe/kp_ab_pairing`` is for a weight vector and a policy and
takes no tag, so a key issued or prepared for any round opens every other round
(as for every MCFE scheme whose functional keys are not bound to a label). The
rule that a label is aggregated with one weight vector only therefore
constrains the adapter's own calls, not the keys already issued. Take round 1
aggregated with the weights ``(1, 1, 1)`` and
:func:`~pyfe4ai.ml.prepare_aggregation` for round 2 with ``(1, 2, 1)``: the
adapter refuses to aggregate round 1 with ``(1, 2, 1)``, but the key of the
:class:`~pyfe4ai.ml.PreparedAggregation` (its ``dk``), handed to the decryptor,
opens round 1 too, and the difference of the two values is the gradient of the
second client in round 1. Two rounds and two weight vectors that differ in one
client's weight can thus isolate that client; the rule is no defence against
a holder of the keys, and which keys exist is the key holder's decision.

The rule binds a label, not the ciphertexts of a round. Where the decryption
ignores the label, as in the function-hiding ``mcfe/fh_multi_ipe_pairing`` and
``mcfe/fh_multi_ipe_pairing_decentralized`` (their ciphertexts carry no label
in an :class:`~pyfe4ai.ml.EncryptedGradient`), the ciphertexts of round 1
would aggregate under a fresh label with the weights ``(1, 2, 1)`` and give
the same difference through the adapter's own calls. For these two schemes
the wrapper therefore keeps, by a digest of each client's encrypted
gradient, the label of the first call that issued a key for it, and
:func:`~pyfe4ai.ml.aggregate_gradients` refuses another label for it
(``ValueError``). A call refused before its key is issued (missing or zero
weights, a label tied to other weights, a prepared key of another label)
records nothing, so the round still aggregates under its own label. The
record grows by one entry per client and aggregated round (about 0.1 KB
each) and is not pruned. This guards against accidents within one wrapper
and its copies; it is not a trust boundary: the wrapper holds every secret,
and a gradient changed in any byte, cut or rearranged, or aggregated
through another wrapper, is a new one to it.

A :class:`~pyfe4ai.ml.PreparedAggregation` keeps the canonical encoding of its
policy in ``policy``; the attributes are judged against it when the round is
aggregated, and a policy that differs from it is refused. Each client
encrypts once per label, as with the other MCFE schemes. The per-client
variant (the clients of one label may hold different sets of attributes) is
not supported by the adapter.

**What it is for.** Small vectors and statistics, up to about 10^3 elements
per aggregate, released under an access policy. It is not a way to aggregate
the gradients of a large model: every element is a ciphertext of its own, of
a few kilobytes, and the aggregator pairs several group elements per client
and element; :doc:`/choosing` compares it with the Ring-LWE MCFE. The adapter
warns (:class:`~pyfe4ai.core.exceptions.FEWarning`) of an aggregation of more
than 1000 elements, with the time it estimates, and of a discrete-logarithm
bound ``n * bound_x * bound_y`` above ``2**26``: ``bound_x`` bounds the
quantised entries, the gradient values times ``10 ** precision``
(``2 ** precision`` with ``qmode="binary"``).

Batch inference
---------------

:func:`~pyfe4ai.ml.encrypt_features_batch` encrypts the rows of a matrix, one
feature vector per row and one ciphertext per row, and
:func:`~pyfe4ai.ml.compute_linear_batch` gives their inner products with one
weight vector, in the order of the rows, deriving its key once:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, compute_linear_batch, encrypt_features_batch

   wrapper = FESchemeWrapper("sife", "ring_lwe", {"eta": 3, "ring_n": 16, "bound_x": 100,
                                                  "bound_y": 100}, precision=1)
   rows = np.array([[3.5, 1.2, 0.8], [-1.0, 2.0, 0.5], [0.0, 0.3, -2.1]])
   batch = encrypt_features_batch(rows, wrapper)                # three ciphertexts
   scores = compute_linear_batch(batch, wrapper, np.array([0.5, -1.0, 2.0]))   # [2.15, -1.5, -4.5]

The containers are those of :func:`~pyfe4ai.ml.encrypt_features`, with the
usual wire form. The key decrypts every container of the batch: batch only
the rows that one key may score. The policy-gated schemes below take
``policy=`` and ``attributes=``, and the identity-based ones ``identity=``,
as the single-vector functions do, the same for every row.

The adapter puts one feature vector in each ciphertext, also for
``sife/ring_lwe``, so that each container stands alone (one row, one score).
The scheme class packs up to ``ring_n`` vectors into one ciphertext (BMMS21
Remark 1; ``encrypt`` of a matrix of ``eta`` rows), and since 1.0 its
parameters cover that (:ref:`packed-ring-lwe`).
:func:`~pyfe4ai.ml.compute_linear` and
:func:`~pyfe4ai.ml.compute_linear_batch` refuse a ciphertext of several
vectors (made with the scheme class).

Policy-gated inference
----------------------

For ``sife/cp_ab_pairing_adaptive`` (*experimental*; ACGU20 Sec. 3.2 with
App. C.4; a defect of the published construction is known, which the
library's version does not have, :doc:`/security`) the features are encrypted under a policy
and the key of the weights holds a set of attributes; the score is computed
only when they satisfy the policy, else ``FEKeyError``:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, compute_linear, encrypt_features

   wrapper = FESchemeWrapper("sife", "cp_ab_pairing_adaptive", {
       "eta": 3, "bound_x": 100, "bound_y": 100, "max_columns": 4, "max_copies": 1,
       "universe": ["purpose:diagnosis", "purpose:marketing", "org:hospital", "org:lab"]}, precision=1)
   enc = encrypt_features(np.array([3.5, 1.2, 0.8]), wrapper,
                          policy="and(purpose:diagnosis, or(org:hospital, org:lab))")
   score = compute_linear(enc, wrapper, np.array([0.5, -1.0, 2.0]),
                          attributes=["purpose:diagnosis", "org:lab"])      # 2.15

For ``sife/kp_ab_pairing_adaptive`` (*experimental*; NPP22 Sec. 4 with the
boxed components, the version of Thm. 7) the arguments swap places: the
features carry the attributes (``encrypt_features(..., attributes=[...])``)
and the key of the weights the policy (``compute_linear(..., policy=...)``).
The stable versions take the same arguments: ``sife/cp_ab_pairing``
(ACGU20 Sec. 3.1, selective simulation security for one challenge ciphertext,
SEL-IND for several by a hybrid argument) as ``sife/cp_ab_pairing_adaptive``,
with the same configuration options, and ``sife/kp_ab_pairing`` (NPP22 Sec. 4
without the boxed components; the paper proves only the version with them, so
this one has no proof of its own) as ``sife/kp_ab_pairing_adaptive``, except
that it also takes a policy with a label on several rows, which the adaptive
version refuses beyond its ``max_copies``. :doc:`/security` states what each
proves.
Each scheme requires its argument of each call and refuses the other one;
every other scheme refuses both. The wrapper is the key authority: it issues
the key for the attributes or the policy that ``compute_linear`` is given, so
the gate controls what such a key opens, not what the holder of the wrapper
can do; pass what was verified for the requester. For ``sife/kp_ab_pairing_adaptive`` a
ciphertext of ``m`` labels holds ``m c (eta + 7) + 2 eta + 3`` group elements (``c`` its ``max_copies``)
and a decryption takes about ``r (eta + 7) + eta + 4`` pairings for a policy of
``r`` rows. In ``sife/cp_ab_pairing_adaptive`` a ciphertext holds ``2 + 3 eta (rows + 1)`` group elements and
the public parameters ``5 + 3 eta (max_columns + universe slots)``: keep the
feature vector short (tens of entries) and ``max_columns`` / ``max_copies``
no larger than the policies need. Each decryption ends with a discrete log in a
base of its own (no table), so ``eta * bound_x * bound_y`` is limited to
``2**36``. The scheme is single-input: it is not for gradient aggregation
(``encrypt_gradient`` refuses it, as the other attribute-based SIFE schemes).

Identity-gated inference
------------------------

For the identity-based schemes ``sife/ib_pairing`` and ``sife/ib_pairing_rom``
(*experimental*; ET25, see :ref:`ib-pairing`) the features are encrypted for
an identity, the client's, and the key of the weights is issued for an
identity; the score is computed only for a key of the ciphertext's identity,
else ``FEKeyError``:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, compute_linear, encrypt_features

   wrapper = FESchemeWrapper("sife", "ib_pairing", {"eta": 3, "bound_x": 100, "bound_y": 100}, precision=1)
   enc = encrypt_features(np.array([3.5, 1.2, 0.8]), wrapper, identity="hospital-a")
   score = compute_linear(enc, wrapper, np.array([0.5, -1.0, 2.0]), identity="hospital-a")   # 2.15

Both calls need ``identity=`` for these two schemes, which refuse ``policy=``
and ``attributes=``; every other scheme refuses ``identity=``. The encryptor
needs only the public parameters and the identity string, nothing registered
per identity (unlike the identity directory of :mod:`pyfe4ai.ac`). The wrapper
is the key generator: it issues the key for the identity ``compute_linear`` is
given, so pass the identity verified for the requester. A ciphertext holds
``2 + 3 (eta + 1)`` elements of G1 (``sife/ib_pairing``, a discrete log in a
new base per decryption, ``eta * bound_x * bound_y`` at most ``2**36``) or
``eta + 1`` elements of GT, 576 bytes each (``sife/ib_pairing_rom``, BLS12-381
only, a cached discrete log): for feature vectors of tens of entries. Both are
single-input, so not for gradient aggregation (they have no ndarray helpers,
and ``encrypt_gradient`` fails on them).

.. _ml-multi-authority:

Multi-authority inference
-------------------------

``sife/ma_ab_pairing`` (*experimental*; DP23 Sec. 5 with the repair of Wang
(ePrint 2026/2642), :ref:`ma-ab-security`) has no master key: each attribute
has an authority of its own, which issues the keys of that attribute, so the
wrapper, one key authority, does not run it:
:func:`~pyfe4ai.ml.encrypt_features`, :func:`~pyfe4ai.ml.compute_linear` and
their batch versions raise ``NotImplementedError`` for a wrapper of it,
whatever the other arguments, and name the class below.
:class:`~pyfe4ai.ml.MultiAuthorityInference` holds public material only (the
global parameters, the authorities' public keys and the quantization), and
each party makes its own. An authority issues the key part of its attribute
for a model owner's ``gid`` and weight vector; the data owner encrypts its
features under a policy over the attributes; the model owner combines the
key parts it holds and gets ``<x, w>`` only if their attributes satisfy the
policy, else ``FEKeyError``:

.. code-block:: python

   import numpy as np
   import pyfe4ai
   from pyfe4ai.ml import MultiAuthorityInference
   from pyfe4ai.schemes.sife.ma_ab_pairing import SIFEMAABPairingAuthority

   kg, _ = pyfe4ai.create("sife/ma_ab_pairing", eta=3, bound_x=100, bound_y=100, max_columns=2)
   kg.setup()
   pp = kg.get_public_parameters()      # no secret: one configuration always gives the same

   # each authority, in its own process, with the secret of its one attribute
   hospital = SIFEMAABPairingAuthority(pp, "org:hospital")
   ethics = SIFEMAABPairingAuthority(pp, "purpose:diagnosis")
   public_keys = [hospital.public_key(), ethics.public_key()]   # published, obtained authentically

   # the data owner: public material only
   data_owner = MultiAuthorityInference(pp, authority_keys=public_keys, precision=1)
   enc = data_owner.encrypt_features(np.array([3.5, 1.2, 0.8]),
                                     policy="and(org:hospital, purpose:diagnosis)")

   # each authority answers the model owner's request (gid authenticated, weights vetted)
   w = np.array([0.5, -1.0, 2.0])
   parts = [MultiAuthorityInference(pp, precision=1).issue_key_part(authority, w, gid="model-owner-7")
            for authority in (hospital, ethics)]

   # the model owner combines the key parts it holds
   model_owner = MultiAuthorityInference(pp, precision=1)
   score = model_owner.compute_linear(enc, w, key_parts=parts)      # 2.15

The container is the usual :class:`~pyfe4ai.ml.EncryptedFeatures`, with its
wire form, and a key part is the scheme's key record, a dict of strings;
``compute_linear`` takes the key parts as a list or a tuple, or combined into
one key by the scheme's
:func:`~pyfe4ai.schemes.sife.ma_ab_pairing.collect_keys` (a dict). The
three calls need ``policy=``, ``gid=`` and ``key_parts=`` (``ValueError``
naming the method). The parties use the same global parameters and the same
quantization (``precision``, ``qmode``): ``compute_linear`` refuses features
quantized otherwise or not ``eta`` long, and key parts issued for other weights
(``FEValidationError``), and key parts of different gids or two of one
attribute (``FEKeyError``); ``encrypt_features`` refuses a policy that names
an attribute without an authority public key, or one attribute twice
(``FEValidationError``).

**Who holds what.** The global parameters hold no secret: anyone recomputes
them from the configuration. Each authority holds the secret of its one
attribute in its
:class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingAuthority`, which
refuses ``copy``, ``deepcopy`` and pickle and does not outlive its process.
A :class:`~pyfe4ai.ml.MultiAuthorityInference` holds public material only
(it pickles; of each authority public key it keeps the fields of the record
and drops any other), so no adapter object holds an authority's secret; a
process that makes several authorities, as the example does for brevity,
holds several.

**Key parts are secret.** They are the model owner's bearer credentials: a
set of key parts of one ``(gid, u)`` whose attributes satisfy a policy reads
``<x, u>`` from every ciphertext under that policy, whoever holds it. A
:class:`~pyfe4ai.ml.MultiAuthorityInference` is not bound to a gid, so any
complete set of parts works in anyone's object, and a key part is
deterministic: a replayed request gets the same part again. Send key parts
over a confidential, authenticated channel, to the authenticated requester
only; do not log them, nor store them anywhere but with the model owner (as
for the partial keys of threshold key issuance, :doc:`/security`; the
library logs none).

**What each party learns.**

* The model owner (its ``gid``) learns ``<x, u>``, ``u`` its quantized
  weights, from every ciphertext whose policy the attributes of its key parts
  satisfy. Under the scheme's proof, which is static only (below), its keys
  reveal nothing more about ``x``; but key parts for ``eta`` independent
  weight vectors give ``x``, and one for a unit vector gives a feature.
* Each authority sees the ``gid`` and the weights of every request as the
  model owner sends them: the floats of the example, more precise than the
  quantized ``u``, unless the model owner rounds them to the quantization
  first (a key part carries ``gid`` and ``u`` in the clear). It is the party
  that decides which weights it issues for: the policy says which attributes
  open a ciphertext, not which weights. It vets the quantized weights of the
  key part, ``part["y"]``, before releasing it, not the floats it was sent:
  rounding can make other weights of them (at ``precision=0``, ``[0.4, 0.45,
  0.6]`` becomes the unit vector ``[0, 0, 1]``, with ties rounded to even).
  An authority learns nothing of ``x`` from its requests, but it can issue a
  key part of its attribute to anyone, itself included: an authority whose
  attribute alone satisfies a policy, or authorities whose attributes
  together do, can read ``<x, u>`` for any ``u`` of their choice, and so
  ``x``, from its ciphertexts.
* The data owner learns nothing about the weights. It chooses the policy,
  which travels in the clear in the ciphertext.
* Whoever handles a ciphertext sees its policy and can change the score it
  decrypts to without any key: the ciphertexts are malleable and not
  authenticated (multiplying ``C0_k`` by ``gT`` adds ``u_k``).

**Trust in each authority** (:ref:`ma-ab-security`). The proof covers any
set of corrupted authorities whose attributes alone do not satisfy the
policy. Each authority must issue key parts for a ``gid`` only to its
authenticated owner, and only to a requester entitled to its attribute: a
key part for someone else's gid makes its holder part of a collusion, since
the key parts of one gid combine. The library can check neither. The data
owner must obtain authentic authority public keys: a substituted key makes
its authority corrupted.

**Status and limits.** *Experimental*. DP23 as published is broken (Wang,
ePrint 2026/2642; the authors' erratum confirms it). The library implements only Wang's repair, whose proof is in
that preprint, re-derived for this library and not peer reviewed. The
security is static only: the corrupted authorities, the policy, the challenge
and every key request are fixed before any honest public key, key or
ciphertext is seen. A deployment as above, where the data owner chooses a
policy after the authorities' public keys are published and the model owner
requests key parts after ciphertexts exist, is outside the proof. Random
oracles (three hash functions into G2), asymmetric DBDH, BLS12-381 only; each
authority controls one attribute, which occurs at most once in a policy. A
ciphertext holds ``eta (1 + rows max_columns)`` elements of GT (576 bytes
each) and ``rows max_columns`` of G1 (the example's, three features under two
authorities, is about 12 KB as JSON): for feature vectors of tens of entries,
not for federated learning.

.. _vertical-inference:

Vertical inference
------------------

In vertical (feature-partitioned) federated inference several parties hold
disjoint slices of the features of the same samples: a bank holds the
income features of an applicant, a clinic the clinical ones. The parties are
the clients of an MCFE scheme (its ``lst_nid``), and every sample has a
label, the same at every party.
:func:`~pyfe4ai.ml.encrypt_features_vertical` encrypts one party's slice of
each sample under the sample's label, one ciphertext per row, and
:func:`~pyfe4ai.ml.compute_linear_vertical` takes the slices of every party
and a weight vector split into one slice ``w_i`` per party, and gives the
score ``sum_i <x_i, w_i>`` of each sample:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import (EncryptedFeatureSlice, FESchemeWrapper, compute_linear_vertical,
                           encrypt_features_vertical)

   parties = ["bank", "clinic"]
   wrapper = FESchemeWrapper("mcfe", "ring_lwe",
                             {"n": 2, "lst_nid": parties, "eta": 3, "bound_x": 1000, "bound_y": 100,
                              "security_profile": "standard"}, precision=1)
   samples = ["applicant-17", "applicant-42"]                  # one label per sample, the same at every party
   bank = np.array([[3.5, 1.2, 0.8], [-1.0, 2.0, 0.5]])       # three features of each sample
   clinic = np.array([[0.3, -2.1], [1.5, 0.0]])                # two features of the same samples

   # what each party sends: its encrypted slices as dicts (JSON-serialisable)
   sent = {"bank": [s.to_dict() for s in encrypt_features_vertical(bank, wrapper, nid="bank", labels=samples)],
           "clinic": [s.to_dict() for s in encrypt_features_vertical(clinic, wrapper, nid="clinic", labels=samples)]}
   received = {nid: [EncryptedFeatureSlice.from_dict(d) for d in rows] for nid, rows in sent.items()}
   weights = {"bank": np.array([0.5, -1.0, 2.0]), "clinic": np.array([1.0, 0.5])}
   scores = compute_linear_vertical(received, wrapper, weights)        # [1.4, 0.0]

``eta`` is the number of slots of a party: the length of its longest slice.
A shorter slice is padded with zeros, and its weights too, so the clinic's
two features above take three slots. ``mcfe/ddh`` and
``mcfe/ddh_ristretto255`` also take one ``eta`` per party (``"eta": {"bank":
3, "clinic": 2}``), and ``mcfe/ab_uipfe_pairing`` has none (a slice of any
length up to ``max_dim``). The bounds of the scheme apply to the quantized
entries, the features and the weights times ``10 ** precision``
(``2 ** precision`` with ``qmode="binary"``). The DDH schemes (``mcfe/ddh``,
``mcfe/ddh_ristretto255``) bound only the score, by the discrete logarithm
of each decryption, whose default bound ``10 ** (precision + 2)`` is meant
for one product of small numbers and is usually too small for a score: raise
it to the largest ``|score|`` times ``scale ** 2`` (``scale`` the factor
above), e.g. ``FESchemeWrapper(..., crypto_options={"dlog_bound": 10 ** 6})``;
a score beyond it raises ``FESchemeError``. The
:class:`~pyfe4ai.ml.EncryptedFeatureSlice` of a row carries the party
(``nid``), the label and the length of the slice (``dim``); its wire form
writes the bytes of a binary ciphertext (``mcfe/ring_lwe`` with
``ct_format="binary"``) as base64.

**Rows and labels.** The parties agree on the samples and their labels
beforehand (record linkage, for instance a private set intersection, is
outside the library). Every party gives its slices in one order, row ``r``
of every party under one label, and
:func:`~pyfe4ai.ml.compute_linear_vertical` refuses (``ValueError``) rows
whose labels differ between parties, a label on two rows, a party missing or
not enrolled, a slice filed under another party than its ``nid``, a party's
slices of two lengths or quantized otherwise than the wrapper, and a weight
slice of another length than its party's slices. The labels travel in the
clear with the ciphertexts: use labels that say nothing of the sample (not a
name or an identity number). The ``nid`` and the label of a slice are claims
of its party, not authenticated, as for gradients (`Policy-gated
aggregation`_): sign or MAC them with the ciphertext where it matters.

**One ciphertext per party and label.** Two ciphertexts of one party under one
label reveal the difference of the two slices: in most schemes here slot by
slot and without any key (in ``mcfe/ddh`` the ratio of the two is
``g^(x - x')``), and in every scheme to a key holder, weighted (the two
scores differ by ``<x - x', w_i>``). The security arguments of the schemes
assume one ciphertext per party and label. The wrapper refuses a label it has
used for the party, in :func:`~pyfe4ai.ml.encrypt_features_vertical` or in
:func:`~pyfe4ai.ml.encrypt_gradient`, and a batch that repeats a label. It
checks every row of a batch (its length, its quantized entries against the
scheme's bound, its label) before it reserves the labels or encrypts a row,
so a batch it refuses reserves nothing. A batch interrupted while it is
encrypted (an exception from the scheme, ``KeyboardInterrupt``) frees the
wrapper's reservations; a ``mcfe/ab_uipfe_pairing`` client object, which
refuses a label it has used, keeps those of the rows it encrypted. A copy of
the wrapper (a pickle, a process of its own) does not know the labels used
after the copy, and another wrapper or the scheme class knows none: a party
in a process of its own (the deployment, where it encrypts with its own
crypto object, built from ``wrapper.pp`` and its key as
:class:`~pyfe4ai.ml.FESchemeWrapper` describes) keeps its own record of the
labels it has encrypted under, and never reuses one. Such a party makes the
container itself, ``EncryptedFeatureSlice(ciphertext=..., nid=..., label=...,
dim=..., precision=..., mode=...)``, with the slice padded to ``eta`` before
it is encrypted; for ``mcfe/ring_lwe`` it encrypts the slice of one sample as
one column, ``encrypt([[v] for v in padded_slice], label)`` (``k = 1``),
never several samples in one ciphertext (:func:`~pyfe4ai.ml.compute_linear_vertical`
refuses ``k > 1``).

**What leaks, to whom.**

* The decryptor, the holder of the functional key (with the wrapper, its
  caller), learns the score of every sample the key opens, and by the MCFE
  guarantee nothing else about the slices. The keys of every scheme here but
  ``mcfe/ring_lwe`` are not bound to a label: one key gives the score of
  every sample encrypted under any label, earlier or later, by the parties of
  the setup. The keys of ``mcfe/ring_lwe`` are bound to a label, and
  :func:`~pyfe4ai.ml.compute_linear_vertical` derives one per row.
* Every weight vector is one linear function of the features of each sample:
  keys for as many linearly independent weight vectors as there are features
  in all give every sample's features, and fewer give their projections; a
  weight vector with one non-zero entry gives that feature of every sample.
  The per-party terms ``<x_i, w_i>`` are not protected from a decryptor that
  holds keys for two weight vectors that differ in one party's slice:
  ``(w_A, w_B)`` and ``(w_A, 2 w_B)`` give ``<x_B, w_B>`` by the difference
  of their scores, and so ``<x_A, w_A>``. The adapter refuses a party whose
  weights are all zero in one call (the score would be that of the other
  parties alone), a guard against accidents, not against a key holder; a
  label may be scored with several weight vectors (several models), each one
  more such function. The key authority must vet the set of weight vectors it
  issues keys for, not each one alone.
* The key authority sees the weights it issues keys for. With the wrapper it
  also holds the master key, which decrypts every slice (one trust domain:
  for experiments). ``mcfe/fh_multi_ipe_pairing`` hides the weights in its
  keys, but the adapter derives the key from the weights it is given.
* A party sees nothing of the other parties' slices through the adapter: it
  encrypts with its own key, sends its ciphertexts to the decryptor and gets
  no ciphertext and no score back. A party that colludes with the decryptor
  learns from its own slice and the score the sum of the other parties'
  terms ``<x_j, w_j>``, with two parties the other party's term exactly;
  that is what the score is, which no scheme hides.
* The scores reach the decryptor only, and the parties only if the decryptor
  sends them. Whoever carries the ciphertexts sees the labels, the parties
  and the lengths of the slices; a ``mcfe/ab_uipfe_pairing`` slice also
  carries its party's attributes in the clear, with their
  ``attributes_digest`` (:doc:`/security`, "The policy and the attribute set
  are public").

**Schemes.** ``mcfe/ddh``, ``mcfe/ddh_ristretto255``, ``mcfe/lwe``,
``mcfe/fullysec_lwe``, ``mcfe/paillier``, ``mcfe/damgard``,
``mcfe/ring_lwe``, ``mcfe/fh_multi_ipe_pairing`` and
``mcfe/ab_uipfe_pairing``, each tested against the plaintext. For
``mcfe/ring_lwe``, whose ciphertexts could hold up to ``ring_n`` vectors, the
adapter puts one slice in each (``k = 1``), since every sample has a label of
its own. ``mcfe/ab_uipfe_pairing`` (*experimental*,
:doc:`/security`) gates the score:
``encrypt_features_vertical(..., attributes=)`` gives each party's
attributes and ``compute_linear_vertical(..., policy=)`` the policy of the
key, which every party's attributes must satisfy (else ``FEKeyError``); a
slice costs 41 elements of G1 per feature and 15 per attribute, and a row
one product of pairings, so it is for slices of tens of features. The
functions refuse (``NotImplementedError``, with the reason):

* ``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client``: known to be
  insecure (:doc:`/security`); they also encrypt one value per client
  (``eta = 1``);
* the threshold and decentralized MCFE whose parties the wrapper runs in one
  process (capability ``ml_servers``, `Multi-party MCFE in one process`_):
  it runs them for :func:`~pyfe4ai.ml.aggregate_gradients` and
  :func:`~pyfe4ai.ml.prepare_aggregation` only. The keys of
  ``mcfe/ring_lwe_threshold`` and ``mcfe/ring_lwe_decentralized`` are bound
  to a label, so vertical inference would need a label key share of every
  server, or every client's key share, for every sample. Use
  ``mcfe/ring_lwe`` or the scheme classes;
* the other threshold and decentralized MCFE
  (``mcfe/uipfe_pairing_decentralized``), whose keys come from a protocol
  between parties, as for aggregation;
* MIFE: no labels, so one key combines one party's slice of one sample with
  another party's slice of another; quadratic FE: a bilinear score, not a
  sum of the parties' inner products;
* SIFE: one party's features (:func:`~pyfe4ai.ml.encrypt_features`,
  :func:`~pyfe4ai.ml.compute_linear`).

.. _quadratic-inference:

Quadratic inference
-------------------

With the single-input quadratic schemes ``quadratic/quad`` (Gay20) and
``quadratic/sgp`` (DSGPP18) a functional key for a matrix ``F`` decrypts
``x^T F x`` of an encrypted feature vector ``x``:
:func:`~pyfe4ai.ml.encrypt_features` (or
:func:`~pyfe4ai.ml.encrypt_features_batch`) encrypts ``x`` as both inputs of
the schemes' ``x^T F y``, and :func:`~pyfe4ai.ml.compute_quadratic` derives the
key of ``F`` (``F_ij`` multiplies ``x_i x_j``) and decrypts;
:func:`~pyfe4ai.ml.compute_quadratic_batch` does so for a list of containers
with one key. Two uses: a second-order term ``x^T W x`` of a model, and the
squared distance to a class centroid ``c``. With the augmented vector
``(x, 1)``, ``||x - c||^2 = (x, 1)^T F_c (x, 1)`` for
``F_c = [[I, -c], [-c^T, c^T c]]``, so nearest-centroid classification takes
one key per class:

.. code-block:: python

   import numpy as np
   from pyfe4ai.ml import FESchemeWrapper, compute_quadratic_batch, encrypt_features_batch

   def centroid_matrix(c):                        # (x, 1)^T F_c (x, 1) = ||x - c||^2
       d = len(c)
       f = np.zeros((d + 1, d + 1))
       f[:d, :d] = np.eye(d)
       f[:d, d] = f[d, :d] = -c
       f[d, d] = c @ c
       return f

   centroids = np.array([[1.0, 1.0], [-1.5, 0.5], [0.0, -2.0]])   # the model: one centroid per class
   wrapper = FESchemeWrapper("quadratic", "quad", {"n": 3, "bound": 100}, precision=1)
   rows = np.array([[0.8, 1.3], [-1.2, 0.1], [0.4, -1.5]])
   batch = encrypt_features_batch(np.hstack([rows, np.ones((3, 1))]), wrapper)    # (x, 1), one ciphertext per row
   distances = np.column_stack([compute_quadratic_batch(batch, wrapper, centroid_matrix(c)) for c in centroids])
   labels = distances.argmin(axis=1)                                               # [0, 1, 2]

Here the key holder learns every ``x`` exactly: with ``K = 3`` centroids in
``d = 2`` dimensions the differences of the distances are ``d`` independent
linear equations in ``x``. Nearest-centroid classification by distances hides
``x`` only when ``K - 1 < d``, and even then each key reveals
``||x - c_k||^2``, more than the ``K - 1`` linear values ``(c_k - c_1)^T x``
that decide the class (`What leaks, to whom`_ below).

``quadratic/sgp`` takes the same configuration and calls. The linear and
quadratic functions do not mix: :func:`~pyfe4ai.ml.compute_linear` and
:func:`~pyfe4ai.ml.compute_linear_batch` refuse a quadratic scheme, and
:func:`~pyfe4ai.ml.compute_quadratic` and
:func:`~pyfe4ai.ml.compute_quadratic_batch` every other scheme
(``NotImplementedError``, naming the function to use). A bilinear form
``x^T F y`` of two vectors of one data owner is the quadratic form of their
concatenation ``(x, y)`` with ``F`` in the upper right block.
``quadratic/miqfe`` (several users, no labels) is not served (below).

**Quantization.** ``x`` and ``F`` are fixed point with the wrapper's scale
``s`` (``10 ** precision``, or ``2 ** precision`` with ``qmode="binary"``); the
decrypted integer carries ``s`` twice from ``x`` and once from ``F``, and the
functions divide it by ``s^3``. The augmented ``1`` is quantized like any
feature.

**Limits.** As the schemes state them: every quantized entry of ``x`` and of
``F`` is at most the scheme's ``bound`` ``B`` in absolute value. ``x`` and
``F`` share the one scale and the one bound, so ``B`` is set by the largest
quantized entry of either, ``s max(|x_i|, |F_ij|)``; for ``F_c`` that is
usually ``c^T c``. The length of ``x`` is the scheme's ``n``, and the
decryption ends with a discrete logarithm bounded by ``n^2 B^3`` (``n m B^3``
for ``quadratic/quad``, whose ``m`` must equal ``n``: the adapter encrypts
``x`` as both inputs), at most ``2^48``. That allows ``B`` up to about 31,500
for ``n = 3``, 14,100 for ``n = 10`` and 3,000 for ``n = 100``. Inputs and
parameters beyond these are refused with
:class:`~pyfe4ai.core.exceptions.FEValidationError` before any group
operation, as are entries that are not finite or not real numbers within
the range of a float (complex numbers, strings that are no number, other
objects; the message names no value), an ``F`` that is not ``n x n`` and a
container of another length or quantization than the wrapper's.

The discrete logarithm costs more as ``n^2 B^3`` grows. The first decryption
of a setup builds a table (at most 69 MB, about 7 s), and the following are
fast while the table stays cached. Above about ``n^2 B^3 = 2^30.6`` every
table rounds up to ``2^21`` buckets (69 MB) and the native cache (128 MB)
holds only one of them, so two setups above that used in turn rebuild it at
every switch, 3 to 7 s each time. Above about ``2^33`` the table stops
growing and a decryption searches up to about ``2 n^2 B^3 / 1.8e6`` steps in
GT: up to about 0.3 s at ``2^36`` and 4 s at ``2^40`` (Apple M2 Max, native
backend), by extrapolation 20 minutes at ``2^48``. :func:`~pyfe4ai.ml.compute_quadratic`
and :func:`~pyfe4ai.ml.compute_quadratic_batch` therefore warn
(:class:`~pyfe4ai.core.exceptions.FEWarning`, before the key is derived) when
``n^2 B^3`` exceeds ``2^36`` (``pyfe4ai.ml.inference.QUADRATIC_WARN_BOUND``,
a threshold outside the compatibility promise), and go on.

A ciphertext holds ``2n + 1`` elements of G1 and ``2n`` of G2
(``quadratic/sgp``) or ``6n + 4`` of G1 and ``n`` of G2 (``quadratic/quad``),
48 and 96 bytes each compressed; the JSON wire form is about 1.5 times that
(at ``n = 3``: 912 bytes compressed and about 1.4 KB as JSON for
``quadratic/sgp``, 1,344 bytes and about 2.0 KB for ``quadratic/quad``). A key
holds ``F`` and one element of G2 (``quadratic/sgp``) or ``5n + 4``
(``quadratic/quad``).

.. _What leaks, to whom:

**What leaks, to whom.**

* A key reveals ``x^T F x`` to its holder, from every ciphertext of the setup
  (a ciphertext is bound to no key, label or time). The value depends on the
  symmetric part ``(F + F^T) / 2`` only.
* Keys for ``d (d + 1) / 2`` linearly independent symmetric matrices (``d``
  the length of ``x``) reveal ``x x^T``, that is ``x`` up to its sign. With
  the augmented ``(x, 1)`` a key can also ask for a linear function of ``x``
  (an ``F`` whose only non-zero entries are in its last row), so ``d`` keys
  reveal ``x``; so do the distances to ``d + 1`` centroids in general
  position, whose differences are linear in ``x``.
* Nearest-centroid classification with one key per class gives the decryptor
  every distance, not only the nearest class. The class follows from the
  ``K - 1`` values ``(c_k - c_1)^T x`` alone (``K`` classes), which linear
  inference (:func:`~pyfe4ai.ml.compute_linear` with the weights
  ``c_k - c_1``) gives without the distance to ``c_1``: use it when the
  distances are not needed.
* The key authority sees every ``F`` it issues a key for, and the decryptor
  knows ``F``: the key carries it in the clear (no function hiding), so the
  centroids of the example are public to the key holder. The data owner
  needs the public parameters only and learns nothing of ``F``.
* The wrapper is the key authority, the encryptor and the decryptor at once
  (the single trust domain of :class:`~pyfe4ai.ml.FESchemeWrapper`): it issues
  a key for any ``F`` that :func:`~pyfe4ai.ml.compute_quadratic` is given, so
  choosing the matrices is its holder's responsibility.

``quadratic/quad`` is proved from pairing assumptions (Gay20: bilateral DLIN,
DDH in G1 and SXDH; the CPA variant), ``quadratic/sgp`` in the generic bilinear
group model (DSGPP18); see :doc:`/threat_model`.

Schemes the adapter does not serve, and why
-------------------------------------------

* **Multi-input FE** (every ``mife/*`` scheme, ``mife/cp_ab_pairing`` among
  them, and ``quadratic/miqfe``): no labels, so one functional key combines a
  client's ciphertexts of different rounds or elements and reads their
  differences; ``encrypt_gradient`` refuses them. ``mife/cp_ab_pairing``
  (ACGU20 Sec. 6, a policy per slot) has the same property, and its
  encryption is private-key per slot with every pad held by the key
  authority. Use an MCFE scheme for federated aggregation.
* **Single-input FE** for aggregation: a key of a single-input scheme opens
  one client's inner product; the adapter uses them for inference.
* ``sife/part_fh_ipe_pairing``: public encryption covers only the vectors in
  the span of a public matrix (one dimension by default); other vectors need
  the key generator's secret-key encryption. It is a building block for
  degree-2 FE, not a scheme for features.
* ``mcfe/uipfe_pairing_decentralized`` (DMPT25 Sec. 7.1), the one
  decentralized MCFE without the capability ``ml_servers``: it has no array
  helpers (a record is one vector of one party for a user set and a label,
  of 20 elements of ``G1`` per entry), its model is dynamic (a user set per
  key and per ciphertext, which the adapter's fixed clients do not
  express), and the project's check does not cover keys issued before
  the ciphertexts, while
  :func:`~pyfe4ai.ml.prepare_aggregation` issues a key first and a key is
  not bound to a label. The adapter refuses it (``NotImplementedError``,
  naming the methods of the scheme class); its class serves the aggregation
  of short vectors, one per party and label, each party holding its own
  object. The other decentralized and threshold MCFE run in one process
  (`Multi-party MCFE in one process`_); the threshold MIFE have no labels
  (above).
* ``mcfe/kp_ab_pairing_per_client`` (*known-insecure*): the clients of one
  label may encrypt for different attribute sets, which the adapter does not
  aggregate; :func:`~pyfe4ai.ml.encrypt_gradient` refuses it.
* **The lattice schemes** ``sife/ib_lwe``, ``sife/ib_unbounded_lwe`` and
  ``sife/kp_ab_lwe``: toy parameters only, and sizes far beyond use at 128
  bits; the adapter refuses them with the reason
  (``pyfe4ai.ml.wrapper.NOT_FOR_ML``).
* **Circuit FE** (every ``bcfe/*`` scheme): a key computes a circuit
  ``C(w, x)`` of one data owner's ``x`` and nothing is aggregated across
  clients, so none of them serves federated learning; the wrapper refuses
  them all (``NotImplementedError``). ``bcfe/gc_ristretto255`` and
  ``bcfe/gc_mlkem`` have the inference path below (`Circuit FE inference`_).
  The bounded-collusion schemes ``bcfe/gvw12_ristretto255`` and
  ``bcfe/gvw12_ristretto255_adaptive`` (GVW12) have none: use their classes
  directly.

Every registered scheme in machine learning
-------------------------------------------

What each scheme of the registry is for in machine learning, and whether
:mod:`pyfe4ai.ml` runs it. *aggregation (adapter)*: federated aggregation
through :func:`~pyfe4ai.ml.encrypt_gradient` and :func:`~pyfe4ai.ml.aggregate_gradients`;
the MCFE schemes of these rows also serve `Vertical inference`_, except
those whose notes say *no vertical inference*; *aggregation (scheme
classes)*: federated aggregation through the scheme classes, which the
adapter does not run; *inference (adapter)*: linear
inference through :func:`~pyfe4ai.ml.encrypt_features` and :func:`~pyfe4ai.ml.compute_linear`
(for ``sife/ma_ab_pairing``, the methods of those names of
:class:`~pyfe4ai.ml.MultiAuthorityInference`), or quadratic inference through
:func:`~pyfe4ai.ml.encrypt_features` and :func:`~pyfe4ai.ml.compute_quadratic`
(`Quadratic inference`_);
*inference (circuit adapter)*: `Circuit FE inference`_; *inference (scheme
classes)*: inference through the scheme class only, for the reason given
above; *none*: not for federated learning or inference, for the reason given
above. The assumptions of each scheme are in :doc:`/choosing`, its review
status in :doc:`/security`. ``python benchmarks/run.py fl-coverage`` in a
source checkout checks the
aggregation path scheme by scheme.

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Scheme
     - Use
     - Notes
   * - ``sife/ddh``
     - inference (adapter)
     - results within the discrete-log bound
   * - ``sife/ddh_ristretto255``
     - inference (adapter)
     - unreviewed
   * - ``sife/lwe``
     - inference (adapter)
     -
   * - ``sife/paillier``
     - inference (adapter)
     - large values
   * - ``sife/damgard``
     - inference (adapter)
     -
   * - ``sife/ring_lwe``
     - inference (adapter)
     - one feature vector per ciphertext through the adapter (`Batch inference`_)
   * - ``sife/fullysec_ring_lwe``
     - inference (adapter)
     - adaptive security
   * - ``sife/fullysec_lwe``
     - inference (adapter)
     - the ``standard`` profile refuses it
   * - ``sife/ib_lwe``
     - none
     - refused by the adapter (``NOT_FOR_ML``): toy parameters only; identity-based access through :mod:`pyfe4ai.ac`
   * - ``sife/ib_unbounded_lwe``
     - none
     - refused by the adapter (``NOT_FOR_ML``): toy parameters only, no security proof
   * - ``sife/kp_ab_lwe``
     - none
     - refused by the adapter (``NOT_FOR_ML``): toy parameters only; attribute-based access through ``sife/kp_ab_pairing``
   * - ``sife/ddh_dynamic``
     - inference (adapter)
     - vectors of varying length
   * - ``sife/fh_ipe_pairing``
     - inference (adapter)
     - its encryption key is equivalent to the master key; :func:`~pyfe4ai.ml.compute_linear` derives the key from the weights it is given, so the function hiding keeps nothing from its caller
   * - ``sife/part_fh_ipe_pairing``
     - none
     - public encryption only in a public subspace (above)
   * - ``sife/cp_ab_pairing``
     - inference (adapter)
     - ``policy=`` to encrypt, ``attributes=`` for the key; selective security
   * - ``sife/kp_ab_pairing``
     - inference (adapter)
     - ``attributes=`` to encrypt, ``policy=`` for the key; no proof of its own (:doc:`/security`)
   * - ``sife/cp_ab_pairing_adaptive``
     - inference (adapter)
     - ``policy=`` to encrypt, ``attributes=`` for the key; small ``eta``; a
       defect of the published construction is known, not in the library's
       version (:doc:`/security`)
   * - ``sife/kp_ab_pairing_adaptive``
     - inference (adapter)
     - ``attributes=`` to encrypt, ``policy=`` for the key
   * - ``sife/ma_ab_pairing``
     - inference (adapter)
     - no master key: :class:`~pyfe4ai.ml.MultiAuthorityInference`, key parts from each attribute's authority (`Multi-authority inference`_); static security only
   * - ``sife/ib_pairing``
     - inference (adapter)
     - ``identity=`` to encrypt and for the key, which must be of the same identity; small ``eta``
   * - ``sife/ib_pairing_rom``
     - inference (adapter)
     - ``identity=`` to encrypt and for the key, which must be of the same identity; BLS12-381 only
   * - ``mife/ddh``
     - none
     - no labels (above)
   * - ``mife/ddh_ristretto255``
     - none
     - no labels (above)
   * - ``mife/lwe``
     - none
     - no labels (above)
   * - ``mife/paillier``
     - none
     - no labels (above)
   * - ``mife/damgard``
     - none
     - no labels (above)
   * - ``mife/ring_lwe``
     - none
     - no labels (above)
   * - ``mife/fullysec_lwe``
     - none
     - no labels (above)
   * - ``mife/fh_ipe_pairing``
     - none
     - no labels (above)
   * - ``mife/fh_multi_ipe_pairing``
     - none
     - no labels (above)
   * - ``mife/ab_uipfe_pairing``
     - none
     - no labels (above)
   * - ``mife/ddh_threshold``
     - none
     - no labels (above)
   * - ``mife/lwe_threshold``
     - none
     - no labels (above)
   * - ``mife/cp_ab_pairing``
     - none
     - no labels (above); private-key encryption per slot
   * - ``mcfe/ddh``
     - aggregation (adapter)
     - short vectors
   * - ``mcfe/ddh_ristretto255``
     - aggregation (adapter)
     - short vectors; unreviewed
   * - ``mcfe/lwe``
     - aggregation (adapter)
     -
   * - ``mcfe/paillier``
     - aggregation (adapter)
     -
   * - ``mcfe/damgard``
     - aggregation (adapter)
     -
   * - ``mcfe/ring_lwe``
     - aggregation (adapter)
     - the choice for model gradients: packed tensors (:doc:`/choosing`)
   * - ``mcfe/fullysec_lwe``
     - aggregation (adapter)
     - adaptive security (one-IND, random-oracle model)
   * - ``mcfe/fh_multi_ipe_pairing``
     - aggregation (adapter)
     - the adapter derives the key from the weights it is given, so the
       function hiding keeps nothing from its caller
   * - ``mcfe/fh_multi_ipe_pairing_threshold``
     - aggregation (adapter)
     - the adapter runs its servers in one process (`Multi-party MCFE in one process`_) and
       derives the key from the weights it is given, so the function hiding keeps nothing from its caller; no vertical inference
   * - ``mcfe/fh_multi_ipe_pairing_decentralized``
     - aggregation (adapter)
     - the adapter derives the keys as the clients in one process, a fresh function tag per key
       (`Multi-party MCFE in one process`_); the function hiding keeps nothing from its caller; no vertical inference
   * - ``mcfe/ddh_threshold``
     - aggregation (adapter)
     - the adapter runs its servers in one process (`Multi-party MCFE in one process`_); no vertical inference
   * - ``mcfe/ddh_decentralized``
     - aggregation (adapter)
     - the adapter derives the keys as the clients in one process (`Multi-party MCFE in one process`_); no vertical inference
   * - ``mcfe/lwe_threshold``
     - aggregation (adapter)
     - the adapter runs its servers in one process (`Multi-party MCFE in one process`_); no vertical inference
   * - ``mcfe/lwe_decentralized``
     - aggregation (adapter)
     - the adapter derives the keys as the clients in one process (`Multi-party MCFE in one process`_); no vertical inference
   * - ``mcfe/ring_lwe_threshold``
     - aggregation (adapter)
     - the adapter runs its servers in one process, also as separate steps (`Threshold MCFE`_); no vertical
       inference (`Vertical inference`_)
   * - ``mcfe/ring_lwe_decentralized``
     - aggregation (adapter)
     - the adapter derives the keys as the clients in one process, for the label and chunks of the
       round (`Multi-party MCFE in one process`_); no vertical inference
   * - ``mcfe/paillier_decentralized``
     - aggregation (adapter)
     - the adapter derives the keys as the clients in one process (`Multi-party MCFE in one process`_);
       the ``standard`` profile refuses it; no vertical inference
   * - ``mcfe/kp_ab_pairing``
     - aggregation (adapter)
     - *known-insecure*, for experiments only (`Policy-gated aggregation`_); no vertical inference
   * - ``mcfe/kp_ab_pairing_per_client``
     - aggregation (scheme classes)
     - *known-insecure*, for experiments only; refused by the adapter (above)
   * - ``mcfe/ab_uipfe_pairing``
     - aggregation (adapter)
     - ``attributes=`` per client, ``policy=``; experimental (:doc:`/security`)
   * - ``mcfe/uipfe_pairing_decentralized``
     - aggregation (scheme classes)
     - keys from the parties, no array helpers, dynamic user sets, keys first not covered (above);
       experimental (:doc:`/security`)
   * - ``quadratic/quad``
     - inference (adapter)
     - ``x^T F x`` (`Quadratic inference`_); proof from bilateral DLIN, DDH and SXDH
   * - ``quadratic/sgp``
     - inference (adapter)
     - ``x^T F x`` (`Quadratic inference`_); proof in the generic bilinear group model
   * - ``quadratic/miqfe``
     - none
     - multi-input, no labels (above)
   * - ``bcfe/gc_ristretto255``
     - inference (circuit adapter)
     - `Circuit FE inference`_
   * - ``bcfe/gc_mlkem``
     - inference (circuit adapter)
     - `Circuit FE inference`_
   * - ``bcfe/gvw12_ristretto255``
     - inference (scheme classes)
     - refused by the adapter, no circuit path (above)
   * - ``bcfe/gvw12_ristretto255_adaptive``
     - inference (scheme classes)
     - refused by the adapter, no circuit path (above); circuits of data degree at most 16

Circuit FE inference
--------------------

With ``bcfe/gc_ristretto255`` (*experimental*, :doc:`bcfe`) the functional
key is the model: a key holder decrypts ``C(w, x)`` for a public circuit
``C`` and the weights ``w`` of its key. :class:`~pyfe4ai.ml.CircuitModel`
builds the circuit of a small model and quantizes its float weights and
features; the authority, the model owner and the data owner are separate
parties (not the single trust domain of :class:`~pyfe4ai.ml.FESchemeWrapper`):

.. code-block:: python

   import numpy as np
   import pyfe4ai
   from pyfe4ai.ml import CircuitModel, encrypt_model_input, issue_model_key, predict

   rng = np.random.default_rng(0)                                   # example weights and features
   W1, b1 = rng.normal(size=(8, 4)), rng.normal(size=8)
   W2, b2 = rng.normal(size=(3, 8)), rng.normal(size=3)
   x = rng.normal(size=4)

   model = CircuitModel.mlp(n_features=4, hidden=8, n_classes=3)   # public: architecture and scales
   params = {"w1": W1, "b1": b1, "w2": W2, "b2": b2}               # the model owner's float weights

   kg, _ = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model.circuit, max_keys=2)   # the authority
   kg.setup()
   key = issue_model_key(kg, model, params, requester="svc-model-owner")             # the model owner's key
   pp, authority_vk = kg.get_public_parameters(), kg.verification_key   # vk once, over a trusted channel

   enc = encrypt_model_input(x, model, pp, authority_vk=authority_vk,
                             security_profile="standard")                  # the data owner
   label = predict(enc, model, key, pp)                                    # the model owner: the class only
   assert label == model.predict_plain(params, x)                          # the same fixed-point model

Read the limits in :mod:`pyfe4ai.ml.circuit_inference` before use, in
particular: the predictions are **not authenticated** (a dishonest data owner
can make ``predict`` return any class), the circuit fixes the architecture
but not the weights (crafted weights, or several slots of one requester, read
features out: only the authority sees and can vet the weights), and the
authority can always obtain the predictions. A data owner that encrypts
repeatedly keeps one :class:`~pyfe4ai.ml.ModelInputEncryptor`, which refuses a
rolled-back or forked slot list across its encryptions.

``examples/bcfe_ml_inference.py`` in the repository runs it. The architectures
are
:meth:`~pyfe4ai.ml.CircuitModel.logistic_regression` (a decision),
:meth:`~pyfe4ai.ml.CircuitModel.linear_classifier` (an argmax over ``k``
classes) and :meth:`~pyfe4ai.ml.CircuitModel.mlp` (one hidden ReLU layer,
then a decision or an argmax); :meth:`~pyfe4ai.ml.CircuitModel.sizes` gives a
model's bytes per slot. With ``key_mode="h2"`` the model owner makes its own
key pairs (:func:`~pyfe4ai.ml.request_model_key`, the authority's
``authorize``, the holder's ``finish``), and the authority alone cannot
decrypt its slot.

One slot of some models (Apple M4 Max, native backend, one thread, median of
seven; ``encrypt_model_input`` and ``predict`` include reading the public
parameters; ``data_wires = "hardwired"``; sizes in raw bytes, the JSON
records a third more):

.. list-table::
   :header-rows: 1
   :widths: 40 20 14 14

   * - Model (8-bit weights and features unless noted)
     - Ciphertext component
     - Encrypt (ms)
     - Predict (ms)
   * - logistic regression, 100 features, 16-bit
     - 1,083,617
     - 139
     - 90
   * - logistic regression, 100 features
     - 288,993
     - 53
     - 31
   * - linear classifier, 100 features, 10 classes
     - 2,902,033
     - 523
     - 296
   * - network 4-8-3 (the example)
     - 224,945
     - 39
     - 21
   * - network 64-16-10
     - 3,740,113
     - 637
     - 362
   * - network 784-128-10
     - 295,200,465
     - (not run)
     - (not run)

A network of MNIST size is out of reach (and with 16-bit words its circuit
exceeds the 2^26-wire bound of the circuit encoding).

.. automodule:: pyfe4ai.ml.circuit_inference
   :no-members:

API
---

.. automodule:: pyfe4ai.ml
   :members:
   :undoc-members:

Quantization
------------

.. automodule:: pyfe4ai.ml.quantization
   :members:
   :undoc-members:
