Primitives
==========

.. automodule:: pyfe4ai.primitives
   :no-members:

Lattices
--------

.. automodule:: pyfe4ai.primitives.lattice
   :no-members:

LWE Parameters
^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.lattice.lwe_utils
   :members:
   :undoc-members:

Seeded LWE Matrices
^^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.lattice.lwe_matrix
   :members:
   :undoc-members:

Ring-LWE
^^^^^^^^

.. automodule:: pyfe4ai.primitives.lattice.ring_lwe_utils
   :members:
   :undoc-members:

Matrices and Digits mod q
^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.lattice.matrix_utils
   :members:
   :undoc-members:

Lattice Trapdoors (MP12)
------------------------

.. automodule:: pyfe4ai.primitives.lattice.trapdoor
   :members:
   :undoc-members:

.. automodule:: pyfe4ai.primitives.lattice.ib_lwe_params
   :members:
   :undoc-members:

.. automodule:: pyfe4ai.primitives.lattice.ib_unbounded_lwe_params
   :members:
   :undoc-members:

BGG+14 Homomorphic Evaluation
-----------------------------

.. automodule:: pyfe4ai.primitives.lattice.bgg_eval
   :members:

.. automodule:: pyfe4ai.primitives.lattice.kp_ab_lwe_params
   :members:
   :undoc-members:

Gaussian Sampling
-----------------

.. automodule:: pyfe4ai.primitives.sampling
   :members:
   :undoc-members:

.. automodule:: pyfe4ai.primitives.sampling_center
   :members:
   :undoc-members:

Hashing
-------

.. automodule:: pyfe4ai.primitives.hashing
   :members:
   :undoc-members:

Groups
------

.. automodule:: pyfe4ai.primitives.groups
   :no-members:

Integer Groups
^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.groups.integer_groups
   :members:
   :undoc-members:

Modular Arithmetic
^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.groups.modular_utils
   :members:
   :undoc-members:

Discrete-Log Solver
^^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.groups.dlog_solver
   :members:
   :undoc-members:

Elliptic-Curve Group (ristretto255)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.groups.ec_group
   :members:

.. automodule:: pyfe4ai.primitives.groups.ristretto255
   :members:

Pairings
--------

.. automodule:: pyfe4ai.primitives.pairing
   :no-members:

Pairing Backend
^^^^^^^^^^^^^^^

The attribute-based schemes of NPP22 use two pieces of the backend beyond the
group operations. ``prepare_g2`` and ``multi_pair_prepared`` take one product
of pairings per row of G1 elements over the same G2 points, which the points
of a functional key are for every element of an array: on BLS12-381 the lines
of the Miller loops are computed once, scaled to a first coefficient of 1
where no line has 0 there, and each row is one Miller loop and one final
exponentiation, on ``get_threads()`` threads (see :doc:`/threading`).
``pair_encoded`` and the Miller-loop shares (``miller_encoded``,
``miller_mul``, ``miller_final``) do the same from the 48-byte encodings of
the G1 elements, on BLS12-381 only; no scheme calls them yet.
``hash_to_g1`` hashes a message to G1 under a domain separation tag: RFC 9380
on BLS12-381, so that the known answers of the RFC reproduce, and on a charm
group, which has no such tag, the tag, a bar and the message as one string.
:func:`~pyfe4ai.primitives.pairing.dpvs.encode` in the dual pairing vector
spaces below builds a basis combination from the exponents with one batch of
powers.

.. automodule:: pyfe4ai.primitives.pairing.pairing_backend
   :members:
   :undoc-members:

.. _encoded-g1-kernels:

Kernels over Encoded G1 Points
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On BLS12-381 the extension also pairs G1 points that are still encoded, so
that no decoded point reaches Python. No scheme of this release calls them.

* :func:`~pyfe4ai.primitives.pairing.pairing_backend.pair_encoded` takes rows
  of 48-byte G1 encodings (:func:`~pyfe4ai.primitives.pairing.pairing_backend.g1_encodings`
  makes them from serialised elements), optionally completes each row with a
  product of powers of its masks, and pairs it over a prepared set of G2
  points, with the same results as ``multi_pair_prepared`` on the decoded
  points. ``check=False`` leaves out the subgroup check of these G1 points;
  this is sound only for points used in that product alone, against checked
  G2 points (the pairing ignores a part of order dividing the cofactor of G1).
  Such encodings are not unique: anyone can turn the encoding of a point into
  another one with the same product, so nothing may hash, deduplicate or
  identify by their bytes.
* :func:`~pyfe4ai.primitives.pairing.pairing_backend.miller_encoded`,
  :func:`~pyfe4ai.primitives.pairing.pairing_backend.miller_mul` and
  :func:`~pyfe4ai.primitives.pairing.pairing_backend.miller_final` split such a
  product into Miller-loop shares, one per sender, multiplied together and
  finished with one final exponentiation per row.
* **Threads.** ``pair_encoded``, ``miller_encoded`` and ``miller_final`` take
  their rows on up to ``get_threads()`` threads, joined before they return;
  the results do not depend on the number of threads.
* **State.** A set of Miller-loop shares is opaque, with no text form, as
  sensitive as the key elements of its lines, and refuses ``copy.copy``,
  ``copy.deepcopy`` and pickle under every protocol (``TypeError``).

Pairing Utilities
^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.pairing.pairing_utils
   :members:
   :undoc-members:

Dual Pairing Vector Spaces
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.primitives.pairing.dpvs
   :members:
   :undoc-members:

BLS12-381
^^^^^^^^^

.. automodule:: pyfe4ai.primitives.pairing.bls12_381
   :members:

Bounded-Key FE
--------------

The building blocks of the bounded-key schemes (:doc:`bcfe`), as reference
algorithms. The backend operations (:mod:`pyfe4ai.backend.interface`) give
the same bytes in both implementations; the schemes call the slot operations
of the second module, which garble and encrypt in one call.

Garbled Circuits
^^^^^^^^^^^^^^^^

The half-gates garbling and its evaluation, on the canonical circuit
encoding of :mod:`pyfe4ai.circuits` (backend operations ``gc_garble`` and
``gc_evaluate``).

.. automodule:: pyfe4ai.primitives.garbling
   :members:

Slot Keys and the Label KEM
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The public keys of a slot, their hash-derived unselected positions and the
hashed ElGamal encryption of the wire labels (backend operations
``bcfe_new_slot``, ``bcfe_place_slot``, ``bcfe_unselected_ok``,
``bcfe_encrypt_slot`` and ``bcfe_decrypt_slot``). The operations that need
randomness take it from the operating system on every call, and the native
implementation wipes ``Delta``, the seeds, ``r`` and the labels; this Python
reference makes no constant-time claim and cannot wipe its copies.

.. automodule:: pyfe4ai.primitives.bcfe_kem
   :members:

ML-KEM-768 and the Hybrid Label KEM
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ML-KEM-768 half of the hybrid labels of ``bcfe/gc_mlkem`` (FIPS
203; backend operations ``mlkem768_*``, natively the ``ml-kem`` crate) and the
hybrid label KEM with hashed ElGamal over ristretto255 (``bcfe_hybrid_*``).

.. automodule:: pyfe4ai.primitives.mlkem
   :members:

.. automodule:: pyfe4ai.primitives.bcfe_hybrid_kem
   :members:

Ed25519 Signatures
^^^^^^^^^^^^^^^^^^

RFC 8032 Ed25519 with a strict verifier, which signs the slot lists of
``bcfe/gc_ristretto255`` (backend operations ``ed25519_public_key``,
``ed25519_sign`` and ``ed25519_verify``; the native implementation uses
curve25519-dalek and the core's SHA-512, gives the same bytes and wipes the
secret scalar and nonce).

.. automodule:: pyfe4ai.primitives.ed25519
   :members:

Binary Fields
^^^^^^^^^^^^^

``GF(2^k)``, ``1 <= k <= 16``, of the stateless bounded-collusion schemes
``bcfe/gvw12_*``: the shares of GVW12 Sec. 5 and their interpolation.

.. automodule:: pyfe4ai.primitives.gf2k
   :members:

Non-committing Bit Encryption (GVW12 Sec. 4.1-4.3)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The single-key instance of ``bcfe/gvw12_ristretto255_adaptive`` (backend
operations ``bcfe_nc_encrypt_instance``, which draws the seed, and
``bcfe_nc_decrypt_instance``).

.. automodule:: pyfe4ai.primitives.bcfe_nc
   :members:
