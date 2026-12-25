RNS moduli for the Ring-LWE schemes
===================================

The Ring-LWE schemes compute modulo ``q``. With ``ring_modulus="prime"``, ``q``
is an NTT-friendly prime. With ``ring_modulus="rns"`` it is a product of
distinct NTT-friendly primes (``q_i = 1 mod 2n``), and the native code works on
one 64-bit residue per prime instead of on 128- or 256-bit words. Decryption
gives the same results and the native code is faster; packed
``mife/ring_lwe`` ciphertexts also need a larger ``sigma1`` than with a prime,
by a factor that grows with ``eta`` (:ref:`packed-ring-lwe`). This page says which schemes may use a
product, and why their security arguments still hold.

Which schemes may use it
------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 28 38

   * - Scheme
     - ``ring_modulus``
     - Does the argument hold for a product?
   * - ``mcfe/ring_lwe_threshold``
     - ``"rns"`` by default, ``"prime"`` selectable
     - yes, if every ``q_i`` exceeds the number of servers (checked)
   * - ``mife/ring_lwe``, ``mcfe/ring_lwe``, ``mcfe/ring_lwe_decentralized``
     - ``"prime"`` by default, ``"rns"`` selectable
     - yes
   * - ``sife/ring_lwe``
     - ``"prime"`` only
     - yes, but the option is not offered
   * - ``sife/fullysec_ring_lwe``
     - ``"prime"`` only
     - **no**: its adaptive proof is for a prime ``q``

A key generator that does not offer the option refuses it.

Hardness of Ring-LWE
--------------------

* **Concrete security depends on the size of** ``q``. The attacks that the
  lattice estimator models see ``q`` only as a number, and the library's
  128-bit table was computed for ``q = 2^k``, which is already composite. Four
  two-factor products of the MIFE and MCFE schemes were estimated again at
  their exact value (`128-bit check of the composite moduli`_); the larger
  products of ``mcfe/ring_lwe_threshold`` rest on the table, which reads
  ``q`` by its size.
* **Decision Ring-LWE is hard for every modulus** (Peikert, Regev and
  Stephens-Davidowitz, STOC 2017).
* **Reducing modulo one factor does not help an attacker.** It gives a sample
  with the same error and a smaller modulus, which is harder. ``x^n + 1`` splits
  completely modulo each ``q_i``, exactly as it does modulo the prime.
* **The hint assumption** (mhe-RLWE, BMMS21 Thm. 1) adds Gaussians over the
  integers to a Ring-LWE sample, and nothing in its reduction needs a prime.

The selective scheme and its compilers
--------------------------------------

* **BMMS21 Sec. 4 (selective IPFE).** Every game step is an identity in the ring
  ``R_q``, a use of (mhe-)RLWE, or a statement about Gaussians over the integers.
  One step of the paper divides by ``Delta = floor(q / K)``. That inverse is not
  needed, since the added term can be shifted into a uniform value, and the
  library also picks its moduli so that ``gcd(Delta, q) = 1``, so the paper's
  text applies as it stands. Packed ciphertexts need a larger ``sigma1`` for a
  product than for a prime (:ref:`packed-ring-lwe`).
* **Correctness** is a bound on integers and depends on the size of ``q`` only.
* **MIFE (ACFGU18 Sec. 3.3, Fig. 4).** The compiler works over ``Z_L`` for any
  integer ``L``; its pads are one-time pads in the additive group.
* **MCFE (BMMS21 Sec. 6, Thm. 5, App. D.2).** The random oracle is programmed in
  ``Z_q``, uniformly for any ``q``. The label hash is within ``2^-128`` of
  uniform per coefficient.
* **Decentralized MCFE (BMMS21 App. D.4).** The pairwise masks cancel in ``Z_q``,
  and a mask is uniform when one pairwise key is unknown.

Threshold MCFE
--------------

``mcfe/ring_lwe_threshold`` is the project's own design. Its modulus has 212 to
218 bits under ``standard``, because of the flooding noise, and is a product of
four primes. These parts of its argument involve ``q``:

* **Shamir sharing** (``t = s``). By the Chinese remainder theorem it is one
  field sharing per factor. The points ``1..s`` and their differences are units
  when every ``q_i > s``, which the key generator and every server check.
* **Replicated and seeded sharing** (``t < s``) are additive in ``Z_q`` and work
  for any ``q``.
* **Flooding** hides the noise by a bound over the integers. Reducing modulo
  ``q`` cannot increase the statistical distance, and decoding uses the size of
  ``q`` only.
* **The label hash** samples exactly uniformly by rejection, for any ``q``
  (``"shake128-rejection"``), or within ``2^-128`` per value
  (``"shake256-wide"``).
* **Binding.** ``pp_binding`` covers ``q`` and, for a product, its factors, so
  key shares made for a prime ``q`` and for a product never serve each other's
  public parameters.

The adaptive scheme needs a prime
---------------------------------

The proof of ``sife/fullysec_ring_lwe`` (BMMS21 Sec. 5) rests on a leftover-hash
lemma over the ring, Theorem 2, which is stated and proved for a prime ``q``.
Its proof counts ideals of ``R_q``, and there are more of them for a product. The
argument also uses that two ring elements are either independent or proportional;
modulo a product they can be proportional modulo one factor only. A version of
the lemma for composite moduli would be a new result. Until there is one, the
key generator refuses ``"rns"``.

How the modulus is chosen and checked
-------------------------------------

* **Factors.** For a lower bound ``L`` on ``q`` and ``k`` factors, ``k - 1`` of
  them are the largest NTT primes below ``L^(1/k)``. The last is the smallest NTT
  prime that brings the product to at least ``L``, advanced until
  ``gcd(floor(q / p), q) = 1``. Each factor has at most 62 bits.
* **Their number.** ``mcfe/ring_lwe`` and ``mcfe/ring_lwe_decentralized`` take
  two and refuse a bound that two cannot hold. ``mife/ring_lwe`` takes three or
  more above about 124 bits. ``mcfe/ring_lwe_threshold`` takes at least three.
  The native code runs up to four factors, about 248 bits; more run in Python,
  with a warning.
* **The size stays the same.** ``q`` exceeds the prime of the same configuration
  by a factor close to 1, had the same bit length in every configuration tested,
  and gets the same ring dimension under ``standard``.
* **NTT.** The root of unity is computed modulo each factor and must satisfy
  ``root^n = -1`` there, which makes the negacyclic NTT a ring isomorphism.
* **Cached parameters.** The factors are public. The record is kept in
  ``param-rns.json``, beside the prime's ``param.json``, and is computed again
  from the configuration and compared when it is loaded, so a planted cache cannot
  choose the factors.
* **Formats.** Ciphertexts hold values in ``[0, q)`` as with a prime. The public
  parameters gain ``q_factors``.

128-bit check of the composite moduli
-------------------------------------

The `lattice estimator <https://github.com/malb/lattice-estimator>`__ (commit
53da598) was run on the exact moduli of configurations for federated learning
(``eta = 1``, ``bound_y = 1``), with the attacks and settings of
``tools/params/estimate_ring_lwe.py``, by
``tools/params/estimate_rns_modulus.py``. ``sigma`` is the width at which the
128-bit table is read, and the table bound is the largest ``log2 q`` that it
allows.

.. list-table::
   :header-rows: 1

   * - ``ring_n``
     - clients, ``bound_x``
     - ``sigma``
     - ``q`` bits (factors)
     - table bound
     - log2 cost, product
     - log2 cost, prime
   * - 4096
     - 3, 100
     - 8.22
     - 80 (40 + 40)
     - 111
     - 189.4
     - 189.4
   * - 4096
     - 3, 2
     - 8.22
     - 63 (32 + 32)
     - 111
     - 251.8
     - 251.8
   * - 4096
     - 10, 100
     - 8.22
     - 86 (43 + 43)
     - 111
     - 174.2
     - 174.2
   * - 8192
     - 3, 100
     - 8.27
     - 82 (41 + 41)
     - 218
     - 407.4
     - 407.4

A product and a prime of the same size cost an attacker the same, far above 128
bits here.

Speed
-----

Measured in October 2026, on the code of that time (before 0.4.0), for
``mcfe/ring_lwe_threshold`` under ``standard`` with 3 clients, 10^4 values and
``s = t = 3``, on one thread. ``benchmarks/PERFORMANCE.md`` has the current
figures of the threshold MCFE, whose default modulus is a product:

.. list-table::
   :header-rows: 1

   * - Step
     - prime ``q``
     - four factors
   * - NTT of 8192 coefficients
     - 1.33 ms
     - 0.59 ms
   * - product of two polynomials
     - 4.19 ms
     - 1.47 ms
   * - partial decryption, binary ciphertexts
     - 19 ms
     - 11 ms
   * - partial decryption, JSON ciphertexts
     - 57 ms
     - 45 ms
   * - encryption at a client
     - 30 ms
     - 26.5 ms

References
----------

* **BMMS21**: J. M. Bermudo Mera, A. Karmakar, T. Marc, A. Soleimanian,
  "Efficient Lattice-Based Inner-Product Functional Encryption", PKC 2022;
  full version `ePrint 2021/046 <https://eprint.iacr.org/2021/046>`__.
* **ACFGU18**: M. Abdalla, D. Catalano, D. Fiore, R. Gay, B. Ursu,
  "Multi-Input Functional Encryption for Inner Products: Function-Hiding
  Realizations and Constructions without Pairings", CRYPTO 2018; full
  version `ePrint 2017/972 <https://eprint.iacr.org/2017/972>`__.
