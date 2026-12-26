BCFE — Functional Encryption for Circuits
==========================================

.. automodule:: pyfe4ai.schemes.bcfe
   :no-members:

The family has four schemes, all *experimental* and *adapted*:
``bcfe/gc_ristretto255`` and ``bcfe/gc_mlkem`` (the same with ML-KEM-768
labels) bound the keys issued in all (this page up to
`Stateless bounded collusion (GVW12)`_; read :ref:`bcfe-security` before
use), ``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive``
bound the size of a colluding coalition (`Stateless bounded collusion
(GVW12)`_; read :ref:`bounded-collusion-fe-gvw12` before use). Their key
generators and crypto classes are importable from :mod:`pyfe4ai.schemes.bcfe`
under their own names; the circuits come from :mod:`pyfe4ai.circuits`, which
``import pyfe4ai`` imports.

What the scheme is
------------------

A public boolean circuit ``C(w, x)`` is fixed at setup: a library circuit of
:mod:`pyfe4ai.circuits` such as the decision of a linear model,
:func:`~pyfe4ai.circuits.library.linear_threshold`. A functional key fixes the
secret parameter ``w`` (the weights and bias of the model). Its holder learns
``C(w, x)`` from a ciphertext of ``x``, and nothing else about ``x``. Anyone
with the public parameters encrypts.

Every key is a *slot*: one instance of the single-key scheme of Sahai and
Seyalioglu ("Worry-Free Encryption", ACM CCS 2010, SS10, Sec. 3.3), with the
guard bit of their Sec. 3.2, issued for one function. A ciphertext garbles
``C`` once per slot with the half-gates scheme of Zahur, Rosulek and Evans
(EUROCRYPT 2015, ZRE15, Fig. 2), with fresh randomness for every slot, and
encrypts the labels of the key wires to the slot's public keys (hashed
ElGamal over ristretto255). Three properties follow, and they decide where
the scheme fits:

* **At most** ``max_keys`` **keys are issued in all.** Every distinct
  (requester, function) takes a slot until ``max_keys`` slots exist
  (:meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.set_max_keys`
  raises the cap). This bounds the keys issued, not the keys that collude:
  any number of the issued keys may collude. It is *not* the bounded-collusion
  notion of Gorbunov, Vaikuntanathan and Wee (CRYPTO 2012) or Ananth and
  Vaikuntanathan (TCC 2019), whose setups for ``Q`` keys let ``Q`` keys be
  issued at any time, also after the ciphertexts.
* **A key decrypts only ciphertexts made after its slot existed.** A
  ciphertext has one component for each slot of the public parameters it was
  made with (or for each slot the encryptor selects,
  ``encrypt(x, slots=...)``). A key issued later has no component in it, and
  ``decrypt`` says so (:class:`~pyfe4ai.core.exceptions.FEKeyError`). Issue
  the keys first, then hand the public parameters to the encryptors.
* **A ciphertext grows with the slots it is encrypted to**, and so does the
  time to make it (`Sizes`_).

So the scheme is for small models (a linear score or decision, a small
network), few keys (a few to a few dozen) and keys issued before the data is
encrypted.

What the scheme is not
----------------------

* **Not function-hiding.** The key holder learns ``w``: its key carries it.
  The authority learns it too (both issuance modes send it ``w``). The
  encryptors do not: the slot list does not show it. What the scheme
  protects is ``x``, from the key holders.
* **Not simulation-secure, and not post-quantum.** The claim is IND
  security against classical adversaries; a ciphertext of
  ``bcfe/gc_ristretto255`` recorded today gives ``x`` up to a future quantum
  computer. ``bcfe/gc_mlkem`` also encrypts the labels under ML-KEM-768, which
  a quantum computer that breaks ristretto255 does not open by that alone,
  but its argument is in the classical random-oracle model and its 128-bit
  labels cap a quantum search at about 2^64 steps (`Hybrid ML-KEM-768 labels`_).
* **Not secure against a malicious encryptor.** An encryptor that garbles
  wrongly can make a key holder's result a function of ``w`` of its choice,
  or any value it likes: results are not authenticated, so a decision
  computed from a ciphertext is only as good as the encryptor's honesty.
* **Not an access control.** The issuance policy is the authority's
  decision on whom it builds a slot for; the cryptography enforces only that
  a key computes ``C(w, .)``.
* **Not safe without a pinned key.** An encryptor encrypts to every slot of
  its slot list. The authority signs each version of the list (Ed25519); an
  encryptor that pins the authority's key encrypts only to a list signed
  under it (`The signed slot list`_). Without a pinned key,
  ``security_profile = "standard"`` refuses to encrypt.
* **Not for large models.** One ciphertext component of a 100-feature linear
  model with 16-bit weights and features is about 1.1 MB (`Sizes`_), about
  4.6 MB with the hybrid labels (`Hybrid ML-KEM-768 labels`_).

The security claim, its assumptions and everything it does not cover are on
:ref:`bcfe-security`.

Usage
-----

The authority issues keys (``key_mode = "h1"``, the default), a data owner
encrypts, a key holder decrypts:

.. code-block:: python

   import pyfe4ai
   from pyfe4ai import circuits
   from pyfe4ai.policy import parse

   model = circuits.linear_threshold(n=4, bw=8, bx=8)     # [sum_i w_i x_i + bias >= 0]
   kg, BCFE = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model, max_keys=4,
                             issuance_policy=parse("and(org:bank, role:scoring)"))
   kg.setup()                         # its state: <cache_dir>/authority/bcfe/<setup digest>

   authenticated_id = "svc-scoring-01"  # the requester id your application authenticated
   key = kg.issue_key({"weights": [3, -2, 1, -4], "bias": 10}, requester=authenticated_id,
                      attributes={"org:bank", "role:scoring"}, label="credit-v3")
   pp = kg.get_public_parameters()    # the signed slot list, with the new slot: hand it to the data owners
   authority_vk = kg.verification_key  # once, over a channel the data owners trust: they pin it

   ct = BCFE({"keys": {"pp": pp}, "authority_vk": authority_vk}).encrypt({"x": [5, 1, 2, 0]})  # the data owner
   BCFE({"keys": {"pp": pp}}).decrypt(ct, key)                    # the key holder: {"decision": 1}

With ``key_mode = "h2"`` the key holder makes the key pairs of its slot
itself (SS10's Pre, Auth and CheckAuth), and the authority alone cannot
decrypt that slot:

.. code-block:: python

   kg, BCFE = pyfe4ai.create("bcfe/gc_ristretto255", circuit=model, max_keys=4, key_mode="h2",
                             issuance_policy=parse("and(org:bank, role:scoring)"))
   kg.setup()

   holder = BCFE.key_holder(kg.get_public_parameters())    # the key holder
   # the request holds w and m + 1 public keys: it goes to the authority only
   request = holder.request({"weights": [3, -2, 1, -4], "bias": 10})
   grant = kg.authorize(request, requester=authenticated_id,
                        attributes={"org:bank", "role:scoring"}, label="credit-v3")
   key = holder.finish(grant)                   # CheckAuth, then the key
   pp = kg.get_public_parameters()              # the slot list, with the new slot
   authority_vk = kg.verification_key           # this authority's key, pinned by the data owners

The examples ``examples/bcfe_credit_scoring.py`` and
``examples/bcfe_holder_generated_keys.py`` in the repository run both flows.
For a model with
float weights, :class:`pyfe4ai.ml.CircuitModel` builds the circuit and
quantizes the weights and features (:doc:`ml`, "Circuit FE inference";
``examples/bcfe_ml_inference.py``).

Issuance
--------

:meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.issue_key`
(h1) and
:meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.authorize`
(h2) take the same steps in the same order, and a step that fails changes
nothing:

1. ``w`` through the circuit's key layout (out of range:
   :class:`~pyfe4ai.core.exceptions.FEValidationError`);
2. the issuance policy on the requester's attributes
   (:func:`~pyfe4ai.policy.formula.evaluate`), before anything is reserved
   (:class:`~pyfe4ai.core.exceptions.FEKeyError`);
3. deduplication per requester: the same ``requester`` asking again for the
   same ``w`` gets the same key, byte for byte (h1, with
   ``keep_issued_keys``, the default), or, for the same request, the same
   grant (h2; a new request with other public keys is refused, since the
   authority does not replace a slot's keys); another requester with the
   same ``w`` gets a slot of its own. The library cannot
   authenticate ``requester``: pass the id that your application has
   authenticated;
4. the cap: once ``max_keys`` slots exist, every request gets the same
   :class:`~pyfe4ai.core.exceptions.FEKeyError`, whether step 3 found a slot
   or not;
5. the slot: its public record is appended to the slot list, the
   authority's private record kept beside it.

In both modes the public keys of the positions a key does not select are
hashed to the group from a fresh secret ``k`` of the slot, so no secret key
of them exists. With h1 the authority makes the selected key pairs and, by
default, keeps every key it issued (it can then decrypt every slot it
kept). With h2 the holder makes them and sends only the public keys; the
authority keeps no key of the slot, so a lost key is not issued again (ask
for a new slot, with another function or requester id), and the grant
carries ``k``, which reveals ``w``: it goes to the key holder only.

The authority's state is a directory, ``<cache_dir>/authority/bcfe/<setup
digest>``: ``setup.json`` (public), ``authority.json`` and the slot store's
files (:class:`~pyfe4ai.schemes.common.slots.SlotStore`: the public slot
list, and a private file of mode ``0o600`` with the slot secrets ``k``, the
kept keys and the deduplication index). Keep it as you would a master key;
:meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.open`
resumes an instance from it. The store is append-only and crash-consistent:
a crash at any step never gives a slot two keys, and at worst uses up a
slot id or a slot. Threads, other authority objects and other processes may
issue on one directory at once (a lock per store object and a file lock,
``fcntl``, so POSIX only); a forked child renews the store's lock
(:doc:`../threading`).

Two rules for the directory, which the library cannot check:

* **One copy in use.** The locks order the calls on one directory, not on
  its copies. Two copies (a second host, or a backup restored while the
  original goes on issuing) each hand out the same slot ids again, to
  different slots, and each counts its own ``max_keys``. Every slot still
  has one key, and the slot list of one copy still holds at most its
  ``max_keys`` slots, but a key of one copy fails the key check against a
  slot of the same id in the other. Issue from one copy only. After
  restoring a backup, issue from the restored directory alone, publish its
  public parameters again, and treat the slots issued after the backup as
  lost: their holders decrypt the ciphertexts made before the restore, not
  those made under the restored slot list.
* **No ACL.** The store trusts a directory and files of its own user that
  no other user can write, checked through one descriptor of the directory
  per call (a directory renamed or swapped during a call is not used). It
  reads the mode bits only: a Linux ACL entry that lets another user write
  shows in the group bits and is refused, a macOS ACL (``chmod +a``, shown by
  ``ls -led``) does not, so do not put one on the directory.

The key holder of h2
(:class:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyHolder`)
keeps the secret keys of its open requests and refuses ``copy.copy``,
``copy.deepcopy`` and pickle (``TypeError``).

The signed slot list
--------------------

An encryptor encrypts ``x`` to every slot of its slot list (or to the slots
it selects), so a slot that someone adds, knowing all its secret keys, would
receive ``x``. Each instance therefore has an Ed25519 key (RFC 8032; drawn by
``setup()``, kept in ``signing.json`` in the authority's directory, its
public key bound into the setup digest), and every
:meth:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator.get_public_parameters`
signs the setup digest, the slot list version and the pp digest (which
covers every slot in order and ``max_keys``) into ``slot_list_signature``.

An encryptor pins the authority's key once, over a channel it trusts (a
published fingerprint, a signed configuration), and passes it to the crypto
object:

.. code-block:: python

   last_seen = 1   # the highest slot_list_version you have accepted: store it with the pinned key
   enc = BCFE({"keys": {"pp": pp}, "authority_vk": authority_vk,   # 64 hex digits or 32 bytes
               "security_profile": "standard",                   # refuse to encrypt without a pinned key
               "min_slot_list_version": last_seen})               # optional: refuse older slot lists

Then ``encrypt`` refuses (:class:`~pyfe4ai.core.exceptions.FEValidationError`)
a slot list that is unsigned or signed by another key, one changed,
reordered, cut or added to after signing (every reader checks the
signature), one older than a list this object already encrypted to (rolled
back) or one that does not extend it (forked: two copies of the authority's
directory issued), and one below ``min_slot_list_version``. Without
``authority_vk`` the signature is checked against the key the public
parameters carry, which a forger replaces along with the list: under
``security_profile = "standard"`` ``encrypt`` raises
:class:`~pyfe4ai.core.exceptions.FEConfigError`, under ``"toy"`` (the
default) it warns (:class:`~pyfe4ai.core.exceptions.FESecurityWarning`).
Decryption and the key holder's ``finish`` accept signed and unsigned lists
alike.

What the signature does not do: a genuine older list replayed to a fresh
encryptor verifies (it lists only genuine slots, so nobody but their holders
gains ``x``; later key holders cannot decrypt; the rolled-back and forked
checks use the object's own history, ``min_slot_list_version`` works across
objects), and it does not protect against whoever holds ``signing.json``:
the authority, or anyone with a copy or backup of its directory, can sign a
slot whose every secret key it knows and read every ``x`` encrypted to that
list. Keep the directory like a master key; the signing key cannot be
rotated within an instance. Ed25519 is not post-quantum; a forgery only
helps while encryptors still accept the key.

Hybrid ML-KEM-768 labels
------------------------

``bcfe/gc_mlkem`` is the same scheme with a hybrid label KEM: every position
of a slot's table holds a ristretto255 point *and* an ML-KEM-768
encapsulation key (FIPS 203), and every label is encrypted under both, its
mask a random oracle of the two shared secrets and of the ML-KEM ciphertext.
A label stays hidden if either the strong Diffie-Hellman assumption in
ristretto255 or ML-KEM-768 holds, so a quantum computer that breaks
ristretto255 does not open a recorded ciphertext by that alone. The
argument is the project's own and in the classical random-oracle model (a
quantum random-oracle argument is not written), and the 128-bit labels and
slot secrets cap a quantum search at about 2^64 steps (Grover on a
ciphertext's offset ``Delta`` by a key holder, or by anyone with
``data_wires = "labels"``; on ``k``, which would show ``w``): designed against
harvest now, decrypt later, at about the level of AES-128, not proved
post-quantum. The unselected positions are hashed for
both halves (h'): the point to the group, the ML-KEM key to one with a uniform
``t``, for which no decapsulation key is known. Everything else -- issuance,
the cap, the signed slot list (still Ed25519), the records, the checks, the ML
adapter -- is that of ``bcfe/gc_ristretto255``:

.. code-block:: python

   kg, BCFE = pyfe4ai.create("bcfe/gc_mlkem", circuit=model, max_keys=4)
   kg.setup()                                     # as above, with the hybrid labels

The cost is size, per position: an entry of 1216 bytes in the public
parameters (32 for ``bcfe/gc_ristretto255``), a label ciphertext of 1104
bytes (16), a secret of 96 bytes in the key (32). For the 100-feature linear
decision with 16-bit words, one slot: 3,970,240 bytes of slot public keys and
a ciphertext component of 4,635,937 bytes (0.1 MB and 1.1 MB classically);
on an Apple M4 Max (native, median of five), one slot takes 178 ms to
encrypt and 110 ms to decrypt on one thread, 65 ms and 38 ms on four
(classically 84 ms and 21 ms, 37 ms and 13 ms: decryption runs one ML-KEM
decapsulation per key bit), and 70 ms to issue on one thread (24 ms). The
first decryption with a key also checks it against its slot (one ML-KEM key
generation per key bit, then cached). The ML-KEM-768
of the native backend is the ``ml-kem`` crate (RustCrypto); the Python
reference (:mod:`pyfe4ai.primitives.mlkem`) gives the same bytes and is
checked against vectors made by OpenSSL. The argument for the hybrid is the
project's own (*experimental*).

The crypto object refuses an option name it does not know
(:class:`~pyfe4ai.core.exceptions.FEConfigError`): a misspelt
``authority_vk`` would otherwise leave an unpinned encryptor.

Records of the first version (``bcfe_version`` 1, unsigned slot lists) are
still read: their keys decrypt their ciphertexts, an instance of that version
reopens and issues (``verification_key`` is ``None``), and an encryption to
its list is refused under ``standard`` or with a pinned key and warns under
``toy``. New setups write version 2; every record of an instance carries its
setup's version, and records of two versions are not mixed. The choice of
Ed25519 over Schnorr signatures on ristretto255, and the other alternatives,
are in the module documentation below.

Sizes
-----

One slot of each library circuit below, in raw bytes; the JSON records carry
them in base64, a third more. The linear circuits have 100 features:
:func:`~pyfe4ai.circuits.library.linear_threshold` (the decision
``[sum_i w_i x_i + bias >= 0]``) and
:func:`~pyfe4ai.circuits.library.linear_score` (the score itself); the MLP
is :func:`~pyfe4ai.circuits.library.mlp` with 64 features, 16 hidden ReLU
units and one output decision, all values 8-bit (``shift = 8``). Besides the
slot public keys, the public parameters carry the encoding of the whole
circuit once (``circuit.encode()``: 1,412,795 bytes for the 16-bit linear
decision); the slot public keys are added as slots are issued, so right after
``setup()`` the public parameters hold the circuit and no slot.

.. list-table::
   :header-rows: 1
   :widths: 34 12 10 12 14 18

   * - Circuit
     - ``data_wires``
     - Key bits ``m``
     - Table entries
     - Slot public keys (in ``pp``)
     - Ciphertext component
   * - Linear decision, 16-bit weights and features
     - ``"hardwired"``
     - 1632
     - 64,459
     - 104,480
     - 1,083,617
   * - the same
     - ``"labels"``
     - 1632
     - 96,248
     - 104,480
     - 1,617,841
   * - Linear decision, 8-bit weights and features
     - ``"hardwired"``
     - 816
     - 16,427
     - 52,256
     - 288,993
   * - the same
     - ``"labels"``
     - 816
     - 25,816
     - 52,256
     - 452,017
   * - Linear decision, 16-bit weights, 8-bit features
     - ``"hardwired"``
     - 1624
     - 29,243
     - 103,968
     - 519,905
   * - the same
     - ``"labels"``
     - 1624
     - 45,032
     - 103,968
     - 785,329
   * - Linear score, 16-bit weights and features
     - ``"hardwired"``
     - 1632
     - 64,535
     - 104,480
     - 1,084,837
   * - the same
     - ``"labels"``
     - 1632
     - 96,324
     - 104,480
     - 1,619,061
   * - MLP 64-16-1, 8-bit
     - ``"hardwired"``
     - 8593
     - 174,054
     - 549,984
     - 3,059,889
   * - the same
     - ``"labels"``
     - 8593
     - 241,510
     - 549,984
     - 4,147,377

.. list-table:: Median times of one slot, 1 / 4 threads (milliseconds; Apple M4 Max, native backend, ``benchmarks/run.py bcfe --runs 7``)
   :header-rows: 1
   :widths: 34 14 16 18 18

   * - Circuit
     - ``data_wires``
     - Issue (h1)
     - Encrypt
     - Decrypt
   * - Linear decision, 16-bit
     - ``"hardwired"``
     - 23.9 / 7.3
     - 83.2 / 35.8
     - 21.1 / 12.6
   * - Linear decision, 16-bit
     - ``"labels"``
     - 23.9 / 7.3
     - 90.9 / 43.6
     - 25.0 / 16.5
   * - Linear decision, 8-bit
     - ``"hardwired"``
     - 12.0 / 3.7
     - 37.4 / 13.7
     - 8.7 / 4.5
   * - Linear decision, 8-bit
     - ``"labels"``
     - 12.0 / 3.7
     - 39.7 / 16.0
     - 9.8 / 5.5
   * - Linear decision, 16-bit weights, 8-bit features
     - ``"hardwired"``
     - 23.8 / 7.3
     - 73.6 / 26.4
     - 16.3 / 7.8
   * - Linear score, 16-bit
     - ``"hardwired"``
     - 24.0 / 7.3
     - 83.1 / 35.7
     - 21.1 / 12.7
   * - MLP 64-16-1, 8-bit
     - ``"hardwired"``
     - 126.2 / 38.2
     - 395.0 / 146.2
     - 87.4 / 42.7
   * - MLP 64-16-1, 8-bit
     - ``"labels"``
     - 126.2 / 38.3
     - 411.4 / 163.0
     - 95.6 / 50.7

Encryption is dominated by the label encryption (one variable-base
multiplication per label), not by the garbling; it scales with the number of
slots a ciphertext is encrypted to.

A ciphertext to ``k`` slots is ``k`` components and a 16-byte nonce, and a
key ``32 (m + 1)`` bytes of scalars. ``data_wires = "hardwired"`` (the
default) folds the data bits into the garbled tables; ``"labels"`` is SS10's
form, with the data bits as input labels in the ciphertext.
For another circuit, :meth:`~pyfe4ai.circuits.circuit.Circuit.stats` of
``circuit.guard()`` gives the table entries of a slot (the scheme garbles
``guard(C)``), and ``python benchmarks/run.py bcfe`` in a
source checkout measures the sizes and the times of issuing, encrypting and
decrypting one slot on the machine at hand. The native extension runs the
garbling and the slot operations; the Python implementation gives the same
bytes, far more slowly (its ristretto255 arithmetic is pure Python), and is
meant for small circuits and tests.

Public and internal modules
---------------------------

:mod:`pyfe4ai.schemes.bcfe` (the key generator, the crypto class and the key
holder it returns) and :mod:`pyfe4ai.circuits` are public. Like the rest of
an experimental scheme, their classes, options and records may still change.
:mod:`pyfe4ai.core.circuit_base`, :mod:`pyfe4ai.core.formats.garbled` (the
records, documented and versioned there),
:mod:`pyfe4ai.schemes.common.slots` and the primitives
(:mod:`pyfe4ai.primitives.garbling`, :mod:`pyfe4ai.primitives.bcfe_kem`, on
:doc:`primitives`) are internal.

Stateless bounded collusion (GVW12)
-----------------------------------

``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive`` are
reference prototypes of the bounded-collusion FE of Gorbunov, Vaikuntanathan
and Wee (CRYPTO 2012, GVW12) Sec. 5: the authority keeps no state, issues any
number of keys, and a coalition of at most ``q`` keys learns only the
outputs of its keys -- per coalition, for one chosen independently of the key
sets of other keys (the notions, the assumptions and what is the project's own:
:ref:`bounded-collusion-fe-gvw12`). They differ in the single-key instance
underneath: the slot of ``bcfe/gc_ristretto255`` (non-adaptive: keys before
the ciphertexts), or GVW12 Sec. 4.3 (adaptive: keys before or after, at about
256 times the size).

They take only circuits of low degree in the data (at most 16): GVW12 Sec. 5
evaluates ``C`` on polynomial shares of ``x``, and the degree of ``C`` sets how
many instances a key needs. No library circuit qualifies (an adder's carry
already has the degree of its width), so the circuit is built with
:class:`~pyfe4ai.circuits.builder.Builder`::

    import pyfe4ai
    from pyfe4ai.circuits import Builder, DataLayout, Field, KeyLayout, OutputLayout, ParamCircuit

    b = Builder(8, 8)                                   # w: 8 key bits, x: 8 data bits
    acc = b.zero
    for i in range(8):                                  # the parity of the bits of x that w selects
        acc = b.xor(acc, b.and_(b.key(i), b.data(i)))
    b.output(acc)
    circuit = ParamCircuit("selected_parity", {"n": 8}, b.build(),
                           KeyLayout([Field("mask", 8, 1, False)]), DataLayout([Field("x", 8, 1, False)]),
                           OutputLayout([Field("y", 1, 1, False)]))

    kg, BCFE = pyfe4ai.create("bcfe/gvw12_ristretto255", circuit=circuit, q=2)
    print(kg.estimate())                                # instances, sizes, scalar multiplications
    kg.setup()
    pp = kg.get_public_parameters()
    key = kg.issue_key({"mask": [1, 0, 1, 1, 0, 0, 0, 1]})   # the same mask always gets the same key
    ct = BCFE({"keys": {"pp": pp}}).encrypt({"x": [1, 1, 0, 1, 0, 0, 1, 0]})
    BCFE({"keys": {"pp": pp}}).decrypt(ct, key)             # {"y": 0}

``q`` (default 2) and ``stat_param`` (default 40 under ``toy``, at least 128
under ``standard``) decide the number of instances ``N``; a ciphertext holds
one component per instance, a key the instance keys of ``D t + 1`` of them.
The constructor refuses a setting whose public key, ciphertext or key exceeds
``max_bytes`` or whose setup, encryption or decryption exceeds
``max_group_ops`` scalar multiplications, naming the numbers;
:meth:`~pyfe4ai.schemes.bcfe.gvw12_ristretto255.BCFEGVW12Ristretto255KeyGenerator.estimate` gives them
before setup. ``python benchmarks/run.py bcfe-gvw12`` in a source checkout
measures the toy
circuits of the benchmark at several ``q`` and ``stat_param``.

.. automodule:: pyfe4ai.schemes.bcfe.gvw12_ristretto255
   :members:
   :inherited-members:

.. automodule:: pyfe4ai.schemes.bcfe.gvw12_ristretto255_adaptive
   :members:
   :inherited-members:

The construction (parameters, arithmetization, shares, the Sec. 4.3
instance) and the shared classes are internal:

.. automodule:: pyfe4ai.schemes.bcfe._gvw12
   :members:

.. automodule:: pyfe4ai.schemes.bcfe._gvw12_base
   :members: encrypt_with, parse_pp, ParsedPublicParameters, GVW12KeyGeneratorBase, GVW12CryptoBase

.. automodule:: pyfe4ai.core.formats.gvw12
   :members:

Garbled Circuits over ristretto255
----------------------------------

.. automodule:: pyfe4ai.schemes.bcfe.gc_ristretto255
   :members:
   :undoc-members:

Hybrid Labels (ML-KEM-768)
--------------------------

.. automodule:: pyfe4ai.schemes.bcfe.gc_mlkem
   :members:

Circuits
--------

.. automodule:: pyfe4ai.circuits
   :no-members:

Circuit
^^^^^^^

.. automodule:: pyfe4ai.circuits.circuit
   :members:
   :undoc-members:

Builder
^^^^^^^

.. automodule:: pyfe4ai.circuits.builder
   :members:
   :undoc-members:

Layouts
^^^^^^^

.. automodule:: pyfe4ai.circuits.layout
   :members:
   :undoc-members:

Library Circuits
^^^^^^^^^^^^^^^^

.. automodule:: pyfe4ai.circuits.library
   :members:
   :undoc-members:

Bristol Fashion
^^^^^^^^^^^^^^^

Circuits of other tools come in through
:func:`~pyfe4ai.circuits.bristol.from_bristol`, the caller marking which
input values are key wires; :func:`~pyfe4ai.circuits.bristol.to_bristol`
writes any circuit out, so that other tools can evaluate or garble it. The
tests cross-check the builder and the garbler on standard circuits written
from their textbook constructions (an adder, a comparator, a multiplier).

.. automodule:: pyfe4ai.circuits.bristol
   :members:

Base Classes
------------

.. automodule:: pyfe4ai.core.circuit_base
   :members:
   :undoc-members:

Serialized Objects
------------------

.. automodule:: pyfe4ai.core.formats.garbled
   :members:

Slot Store
----------

.. automodule:: pyfe4ai.schemes.common.slots
   :members:
   :undoc-members:
