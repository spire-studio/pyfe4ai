# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (pre-1.0: minor bumps may break
compatibility).

## [Unreleased]

### Changed — texts on the installation from PyPI

- The README and *Upgrading* name the command for an upgrade,
  `pip install --upgrade pyfe4ai`.
- *Installation* says where the files on PyPI come from, and that the
  examples, benchmarks and tools are in the repository, not in the package.
- *Environment variables* says that `PYFE4AI_NO_NATIVE` and `PYFE4AI_ABI3` act
  only when `pip` builds the package.
- The project page has the install command on its first screen.

### Added — the film and a Chinese project page

- The project page shows the film “One key” (1:41, English and Chinese), a
  section on why only the sum is opened, and the result of the training run in
  the film: `examples/ml_fl_training_breast_cancer.py`.
- `site/zh/` is the project page in Chinese. `tools/gen_site_zh.py` writes it
  from the English page and `tools/site_zh.txt`; a test keeps the two in step.

### Changed — texts of the project page

- The questions about a key are “Who can read it?” (it was “What must
  match?”), “Who must take part?” and “What does it open?”, also on the social
  card. The examples are three hospitals, and the sum has no weights.
- The picture of threshold decryption shows each server using its own part of
  the key. The parts are never put together.
- In the light colours, the block behind “f(x)” in the headline is drawn around
  the letters. It sat too low, and the brackets stood out above it.
- The titles of all sections have one size. There were four, and most were
  larger than the headline of the page.

### Changed — Chinese name

- The Chinese name of the library is 掌灯; `assets/branding/lockup-zh.svg` and
  `lockup-zh-dark.svg` show “掌灯 · 可控密态计算库”.

## [1.0.1] — 2026-12-26

The first release on PyPI: `pip install pyfe4ai`. No scheme, key, record or
result differs from 1.0.0, and the native code is the same.

### Added — binary wheels

- Wheels with the Rust extension for Linux (x86-64 and ARM64, glibc 2.28 or
  later) and macOS (Apple silicon and Intel), one per platform for CPython
  3.10 and later, and a source distribution. Without a Rust toolchain the
  source distribution installs too, without the extension. Windows is not
  tested. `docs/install.rst` lists what each platform gets.
- `.github/workflows/wheels.yml` (a draft until now) builds them, runs the
  full suite on every wheel, and uploads only when asked to and approved;
  `tools/check_dist.py` looks through the files first, and
  `tools/smoke_test.py` runs the README's programs on an installed package.

### Fixed — the extension on CPython 3.14 and later

- Installed from source on CPython 3.14 or later, the package silently had no
  Rust extension: the version-specific build uses a C API function that is no
  longer there. `setup.py` and `tools/build_rust.py` now build for the stable
  ABI on these versions, as the wheels do. Free-threaded builds of CPython get
  no extension, and no attempt to build one.
- The source distribution has all files of the Rust tests.

### Fixed — draws in a signal handler on CPython 3.14

- On CPython 3.14 a program could hang when a signal handler drew from an
  `XofRandom` (the seeded bit source of `pyfe4ai.primitives.sampling`) while
  the main program drew from one: this version runs handlers right after a
  `with` statement has taken its lock, and the handler then waited for the lock
  of the code it had interrupted. The lock is reentrant now, and the order of
  the steps under it keeps two draws from ever using the same block. The
  numbers drawn are the same.

### Changed — packaging and texts

- The license metadata is the SPDX expression `Apache-2.0` with the license
  files (PEP 639; building from source needs setuptools 77 or later). The
  classifiers name Python 3.10 to 3.15, Linux and macOS, and *Beta* instead of
  *Alpha*: the stable tier has had its compatibility promise since 1.0.0.
- The notice for a missing extension, and the errors of the pairing schemes
  without it, name the wheels; the notice gives the factor of the current
  measurements, 5 to 40 (it was 5 to 35).
- Two references of the scheme table are exact now: `mife/fh_ipe_pairing` is
  ACFGU18 Fig. 18, the instantiation of the generic Fig. 12, and
  `mcfe/fh_multi_ipe_pairing` is Sec. 4.2, Fig. 1 of the TCC 2021 paper
  AGT21b (Sec. 6.2 of its full version).
- The links of the README are absolute, so that they work on PyPI too.
- The workflows use current versions of their actions.

### Changed — social card

- The social card (`assets/branding/social-card*`, the Open Graph image of the
  project page) follows the design of the 1.0 project page: a key opens f(x)
  in a block of ciphertext.

## [1.0.0] — 2026-12-25

### Added — bounded-key FE (experimental)

- **`bcfe/gc_ristretto255`** (`BCFEGCRistretto255`,
  `BCFEGCRistretto255KeyGenerator`, `BCFEGCRistretto255Config`; new family
  `bcfe`, capability `bounded_keys`; status *experimental*, fidelity
  *adapted*): FE for a public boolean circuit `C(w, x)`, one slot per issued
  function (SS10 Sec. 3.3 with the guard bit of Sec. 3.2), half-gates garbling
  (ZRE15) and hashed-ElGamal labels over ristretto255; keys issued by the
  authority (`issue_key`) or made by their holder (`key_holder(pp).request`,
  `authorize`, `finish` with SS10's CheckAuth), an issuance policy,
  deduplication per requester, the cap `max_keys`, `encrypt(x, slots=...)`;
  records in `pyfe4ai.core.formats.garbled`, the append-only slot store in
  `pyfe4ai.schemes.common.slots`; examples `bcfe_credit_scoring.py` and
  `bcfe_holder_generated_keys.py`.
- **`pyfe4ai.circuits`** (imported by `import pyfe4ai`): `Circuit` (canonical
  encoding, digest, `guard()`, `stats()`, plain evaluation), `Builder`
  (constant folding, word arithmetic, Booth multiplication, comparisons, ReLU,
  argmax), key, data and output layouts, and the library circuits
  `linear_threshold`, `linear_score`, `mlp` and `argmax_scores`.
- **Backend operations** `gc_garble`, `gc_evaluate`, `bcfe_new_slot`,
  `bcfe_place_slot`, `bcfe_unselected_ok`, `bcfe_encrypt_slot` and
  `bcfe_decrypt_slot`: the Python reference (`pyfe4ai.primitives.garbling`,
  `pyfe4ai.primitives.bcfe_kem`) and the native implementation give the same
  bytes (known-answer tests); the native one draws its randomness from the
  operating system and wipes `Delta`, the seeds, `r` and the labels.
- **Benchmark** `python benchmarks/run.py bcfe`: gate statistics, slot and
  ciphertext-component sizes and the median times of issuing, encrypting and
  decrypting one slot, per library circuit and data-wire mode.
- **Security caveats** (`docs/security.rst`, "Bounded-key FE"): IND security in
  the random-oracle model under strong DH, by the project's own argument
  (reviewed internally twice; no external review); total issuance bounded by
  `max_keys`, not the collusion bound of GVW12 / AV19; keys decrypt only
  ciphertexts made after their slot; the key holder learns its `w`; classical
  security only; honest encryptor assumed; requester ids must be authenticated
  by the caller; the issuance policy is not cryptographic access control;
  public parameters trusted as distributed; not constant-time.

### Added — threshold key issuance and identity directory (experimental)

- **`pyfe4ai.ac`: identity directory (experimental).**
  `IdentityKeyCentre` runs one `sife/fullysec_ring_lwe` instance per identity
  (shared parameter record, independent secrets) and publishes a directory of
  the identities' encryption keys; `IdentityDirectory` checks a directory
  (and, given `expected_digest`, that it is the expected one), encrypts
  vectors and ndarrays for an identity and decrypts with that identity's keys.
  Ciphertexts and keys carry the identity and the digest of its entry, and
  decryption refuses (`FEKeyError`) a mismatch. Records in
  `pyfe4ai.core.formats.identity`, format id
  `IDENTITY_DIRECTORY_VERSION`. The key centre holds every identity's master
  key, ciphertexts name their identity, and there is no revocation. Keep one
  key centre object: it refuses `copy`, `deepcopy` and pickle.

- **Threshold key issuance for `sife/cp_ab_pairing` (experimental),
  capability `distributed_keygen`.** `SIFECPABPairingDealer` shares the
  master key among `s` key servers and hands each its share once;
  `SIFECPABPairingKeyServer.issue(request, authenticated_requester)` answers with a masked
  partial key after its operator's approval rule, which sees the whole
  request (weights included) and the authenticated requester;
  `SIFECPABPairingKeyCombiner` builds requests and checks the product of
  `t` partial keys with pairings before returning an ordinary key. Public
  parameters, ciphertexts and decryption are unchanged. Requires
  authenticated, confidential channels between requester and servers. Records
  in `pyfe4ai.core.formats.keyissue`. Dealers and key servers refuse `copy`,
  `deepcopy` and pickle.
- **Examples** `sife_cp_ab_pairing_keyissue_demo.py` and
  `ac_identity_directory_minimal.py`.

### Documentation — threshold key issuance and identity directory

- Security: threshold key issuance, its conditions and limits; the identity
  directory's guarantees and limits.

### Added — multi-authority attribute-based IPFE (experimental)

- **`sife/ma_ab_pairing`** (`SIFEMAABPairing`, `SIFEMAABPairingKeyGenerator`,
  `SIFEMAABPairingConfig`, with `SIFEMAABPairingAuthority` and `collect_keys`;
  status *experimental*, fidelity *adapted*, capability `access_control`): the
  decentralized multi-authority attribute-based IPFE of DP23 Sec. 5 (small
  universe) with the repair of Wang (ePrint 2026/2642, a preprint), App. A.3;
  static IND-CPA (Wan26 Thm. 4) from asymmetric DBDH in the random oracle
  model, on BLS12-381 only. DP23 as published is broken (Wang). The global
  parameters hold no secret; each attribute has an authority of its own,
  which issues deterministic keys for an identity `(gid, u)`. Both are inputs
  of H3, so keys of one GID for different `u` do not combine; the index list
  is fixed to `(1, ..., eta)` and H3 takes it too (the paper's H3 does not),
  for a later version with other index lists. A ciphertext holds `eta (1 + l d)` GT elements: not for
  federated learning. Records `MAAB*` in `pyfe4ai.core.formats.pairing`,
  marker `ma_ab_hash` (`pyfe4ai.core.versions.MA_AB_HASH`).

### Documentation — multi-authority attribute-based IPFE

- Security: a section on `sife/ma_ab_pairing`, what Wan26 Thm. 4 covers and
  what it does not (static model only, one key tuple per identity, GIDs and
  authority public keys to be authenticated, not for FL); the DP23 entry
  points to it. Threat model, choosing a scheme, the audit package (group B),
  README, SECURITY.md and the project page list it.

- Security, *Further IPFE constructions not provided*: DP23 and DKW21b are
  broken as published (Wang, ePrint 2026/2642, a preprint, with a repair; the
  authors' errata confirm it), and what the library provides instead; AGT21b
  Sec. 3 refers to the full version, whose Theorem 5.2 has sketched
  reductions and no prime-order construction.

### Tests — multi-authority attribute-based IPFE

- `tests/sife/test_ma_ab_pairing.py`: a regression test of the repair against
  the published attack; the zero sharings cover the padded columns; the
  hash inputs as bytes and a known answer; refusals of policies, gids, keys of
  two identities and objects of another setup.

### Changed — performance: BLS12-381 G1 decoding

- **G1 decoding on BLS12-381** takes a square root of its own (a sliding
  window over the fixed exponent `(p + 1) / 4`: 82 multiplications instead of
  229, with as many squarings). It accepts exactly the encodings arkworks
  accepted and gives the same points (compared with arkworks on valid, edited
  and random inputs, and with the 1.0 build on the records of every pairing
  scheme), so records and results are unchanged. Every G1 decoding of every
  pairing scheme uses it: on an M4 Max, one thread, a decoding takes 36.8
  instead of 40.1 us, and a decryption of `sife/cp_ab_pairing` at `eta = 1000`
  41.6 instead of 45.0 ms (`sife/kp_ab_pairing`: 47.1 instead of 50.5 ms).

### Added — pairing kernels over encoded G1 points

- **Pairing kernels over encoded G1 points** (BLS12-381, no caller yet):
  `pair_encoded` (rows of 48-byte encodings, optionally completed by a product
  of powers of masks, paired over prepared G2 points in one call; `check=False`
  leaves out the subgroup check of points used only in that product),
  `g1_encodings`, and the Miller-loop shares `miller_encoded`, `miller_mul` and
  `miller_final`, in `pyfe4ai.primitives.pairing.pairing_backend`
  (`encoded_pairing(group)` tells whether a group has them). See "Kernels over
  encoded G1 points" in `docs/threading.rst`.

### Added — stable-ABI build and third-party notice

- **A stable-ABI build of the Rust extension** (opt-in):
  `PYFE4AI_ABI3=1 pip install .` or `python tools/build_rust.py --abi3`
  builds `pyfe4ai/_rust_native.abi3.so` (`.pyd` on Windows), one library for
  every CPython from 3.10 on (cargo feature `abi3`, PyO3's `abi3-py310`), and
  `pip wheel` then makes a `cp310-abi3` wheel. The version-specific build
  stays the default and is unchanged. The stable ABI lacks some CPython
  calls the extension uses; `rust/native` has a fallback for each that gives
  the same values (decimal ciphertext text in and out, the Python ints of
  the wide Gaussian sampler). Cost against the default build (M4 Max, one
  thread): the JSON aggregator of `mcfe/ring_lwe` about +3 % (C API calls
  per decimal string), the wide sampler (sigma = 2^200) +2 % (rounded) and
  +4 % (FACCT) (a `bytes` object and a call of
  `int.from_bytes` per sample); the binary ciphertexts, the threshold,
  dense-LWE, ristretto255 and pairing schemes and the narrow samplers within
  about 1-3 %.
- **`NOTICE-THIRD-PARTY`**: the licenses of the Rust crates linked into the
  extension (MIT, Apache-2.0 or BSD-3-Clause), in every wheel and the sdist;
  `tools/third_party_licenses.py` regenerates it offline from
  `rust/native/Cargo.lock` (`--check`: whether it is current).

### Added — ACGU20 Sec. 3.2 and Sec. 6, NPP22 Sec. 4 adaptive (experimental)

- **`sife/cp_ab_pairing_adaptive`** (`SIFECPABPairingAdaptive`,
  `SIFECPABPairingAdaptiveKeyGenerator`, `SIFECPABPairingAdaptiveConfig`;
  status *experimental*, fidelity *adapted*, capability `access_control`): the
  adaptively secure ciphertext-policy attribute-based IPFE of ACGU20 Sec. 3.2
  (Fig. 7) with the function encoding of App. C.4 for read-once span programs,
  over BLS12-381 (SXDH). AD-IND by Thm. 3.6, one challenge ciphertext (several
  by a hybrid); no simulation security. A defect of the published
  construction is known (the details will be published once the authors
  have been notified). Keys hold
  `5 + 2 copies` elements of G2 (`copies` those of the key's labels),
  ciphertexts `2 + 3 eta (rows + 1)` and the public parameters
  `5 + 3 eta (max_columns + universe slots)` elements of G1,
  so it is for small `eta`; a decryption's discrete log has a base of its own,
  and `eta * bound_x * bound_y` is limited to `2^36`. No threshold key
  issuance, no offline phase. Records `CPABAdaptive*` in
  `pyfe4ai.core.formats.pairing`; example
  `sife_cp_ab_pairing_adaptive_minimal.py`.
- **`mife/cp_ab_pairing`** (`MIFECPABPairing`, `MIFECPABPairingKeyGenerator`,
  `MIFECPABPairingConfig`; status *experimental*, fidelity *adapted*,
  capability `access_control`): the multi-input transformation of ACGU20
  Sec. 6 (Fig. 13) over `sife/cp_ab_pairing`, one policy per slot fixed at
  setup (option `policies`), slots sharing `g1` and `g2`, a key refused when a
  slot's attributes fail its policy (Fig. 13). SEL-IND (Thm. 6.3 with the
  SEL-SIM of Thm. 3.2) when every honest slot of a key has a ciphertext.
  Sec. 3.2 cannot replace Sec. 3.1 inside: its decryption base differs per
  ciphertext and key, and it has no public `Add`.
  **No labels**: a key combines ciphertexts of different rounds, so it is not
  for federated aggregation (the ML adapter refuses it, as every MIFE).
  Records `MIFECPAB*`; example `mife_cp_ab_pairing_minimal.py`.
- **`sife/kp_ab_pairing_adaptive`** (`SIFEKPABPairingAdaptive`,
  `SIFEKPABPairingAdaptiveKeyGenerator`, `SIFEKPABPairingAdaptiveConfig`;
  status *experimental*, fidelity *faithful*, capability `access_control`):
  NPP22 Sec. 4 Fig. 1 *with* the boxed components, the version that Thm. 7
  proves adaptively IND-CPA secure from SXDH (one challenge ciphertext,
  several by a hybrid). The stable `sife/kp_ab_pairing` stays the selective
  version. The boxes give the dual bases `eta + 7` and `eta + 3` dimensions:
  a ciphertext of `m` labels holds `m c (eta + 7) + 2 eta + 3` elements of G1 (`c = max_copies`),
  a key for `r` rows `r (eta + 7) + eta + 3` of G2, so it is for small `eta`.
  A label on several rows of a policy takes one copy per row, an
  attribute of its own (`max_copies`, default 1: a repeated label is refused
  unless configured; a ciphertext carries every copy of its labels).
  Only the three rows of each basis that the scheme uses are drawn
  (`pyfe4ai.primitives.pairing.dpvs.dual_rows`, with their joint
  distribution in a random dual pair, checked by enumeration over small
  fields). Threshold key issuance: see the next entry. Records `KPABAdaptive*`.
- **Threshold key issuance of `sife/kp_ab_pairing_adaptive`**
  (`pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue`:
  `SIFEKPABPairingAdaptiveDealer`, `SIFEKPABPairingAdaptiveKeyServer`,
  `SIFEKPABPairingAdaptiveKeyCombiner`; capability `distributed_keygen`,
  experimental): `s >= 2 tau + 1` key servers hold Shamir shares of the basis
  vectors of the master key, derive shares of each key's randomness by
  pseudorandom secret sharing from the request digest, and any `2 tau + 1` of
  them issue a key with local products and zero-sum masks, without messages
  between servers. No `t`-of-`s` linear issuance as for `sife/cp_ab_pairing`
  is offered: one in which a server holds the basis exponents, or in which
  the randomness is known, is broken (whoever holds the exponents relabels
  keys; whoever knows the ratio of two rows' randomness forges rows), and the
  other linear designs examined have no security argument. Against at most `tau` servers and any number of users,
  corrupted before setup (servers possibly malicious), the scheme's adaptive
  IND security is inherited (the project's own argument, reviewed and
  checked again inside the project); it needs a trusted dealer, mutually
  authenticated confidential channels and an approval rule that decides on
  the policy and `y`. Availability needs `s >= 3 tau + 1`; at most 10 servers
  (PRSS keys). The combiner checks the key with pairings. The combined key is
  the scheme's `KPABAdaptiveFunctionalKey`.
  Records `KPABKeyServers`, `KPABKeyServerShare`, `KPABKeyRequest`,
  `KPABPartialKey` (`pyfe4ai.core.formats.keyissue`), experimental.
- **Policy-gated inference** in the ML adapter: `encrypt_features(...,
  policy=)` and `compute_linear(..., attributes=)` for
  `sife/cp_ab_pairing_adaptive`, `encrypt_features(..., attributes=)` and
  `compute_linear(..., policy=)` for `sife/kp_ab_pairing_adaptive`; every
  other scheme refuses both arguments.
  Example `ml_inference_policy.py`; `docs/api/ml.rst` lists the schemes the
  adapter does not serve and why.
- Known-answer fixtures of the three schemes (`tests/sife/kat/acgu20_kat.py`:
  the records of seeded runs and their results, checked byte for byte).

### Changed — ACGU20 and NPP22 adaptive schemes

- `sife/cp_ab_pairing` has two internal helpers (setup with given generators,
  the decryption target before the discrete log) that `mife/cp_ab_pairing`
  uses; its behaviour, API, options and records are unchanged.
- `pyfe4ai.schemes.common.kp_ab.attribute_pairs` takes the dimension of `F`
  (default 8, as before).

### Added — multi-client attribute-based unbounded IPFE (DMPT25)

- **`mcfe/ab_uipfe_pairing`** (`MCFEABUIPFEPairing`,
  `MCFEABUIPFEPairingKeyGenerator`, `MCFEABUIPFEPairingConfig`; capability
  `access_control`; status *experimental*, fidelity *faithful*): DMPT25
  (ePrint 2025/423) Sec. 6.1 over Secs. 5.1 and 4.1, with the slotted IPFE of
  LL20 App. A Construction 52, `k = mbar = 1` (SXDH, standard model). Each
  client encrypts a vector of any length (up to `max_dim`) for a set of
  attributes of its own; a key for a policy and weights on any indices of each
  client's vector opens the weighted sum when every client's set satisfies the
  policy. Records in `pyfe4ai.core.formats.ab_uipfe`, the exponent layer in
  `pyfe4ai.schemes.common.ab_uipfe`; the decryption checks the weights and the
  index or attribute of every key vector against the public slots the key
  shows. A client encrypts once under a label: its crypto object refuses a
  second encryption under a label. Known answers in
  `tests/mcfe/kat/ab_uipfe_v1.json`.
- **ML adapter:** `encrypt_gradient(..., attributes=)` and
  `aggregate_gradients(..., policy=)` take `mcfe/ab_uipfe_pairing`, with a set
  of attributes per client, each of which must satisfy the policy before a key
  is issued; example `ml_fl_aggregation_policy_uipfe.py`.

- **`mife/ab_uipfe_pairing`** (`MIFEABUIPFEPairing`, experimental): DMPT25
  App. A.1, the weak multi-input version (no labels; its theorem is stated
  for legitimate keys); not for federated learning, no ndarray helpers.
- **`mcfe/uipfe_pairing_decentralized`** (`DecentralizedMCFEUIPFEPairing`,
  experimental): DMPT25 Sec. 7.1, dynamic decentralized unbounded IPFE with
  the all-or-nothing encapsulation of CDSGPP20 Sec. 5.2 and a Diffie-Hellman
  NIKE: parties issue key shares for any user set of registered parties;
  20 group elements per coordinate. Known answers in
  `tests/mcfe/kat/uipfe_dd_v1.json`.

### Security — DMPT25

- The published security arguments of DMPT25 (Thms. 8 to 10) do not cover
  the constructions as printed; the details will be published once the
  authors have been notified (`docs/security.rst`). The three schemes are
  registered as *experimental*.

### Changed — bounded-key FE: signed slot lists (`bcfe_version` 2)

- **The slot list of `bcfe/gc_ristretto255` is signed.** `setup()` draws an
  Ed25519 key for the instance (RFC 8032; `signing.json` in the authority's
  directory, mode `0o600`) and binds its public key (`authority_vk`) and the
  signature scheme (`sig`, `"ed25519-v1"`) into the setup digest; every
  `get_public_parameters()` signs the setup digest, the slot list version and
  the pp digest (`slot_list_signature`). Every reader verifies the signature
  under the key the public parameters carry (strict: `S < L`, canonical
  encodings, a key of the prime-order subgroup): integrity; only a pinned key
  authenticates the list. Whoever holds `signing.json` can sign a slot of its
  own: keep it like the master key.
  The key generator's `verification_key` is the key encryptors pin.
- **Encryptors pin the authority's key.** New crypto options `authority_vk`,
  `security_profile` and `min_slot_list_version`: with a pinned key `encrypt`
  refuses an unsigned list, another key's list, an older list than the object
  already used (rolled back) and one that does not extend it (forked), the
  object's history advancing only after an encryption succeeded; an unknown
  crypto option name is refused (`FEConfigError`); without
  one, `security_profile="standard"` refuses to encrypt (`FEConfigError`) and
  `"toy"` warns (`FESecurityWarning`). This mitigates the forged-slot-list
  threat (a slot whose secret keys the forger knows received `x`).
- **Records:** `bcfe_version` 2 (new fields `sig`, `authority_vk`,
  `slot_list_signature`; `pyfe4ai.core.versions.BCFE_SIG`,
  `BCFE_VERSIONS_READ`). Version 1 records are still read: their keys decrypt
  their ciphertexts, a version-1 instance reopens and issues, and an
  encryption to its unsigned list is refused under `standard` or with a pinned
  key and warns under `toy`. An instance writes one version in all its
  records; a record of the other version is refused.
- **Backend operations** `ed25519_public_key`, `ed25519_sign` and
  `ed25519_verify` (Python reference `pyfe4ai.primitives.ed25519`; native on
  curve25519-dalek and the core's SHA-512, byte-identical, constant-time for
  the secret scalar and nonce); RFC 8032 test vectors and a known answer
  computed with an independent implementation.

### Added — bounded-key FE: labels also under ML-KEM-768 (`bcfe/gc_mlkem`; hybrid, not proved post-quantum)

- **`bcfe/gc_mlkem`** (`BCFEGCMLKEM`, `BCFEGCMLKEMKeyGenerator`,
  `BCFEGCMLKEMConfig`; *experimental*, *adapted*): `bcfe/gc_ristretto255`
  with a hybrid label KEM (`kem = "ristretto255-mlkem768-hybrid-v1"`):
  every position holds a ristretto255 point and an ML-KEM-768 key (FIPS 203),
  every label is encrypted under both, the mask a random oracle of the two
  shared secrets and the ML-KEM ciphertext, so labels stay hidden if either
  strong DH or ML-KEM-768 holds. Designed against harvest now, decrypt later,
  not proved post-quantum: the argument is in the classical random-oracle
  model, and the 128-bit labels and slot secrets cap a quantum search at about
  2^64 steps; the slot list stays signed with Ed25519. Unselected ML-KEM keys
  are hashed to a uniform `t` (h'). In h2, the holder's points and ML-KEM keys
  must each be pairwise distinct. Issuance (h1, h2), the cap, the signed slot list, the
  records and the ML adapter are shared with `bcfe/gc_ristretto255` (the
  scheme module now takes a `LabelKem` profile; `gc_ristretto255`'s bytes are
  unchanged). Per position: 1216-byte entries, 1104-byte label ciphertexts,
  96-byte secrets.
- **ML-KEM-768**: `pyfe4ai.primitives.mlkem` (Python reference, checked
  against vectors of OpenSSL 4.0.3) and the native one on the `ml-kem` crate
  0.3.4 (RustCrypto; new dependency of the extension, with its dependencies,
  MIT/Apache-2.0; the extension now needs Rust 1.87). Backend operations
  `mlkem768_keygen` / `encaps` / `decaps` and `bcfe_hybrid_*`, byte-identical.
- `pyfe4ai.ml.CircuitModel` and `ModelInputEncryptor` run on either bcfe
  scheme; `run.py bcfe --kem mlkem` times the hybrid.

### Added — bounded-key FE: ML inference adapter and Bristol Fashion circuits

- **`pyfe4ai.ml.CircuitModel`** and `issue_model_key`, `request_model_key`,
  `encrypt_model_input`, `predict`, `EncryptedModelInput`
  (`pyfe4ai.ml.circuit_inference`): encrypted inference of small models with
  `bcfe/gc_ristretto255`, the key being the model. Logistic regression
  (decision), linear classifier (argmax over `k` classes) and a network with
  one hidden ReLU layer (decision or argmax); float weights and features are
  rounded to fixed point (`frac_bits`, refused or `clip=True` when they do not
  fit; the message names the element, never the value); `predict_plain`
  computes the same fixed-point model in the clear and `sizes()` gives the
  bytes per slot. The authority, the model owner and the data owner are
  separate parties; the data owner pins the authority's key, and a
  long-lived `ModelInputEncryptor` keeps the slot list's history (rolled-back
  and forked lists refused across encryptions). The model's kind and scales
  are part of the circuit description, so public parameters of other scales
  are refused. Limits are documented, among them that predictions are not
  authenticated (a dishonest data owner can force any class), that crafted
  weights or several slots read features out (only the authority sees and
  vets the weights), that the authority can always obtain the predictions,
  and: about 1.1 MB per slot for a 100-feature logistic regression
  (16-bit), about 295 MB for a 784-128-10 network (8-bit), no function privacy, keys
  before data, honest encryptor, every selected slot gets a prediction, and
  not for federated aggregation (`FESchemeWrapper` refuses `bcfe` and points
  to the adapter). Example `bcfe_ml_inference.py`.
- **`pyfe4ai.circuits.mlp_argmax`**: one hidden ReLU layer, then the argmax
  of `k` output scores (`mlp` shares its hidden layer; its circuits are
  unchanged, digest for digest).
- **Bristol Fashion import and export** (`pyfe4ai.circuits.bristol`:
  `from_bristol`, `to_bristol`, `parse_bristol`): XOR, AND, INV, EQ, EQW and
  MAND; the caller marks the key input values (`key_inputs`), `bit_order`
  says how a value's wires hold its bits; constants and copies are folded by
  the builder, a constant output is refused; the parser is strict and bounded
  for untrusted files (one line at a time, the header first, at most
  `max_gates` gate lines, 2^22 by default). Library circuits round-trip digest for digest; the
  tests cross-check the builder and the garbler (both backends, both
  data-wire modes) on an adder, a comparator and a multiplier written from
  their textbook constructions.

### Added — stateless bounded-collusion FE (GVW12), experimental

- **`bcfe/gvw12_ristretto255`** (`BCFEGVW12Ristretto255`,
  `BCFEGVW12Ristretto255KeyGenerator`, `BCFEGVW12Ristretto255Config`; new
  capability `bounded_collusion`; status *experimental*, fidelity *adapted*):
  the bounded-collusion FE of GVW12 Sec. 5 over single-key instances of SS10
  Sec. 3.3 (the slot of `bcfe/gc_ristretto255`, with both secret keys of every
  position derived from a master seed): a stateless authority, any number of
  keys, a coalition of at most `q` keys learns only its outputs (per coalition,
  chosen independently of the key sets of other keys);
  (q, many)-NA-SIM with the keys issued before the ciphertexts.
- **`bcfe/gvw12_ristretto255_adaptive`** (`BCFEGVW12Ristretto255Adaptive`, ...):
  the same over GVW12 Sec. 4.3 instances (the whole garbling under the
  non-committing bit encryption of Sec. 4.1); (q, one)-AD-SIM and
  (q, many)-AD-IND, keys before or after the ciphertexts.
- Both: circuits of data degree at most 16, evaluated on polynomial shares in
  `GF(2^k)` (`pyfe4ai.primitives.gf2k`); parameters from `q`, the degree and
  `stat_param` with exact bounds in place of GVW12's Lemma B.1; deterministic
  keys (a PRF on `w`); the options `q`, `stat_param` (at least 128 under
  `standard`), `data_wires`, `max_bytes` and `max_group_ops` (refusals before
  setup, with the sizes; `estimate()` gives them); records in
  `pyfe4ai.core.formats.gvw12`, markers in `pyfe4ai.core.versions`
  (`check_gvw12_markers`; the records' `bcfe_version` is `GVW12_BCFE_VERSION`
  = 1, independent of the version 2 of the signed slot lists); the benchmark command `bcfe-gvw12`. Reference
  prototypes: not for federated learning (no ML adapter; `FESchemeWrapper`
  refuses them), see the security page.

### Added — lattice identity-based IPFE (experimental, toy only)

- **`sife/ib_lwe`** (`SIFEIBLWE`, `SIFEIBLWEKeyGenerator`, `SIFEIBLWEConfig`;
  status *experimental*, fidelity *adapted*): identity-based inner-product FE
  from LWE, ACGU20 Sec. 4 (GPV IBE + ALS, AD-IND in the random-oracle model).
  `Z_id` derived from a PRF key of the master key; widths and min-entropy by
  the project's own estimate; ciphertexts name their identity unless
  `anonymous=True`. Toy parameters only: `standard` refuses
  it with the 128-bit sizes (public key 4.2–18 GB, ciphertexts 3.8–11 MB).
  Records in `pyfe4ai.core.formats.ib_lwe`; example `sife_ib_lwe_minimal.py`.
- **`pyfe4ai.primitives.sampling_center`**: the discrete Gaussian
  `D_{Z,sigma,c}` with an arbitrary centre (widths 2.25–6.25, centres with 64
  fractional bits), the isochronous rejection sampler of Falcon's
  `SamplerZ`; about 2^-120 per sample.
- **`pyfe4ai.primitives.lattice.trapdoor`**: MP12 gadget trapdoors (the
  computational trapdoor for a prime `q`), Klein's sampler over the gadget
  lattice and SamplePre with the convolution perturbation;
  **`pyfe4ai.primitives.lattice.ib_lwe_params`**: the parameters of ACGU20
  Sec. 4 and the 128-bit sizes.
- **Backend operations** `gaussian_center` and `trapdoor_preimage`, native in
  `rust/core` (`gauss_center`, `mp12`: no branch, memory access or division on
  secret values; on an Apple M4 Max the sampler's time still depends slightly on
  the values drawn, see *Side channels*) and
  `rust/native` (`lattice`): the same samples and preimages as the Python
  reference for a given `XofRandom`; `ct_dudect` targets `center_trial` and
  `center_null`.

### Added — lattice identity-based unbounded IPFE (experimental, toy only)

- **`sife/ib_unbounded_lwe`** (`SIFEIBUnboundedLWE`,
  `SIFEIBUnboundedLWEKeyGenerator`, `SIFEIBUnboundedLWEConfig`; status
  *experimental*, fidelity *adapted*): identity-based unbounded inner-product
  FE from LWE, CT26 Sec. 5 (Cini and Tairi, ePrint 2026/062, a preprint;
  strict: a key decrypts its identity and its length only), vectors of any
  length up to `max_length`. No security proof: the published security
  argument does not cover the construction as printed (the authors were
  notified on 2026-12-21). Explicit constants for
  the paper's `O(.)` and `lambda^omega(1)`, with flooding at
  `2^-stat_param` (toy default 16); MP12 computational trapdoors padded to
  the leftover-hash bound; the width condition of ACGU20's Lemma A.4 for the
  inner ALS layer; identities hashed to 256 bits; the coins of the keys
  derived from a PRF key of the master key. Toy parameters only: `standard` refuses it (with flooding
  at 2^-128 the LWE of the proof needs n > 6144, public trapdoor blocks above
  1.2 TB and ciphertexts above 0.3 GB per coordinate); no ndarray helpers, and
  the ML adapter refuses it. Records in `pyfe4ai.core.formats.ib_unbounded_lwe`;
  parameters in `pyfe4ai.primitives.lattice.ib_unbounded_lwe_params`; example
  `sife_ib_unbounded_lwe_minimal.py`.
- `MP12Trapdoor` accepts moduli above `2^62` (the public block is then
  computed with Python integers; the outputs below `2^62` are unchanged).

### Added — lattice key-policy attribute-based IPFE (experimental, toy only)

- **`sife/kp_ab_lwe`** (`SIFEKPABLWE`, `SIFEKPABLWEKeyGenerator`,
  `SIFEKPABLWEConfig`; status *experimental*, fidelity *adapted*):
  key-policy attribute-based inner-product FE from LWE, PD21 Sec. 4 (Pal and
  Dutta, LATINCRYPT 2021; ePrint 2021/178) with the evaluation algorithms of
  BGG+14. A fixed universe of up to 64 labels (`universe`, required); a key
  for a monotone policy of `pyfe4ai.policy` (compiled to and/or gates of
  multiplicative depth at most `max_depth`) and weights `y` decrypts `<x, y>`
  of the ciphertexts whose labels satisfy the policy. The published
  security argument (Thm. 6) does not cover the construction as printed
  (the authors were notified on 2026-12-21); the project's own
  argument covers one policy (one compiled circuit) that accepts the
  challenge labels, with any number of its keys, and keys of two or more
  such policies are outside it. MP12 computational trapdoor with uniform
  padding columns for the leftover-hash steps; ACGU20's Lemma A.4 and
  min-entropy conditions for the final ALS step; `R_f` derived from a PRF
  key and `B_f`; noise widths in `kp_ab_lwe_params`. Toy
  parameters only: `standard` refuses it (with flooding at 2^-128 the LWE of
  the proof needs n of 5952 to 6144, the end of the estimator table, at
  depth 0 with small bounds, and beyond the table with larger bounds and
  from depth 1; a public trapdoor block above 200 GB and ciphertexts above
  60 MB per label); no ndarray helpers, and the ML adapter refuses it.
  Records in `pyfe4ai.core.formats.kp_ab_lwe`; parameters in
  `pyfe4ai.primitives.lattice.kp_ab_lwe_params`; example
  `sife_kp_ab_lwe_minimal.py`.
- `pyfe4ai.primitives.lattice.bgg_eval`: BGG+14's `Evalpk`, `Evalct` and
  `Evalsim` for boolean circuits (and, or, xor, nand, not), the compilation
  of monotone formulas to circuits, and exact products with bit
  decompositions for moduli of any size (int64 over 32-bit limbs).

### Added — identity-based IPFE over pairings (experimental)

- **`sife/ib_pairing`** (`SIFEIBPairing`, `SIFEIBPairingKeyGenerator`,
  `SIFEIBPairingConfig`; status *experimental*, fidelity *adapted*;
  capability `identity`): the transformation of ET25 Sec. 3 (AD-IND to
  AD-SIM) over the adaptively secure IPFE of ACGU20 Sec. 3.2 (Fig. 7) with the
  identity encoding of its App. C.1, in dimension `eta + 1`: ciphertexts of
  `(x, 0)`, keys of `(y, <r_id, y>)` with `r_id` from a SHAKE-256 PRF.
  AD-SIM for one challenge ciphertext in the standard model from SXDH and a
  PRF, the scheme of ET25 Sec. 1.2 and Table 1 (which state AD-SIM from SXDH
  with a loss linear in the keys); with identities hashed to `Z_p` the bound
  is `Adv <= Adv_PRF + Adv_CR + Adv_DDH(G1) + 4 Q Adv_DDH(G2) + (Q + 2) / p`,
  `Adv_CR` that of a collision of the identity map. The composition needs App. C.1 to meet Def. 3.5 over
  all of `Z_p` with `w0` revealed, which the papers do not state and the
  tests check; ET25 Thm. 1 is used for challenges of one identity only (Fig. 7
  does not hide identities). Identities mapped to `Z_p` by
  SHAKE-256; any asymmetric group; ciphertexts of `2 + 3 (eta + 1)` elements
  of G1 naming their identity; a discrete log with a new base per decryption
  (`eta bound_x bound_y` up to `2^36`); malleable, not authenticated; key
  escrow. Records `IBPairing*` in `pyfe4ai.core.formats.pairing`; marker
  `pyfe4ai.core.versions.IB_PAIRING_CONSTRUCTION`; example
  `sife_ib_pairing_minimal.py`.
- **`pyfe4ai.schemes.common.acgu20_fig7`**: the part of ACGU20 Fig. 7 that
  does not depend on the function encoding, shared by
  `sife/cp_ab_pairing_adaptive` (whose records and outputs are unchanged:
  its seeded known answers are reproduced byte for byte) and
  `sife/ib_pairing`.
- **`sife/ib_pairing_rom`** (`SIFEIBPairingROM`, `SIFEIBPairingROMKeyGenerator`,
  `SIFEIBPairingROMConfig`; status *experimental*, fidelity *adapted*; new
  capability `identity`): the identity-based inner-product FE of ET25 Sec. 5
  (Edamura and Takayasu, PKC 2025, ePrint 2025/398), `Pi_DBDH`. An encryptor
  needs the public parameters and an identity string (`encrypt(x,
  identity=...)`); a key for `(identity, y)` (credentials `identity`,
  `fusion_weight`) decrypts `<x, y>` of that identity's ciphertexts, and a key
  of another identity is refused (`FEKeyError`). AD-SIM for one challenge
  ciphertext in the random-oracle model with a tight reduction (ET25 Thm. 3).
  Moved from the paper's symmetric group to BLS12-381 with `H(id)`, `h2` and
  the keys in G1 and `g2^s`, `h1` in G2; the proof then needs DBDH-a12 (given
  `g1, g2, g1^a, g2^a, g1^b, g2^c`, `e(g1, g2)^(abc)` is pseudorandom), an
  assumption of our own reading, implied by DBDH with every exponent in both
  groups. One RFC 9380 `hash_to_curve` into G1 per coordinate of `H(id)`,
  inputs length-prefixed after the `pp_binding`; `r_id` from a SHAKE-256 PRF,
  so keys are deterministic per identity and `y`. Ciphertexts of one G2 and
  `eta + 1` GT elements, naming their identity; malleable, not authenticated;
  key escrow; BLS12-381 only. Records `IBPairingROM*` in
  `pyfe4ai.core.formats.pairing`; marker
  `pyfe4ai.core.versions.IB_PAIRING_ROM_CONSTRUCTION`; identity helpers in
  `pyfe4ai.schemes.common.ib_identity`; example
  `sife_ib_pairing_rom_minimal.py`.
- **ML adapter: identity-gated inference** for both schemes
  (`pyfe4ai.ml.inference.IDENTITY_SIFE`): `encrypt_features(...,
  identity=)` encrypts the features for an identity and `compute_linear(...,
  identity=)` issues the key of the weights for an identity; a key of
  another identity is refused (`FEKeyError`). Both calls require the
  argument for these schemes, which refuse `policy=` and `attributes=`;
  every other scheme refuses `identity=`. No aggregation path (single-input
  schemes). Example `ml_inference_identity.py`.
- Tests: known answers (seeded) of both; for `sife/ib_pairing_rom` the
  reduction to DBDH-a12 and the simulator of the last game of the proof run
  on real BLS12-381 elements through the library's decryption, and the attack
  on related hashes of the coordinates (a ciphertext alone gives `2 x_1 -
  x_2`) with its failure on the library's hashes; for `sife/ib_pairing`
  Def. 3.5 of the module's encoding by an exact rank test (with a control)
  and the simulator of ET25 Thm. 1 on real elements; identity refusals,
  fork; regression tests of the error types and of the wording of the
  claims.
- Docs: security (*Identity-based IPFE over pairings*), threat model, audit
  questions Q32 and Q33, choosing, README, `SECURITY.md`, project page,
  configuration page.

### Documentation — issues in published constructions

- *Issues in published constructions* (`docs/security.rst`, *Scheme
  status*): the issues the project found in NPP22, ET25, RD25, CT26 and PD21,
  each with its conclusion and what the library does. The authors were
  notified on 2026-12-21. The documentation gives no technical details.
- PD21 is cited as its LATINCRYPT 2021 version; the library follows ePrint
  2021/178 of 2021-02-21. RD25: the known defect concerns its uIPFE #1.

### Documentation — IPFE constructions not provided

- *Further IPFE constructions not provided* (`docs/security.rst`, formerly
  *Attribute-based IPFE not provided*) lists the two unbounded IPFE schemes
  in RD25 (its uIPFE #1, and the scheme of Dutta et al. as RD25 gives it; the
  original papers were not checked), which are not provided: a defect of
  uIPFE #1 as published is known. The entry for ACGU20 now points to
  `sife/ib_lwe` for its Sec. 4.
- The same list gives the reason CT26 Sec. 6 (attribute policies) is not
  provided: one key in total may decrypt the challenge. The entry for
  PD21 no longer says it admits a single key: its Thm. 6 is stated for one
  policy that accepts the challenge attribute, with any number of keys for
  that policy.

### Security — `mcfe/lwe_decentralized`: carry mask on the key shares (experimental)

- The clients' key-share contributions were sent over the integers (since
  0.3.0), so their decrypted sum revealed `floor(sum y_i s_i / q)` in every
  coordinate of the uniform part `s` of the keys: more than the functional
  key mod `q` that `mcfe/lwe` issues and from which our argument simulates
  the shares. No attack is known. The `s` part of each
  contribution is now reduced mod `q` and masked by `q rho_i`, as in
  `mcfe/ddh_decentralized`: `rho_i` lies below `2^(stat_param + bits(n))`
  (public parameter `mask_bits`) and is derived with SHAKE-256 from a new
  per-client key (`mask_key` in the encryption key) and `H(y)`. The short
  part `t` stays over the integers. The combined functional key is the same.
- The argument is our own, so the scheme moves from reviewed to experimental
  (ad-hoc): it leaves the stable tier, and its records leave the 1.0.0
  compatibility fixtures and the 0.5.0 prototype set.
- Encryption keys and public parameters of earlier versions are refused when
  deriving a key share (`FEKeyError`, `FESchemeError`): run the setup again.
  So are a mask key that is not 64 hex digits and a `mask_bits` other than
  `stat_param + bits(n)`.
  Ciphertexts and combined functional keys keep their format. The DCR
  modulus is sized for the masked contributions, so `toy` parameter records
  of earlier versions are regenerated.
- The carry-mask derivation of `mcfe/ddh_decentralized` moved to
  `pyfe4ai.schemes.mcfe.decentralize.carry_mask`, with the same output.

### Security — decentralized key shares: weights must name clients by their ids

- `mcfe/paillier_decentralized`, `mcfe/ddh_decentralized` and
  `mcfe/lwe_decentralized` (since 0.3.0): a client read its weight under its
  own id, but bound its key share to `H(y)`, a hash of the weights as JSON,
  whose keys are strings. For the integer id `1`, `{1: y}` and `{"1": y}`
  hash alike (so do `{True: y}` and `{"true": y}`, `{1.0: y}` and
  `{"1.0": y}`), and the client reads `y` only from the first; for the
  string id `"1"`, `{"1": y}` and `{1: y}`. Whoever requests key shares
  could thus get two shares of one client under one label with different
  contributions; their quotient opens the client's contribution, the MCFE2
  masks cancelling, and one such pair per key row opens the client's key.
  This needs integer client ids, or string ids that JSON also writes for
  another key (a number, `true`, `false`, `null`, `NaN`, `Infinity`,
  `-Infinity`). Ids
  such as `"nid_0"` were not affected.
- A client now reads the weights once, keyed by the ids of `lst_nid`, and
  refuses keys that are not client ids of their type (`FEValidationError`);
  clients that are absent still contribute zero, and the shares of valid
  weights are unchanged. `mcfe/ring_lwe_decentralized` (all clients named,
  by their ids), `mcfe/fh_multi_ipe_pairing_decentralized` (keys bound to
  `tag_f` and the client's own weights) and
  `mcfe/uipfe_pairing_decentralized` were not affected.
- The weights digest (`weights_id`,
  `pyfe4ai.schemes.threshold.binding.fusion_weight_id`) of the schemes that
  record one takes client ids
  only, all `str` or all `int`: `True` or `1.0` as a key, which threshold
  key generators such as `mcfe/ring_lwe_threshold` took for the id `1`, gave
  one function several digests, each with its own sharing and noise. They are
  refused (`FEValidationError`; mixed `str` and `int` keys raised a
  `TypeError` before), and `mcfe/ddh_threshold` checks the digest before it
  deals a sharing.

### Changed — the registry

- 62 registered schemes (35 reviewed, 22 experimental, 3 unreviewed, 2
  known-insecure; 0.5.0 had 46); README, `SECURITY.md`, the documentation
  and the project page follow.

### Compatibility policy (1.0 freeze)

- **Stability tiers** (`pyfe4ai.core.stability`), derived from the review
  status: *reviewed* schemes are **stable**, *experimental* and *unreviewed*
  ones **experimental**, *known-insecure* ones stay outside any promise.
  `tier()`, `config_tier()`, `stable_schemes()`; `EXPERIMENTAL_OPTIONS`
  (`sife/fullysec_ring_lwe` `ndarray_layout="packed"`) and
  `EXPERIMENTAL_CAPABILITIES` (`sife/cp_ab_pairing` `distributed_keygen`;
  `ml_servers` of the reviewed threshold and decentralized MCFE, see *Added —
  ML adapter: decentralized and threshold MCFE in one process*) name the
  experimental parts of stable schemes.
- Within 1.x the stable tier keeps its public API, configuration options and
  serialized records backward compatible: every 1.x release reads the records
  1.0 wrote; records only gain optional fields; version markers never change
  or get reused; changes are deprecated before removal in 2.0; security fixes
  may refuse insecure schemes, options or records in any release, and never
  rename or re-encode. See `docs/compatibility.rst`.
- `pyfe4ai.core.versions` lists `POLICY_COMPILER`, the marker of the
  attribute-based records, with the other markers.

### Deprecated

- `FEDeprecationWarning` (a subclass of `FEWarning`, shown by default) and
  `pyfe4ai.core.exceptions.warn_deprecated` for the deprecations of the
  stable tier; `docs/deprecations.rst` lists them.
- `ThresholdMIFEDDHKeyGenerator.lambd` (`mife/ddh_threshold`, the alias of
  `sec_param` of versions <= 0.2.0): deprecated, removed in 2.0; use
  `sec_param`.

### Security

- **The native exact Gaussian sampler (FACCT) branches on the values it draws
  only at its decisions** (`rust/core/src/facct.rs`, `facct_wide.rs`), not on
  the values it returns. The time of 0.4.0 to
  0.5.0 depended on them: an output with `y = 0` skipped the acceptance test,
  and the fixed-point exponential started from a floating-point estimate with
  correction loops (the wide kernel also compared `y` with `k`, and measured
  its product, word by word up to the first difference). Now every candidate
  takes the test (`y = 0` accepted by a mask), the exponential has no branch
  and reads its whole table, and the comparisons read every word; only the
  redraws (`y >= k`, a rejected candidate, `-0`) and the deferral to the exact
  threshold (about one test in 2^99) branch. The samples are the same bit for
  bit: the tests keep the 0.4.0-0.5.0 sampler as a reference (every boundary
  of the exponential and 4·10^6 inputs; 14 narrow and 8 wide tables over
  thousands of seeds, with the same samples, stream positions and calls of the
  exact threshold), and 5 widths x 400 seeds match the Python reference.
  Measured (`docs/security.rst`, *Side channels*): replaying one sample's
  decisions with other values, the old sampler differs by about -4 %, the new
  one by +0.0040 % [-0.0013, +0.0093] on the release code and by -0.0054 % to
  +0.0038 % for four more fixed scripts (each interval containing 0); in the
  wide kernel seeds of one shape differ by +0.044 % before and by -0.0104 %
  and -0.0005 % in two runs after (a test that cannot separate the values
  from the order of the decisions). The time still follows the
  number of candidates and the order of the decisions, neither of which
  depends on the values returned. Cost: 1 to 15 % per sample (the most at
  small widths, where one candidate in four had `y = 0`).
- **The native garbling of `bcfe/gc_ristretto255` sets the processor's
  data-independent-timing mode** (PSTATE.DIT, on aarch64 processors with
  FEAT_DIT such as Apple silicon; `rust/core/src/dit.rs`) for its thread and
  puts the previous value back afterwards; on other processors nothing
  changes. Measured without it on an Apple M4 Max, the shape of the
  garbling's time distribution depended on the secret seed (its means within
  the control); with it, the same tests were clean (`docs/security.rst`,
  *Side channels*). The mechanism was not found, and DIT does not make
  branches or memory accesses constant-time. The garbled output is the same
  byte for byte. Cost on that machine: the garbling 8 to 9 % slower, the
  encryption of a slot 1.6 to 2.5 %; on an Apple M2 Max the garbling's time
  did not change measurably.
- **The conditional subtractions of the native NTT, of the modular addition,
  subtraction and Montgomery product, and of the RNS residues and their CRT
  no longer compile to branches on x86-64** (`rust/core/src/arith.rs`,
  `ntt.rs`, `rns.rs`). rustc had made jumps of them in the NTT, whose time
  then depended on the coefficients: on an x86-64 server a fixed polynomial
  took 23.5 % less time than random ones. They are now masks behind the
  optimisation barrier of the exact sampler, and the reduction of a residue
  in the RNS split and join no longer branches or divides. Results are bit
  for bit the same. The NTT is 4 to 9 % slower on an Apple M4 Max and
  about 26 % faster on x86-64 (60-bit `q`).
- **The native reduction of signed values (noise, randomness, plaintexts) and
  the uniform flooding noise no longer branch on the values.** With 256-bit
  words, which serve moduli of more than 125 bits and of three or four RNS
  primes (the default of `mcfe/ring_lwe_threshold`), 0.4.0 to 0.5.0 branched
  on the sign of each value and on zero in every encryption, and on the size
  of the noise in a partial decryption. The time then depended on the secret:
  1024 non-negative values took 71 % less time than values of random signs
  on an Apple M4 Max and 79 % less on an x86-64 server, and the flooding
  noise of a fixed key 4.7 % less than that of random keys on the M4 Max. The
  reduction now takes the magnitude mod `q` without a division and applies
  the sign with a mask, for every word size, and the flooding noise is one
  modular subtraction (`rust/core/src/arith.rs`, `threshold.rs`). On both
  machines the same tests are now within the control (`docs/security.rst`,
  *Side channels*). Results are bit for bit the same. An encryption with
  64-bit words is 1 to 4 % slower on the M4 Max, with 128-bit and 256-bit
  words the same within 1 %.
- **Key shares read in the binary format and the draws of the Shamir and
  replicated sharings are compared with `q` without branches.** With 256-bit
  words (the default of `mcfe/ring_lwe_threshold`), 0.4.0 to 0.5.0 compared
  each value with `q` limb by limb and stopped at the first limb that
  differed, when a server read its key share in the binary format and when the
  dealer drew the coefficients of a Shamir sharing or the pieces of a
  replicated one. The time then followed the top limbs of the values: on an
  Apple M4 Max values sharing the top limbs of `q` took 60 % less time to read
  than random values and a fixed draw 41 % less (x86-64: 27 % and 29 % less).
  The comparison is now the borrow of `v - q`, taken as a mask behind the
  optimisation barrier of the exact sampler, and a key share is checked whole
  before it is accepted or refused (`rust/core/src/arith.rs`, `threshold.rs`,
  `shamir.rs`). On both machines the same tests no longer flag; on x86-64 a
  fixed draw of the rejection step left a difference of about 0.008 % (1.4 ns
  for 1024 draws) that they do not rule out (`docs/security.rst`, *Side
  channels*). The values accepted, the draws and the bytes read are the same.
  Reading 1024 values with a 200-bit `q` takes 2.6 µs on the M4 Max, about
  as before, and about 12 µs on x86-64, about 3 ns per value more than the old
  code when its branches were predictable.

### Security — packed Ring-LWE ciphertexts

- **The widths of `sife/ring_lwe` and `mife/ring_lwe` cover ciphertexts of
  several vectors.** A ciphertext holds up to `ring_n` vectors (BMMS21
  Remark 1), but up to 0.5.0 `sigma1` was derived for one plaintext
  difference per ciphertext (step G3 -> G4 of BMMS21 Sec. 4, Lemma 1 with
  `||x1 - x0|| <= 2X sqrt(eta)`), so packing with `eta >= 3` was outside the
  proof (for `mife/ring_lwe`, where the factor below exceeds 1). No attack is
  known. `sigma1` now carries a packing factor from the project's derivation
  of the packed case, reviewed within the project (`docs/security.rst`,
  *Packed Ring-LWE ciphertexts*), with `D* = min(eta - 1, ring_n)`:
  `sqrt(D*)` for `sife/ring_lwe` (prime `q`: a basis of the challenge
  differences chosen modulo `q`); for `mife/ring_lwe`, `sqrt(max(1, D*/n))`
  with a prime `q` and `sqrt(max(1, F(D*)/n))` with an RNS one (an integer
  basis of the differences' lattice, Micciancio-Goldwasser Lemma 7.1;
  `F(d) = sum_{k <= d} max(1, k/4)`); 1 for `eta <= 2`
  (`ring_lwe_utils.bmms21_packing_factor`). `ring_n = "auto"` takes the
  factor of each candidate. `sigma2`, `sigma3` and `q` follow as before.
- Records: parameter records whose factor exceeds 1 carry new markers,
  `bmms21-sec4.2-packed/v1` (`SIFE_RING_LWE_PACKED_RECORD`) and
  `acfgu18-bmms21-packed/v1` (`MIFE_RING_LWE_PACKED_RECORD`); a cached record
  of the earlier derivation is regenerated, with an `FEWarning`. Records
  whose factor is 1 (`eta <= 2`; `mife/ring_lwe` with `n >= D*`, resp.
  `F(D*)`) are unchanged and reused. Public parameters of the earlier
  derivation under `standard`, and those of versions <= 0.3.0, which record
  no profile, encrypt one vector per ciphertext only (`FEKeyError` for more:
  set up new keys to pack; `sigma1` is compared with the derivation up to a
  relative `1e-9`); ciphertexts made with them still decrypt, and under
  `toy` nothing is refused. The record
  fixtures of 1.0.0 of both schemes are rewritten with a packed step
  (`eta = 4`), and `markers.json` gains the two markers.
- Cost under `standard`: `q` grows by about `log2` of the factor's square,
  sometimes with a larger `ring_n`. `examples/ml_inference_breast_cancer.py`
  (`eta = 31`, `X = 1500`, `Y = 132`): `q` 116 -> 121 bits at
  `ring_n = 8192`; `examples/ml_inference_digits.py` (`eta = 65`, `X = 16`,
  `Y = 2683`): `ring_n` 4096 -> 8192, `q` 107 -> 115 bits.
- `mife/ring_lwe` with `ring_modulus="rns"`: a modulus that two NTT primes
  below 2^62 cannot hold (above about 124 bits, which the packing factor can
  require) has three or more factors, as in `mcfe/ring_lwe_threshold`,
  instead of raising `FEValidationError`; moduli that two factors hold are
  unchanged. More than four factors (above about 248 bits) run on the Python
  path, with an `FEWarning`.
- The MCFE family (`mcfe/ring_lwe`, `mcfe/ring_lwe_threshold`,
  `mcfe/ring_lwe_decentralized`) keeps its parameters and records byte for
  byte: its security does not use this condition, given at most one
  ciphertext per client and label and, for every label under which keys are
  derived, a ciphertext under that label of every client with a nonzero
  weight in a key.
- Documentation: *Batch inference* (`docs/api/ml.rst`) says that the
  parameters cover packing and that the adapter still puts one vector in
  each container; `SECURITY.md` (*Fixed Issues*), the threat model, the
  audit package and the registry notes of the three schemes follow.
- Tests: `tests/params/test_packed_parameters.py` (the formulas, the factor
  per scheme and modulus, `ring_n = "auto"`, the three-factor modulus on
  both backends, the regeneration and the refusal; the parameter records of
  204 MCFE configurations and of 61 configurations whose factor is 1 equal
  those of the previous version).

### Documentation — every client of a key encrypts (MCFE, MIFE)

- `docs/security.rst`, *Every client of a key encrypts*: `mcfe/ring_lwe` and
  `mcfe/ring_lwe_decentralized` are secure only when every client encrypts
  at most once per label and, for every label under which keys are derived,
  every client with a nonzero weight in a key has encrypted under that label;
  the scheme classes check neither. Otherwise two keys of a label that give a
  client that did not encrypt under it the same nonzero weight give the other
  clients' inner product with the difference of the weights. The same holds,
  under every label, for the MCFE schemes whose key is the aggregate
  `sum_i y_i s_i` (`mcfe/ddh`, `mcfe/ddh_ristretto255`, `mcfe/damgard`,
  `mcfe/paillier`, `mcfe/lwe`, `mcfe/fullysec_lwe`, `mcfe/ddh_decentralized`,
  `mcfe/lwe_decentralized`, `mcfe/ddh_threshold`, `mcfe/lwe_threshold`), and
  for the slots of the MIFE schemes with the ACFGU18 pads (`mife/ddh`,
  `mife/ddh_ristretto255`, `mife/damgard`, `mife/paillier`, `mife/lwe`,
  `mife/fullysec_lwe`, `mife/ring_lwe`, `mife/ddh_threshold`). The servers
  of `mcfe/ring_lwe_threshold` need a ciphertext of every client of a key
  and its ciphertexts carry the clients' MAC tags, which enforces the
  condition; `mcfe/ddh_threshold`, `mife/ddh_threshold` and
  `mcfe/lwe_threshold` do not authenticate ciphertexts, so a ciphertext no
  client made passes their servers. The ML
  adapter's default policy enforces the conditions (one ciphertext per
  client and label, a ciphertext and a nonzero weight of every enrolled
  client, one weight vector per label). The threat model and the trust
  assumptions in brief say so too. No code change.

### Changed

- `ThresholdMCFEDDH.L` (`mcfe/ddh_threshold`), a static method no caller used,
  is private (`_lagrange_at_zero`), without a deprecation (0.x to 1.0).
- `mife/ddh_threshold`: `decrypt` refuses a server's key share with
  `FEKeyError`, pointing to `share_decrypt` and `combine_decrypt`, instead of
  returning `None`; a whole functional key decrypts as before.
- **Benchmarks:** `python benchmarks/run.py setup-costs` also covers
  `bcfe/gc_ristretto255`, set up for the `lr16` circuit of `run.py bcfe`. An
  entry whose configuration the key generator does not accept is reported as
  `unusable` with the reason (before, such an error stopped the command or was
  reported as `refused`); the other rows are still printed, each unusable
  entry is named on stderr and the command exits with status 1.

### Documentation — 1.0 freeze

- README and `SECURITY.md`: the security notice rewritten (not externally
  audited, with a link to the audit package; `toy` not secure; nothing
  guaranteed constant-time) and the stability promise of the stable tier.
- New page `docs/audit.rst`, the audit package: the scope by priority (the
  stable tier first, every registered scheme placed, checked against the
  registry by `tests/api/test_audit_package.py`), the material, the questions
  for auditors, and the conclusions and fixes of the internal reviews. The
  results of an external audit will be published there and in `SECURITY.md`.
- New page `docs/threat_model.rst`: who is trusted, what each family reveals
  by design and what is out of scope, family by family, and the security
  notions checked against the papers; README and `SECURITY.md` link to it
  (`tests/api/test_threat_model.py`).
- New pages `docs/compatibility.rst` and `docs/deprecations.rst`; the trust
  assumptions in brief open `docs/threat_model.rst`, and `docs/security.rst`
  gains "Side channels" (the native paths checked, how, and what was not checked): no checked
  path's mean time differed by its secret values beyond the control (the
  exact Gaussian sampler after the change under *Security*), but without the
  processor's data-independent-timing mode the shape of the time
  distribution of the native garbling of `bcfe/gc_ristretto255` depended on
  its seed, which is secret (the means within the control; the garbling now
  sets that mode, see *Security*): the mechanism was not found, and whether
  this could be exploited was not evaluated. The label KEM of
  `bcfe/gc_ristretto255` was timed from Python (`tools/ct_bcfe.py`).
- `SECURITY.md` and, in short, the README's Known Issues state the conditions
  of the experimental parts: the `bcfe` schemes assume an honest encryptor,
  the threshold key issuance needs mutually authenticated, confidential
  channels, and the identity directory is key escrow; the README counts and
  lists of schemes are tested against the registry.
- The README status table, the documentation's table and the site matrix show
  each scheme's tier; the configuration page names each scheme's tier and its
  experimental option values.
- Docstrings: the seven `encrypt` methods that had none; the references and
  fields that the nitpicky Sphinx build reported (now clean with `-n`).

### Tests — 1.0 freeze

- `tests/compat`: record fixtures of every stable scheme (the frozen set of
  1.0.0, `tests/compat/fixtures/1.0.0/`, 35 schemes written on the native
  backend, and a 0.5.0 sample set) and the compatibility test that
  later versions must pass: the records decrypt to the same values, fresh
  ciphertexts under the stored keys decrypt with the stored keys, stored
  partials combine, parameter records are reused, no field of a record is
  dropped or re-encoded at any depth, the version markers keep their values,
  and no scheme of a fixture set leaves the stable tier (except to
  known-insecure). `mcfe/lwe_decentralized` left both sets before the
  release, with its carry mask.
- `rust/core/examples/ct_dudect/`: the timing-leak harness of the
  constant-time check (dudect-style; the secret drawn from a seed into one
  buffer for both classes, or a single secret value; both classes prepared
  alike and leaving the same cache state; judged by effect size against a
  constant-time control), with the FACCT replay targets (`facct_values`:
  one sample's decisions, other values) and the garbling targets
  (`GARBLE_DIT=0` times the garbling without the library's DIT);
  `tools/ct_bcfe.py` times the bcfe label KEM of the native extension from
  Python.
- The full suite and the fork tests of the native kernels ran natively on
  Linux aarch64 (Ubuntu 24.04 in a container): forked children are limited to
  one thread and give the parent's results, as on macOS, which the 0.4.1
  entry left unverified for Linux (`docs/threading.rst`).

### Added — examples on real data

- `examples/ml_fl_training_breast_cancer.py`, `ml_inference_breast_cancer.py`
  and `ml_inference_digits.py`: federated training with `mcfe/ring_lwe` and
  inference with `sife/ring_lwe` (scores) and `bcfe/gc_ristretto255` (the
  decision only) on scikit-learn's bundled breast-cancer and digits data,
  under `security_profile="standard"`, each compared with the same model in
  the clear; they need scikit-learn, which stays out of the library's
  dependencies. `tests/examples/test_real_data_examples.py` runs them where
  scikit-learn and the native extension are installed.

### Added — ML adapter: batch inference, stable attribute-based inference

- `encrypt_features_batch` and `compute_linear_batch` (`pyfe4ai.ml`): the
  rows of a matrix encrypted for inference, one feature vector per
  ciphertext, and their inner products with one weight vector, in the order
  of the rows, its key derived once. The containers are those of
  `encrypt_features`. Docs: *Batch inference* in `docs/api/ml.rst`.
- `encrypt_features`, `compute_linear` and the batch functions refuse values
  that are not finite (`FEValidationError`, a `ValueError`; NaN was quantized
  to an arbitrary integer before, infinity refused by the bound check with
  the same class), and `compute_linear` refuses a ciphertext that holds several
  feature vectors (`ValueError`, made with the scheme class) instead of
  reporting that it does not decrypt.
- Policy-gated inference also serves the stable schemes
  `sife/cp_ab_pairing` (`encrypt_features(..., policy=)`,
  `compute_linear(..., attributes=)`) and `sife/kp_ab_pairing` (the other way
  round), as their adaptive versions; `POLICY_SIFE` and `ATTRIBUTE_SIFE` of
  `pyfe4ai.ml.inference` list them. `sife/kp_ab_pairing` has no proof of its
  own (`docs/security.rst`).

### Added — ML adapter: quadratic inference

- `compute_quadratic` and `compute_quadratic_batch` (`pyfe4ai.ml`): `x^T F x`
  of an encrypted feature vector for a matrix `F`, with the single-input
  quadratic schemes `quadratic/sgp` and `quadratic/quad`
  (`SINGLE_INPUT_QUADRATIC` of `pyfe4ai.ml.inference`); the batch form derives
  the key of `F` once. `encrypt_features` and `encrypt_features_batch` now
  serve these two schemes, encrypting `x` as both inputs of their `x^T F y`
  (they failed on them before). `x` and `F` are quantized with the wrapper's
  scale `s` and the value is divided by `s^3`. Lengths other than the
  scheme's `n`, quantized entries beyond its `bound` `B`, `quadratic/quad`
  with `m != n`, parameters whose decryption bound `n^2 B^3` exceeds `2^48`,
  entries that are not finite, an `F` that is not `n x n` and containers of
  another length or quantization are refused with `FEValidationError` before
  any group operation; above `n^2 B^3 = 2^36` (`QUADRATIC_WARN_BOUND`, where a
  decryption takes up to about 0.3 s, and more above) the two functions warn
  (`FEWarning`) before the key is derived. `compute_linear` now refuses the
  quadratic schemes with `NotImplementedError` pointing to
  `compute_quadratic` (it failed on them in the key generator before), as
  `compute_linear_batch` does, and the quadratic functions refuse every other
  scheme pointing to `compute_linear`. The other families behave as before.
- One conversion of the inputs to floats for the inference functions and
  `encrypt_gradient`: `encrypt_gradient` (the gradient, before its label is
  reserved), `encrypt_features`, `encrypt_features_batch` (the features,
  every scheme), `compute_linear`, `compute_linear_batch` (the weights), the
  quadratic functions (`F`), the methods of `MultiAuthorityInference`
  (features and weights) and `encrypt_features_vertical`, `compute_linear_vertical`
  (features and weights; they still refuse `None`, a dict, a str or bytes as
  a whole, now with `FEValidationError`, a `ValueError` as before):
  entries that are not real numbers within the range of a float are refused
  with `FEValidationError` (a `ValueError`), whose message and traceback
  hold no value. That covers complex numbers (an array of a complex dtype, or
  a complex entry of an object array: a complex scalar or a 0-d complex
  array), which numpy cast to their real part
  with only a `ComplexWarning` before; strings that are no number (numpy's
  `ValueError` quoted them); integers beyond a float (`OverflowError`); and
  dicts, sets and other objects (`TypeError`). Every input accepted before
  (numeric strings, bools, `Decimal`, `Fraction`, any real dtype) is
  accepted with the same value.
- Docs: *Quadratic inference* in `docs/api/ml.rst`, with the squared distance
  to a class centroid as `(x, 1)^T F_c (x, 1)` (nearest-centroid
  classification, one key per class), the limits and what leaks to whom (a
  key reveals `x^T F x`; keys for `d (d + 1) / 2` independent symmetric
  matrices reveal `x` up to its sign; distances to `d + 1` centroids in
  general position, as in the example, reveal `x`; the key authority and the
  decryptor see `F`). In *Every registered scheme in machine learning* the
  two schemes move to *inference (adapter)*; `quadratic/miqfe` stays out
  (multi-input, no labels).

### Added — ML adapter: multi-authority inference (`sife/ma_ab_pairing`, experimental)

- `MultiAuthorityInference` (`pyfe4ai.ml`): linear inference with the
  multi-authority attribute-based IPFE, which has no master key and so does
  not run in `FESchemeWrapper`. The object holds public material only (the
  global parameters, the fields of the authorities' public-key records, the
  quantization), and each party makes its own: an authority answers a model
  owner's request with `issue_key_part(authority, weights, gid=)`, the key
  part of its attribute for that gid and the quantized weights, its secret
  staying in its own `SIFEMAABPairingAuthority`; the data owner encrypts
  with `encrypt_features(features, policy=)`; the model owner combines the
  key parts it holds (a list, a tuple, or their `collect_keys` key) with
  `compute_linear(encrypted, weights, key_parts=)`, which gives the score
  only if their attributes satisfy the policy (`FEKeyError` otherwise, and
  for key parts of different gids). Features come back in
  `EncryptedFeatures`; key parts are the scheme's key records.
  `compute_linear` refuses features quantized otherwise than the model
  owner's object or not of length `eta`, and key parts issued for other
  weights. `pyfe4ai.ml.inference.MULTI_AUTHORITY_SIFE` names the scheme. The
  scheme's security is static only, from a preprint, Wang (ePrint
  2026/2642); the usual flow, a policy chosen after the authorities' public
  keys are published and key parts requested after ciphertexts exist, is
  outside the proof.
- Key parts are the model owner's secret bearer credentials: a set of key
  parts of one gid and weights whose attributes satisfy a policy opens every
  ciphertext under it, in any `MultiAuthorityInference` (the object is not
  bound to a gid), and a replayed request gets the same part. Send them over
  a confidential, authenticated channel to the authenticated requester only;
  do not log them, nor store them anywhere but with the model owner. An
  authority vets the quantized weights of a key part (`part["y"]`), not the
  floats it was sent: rounding can turn them into other weights.
- `encrypt_features`, `encrypt_features_batch`, `compute_linear` and
  `compute_linear_batch` raise `NotImplementedError` for a `FESchemeWrapper`
  of `sife/ma_ab_pairing`, before any other check, naming the function and
  `MultiAuthorityInference`. Before, they failed with other errors: the
  adapter's own `ValueError` for `policy=`, and without it the scheme's
  `FEValidationError` (no policy) or, when the key was derived, its
  `FEKeyError` "no master key". The wrapper itself is still built for the
  scheme.
- Docs: *Multi-authority inference* in `docs/api/ml.rst` (what each party
  holds and learns, the secrecy of key parts, the trust in each authority),
  run as written by `tests/ml/test_ml_inference_multi_authority.py`; in the
  table of every scheme `sife/ma_ab_pairing` is now *inference (adapter)*.

### Added — ML adapter: vertical inference

- `encrypt_features_vertical`, `compute_linear_vertical` and the container
  `EncryptedFeatureSlice` (`pyfe4ai.ml`, module `pyfe4ai.ml.vertical`):
  vertical (feature-partitioned) inference with MCFE. Each party, a client
  of the scheme, encrypts its slice of the features of every sample under
  the sample's label, one ciphertext per row (one vector per ciphertext,
  also for `mcfe/ring_lwe`; a slice shorter than `eta` padded with zeros);
  the decryptor gets the score `sum_i <x_i, w_i>` of every row for a weight
  vector split into one slice per party, with one key for all rows (one per
  row for `mcfe/ring_lwe`, whose keys are bound to a label). Served:
  `mcfe/ddh`, `mcfe/ddh_ristretto255`, `mcfe/lwe`, `mcfe/fullysec_lwe`,
  `mcfe/paillier`, `mcfe/damgard`, `mcfe/ring_lwe`,
  `mcfe/fh_multi_ipe_pairing`, and `mcfe/ab_uipfe_pairing` with
  `attributes=` per party and `policy=` for the key. Refused
  (`NotImplementedError`, with the reason): the known-insecure
  `mcfe/kp_ab_pairing` and `mcfe/kp_ab_pairing_per_client`,
  `mcfe/ring_lwe_threshold` (its servers would need a label key share per
  sample) and the other threshold and decentralized MCFE, MIFE (no labels)
  and SIFE. The wrapper refuses a label it has used for a party (shared with
  `encrypt_gradient`) and a batch that repeats one, and checks every row
  (length, bound, label) before it reserves a label or encrypts a row;
  `compute_linear_vertical` refuses a missing party, rows whose labels differ
  between parties, a `mcfe/ring_lwe` slice of several vectors, weights that
  are not a vector of numbers or of another length than the party's slices,
  a party with all-zero weights and values that are not finite.
  `EncryptedFeatureSlice.to_dict` writes the bytes of binary ciphertexts as
  base64. Docs: *Vertical inference* in `docs/api/ml.rst`, with what leaks to
  whom (one key opens every label but in `mcfe/ring_lwe`; keys for two
  weight vectors that differ in one party's slice give the per-party terms,
  which the zero-weight refusal does not prevent); the scheme table marks the
  aggregation schemes without vertical inference.

### Fixed — ML adapter: values beyond an int64

- `QuantizationConfig.quantize_array` refuses (`FEValidationError`, a
  `ValueError`) an entry that is not finite or whose quantized value is
  `2**63` or more in absolute value, and multiplies integer arrays in int64
  (in a narrower dtype the product wrapped: uint8 200 at precision 1 gave
  208). The cast to int64 saturated (and a product of integers wrapped)
  without an error, so `encrypt_features`, `compute_linear` and their batch
  forms encrypted, or issued a key for, the saturated number with the
  schemes that bound no plaintext (`sife/ddh`, `sife/ddh_ristretto255`, and
  `mcfe/ddh`, `mcfe/ddh_ristretto255` in vertical inference), and the result
  was wrong; `estimate_bounds` and `analyze_precision_loss` reported bounds
  and errors of the wrapped numbers. The gradient helpers quantize with
  `scale_to_int`, which already refused such values.

### Documentation — the machine-learning use of every scheme

- `docs/api/ml.rst`, *Every registered scheme in machine learning*: one row
  per registered scheme with its use (aggregation through the adapter or
  through the scheme classes, inference through the adapter, its circuit
  inference or the scheme classes, or none) and the reason where the adapter
  does not run it. *Schemes the adapter does not serve* now also covers
  `sife/part_fh_ipe_pairing`, quadratic FE,
  `mcfe/uipfe_pairing_decentralized` (no ndarray helpers, user sets per key
  and per ciphertext, and keys issued before the ciphertexts, which the
  project's check does not cover) and `mcfe/kp_ab_pairing_per_client`; the other
  decentralized and threshold MCFE run in one process (*Added — ML adapter:
  decentralized and threshold MCFE in one process*).
  `tests/ml/test_ml_scheme_table.py` keeps the table in step with the
  registry and with the adapter's refusal lists and scheme sets;
  `python benchmarks/run.py fl-coverage` runs the aggregation path.

### Added — ML adapter: decentralized and threshold MCFE in one process

- `aggregate_gradients` and `prepare_aggregation` (`pyfe4ai.ml`) take eight
  more multi-party MCFE schemes, whose parties the wrapper runs in one
  process (registry capability `ml_servers`, as for
  `mcfe/ring_lwe_threshold`): the decryption servers of
  `mcfe/ddh_threshold`, `mcfe/lwe_threshold` and
  `mcfe/fh_multi_ipe_pairing_threshold` (`servers=`, by default the first
  `t` of `lst_sid`), and the clients' key derivation of
  `mcfe/ddh_decentralized`, `mcfe/lwe_decentralized`,
  `mcfe/ring_lwe_decentralized` (for the label and the chunks of the round),
  `mcfe/paillier_decentralized` and
  `mcfe/fh_multi_ipe_pairing_decentralized` (a fresh function tag per key).
  The arguments are those of `mcfe/ring_lwe_threshold`; no public name or
  config key is new. One process then holds every party's secrets, so this
  shows the protocols' results and costs, not their threshold or
  decentralization guarantee: it is for experiments. The capability is
  **experimental**: `pyfe4ai.core.stability.EXPERIMENTAL_CAPABILITIES` lists
  it for the reviewed schemes among them (`mcfe/ddh_threshold`,
  `mcfe/lwe_decentralized`, `mcfe/ring_lwe_decentralized`,
  `mcfe/paillier_decentralized`, `mcfe/fh_multi_ipe_pairing_decentralized`,
  whose tier reads "stable; experimental: ml_servers"), so the stable tier
  does not cover this path; the others, `mcfe/ring_lwe_threshold` among them,
  are experimental schemes. The schemes keep their review status and
  security notes; the capability's description in the registry says what it
  now covers.
- The separate server steps (`partial_decrypt_gradients`,
  `combine_partial_decryptions`, `ThresholdPartial`) stay for
  `mcfe/ring_lwe_threshold`; the other threshold MCFE refuse them
  (`NotImplementedError`). `servers=` is refused for a decentralized scheme,
  and `allow_partial=True` with a subset of the clients for
  `mcfe/fh_multi_ipe_pairing_threshold` (by its key generator,
  `FEValidationError`), `mcfe/ring_lwe_decentralized` and
  `mcfe/fh_multi_ipe_pairing_decentralized` (`ValueError`; a weight 0 with
  the client's ciphertext is accepted).
  `mcfe/uipfe_pairing_decentralized` stays with its scheme class (no ndarray
  helpers, user sets per key and per ciphertext, and keys issued before the
  ciphertexts, which the project's check does not cover;
  `NotImplementedError`).
  Vertical inference still refuses every threshold and decentralized MCFE,
  with the reason of its kind (`pyfe4ai.ml.vertical`).
- For `mcfe/fh_multi_ipe_pairing` and
  `mcfe/fh_multi_ipe_pairing_decentralized`, whose decryption does not depend
  on the label, the wrapper keeps, by a digest of each client's encrypted
  gradient, the label of the first call that issued a key for it (checked
  before a key is issued, recorded once it is, so a refused call records
  nothing; one entry per client and aggregated round, carried by copies of
  the wrapper), and `aggregate_gradients` refuses another label for it
  (`ValueError`): before, the ciphertexts of a round aggregated under a fresh
  label with a second weight vector, and the two results isolated a
  client's gradient through the adapter's own calls. A guard against
  accidents within one wrapper, not a trust boundary.
- `encrypt_gradient` and `precompute_gradient` (`shape=()`) refuse a 0-d
  gradient, a scalar (`ValueError` naming the function and suggesting
  `np.atleast_1d`), before a label is reserved; a gradient of one element
  aggregates as before. 0-d gradients were accepted by some schemes and
  inconsistent across them: `mcfe/ddh`, `mcfe/lwe`, `mcfe/paillier`,
  `mcfe/fh_multi_ipe_pairing` and several of the multi-party schemes
  encrypted one and failed in the aggregation (`AttributeError`) after the
  label was reserved, and the others returned a scalar or a 0-d array.
- Docs: *Multi-party MCFE in one process* in `docs/api/ml.rst`, with the
  rows of the eight schemes in its table moved to *aggregation (adapter)*;
  `docs/threshold_ml.rst`, `docs/choosing.rst`, `docs/compatibility.rst`,
  `docs/threat_model.rst`, the ML adapter section of `docs/security.rst`,
  the README (stability, scheme status, known issues) and `SECURITY.md`. Tests:
  `tests/ml/test_ml_adapter_multi_party.py`; `python benchmarks/run.py
  fl-coverage` reports the eight schemes usable.

### Fixed — the record reader of the attribute-based pairing schemes

- The record reader of the attribute-based pairing schemes names GT in its
  refusals: a ciphertext of `sife/ma_ab_pairing` whose `c0`, `c1` or `c3`
  held an element tagged as another group raised `KeyError` instead of
  `FEValidationError` naming the field.

### Changed — logo, favicon and social card

- New mark: a rounded window holding a few data points and an S-shaped curve
  for the function f; one amber point, f(x), sits in the opening. It replaces
  the inner-product mark, since the library now covers quadratic functions,
  circuits under bounded collusion and attribute- and identity-based keys too.
  A large form with a grid of points is for social cards and covers.
- `assets/branding/` holds the marks, lockups (light and dark, English and
  Chinese), favicons, app icons, the social cards and PDF copies; its
  `README.md` says which file to use where and lists the colours. The unused
  `logo-header.png` and the old `logo-simple.png` are gone.
- The README shows the light or dark lockup with the reader's colour scheme.
  The project page uses the new mark, wordmark, favicons (SVG that follows the
  colour scheme, ICO, Apple touch icon) and social card; its brand colour
  tokens follow the logo. The documentation shows the lockup in the sidebar and
  uses the favicon, and its links take the logo's blue (`#235ea3` light,
  `#7cb2f2` dark).

### Documentation — README, documentation and project page of 1.0

- **README** shortened: *Stability and Upgrading* with what users of 0.4 and
  0.5 have to check, a federated-learning example, the sixteen new
  experimental schemes in a folded table, and Known Issues as five points; the
  documentation has the details.
- **Upgrading** (`docs/upgrading.rst`) goes by version and starts with the keys
  to set up again. `SECURITY.md` lists the two fixed issues of the
  decentralized MCFE schemes (*Security* above) with who is affected.
- **Security pages.** `docs/security.rst` keeps the conclusions; the details
  are on new pages: attribute- and identity-based schemes, circuits, lattice
  schemes with toy parameters, and side channels. `docs/rns_modulus_review`
  is now `docs/rns_modulus`, rewritten; the old address redirects.
- *Experimental* is defined alike everywhere: not fully backed by a published
  argument, or new code checked only within the project.
- **Project page** redesigned around one functional key and its three questions
  (what it opens, what must match, who must take part), with a scheme finder,
  a light and a dark colour set, and two fonts under the SIL Open Font License
  (`site/assets/fonts/OFL.txt`).
- **Performance** numbers measured on the 1.0 code (`benchmarks/PERFORMANCE.md`,
  README, project page); numbers that were not measured again stand apart.

## [0.5.0] — 2026-11-22, not tagged

This version was not released on its own: it was on `main` from 2026-11-22
until 1.0.0.

**Highlights.** Attribute-based inner-product functional encryption over
pairings: `sife/cp_ab_pairing` and `sife/kp_ab_pairing`, reviewed against their
papers, and the multi-client `mcfe/kp_ab_pairing` and
`mcfe/kp_ab_pairing_per_client`, which are known-insecure (see Security);
`pyfe4ai.policy`
for monotone access policies and attribute labels; policy-gated aggregation in
the ML adapter, for experiments (it runs on `mcfe/kp_ab_pairing`); BLS12-381 batches on several threads and products of pairings
over prepared G2 points. There are now 46 registered schemes. PyFE4AI remains
an experimental research prototype, not recommended for production use.

### Security

- **`mcfe/kp_ab_pairing` and `mcfe/kp_ab_pairing_per_client` are
  known-insecure.** A privacy defect of the published construction (NPP22,
  Nguyen, Phan and Pointcheval, ePrint 2022/215, Sec. 5.2 Fig. 3 and Sec. 5.4)
  is known; the authors were notified on 2026-12-21. The defect is in the
  construction, not in the implementation.
  Both schemes are registered as *known-insecure* (they warn when built, and
  `security_profile="standard"` refuses them) and are kept for functionality
  and performance experiments. `sife/kp_ab_pairing` is not affected. The ML
  adapter's policy-gated aggregation runs on `mcfe/kp_ab_pairing` and is for
  experiments only. The fixed-tag MIFE variant of NPP22 (Remark 16) is not
  provided.
- **`mcfe/kp_ab_pairing`: the label and the attributes of a ciphertext are
  claims of its client, and a key opens every tag.** The `label` and the
  `attributes_digest` of a ciphertext are claims of its client that the
  decryption does not check against the points: the encryption key of a client
  can check its own ciphertext and the master key all of them, an aggregator
  that holds neither cannot. The decryption checks that the clients agree and
  gives a `ValueError` (no discrete log) for one that hashed other points than
  it says; a functional key opens its inner product under any tag, so whoever
  holds the ciphertexts of a whole round, an aggregator with no key among
  them, can write another label into all of them, and they decrypt to the
  value of the round in which they were made (integrity, not confidentiality;
  sign or MAC the label with the record where that matters: a MAC needs a key
  that each client shares with the decryptor and does not protect against the
  decryptor itself, a signature does). A key issued for any round opens every
  other round, so the rule of the ML adapter that a label is aggregated with
  one weight vector only does not keep two rounds, with weights that differ in
  one client, from isolating that client for a holder of the keys.
  `docs/security.rst` and `docs/api/ml.rst` say what a decryption does and
  does not catch.
- **The time of `encrypt` in the attribute-based schemes hardly shows the
  signs of the plaintext, and none of them is constant-time.** `encrypt` of
  `sife/cp_ab_pairing`, `sife/kp_ab_pairing` and `mcfe/kp_ab_pairing` (which
  `mcfe/kp_ab_pairing_per_client` takes over), and the online phase of the
  offline / online encryption of `sife/cp_ab_pairing`, take `|x_i|` as the
  exponent (`encrypt` on the inverse of `g1` for a negative `x_i`, the online
  phase by a division), so their time hardly shows the signs of `x`. They are
  not constant-time: the sizes of the `x_i` and the zeros still show, and the
  online phase shows roughly how large the coordinates are and how many are
  zero. In `mcfe/kp_ab_pairing` every element of a vector is a call of its own
  (`docs/security.rst`, *Offline / online encryption* and *Timing of `encrypt`
  in the key-policy schemes*).
- **The three schemes are checked against their papers, and what the papers
  prove is stated.** `sife/cp_ab_pairing` and `sife/kp_ab_pairing` have the
  status *reviewed* (checked against the cited construction, for NPP22 its
  ePrint revision of 2022-09-18, no security defect known; not a security
  audit), with the fidelity *adapted* and *faithful*; `mcfe/kp_ab_pairing` is
  *faithful* to Fig. 3 and *known-insecure* (above). The security of
  `sife/cp_ab_pairing` is selective, for one challenge ciphertext. The paper
  of `sife/kp_ab_pairing` proves the version with the boxed components and
  says the selective one, which the library implements, follows with similar
  techniques. Ciphertexts of all three are malleable and not authenticated.
  `docs/security.rst` lists what each paper proves and what none of the proofs
  covers.

### Added

- **`pyfe4ai.policy`**, monotone access policies in pure Python (standard
  library and `pyfe4ai.core.exceptions` only, Python integers). A policy is a
  formula of attribute labels (`namespace:value`) built from `And`, `Or` and
  `Threshold` nodes, written in a text syntax (`and(org:A, 2of(org:B, org:C,
  role:auditor))`, `parse`) with a canonical encoding and a policy digest
  (`canonical_encoding`, `policy_digest`). `Universe` fixes the labels of a
  setup and the copies of each, `attribute_to_zq` hashes a label to `Z_q` and
  `attribute_set_digest` hashes the set of labels of a key or a ciphertext,
  whatever order and repeats it was written in.
  `compile_formula` turns a formula into a monotone span program by nested
  Shamir sharing with the Lewko-Waters rules, with its shares and its
  reconstruction coefficients (`compile_zero_one` rewrites the formula so
  that every coefficient is 0 or 1); `read_once_rows` gives each row that
  carries a repeated label a copy of its own; `qualified_families` lists the
  minimal qualified and the maximal unqualified sets of a short list of
  holders and `q2_violation` checks the Q2 condition. A formula is at most
  `MAX_DEPTH` gates deep and compiles to at most `DEFAULT_MAX_ROWS` rows by
  default; invalid input raises `FEValidationError`.
- **`sife/cp_ab_pairing`** (`SIFECPABPairing`, `SIFECPABPairingKeyGenerator`,
  `SIFECPABPairingConfig`; status *reviewed*, checked against the paper):
  ciphertext-policy attribute-based inner-product functional encryption over
  pairings, after Abdalla, Catalano, Gay and Ursu (ASIACRYPT 2020), Sec. 3.1
  Fig. 1 with the read-once span-program encoding of App. B.2 (`k = 1`).
  `encrypt(x, policy=...)` encrypts under a policy; a functional key for a
  vector `y` and a set of attribute labels opens `<x, y>` only if the labels
  satisfy the policy. Options: `universe` (required), `max_copies` (default
  4), `max_columns` (16) and `max_rows` (64). Rows of attributes outside the
  policy are omitted from the ciphertext, a repeated attribute takes copies,
  and the Decode of App. B.2 is used with the sign corrected (see the module
  documentation). Ciphertexts and keys carry a digest of their public
  parameters, which tells two setups apart and is not a signature. Its
  security is selective (see Security). Like `sife/part_fh_ipe_pairing`, the
  scheme has no ndarray helpers.
- **Offline / online encryption of `sife/cp_ab_pairing`.**
  `precompute(policy)` computes all of a future ciphertext but the plaintext
  term, and `encrypt(x, precomputed=...)` multiplies that term in; with the
  same randomness the ciphertext is the one of `encrypt`. The precomputation
  opens its ciphertext without a key, so it is secret and one-time: a second
  use, `copy`, `pickle` and use by another object or process are refused, and
  only copying its attributes by hand gets past that. The time of the two
  phases is under Security.
- **`sife/kp_ab_pairing`** (`SIFEKPABPairing`, `SIFEKPABPairingKeyGenerator`,
  `SIFEKPABPairingConfig`; status *reviewed*, checked against the paper):
  key-policy attribute-based inner-product functional encryption over
  pairings, after Nguyen, Phan and Pointcheval (ASIACRYPT 2022), Sec. 4 Fig. 1
  without the boxed components (the selective version). The policy is in the
  functional key (`credentials={"fusion_weight": y, "policy": ...}`) and the
  attributes are in the ciphertext (`encrypt(x, attributes=...)`, any
  collection of labels): a key opens `<x, y>` only if the labels satisfy its
  policy. Options: `max_rows` (default 64, the rows of a policy's span
  program) and `max_attributes` (64, the labels of a ciphertext); there is no
  universe, a label has at most 1024 characters (`MAX_LABEL_CHARS`) and the
  key generator refuses a policy with a longer one. A label is hashed to
  `Z_q`, and `[y]_2` is computed by the decryptor and is not part of the key.
  Decryption checks the version markers, the digest of the policy, every
  length and every element of a ciphertext before it pairs anything, and
  refuses attributes that do not satisfy the policy before any pairing.
  Ciphertexts, keys and public parameters carry a digest of their public
  parameters, which tells two setups apart and is not a signature. The scheme
  has no ndarray helpers. What the paper proves of it, and the time of
  `encrypt`, are under Security.
- **`mcfe/kp_ab_pairing`** (`MCFEKPABPairing`, `MCFEKPABPairingKeyGenerator`,
  `MCFEKPABPairingConfig`; status *reviewed*, checked against the paper):
  multi-client key-policy attribute-based inner-product functional encryption
  over pairings, after Nguyen, Phan and Pointcheval (ASIACRYPT 2022), Sec. 5.2
  Fig. 3. Each client encrypts one scalar under a tag and a set of attribute
  labels (`encrypt([x], label, attributes=...)`); a functional key for weights
  `y` (a dict from every client to a list of one integer) and a policy
  (`credentials={"fusion_weight": y, "policy": ...}`) opens `sum x_i y_i`
  under any tag, if the attributes satisfy the policy. The tag is hashed to
  `G1` (the random oracle of the paper; RFC 9380 under the domain separation
  tag `PYFE4AI-V05-MCFE-KPAB-TAG`), all clients of a decryption use one tag
  and one set of attributes, and the decryption needs the ciphertext of every
  client, also of one with weight 0 (Remark 10). Options: `n` (required),
  `lst_nid`, `bound_x` and `bound_y` (default 16), `max_rows` (64) and
  `max_attributes` (64); `eta` is 1. A client must encrypt once under a tag,
  which the scheme layer does not check, as with the other labelled schemes.
  What a ciphertext claims, the keys that open every tag, and the time of
  `encrypt` are under Security. The scheme has ndarray helpers
  (`encrypt_lst_ndarray`, `decrypt_lst_ndarray_ct`, `check_ndarray_ct`), and
  the ML adapter serves it (`encrypt_gradient(..., attributes=)`,
  `aggregate_gradients(..., policy=)`).
- **`mcfe/kp_ab_pairing_per_client`** (`MCFEKPABPairingPerClient`,
  `MCFEKPABPairingPerClientKeyGenerator`, `MCFEKPABPairingPerClientConfig`;
  status *known-insecure*): the version of `mcfe/kp_ab_pairing` in which each
  client encrypts for a set of attributes of its own, after Nguyen, Phan and
  Pointcheval (ASIACRYPT 2022), Sec. 5.4. The tag alone is hashed, so the
  clients need not agree on the set; the bases `H_i` have a fifth dimension,
  with `theta_i h_i,5` in the encryption key and a fifth coordinate `d_i` in
  the functional key, drawn afresh for each key with `sum theta_i d_i = 0`.
  The scheme is known-insecure (see Security) and kept for functionality and
  performance experiments; its key generator and crypto
  objects emit a `FESecurityWarning` that names the issue, and the `standard`
  profile refuses it. The master key holds `h*_i,5` as well, which the paper's
  list leaves out; each client has its own root `a_i,0` and shares in a key,
  and `z` is shared. A decryption reconstructs with the attributes of each
  client, and gives a `FEKeyError` that names the first client whose
  attributes do not satisfy the policy, also one with weight 0. The options
  and the public parameters are those of `mcfe/kp_ab_pairing`; the ciphertext
  has no `attributes_digest`, `c_ipfe` and `k_ipfe` have five elements. The
  ndarray helpers (`encrypt_lst_ndarray`, `decrypt_lst_ndarray_ct`,
  `check_ndarray_ct`) take one set of attributes for each client for the whole
  call, and the sets may differ between clients. A client must encrypt once
  under a tag (two ciphertexts of one client under one tag give away the
  difference of the plaintexts whatever their sets). The ML adapter refuses the scheme (the
  clients of one label may hold different sets, which it does not aggregate).
- **`access_control` capability** (`pyfe4ai.CAPABILITIES`): the ciphertext
  or the key carries an access policy or an attribute set (from
  `pyfe4ai.policy`), and decryption succeeds only if the attributes satisfy
  the policy, within the security proof of the scheme;
  `pyfe4ai.list_schemes(capabilities="access_control")` lists
  `sife/cp_ab_pairing`, `sife/kp_ab_pairing`, `mcfe/kp_ab_pairing` and
  `mcfe/kp_ab_pairing_per_client`. There are now 46 registered schemes.
- **Policy-gated aggregation in the ML adapter.** For `mcfe/kp_ab_pairing`,
  `encrypt_gradient(..., attributes=...)` encrypts a client's gradient for a
  set of attributes and `aggregate_gradients(..., policy=...)` (and
  `prepare_aggregation`) issues the key for a policy and releases the sum only
  if the attributes of the round satisfy it (`FEKeyError` otherwise).
  `FESchemeWrapper.access_control` says whether a scheme takes them, and
  `PreparedAggregation.policy` holds the canonical encoding of the policy.
  Before a key is issued and before any pairing the adapter has the scheme
  check the ciphertexts (`ValueError` naming the layer, the element or the
  client), and it refuses a missing client and `allow_partial=True`. It warns
  (`FEWarning`) of more than 1000 elements, with the time it estimates, and of
  a discrete-logarithm bound `n * bound_x * bound_y` above `2**26`.
  `mcfe/kp_ab_pairing_per_client` is refused (`NotImplementedError`). See
  `docs/api/ml.rst` for what the checks cannot see (the `label` and the
  attributes of a ciphertext are the client's claims).
- **`pyfe4ai.primitives.pairing.dpvs`**: dual pairing vector spaces over an
  asymmetric pairing group (dual bases `B`, `B*` with `B B*^T = mu I`, vectors
  of group elements, scalar combinations and the coordinate-wise pairing),
  factored out of `mife/fh_multi_ipe_pairing` as a shared module.
  `dpvs.encode` builds the vector `generator ** (sum_i c_i B_i)` from the
  exponents with one batch of powers, and `dpvs.combine` computes all the
  coordinates of its vector in one `multiexp_many` call; the vectors are the
  same.
- **Hash to G1 under a domain separation tag.** `PairingGroup.hash(msg, kind,
  dst=...)` of BLS12-381 takes the tag of RFC 9380 (1 to 255 bytes), and
  `pairing_backend.hash_to_g1(group, msg, dst)` does the same on every group:
  the RFC 9380 suite `BLS12381G1_XMD:SHA-256_SSWU_RO_` on BLS12-381, and on a
  charm group, which has no tag, the tag, a bar and the message as one string
  (refused if the tag has a bar or a NUL byte, or the message a NUL byte).
- **Threads over BLS12-381 batches.** `set_threads` (`PYFE4AI_THREADS`, default
  one) now also applies to `PairingGroup.deserialize_many` and to the new
  `PairingGroup.serialize_many`, `bls12_381.msm_many` and, for every pairing
  group, `pairing_backend.multiexp_many` and `pairing_backend.serialize_many`,
  and to the Miller loops of `multi_pair` and to `prepare_g2` and
  `multi_pair_prepared` (below). A batch below 16 items stays on one thread
  (`multi_pair_prepared` takes its rows on up to the set number of threads
  however few they are), and the result does not depend on the number of
  threads.
- **Faster BLS12-381 kernels.** `serialize_many` inverts once per group instead
  of once per point (the bytes are the same), and one power in G2 uses the
  endomorphism of the curve as four 64-bit terms, about a quarter faster.
- **Products of pairings over prepared G2 points.** `prepare_g2(points)` stores
  the lines of the Miller loops of fixed G2 points, and
  `multi_pair_prepared(rows, prepared)` takes one product of pairings per row of
  G1 elements over them, one final exponentiation per row, with the results of
  `multi_pair` for each row, in `bls12_381` and `pairing_backend` (on a charm
  group `prepare_g2` returns the points and the rows are paired one by one). The
  lines are scaled to a first coefficient of 1, which the final exponentiation
  removes, unless a line has 0 there. A prepared set is opaque, with no text
  form: it comes from a functional key. The native functions are
  `bls_prepare_g2` and `bls_multi_pair_prepared` (`PreparedG2`). The aggregation
  of 10 clients, 1000 elements each, a policy of three attributes and a discrete
  logarithm over 2^24 (`mcfe/kp_ab_pairing`, `decrypt_lst_ndarray_ct`, medians
  of five rounds) takes 49.5 s on one thread and 8.0 s on eight, of which the
  pairings are 30.1 s and 4.1 s; with the lines kept as they are computed, not
  scaled to a first coefficient of 1, it takes 59.4 s and 9.3 s.

### Changed

- **The `standard` profile refuses a known-insecure scheme.** The registry
  derives the `refused` reason of a scheme whose status is `known-insecure`
  from its issue, so its key generator raises `FEValidationError` under
  `security_profile="standard"` like any refused scheme, naming the issue (the
  tables of the documentation and of the project page count it as refused);
  under `toy` it still warns (`FESecurityWarning`) and builds. Before, no
  registered scheme was known-insecure; `mcfe/kp_ab_pairing_per_client` is the
  first.
- **Key generators check the names of their options.** A key that no scheme
  declares now raises `FEConfigError`: before, a misspelt option was dropped
  without a word, so `security_prfile="standard"` ran the `toy` profile. An
  option of another scheme, and the keys `bound_u`, `label_modulus` and
  `u_bound` of versions <= 0.2.0, stay ignored and now draw a `FEWarning` that
  names them. Under `standard` an option of another scheme raises
  `FEConfigError` too: `m=4` on a threshold scheme would leave `t` at its
  default. A subclass of a key generator may read options of its own, so
  a key that its scheme does not declare only draws the warning: there a
  misspelt `security_profile` does leave the `toy` profile. Crypto objects
  take their config as before.
- **No warning for a parameter record that holds the configuration only.**
  `sife/fh_ipe_pairing`, `sife/part_fh_ipe_pairing`, `sife/cp_ab_pairing`,
  `sife/kp_ab_pairing`, `mife/fh_multi_ipe_pairing`, `mcfe/kp_ab_pairing`,
  `mcfe/kp_ab_pairing_per_client` and `quadratic/sgp` store no group element
  and no seed, so replacing their record, for another configuration or because
  it is unreadable, no longer draws a `FEWarning` (a message at INFO is
  logged); every other scheme warns as before.
- **Labels that are not text are refused.** A label of the labelled
  multi-client schemes (`mcfe/*`) that holds a lone surrogate, such as the two
  halves of the UTF-16 pair of U+1F600 held as two characters, now raises
  `FEValidationError`. Before, it was encoded like the character U+1F600, so
  two different labels gave one tag, and a client that used both encrypted
  twice under a tag without the library noticing. An element label
  whose layer or index is not made of integers raises `FEValidationError` too,
  where it raised `ValueError` or `TypeError`.

### Fixed

- **Forked children no longer crash on macOS after multi-threaded native
  calls**: the fix of 0.4.1 (see its section below: forked children of a
  multi-threaded process run native calls on one thread; `parallel_for`
  joins its workers; the lazy native tables are built at import), also in
  0.5.0. It covers the kernels new in 0.5.0 as well: the BLS12-381 batches
  on several threads (`serialize_many`, `deserialize_many`, multi-scalar
  multiplication, multi-pairings, also over prepared points, and the
  preparation of G2 points) run on one thread in such a child.
  `pyfe4ai.backend.effective_threads()` is in both releases.
- **A refused key no longer ties the label of a round in the ML adapter.**
  `aggregate_gradients` and `prepare_aggregation` tied the label to the
  weights of a call before they asked the key generator for the key, so a
  request that it refused (weights beyond `bound_y`, or for
  `mcfe/kp_ab_pairing` a policy it does not take) left the label tied to
  weights that no key was issued for, and every later call under that label
  with other weights was refused (`ValueError`, already aggregated with other
  weights). The label is now tied once the key is issued; other weights are
  still refused before a key is issued for them.

### Known issues

- **`mcfe/kp_ab_pairing` and `mcfe/kp_ab_pairing_per_client` are
  known-insecure** (see Security). Their policy should not be relied on, and
  the ML adapter's policy-gated aggregation is for experiments only. No repair
  is implemented. The `standard` profile refuses both schemes, and the ML
  adapter does not take `mcfe/kp_ab_pairing_per_client`.
- **Charm groups other than BLS12-381.** The keys and public parameters of the
  groups that charm provides (MNT224, BN254, ...) must come from a trusted
  source: its deserializer may hang on a malformed G2 string, and it accepts
  junk under a valid type tag. The attribute-based schemes hold only G1
  elements in their ciphertexts, refuse any other type tag before charm reads
  a string, and refuse a string that is not the one its element serialises to.
  charm ignores bytes after an element, and strings cut short have decoded to
  the honest element, which suggests that it reads past the end of its buffer;
  that check runs after the read, and the other pairing schemes do not make
  it. A charm group has no domain separation tag either: there the key-policy
  MCFE schemes hash a tag to G1 by hashing the domain separation tag, a bar
  and the message as one C string, and only on BLS12-381 is that hash the RFC
  9380 one that the schemes' random-oracle argument takes. Prefer BLS12-381
  for ciphertexts from parties you do not trust.
- **No side-channel hardening.** No scheme is hardened against side channels,
  and the exponentiations of the pairing schemes are not constant-time; for
  `encrypt` of the attribute-based schemes see Security.
- **`mcfe/kp_ab_pairing` is for small vectors and statistics.** Every element
  is a ciphertext of its own, and the aggregator pairs several group elements
  per client and element, so it suits aggregates of up to about 10^3 elements,
  not the gradients of a large model (`docs/choosing.rst`). The ML adapter
  warns (`FEWarning`) of more than 1000 elements and of a discrete-logarithm
  bound above `2**26`. A decryption needs the ciphertexts of all `n` clients,
  also of one whose weight is 0 (NPP22 Remark 10; the library has no
  all-or-nothing layer).
- **One ciphertext per client and tag.** A client must encrypt once under a
  tag: two ciphertexts of one client under one tag have the same hash points
  and give away the difference of the two plaintexts. The scheme classes do
  not check it, as with the other labelled schemes; the ML adapter reserves
  each `(client, label)` pair.
- **Policies, attributes and keys.** A functional key carries its policy
  (key-policy) or its list of attributes (ciphertext-policy) in the clear, and
  a ciphertext carries its list of attributes or its policy: none of the
  attribute-based schemes hides them. Keys are trusted input: the `pp_binding`
  of a key, a ciphertext or a record is a digest of the public parameters,
  which tells the objects of two setups apart and is not a signature.
- **A race between two calls of the ML adapter under one label.** Of two calls
  that pass the check at once with other weights for one label, the first to
  tie it keeps the label and the other is refused (`ValueError`) only after it
  has obtained its key; in the threshold MCFE that the wrapper runs, the
  losing call has already obtained key shares from the servers (its weight key
  share is added to the wrapper's server objects where they lack it), and
  these shares never reach the caller.

## [0.4.1] — 2026-11-22

A patch release with one fix: native code no longer kills forked children on
macOS. Nothing else in the library changes; formats, keys and parameters are
those of 0.4.0. The benchmark scripts of the repository (not part of the
package) gain commands and options (see Added).

### Fixed

- **Forked children no longer crash on macOS after multi-threaded native
  calls (0.4.0 is affected).**
  - *The crash:* the native core's `parallel_for` waited for its worker
    threads in `std::thread::scope`, which parks the calling thread when the
    workers finish after it. On macOS the Rust standard library parks on a
    libdispatch semaphore, and libdispatch refuses to work in the child of a
    fork from a multi-threaded process. So in a child forked from a process
    that had run any kernel with more than one thread (`set_threads`,
    `PYFE4AI_THREADS`), the next multi-threaded native call killed the child
    (SIGTRAP, "BUG IN CLIENT OF LIBDISPATCH: Use-after-free of
    dispatch_semaphore_t"). Every multi-threaded kernel was affected (MCFE,
    MIFE, sampling, Ring-LWE, dense LWE, ristretto255 MCFE), timing-dependent.
    This hits `multiprocessing` with the `fork` start method and any library
    that forks workers.
  - *The fix:* in a process forked from one that has run a native kernel with
    several threads, native calls now run with one thread. The native core
    records the first process that runs several threads (by process id, with
    no wait), so the rule covers direct `pyfe4ai._rust_native` calls and forks
    not made through `os.fork`, and a later `set_threads(n)` in the child does
    not lift it. A child of a process that never ran several threads keeps
    them.
  - *Second guard:* `parallel_for` joins every worker it starts (also when a
    share panics) instead of waiting for them in the scope, so the calling
    thread does not park there either.
  - *Lazy tables:* the native tables built on first use (the Gaussian
    sampler's tables, the BLS12-381 pairing generator, the group order and
    the hash key of its dlog tables) are now built when the extension is
    imported, and the sampler's tables without any wait. A contended first
    build made a thread wait, which the pid rule could not see.
  - *Cost:* native calls in a forked child are single-threaded, on every
    platform: fork-based workers on Linux lose their native threads too.
    Pre-fork servers and fork-based pools that want native threads per worker
    should use `spawn` or `forkserver`. Importing the extension now builds the
    tables: loading the extension module itself (after the `pyfe4ai` package,
    which takes far longer) takes about 3.7 ms on an Apple M-series Mac, most
    of it these tables.
  - *Unchanged:* results; no randomness is cached across calls.
  - The crash is specific to macOS (Linux waits on a futex, not
    libdispatch); this was not run natively on Linux, so that is expected,
    not verified.
  - Regression tests: `tests/native/test_native_fork.py`, and
    `rust/core/tests/fork_*.rs` for the lazy tables and the joined form. They
    fail with SIGTRAP on macOS when the fix is reverted. See
    `docs/threading.rst`, "Processes and fork".
  - With 0.4.0, run multi-threaded native kernels only in processes that do
    not fork afterwards, use the `spawn` or `forkserver` start method, or keep
    one thread (`PYFE4AI_THREADS=1`).

### Added

- `pyfe4ai.backend.effective_threads()`: the thread count one native call
  uses in this process (1 in a forked child of a process that ran several).
  `backend_info()["threads"]` now reports it instead of the configured
  count; the two differ only in such a child.
- Benchmarks: `--security-profile` for the scheme-family commands of
  `benchmarks/run.py` (`sife` to `quadratic`, `ndarray`), and the commands
  `fl-aggregation`, `fl-multiparty` and `setup-costs` (gradient aggregation
  through the ML adapter, the threshold and decentralized flows, and
  parameter generation of every registry entry); the family commands also
  cover the SIFE, MIFE and quadratic schemes they left out.
- Benchmarks: `fl-compare --weights`, one integer weight per client (default
  all 1), for the weighted FL aggregation.

## [0.4.0] — 2026-10-26

**Highlights.** An optional Rust extension runs the lattice, threshold,
ristretto255 and BLS12-381 code natively (an MCFE Ring-LWE round of 10^4
gradient elements: 18 ms per client instead of 198 ms); a cryptographic code
review fixed, among others, a leak in the threshold LWE layers of v0.3.0;
exact Gaussian sampling by default for the lattice MIFE / MCFE schemes, and
faster threshold MCFE defaults; schemes are built
by id with `pyfe4ai.create("family/variant", config)`, and the package and
its class names were reorganised.

**Upgrading from v0.3.0** -- see the
[upgrade guide](https://spire-studio.github.io/pyfe4ai/docs/upgrading.html):
update imports (Code organization); re-key the threshold LWE layers after
finishing only the v0.3.0 rounds that must finish (with `t < s` their
partial decryptions still leak); store and transmit the `sharing_id` of
`mcfe/ring_lwe_threshold` key shares and partial decryptions; regenerate the
keys of `sife/lwe` / `mife/lwe` with `lwe_n = "auto"` and of the pairing
schemes (BLS12-381); move the parameter cache from `./config/`; expect
`FESchemeError` where `combine_decrypt` returned `None` for partial
decryptions of different ciphertexts (`None` still means a value out of
range); use `str` or `int` ids. PyFE4AI remains an experimental research
prototype, not recommended for production use.

### Code organization (breaking)

- **Modules moved** (no aliases remain at the old paths; algorithms,
  parameters and serialized formats are unchanged). The package is now in
  layers: `pyfe4ai.core` (base classes and the parameter cache, the
  configurations, the serialized objects and their versions, security
  profiles, review status, one-time precomputations, exceptions),
  `pyfe4ai.schemes` (the families, plus `schemes.common` and
  `schemes.threshold`), `pyfe4ai.primitives` (lattices, sampling, hashing,
  groups, pairings), `pyfe4ai.backend` (native or Python implementation)
  and `pyfe4ai.ml` (the ML adapter). `pyfe4ai` exports its entry points
  (see `pyfe4ai.create()` below); the configuration types are the config classes of
  `pyfe4ai.core.config` (see Formats, versions and configurations), no
  longer re-exported by `pyfe4ai.schemes`. Update imports as follows:

  | Old | New |
  |---|---|
  | `pyfe4ai.utils.ml_adapter` | `pyfe4ai.ml` (defined in `ml.wrapper`, `ml.serialization`, `ml.gradients`, `ml.threshold` and `ml.inference`; its scheme table `_SCHEME_REGISTRY` and `_LABEL_SCHEMES`: the scheme registry `pyfe4ai.core.registry`, see Scheme registry) |
  | `pyfe4ai.utils.quantization` | `pyfe4ai.ml.quantization` |
  | `pyfe4ai.utils.exceptions`, the exceptions re-exported by `pyfe4ai.utils` | `pyfe4ai.core.exceptions` |
  | `pyfe4ai.utils.crypto_constants` | `pyfe4ai.core.constants` |
  | `pyfe4ai.utils.crypto_utils`, its hashes (`hash_to_qr_group`, `hash_to_zn2_star`, `paillier_base`, `hash_to_zq_vector`, ...) | `pyfe4ai.primitives.hashing` |
  | `pyfe4ai.utils.crypto_utils`, its groups (`generate_group_primes`, `group_generator_fe`, `group_generator_threshold_fe`, `is_dl_group`, `is_dcr_modulus`, `RFC3526_PRIMES`, ...) | `pyfe4ai.primitives.groups.integer_groups` |
  | `pyfe4ai.utils.sampling_utils` | `pyfe4ai.primitives.sampling` |
  | `pyfe4ai.utils.ring_lwe_utils`, `.lwe_utils`, `.lwe_matrix`, `.matrix_utils` | `pyfe4ai.primitives.lattice.ring_lwe_utils`, `.lwe_utils`, `.lwe_matrix`, `.matrix_utils` (`canonical_ring_ciphertext`: `pyfe4ai.core.formats.binary`, see Formats, versions and configurations) |
  | `pyfe4ai.utils.modular_utils`, `.dlog_solver` | `pyfe4ai.primitives.groups.modular_utils`, `.dlog_solver` |
  | `pyfe4ai.utils.pairing_backend`, `.pairing_utils` | `pyfe4ai.primitives.pairing.pairing_backend`, `.pairing_utils` |
  | `pyfe4ai.utils.validation` | `pyfe4ai._validation` (internal) |
  | `pyfe4ai.schemes.ipfe` | `pyfe4ai.core.base` |
  | `pyfe4ai.schemes.status`, `pyfe4ai.schemes.profiles` | `pyfe4ai.core.status`, `pyfe4ai.core.profiles` (the profile rules, `resolve` and its tables: `pyfe4ai.core.config`; the status entries, `SchemeStatus` and the status values, and the scheme kinds: `pyfe4ai.core.registry`, see Scheme registry) |
  | `pyfe4ai.schemes.abdp15_lwe`, `.ddh_base` | `pyfe4ai.schemes.common.abdp15_lwe`, `.ddh_base` |
  | `pyfe4ai.schemes.config_types` (TypedDicts) | `pyfe4ai.core.config` (config classes; see Formats, versions and configurations) |
  | `pyfe4ai.schemes.threshold_utils` | split into `pyfe4ai.schemes.threshold.sharing`, `.binding`, `.codec` and `.roles` (names unchanged; see the next table) |
  | `pyfe4ai.logger` (`init_logging_config`), `pyfe4ai/config.yaml` | removed (see Logging) |

  The threshold schemes share these modules (`schemes.threshold`):
  `sharing` (Shamir, replicated and seed-expanded replicated sharing, dealt
  and added up for an enrolled set), `binding` (what key shares,
  ciphertexts and partial decryptions are bound to: `pp_binding`, the
  binding fields of each threshold LWE scheme, weights, client MAC tags),
  `codec` (encodings
  of key material, threshold ciphertexts and partial decryptions, strict
  parsing), `store` (stores and caches of key-share parts and sums, their
  locks), `roles` (server and combiner logic: checks, the flooding noise,
  combination) and `kl`. The names of v0.3.0's `threshold_utils` moved:

  | Old (`pyfe4ai.schemes.threshold_utils`) | New |
  |---|---|
  | `eval_poly`, `share_secret`, `lagrange_coefficient_at_zero`, `lagrange_at_zero`, `center_mod`, `share_points`, `validate_threshold` | `pyfe4ai.schemes.threshold.sharing` |
  | `fusion_weight_id`, `check_fusion_weight`, `client_server_mac_keys`, `ciphertext_tag`, `tag_ciphertext`, `check_ciphertext_tags` | `pyfe4ai.schemes.threshold.binding` |
  | `ciphertexts_digest` | `pyfe4ai.schemes.threshold.codec` |
  | `validate_enrolled`, `validate_partial_decryptions`, `partial_groups`, `combine_consistently`, `combine_elementwise` | `pyfe4ai.schemes.threshold.roles` |

  The construction ids of the threshold LWE layers (private constants of the
  scheme modules) are in `pyfe4ai.core.versions` (`TMIFE_LWE_*`,
  `TMCFE_LWE_*`, `TMCFE_RING_LWE_*`).

  Objects pickled by an earlier version that refer to a moved module (for
  example a pickled `FESchemeWrapper`, which holds a `QuantizationConfig`)
  do not load. The serialized keys, shares, ciphertexts and partial
  decryptions (JSON and binary) are unchanged.
- **Formats, versions and configurations** (this reorganisation itself
  changes no serialized byte, accepted or refused input, or exception):
  - `pyfe4ai.core.formats` declares every serialized object -- parameter
    records, public parameters, encryption keys, functional keys, key
    shares (whole, weight and label parts, replicated pieces), ciphertexts,
    partial decryptions, the ML wire objects -- as a `Record`: its fields in
    wire order, what each holds and what an absent field means. A record is
    a typed view of the object's dict itself (`Record.from_dict(d).to_dict()
    is d`; reading a field is the dict read, with its exception), and the
    schemes build and read their objects through them. The byte codecs of
    the Ring-LWE ciphertexts are in `core.formats.binary`.
  - `pyfe4ai.core.versions` holds every version marker and compatibility
    decision in one place: parameter-record ids, the threshold construction
    ids, the sharing, flooding, label-hash and ciphertext-format markers with
    what their absence means, sharing ids, key-share parts, the flooding
    noise version and the state versions, with the checks that accept,
    refuse or regenerate (the schemes call them where they checked before).
  - `pyfe4ai.core.config`: a key generator's config is converted at entry
    into the config class of its scheme (`MCFERingLWEConfig`,
    `ThresholdMCFERingLWEConfig`, ...; a `dict` subclass, so dict configs keep
    working) and completed by its security profile there; each class
    declares its options with their defaults and accepted values
    (`config.ring_n` reads an option with its default). The page
    *Configuration options* of the documentation lists every scheme's
    options, their defaults under each profile and the refused combinations,
    rendered from these declarations. The `TypedDict`s of
    `schemes.config_types` are replaced by these classes, which keep
    their names where a class remains (`DDHConfig(sec_param=128, eta=3)`
    still builds a config); for static typing they are `dict` subclasses,
    not `TypedDict`s.

  | Old | New |
  |---|---|
  | `pyfe4ai.schemes.config_types`: `FEBaseConfig`; `DDHConfig`, `DamgardDDHConfig`, `LWEConfig`, `RingLWEConfig`, `PaillierConfig`, `PairingIPEConfig`, `CryptoConfig`; `MCFELWEConfig`, `MCFERingLWEConfig`, `ThresholdMCFELWEConfig`, `ThresholdMCFERingLWEConfig`, `QuadraticQuadConfig`, `QuadraticSGPConfig`, `MultiInputQuadraticConfig` | `pyfe4ai.core.config`: `SchemeConfig`; the same names, but `QuadraticMIQFEConfig` (see Class names) |
  | the same module: `PairingMultiIPEConfig`, `PartFHIPEConfig`, `ThresholdDDHConfig`, `ThresholdLWEConfig`, `ThresholdPairingMultiIPEConfig` | `pyfe4ai.core.config`: `MIFEFHMultiIPEPairingConfig`, `SIFEPartFHIPEPairingConfig`, `ThresholdConfig` (and `ThresholdMIFEDDHConfig`, `ThresholdMCFEDDHConfig`), `ThresholdSharingConfig` (and `ThresholdMIFELWEConfig`), `ThresholdMCFEFHMultiIPEPairingConfig` |
  | `pyfe4ai.schemes.profiles`: `resolve`, `STANDARD_PAIRING_GROUP`, `_STANDARD_MINIMA`, `_STANDARD_FIXED`, `_REFUSED` | `pyfe4ai.core.config`: `resolve`, `STANDARD_PAIRING_GROUP`, `STANDARD_MINIMA`, `STANDARD_FIXED` (and `STANDARD_PRESETS`); `_REFUSED`: the `refused` reason of each scheme in `pyfe4ai.core.registry` |
  | `pyfe4ai.utils.ring_lwe_utils.canonical_ring_ciphertext` | `pyfe4ai.core.formats.binary.canonical_ring_ciphertext` |
  | `pyfe4ai.schemes.abdp15_lwe.CONSTRUCTION`; the record ids of the other schemes (private constants) | `pyfe4ai.core.versions`: `SIFE_LWE_RECORD`, `MIFE_LWE_RECORD`, `SIFE_FULLYSEC_LWE_RECORD`, ..., `DMCFE_PAILLIER_RECORD` (the same values) |
- **`pyfe4ai.create()` and the top-level package**:
  `pyfe4ai.create("family/variant", config=None, **options)` builds the
  key generator of a scheme exactly as its class does (config class and
  security profile; not set up -- call `setup()`) and returns it with the
  scheme's crypto class as `CreatedScheme(key_generator, crypto)`:
  `kg, MCFE = pyfe4ai.create("mcfe/ring_lwe", n=3)`; `options` are added to
  a copy of `config`. `pyfe4ai` now exports `create`, `CreatedScheme`, the
  registry queries `list_schemes(family, capabilities=..., status=...,
  kind=...)`, `get_scheme` (a `Scheme`: classes, kind, capabilities, review
  status), `CAPABILITIES`, `get_scheme_status` and `SchemeStatus`, and every
  exception and warning of the library: `FEError`, `FEConfigError`,
  `FEKeyError`, `FEValidationError`, `FESchemeError`, `MixedSharingsError`,
  `FESecurityWarning` and `FEWarning`, and `backend_info()` (see Added). It
  no longer re-exports `SIFE`,
  `SIFEKeyGenerator`, `MIFE`, `MIFEKeyGenerator`, `MCFE` and
  `MCFEKeyGenerator`: use `create()`, or import the classes under their new
  names from the family packages (`from pyfe4ai.schemes.sife import
  SIFEDDH`). `import pyfe4ai` no longer imports the scheme modules (and with
  them the native extension); they are imported when first used. The API
  page of the documentation lists the public modules (`pyfe4ai`, the family
  packages, `core.registry`, `core.config`, `core.status`, `core.profiles`,
  `core.exceptions`, `pyfe4ai.ml`, the backend selection of
  `pyfe4ai.backend` and a few named entry points) and the internal ones
  (`core.base`, `core.formats`, `core.versions`, `core.one_time`,
  `core.forksafe`, `schemes.common`, `schemes.threshold`, `primitives`, ...), which may change
  without notice.
- **Scheme registry** (`pyfe4ai.core.registry`): one entry per scheme,
  `SCHEMES`, the single source of what the library records about it -- its
  id `family/variant`, module and classes (key generator, crypto class,
  config class; named after the id, see Class names), its kind, the reason
  the `standard` profile refuses it (if it does), its review status and its
  capabilities: `labels`, `threshold`, `decentralized`, `pairing`,
  `ml_servers` (the ML adapter runs its decryption servers), `binary_ct`
  and `rns`. The tables that were kept apart are derived from it:
  `core.status.SCHEME_STATUS` (and the README and documentation tables),
  `core.profiles.SCHEME_KIND`, the refusals of `core.config.resolve` (the
  former `_REFUSED`), the schemes of the ML adapter (its private
  `_SCHEME_REGISTRY` and `_LABEL_SCHEMES` are removed) and the scheme lookups
  of the benchmark scripts. `SchemeStatus` and the status values are defined in the registry
  (still importable from `pyfe4ai.core.status`, which keeps the status
  queries); `get_scheme_status` also takes `"family/variant"`. The
  configuration page lists the schemes of each kind and the refusals in
  registry order.
- **Class names**: the classes of every scheme are named after its id
  `family/variant`, one name per class: `Threshold` or `Decentralized` for
  the variants with that suffix, then the family (`SIFE`, `MIFE`, `MCFE`,
  `Quadratic`), then the rest of the variant in CamelCase with its acronyms
  in capitals; the key generator adds `KeyGenerator`, the config class
  `Config` (`mcfe/ring_lwe`: `MCFERingLWE`, `MCFERingLWEKeyGenerator`,
  `MCFERingLWEConfig`). The classes below are renamed (each with its
  `...KeyGenerator`); the aliases that the family packages exported
  (`DMCFE`, `DMCFELWE`, `DMCFERingLWE`, `DynamicSIFE`, `SIFEDamgardDDH`,
  `MIFEDamgardDDH`, `MCFEDamgardDDH` and their `...KeyGenerator`) are
  removed, and no alias remains at an old name. `pyfe4ai.schemes.sife`,
  `.mife`, `.mcfe` and `.quadratic` export the classes of every scheme of
  their family (now also `SIFEDDHRistretto255`, `SIFEFullySecRingLWE`,
  `MIFEDDHRistretto255` and `MCFEDDHRistretto255`). Serialized keys,
  shares, ciphertexts, partial decryptions and parameter records contain
  no class name and are unchanged (the scheme-type folders of the parameter
  cache, such as `authority/SIFE/`, keep their names). Objects pickled by an
  earlier version that refer to a renamed class do not load
  (`AttributeError`); the threshold MCFE over Ring-LWE keeps its names, and
  refuses its key generators, clients and servers pickled by v0.3.0 ("pickled
  by an incompatible version of pyfe4ai").

  | Scheme | Old (v0.3.0) | New |
  |---|---|---|
  | `sife/ddh` | `SIFE`, `SIFEKeyGenerator` | `SIFEDDH`, `SIFEDDHKeyGenerator` |
  | `sife/ddh_dynamic` | `SIFEDynamic` (alias `DynamicSIFE`) | `SIFEDDHDynamic` |
  | `sife/damgard` | `SIFEDamgard` (alias `SIFEDamgardDDH`) | `SIFEDamgard` |
  | `sife/fh_ipe_pairing` | `SIFEFHIPE` | `SIFEFHIPEPairing` |
  | `sife/part_fh_ipe_pairing` | `SIFEPartFHIPE` | `SIFEPartFHIPEPairing` |
  | `mife/ddh` | `MIFE` | `MIFEDDH` |
  | `mife/damgard` | `MIFEDamgard` (alias `MIFEDamgardDDH`) | `MIFEDamgard` |
  | `mife/fh_ipe_pairing` | `MIFEFHIPE` | `MIFEFHIPEPairing` |
  | `mife/fh_multi_ipe_pairing` | `MIFEFHMultiIPE` | `MIFEFHMultiIPEPairing` |
  | `mife/ddh_threshold` | `ThresholdMIFE` | `ThresholdMIFEDDH` |
  | `mcfe/ddh` | `MCFE` | `MCFEDDH` |
  | `mcfe/damgard` | `MCFEDamgard` (alias `MCFEDamgardDDH`) | `MCFEDamgard` |
  | `mcfe/fh_multi_ipe_pairing` | `MCFEFHMultiIPE` | `MCFEFHMultiIPEPairing` |
  | `mcfe/fh_multi_ipe_pairing_threshold` | `ThresholdMCFEFHMultiIPE` | `ThresholdMCFEFHMultiIPEPairing` |
  | `mcfe/fh_multi_ipe_pairing_decentralized` | `DecentralizedMCFEFHMultiIPE` | `DecentralizedMCFEFHMultiIPEPairing` |
  | `mcfe/ddh_threshold` | `ThresholdMCFE` | `ThresholdMCFEDDH` |
  | `mcfe/ddh_decentralized` | `DecentralizedMCFE` (alias `DMCFE`) | `DecentralizedMCFEDDH` |
  | `mcfe/lwe_decentralized` | `DecentralizedMCFELWE` (alias `DMCFELWE`) | `DecentralizedMCFELWE` |
  | `mcfe/ring_lwe_decentralized` | `DecentralizedMCFERingLWE` (alias `DMCFERingLWE`) | `DecentralizedMCFERingLWE` |
  | `quadratic/miqfe` | `MultiInputQuadratic` | `QuadraticMIQFE` |

  The other schemes keep their class names (`SIFELWE`, `MCFERingLWE`,
  `ThresholdMCFERingLWE`, `DecentralizedMCFEPaillier`, `QuadraticSGP`, ...).
- **Logging**: the library no longer configures logging or writes log
  files. `pyfe4ai.logger.init_logging_config()` and the packaged
  `config.yaml` (console and rotating files under `./logs/`) are removed;
  the `pyfe4ai` logger has a `NullHandler`, and the modules log to
  `logging.getLogger(__name__)` as before. Configure logging in the
  application (e.g. `logging.basicConfig(level=logging.DEBUG)`); without
  it, the library's log messages are no longer printed by Python's
  last-resort handler. What an application should see is therefore also
  issued as a warning, `pyfe4ai.core.exceptions.FEWarning` (a
  `UserWarning`, not an `FESecurityWarning`): a cached parameter record that
  no longer matches its configuration or is unreadable and is regenerated
  (with new parameters and seeds), a request answered with `None` (an
  unknown server id, an unknown client id in the MIFE and MCFE DDH schemes
  -- the other schemes answer an unknown client with `None` silently --, a
  decryption out of range or with a wrong key), and a slower
  fallback (an RNS modulus of the threshold Ring-LWE MCFE with more factors
  than the native ring, a modulus without an NTT root). Each warning is
  attributed to the application's call (the first caller outside pyfe4ai),
  so the default filter shows it once per call site, and its text holds no
  caller-supplied value (an unknown id is in the log record only). A
  warnings filter by module therefore matches the application's module: a
  filter such as `ignore::pyfe4ai.core.exceptions.FEWarning:pyfe4ai.*` no
  longer matches the library's `FEWarning`s, while one on the
  application's own module does; filters by category are unaffected
  (`FESecurityWarning`s are attributed the same way, see Changed). PyYAML is
  no longer a dependency.
- **Parameter cache location**: key generators keep their parameter
  records in a per-user cache directory instead of `./config/` of the
  working directory: `~/Library/Caches/pyfe4ai` on macOS,
  `$XDG_CACHE_HOME/pyfe4ai` (`~/.cache/pyfe4ai`) on Linux and other POSIX
  systems, `%LOCALAPPDATA%\pyfe4ai\Cache` on Windows
  (`pyfe4ai.core.base.default_cache_dir()`). The `PYFE4AI_CACHE_DIR`
  environment variable overrides it, and a `cache_dir` entry in a key
  generator's config (also through the ML wrapper's key-generator config)
  overrides both. Below that directory the layout and the records are
  unchanged (`authority/<scheme type>/param.json`, `param-rns.json`, ...):
  to keep an existing cache, move `./config/authority` there or set
  `PYFE4AI_CACHE_DIR=./config`. The cache is trusted (see the README's
  known issues): it must not be writable by others.
- **Threads, processes and copies**: a documentation page
  (`docs/threading.rst`) lists the process-wide state, the objects several
  threads may share, and what copies, pickles and `fork()` do to caches,
  locks and secrets; the library registers one fork handler
  (`pyfe4ai.core.forksafe`), and `tests/state/test_global_state.py` refuses
  new module-level caches or locks.
- **Tests by topic**: the test modules at the top of `tests/` moved into
  one directory per topic (`tests/<group>/`, file names unchanged); the
  scheme tests (`tests/sife/`, `mife/`, `mcfe/`, `quadratic/`) stay, and the
  security regression tests are in `tests/security/`.
  `tests/conftest.py` marks every test with its group (`pytest -m
  threshold`), `core` (no pairing backend needed) or `extended` (pairing
  schemes and quadratic FE), `native` (needs the extension or the
  `rust/core` C ABI) and `slow` (2 s or more); the marks are registered in
  `pyproject.toml`, which now passes `--strict-markers`. See CONTRIBUTING.md,
  "Tests".

  | Old (`tests/`) | New |
  |---|---|
  | `test_scheme_status.py`, `test_exceptions.py` | `tests/api/` |
  | `test_client_lists.py`, `test_param_cache.py`, `test_param_cache_secrets.py` | `tests/config/` |
  | `test_security_profiles.py`, `test_ring_parameters.py`, `test_wide_lwe.py` | `tests/params/` |
  | `test_sampling.py` | `tests/sampling/` |
  | `test_ntt.py`, `test_lwe_matrix.py`, `test_plaintext_encoding.py` | `tests/lattice/` |
  | `test_crypto_primitives.py`, `test_dlog_solver.py`, `test_pairing_groups.py` | `tests/primitives/` |
  | `test_threshold_consistency.py` | `tests/threshold/` |
  | `test_ml_adapter.py`, `test_quantization.py` | `tests/ml/` |
  | `test_weight_validation.py`, `test_paillier_decrypt_hardening.py`, `test_ndarray_decrypt_failures.py` | `tests/hardening/` |

  The groups `backend`, `native`, `offline` and `state` hold tests added
  after v0.3.0.
- **Benchmarks: one command line** `benchmarks/run.py <command>` replaces
  the scripts of `benchmarks/` (the code of each command is in
  `benchmarks/commands/`; options and output unchanged, `run.py --help` lists
  the commands, `run.py <command> --help` the options; the new benchmarks are
  listed under Added):

  | Old (`python benchmarks/...`) | New (`python benchmarks/run.py ...`) |
  |---|---|
  | `benchmark_sife_instantiations.py` | `sife` |
  | `benchmark_mife_instantiations.py` | `mife` |
  | `benchmark_mcfe_instantiations.py` | `mcfe` |
  | `benchmark_dmcfe_instantiations.py` | `dmcfe` |
  | `benchmark_tmife_instantiations.py` | `tmife` |
  | `benchmark_tmcfe_instantiations.py` | `tmcfe` |
  | `benchmark_lwe_family.py` | `lwe-family` |
  | `benchmark_fh_multi_ipe_family.py` | `fh-family` |
  | `benchmark_quadratic_family.py` | `quadratic` |
  | `benchmark_ndarray_helpers.py` | `ndarray` |
  | `benchmark_ntt.py` | `ntt` |
  | `fl_path_coverage.py` | `fl-coverage` |
- **Repository layout**: `Dockerfile.pairing` moved to
  `docker/Dockerfile.pairing` (`docker build -f docker/Dockerfile.pairing
  -t pyfe4ai-pairing .`); the parameter estimators moved to
  `tools/params/` (`tools/params/estimate_ring_lwe.py`, ...); the `logs/`
  folder is gone (Logging);
  `requirements.txt` is removed: `pyproject.toml` is the only list of
  dependencies (`pip install -e ".[test]"`), and `environment.yml` keeps
  the conda-specific parts (Python, pip, gmpy2 from conda-forge).

### Breaking changes and upgrade notes

- **Re-key the threshold LWE layers** (`mife/lwe_threshold`,
  `mcfe/ring_lwe_threshold`, `mcfe/lwe_threshold`). This release refuses
  every key share issued by v0.3.0 (`FEKeyError`): the derandomised flooding
  noise has a new derivation (decryption keys carry `noise_version = 2`; new
  construction ids), and key shares are bound to their public parameters
  (`pp_binding`, see Security). For `t < s` the key is also shared
  differently (replicated sharing, see Security) under new parameter
  records, so `setup()` draws a new public matrix or polynomial. To upgrade:
  1. finish with v0.3.0 only the rounds that must finish under the old keys
     (the leak described under Security remains for them: with `t < s`
     every partial decryption under v0.3.0 key shares leaks);
  2. run this release's key generator (`setup()`, `get_private_keys`,
     `get_decryption_keys`) and hand out the new client keys and key shares;
  3. discard the old key shares.
- **Shamir sharing with `t < s` is refused** by the key generators of these
  layers under `standard` and warns (`FESecurityWarning`) under `toy`.
  Servers refuse Shamir key shares with `t < s` (`FESchemeError`) unless
  their crypto config has `legacy_shamir="warn"`, which never applies to
  public parameters of the `standard` profile and has no environment
  variable. `"shamir"` stays the default for `t = s`, with unchanged outputs.
- **New defaults of `mcfe/ring_lwe_threshold`** (both profiles):
  * binary ciphertexts and partial decryptions (`ct_format="binary"`);
  * an RNS modulus (`ring_modulus="rns"`): `q` is a product of at least three
    NTT primes below `2^62` (four of about 54 bits under `standard`), each
    above `s`;
  * split key shares (`key_shares="split"`): a server first receives its
    share of the label-independent part of the key once per weight vector
    (`get_weight_key_share` at the key generator, `add_weight_key_share` at
    the server; `has_weight_key_share`), then per round only the shares of
    the label terms, which `get_decryption_keys` returns unless
    `key_part="full"`. The key generator keeps the sharings of the last 64
    weight vectors (`threshold.store.WEIGHT_SHARINGS_KEPT`); weights issued again after that
    get a new share set, and their servers need the new weight part;
  * uniform flooding of the partial decryptions (`flooding="uniform"`, noise
    on `[-2^tau, 2^tau)` with `tau = bits(B) + stat_param`, read from the
    request's seeded SHAKE-256 stream): the same statistical distance per
    coefficient as the Gaussian, and `q` of 212 instead of 215 bits under
    `standard` (what it gives up against the Gaussian beyond that bound is in
    the module docstring).

  `ct_format="json"`, `ring_modulus="prime"`, `key_shares="full"` and
  `flooding="gaussian"` select the formats of v0.3.0 (JSON ciphertexts, a
  prime `q`, whole key shares, Gaussian flooding); re-keying is still
  required (above). Cached v0.3.0 parameter records are re-derived; RNS
  records are kept in `param-rns.json`, beside the prime's `param.json`.
  Mixed formats are refused with a message that names the fix (a label part
  without its weight part, JSON ciphertexts under binary public parameters,
  and the other way round). The opt-in `sharing="replicated-seeded"` issues
  whole key shares.
- **Sharing ids** (`mcfe/ring_lwe_threshold`). Every sharing the key
  generator issues -- whole key shares, or the label parts of one label --
  has a random `sharing_id`, which the partial decryptions carry. Partials of
  two sharings of one key would decode to a wrong value inside the decoding
  bound rather than fail, so combiners refuse them
  (`pyfe4ai.core.versions.MixedSharingsError`:
  fetch the label parts again for all servers; the ML adapter's
  `aggregate_gradients` does this once by itself). A label part asked for
  again after it left the key generator's cache (the last 16 labels per
  weight vector, `threshold.store.LABEL_PARTS_KEPT`) is a new sharing. **Store and transmit
  the `sharing_id` with every key share and partial decryption**: partials
  without one combine only with each other, so a layer that drops it on all
  sides would let two sharings be mixed unnoticed.
- **MCFE label hash** (`mcfe/ring_lwe` and its threshold and decentralized
  variants; the dense-LWE MCFE family `mcfe/lwe`, `fullysec_lwe`,
  `lwe_threshold`, `lwe_decentralized`): labels are hashed to `Z_q` by
  rejection sampling from SHAKE128 (`label_hash="shake128-rejection"`, the
  new default), exactly uniform and cheaper, so **MCFE ciphertexts and
  functional-key terms differ from v0.3.0**. Data without the field -- that
  of v0.3.0 -- is read as `"shake256-wide"`, the v0.3.0 hash, so v0.3.0
  public parameters, keys and ciphertexts keep working together;
  `label_hash="shake256-wide"` gives new setups the old hash. The mode is
  recorded in the public parameters, client keys, functional keys, key shares
  and ciphertext layers, and data of different modes is refused instead of
  decrypting to wrong sums.
- **ABDP15 LWE dimensions** (`sife/lwe`, `mife/lwe`; see Security): records
  cached for `lwe_n = "auto"`, in any profile, no longer match their
  re-derivation and are regenerated on load with a new seed for `A`. Keys,
  public parameters and ciphertexts made under the old record stop matching
  it, and the only signs are a logged error and an `FEWarning`: **generate
  keys again after upgrading.** Records for an explicit `lwe_n` (such as the `toy` default 32)
  are kept; under `standard` an explicit `lwe_n` that meets only the old rule
  is refused. Under `toy`, `mife/lwe_threshold` with `lwe_n = "auto"` picks a
  larger dimension (3456 -> 3904 for `X = Y = 20`, `stat_param = 64`) and
  raises where nothing up to 6144 fits.
- **Ring-LWE MIFE / MCFE parameters** (`mife/ring_lwe`, `mcfe/ring_lwe` and
  its threshold and decentralized variants) are sized for messages of norm
  `3X` (see Security): cached parameters are re-derived (construction
  `acfgu18-bmms21/v5`), and `q` grows by 3 to 4 bits.
- **Pairing groups:** every pairing-based scheme defaults to BLS12-381 from
  the Rust extension, under both profiles. Toy keys, public parameters and
  ciphertexts of earlier versions (MNT224) cannot be read on it; pass
  `pairing_group_param="MNT224"`, with charm-crypto installed, to keep using
  them. Under `standard` BLS12-381 replaces BN254 (about 100-bit) and still
  emits a `FESecurityWarning` (about 120-126-bit security). Without the Rust
  extension the pairing-based schemes need charm-crypto and an explicit
  group.
- **Exact Gaussian sampling by default** (FACCT, see Security) for the
  Ring-LWE MIFE / MCFE family (keys and encryption noise), the dense-LWE
  MCFE keys `t`, `sife/fullysec_ring_lwe` and, under `standard`, the
  public-key noise of ABDP15 (`sife/lwe`, `mife/lwe`). These schemes record
  `gaussian_sampler` in their public parameters and ignore the process-wide
  choice (`set_gaussian_sampler`, `PYFE4AI_GAUSSIAN_SAMPLER`); `standard`
  refuses `gaussian_sampler="rounded"` for them, `toy` still accepts it.
  Formats are unchanged; public parameters without the field (earlier
  versions) give FACCT to new encryptions.
- **Refused under `standard`**, besides the ALS16 schemes and
  `mcfe/paillier_decentralized`: `mife/lwe_threshold` (no parameter set is
  both secure and usable, see Security), an explicit `sharing="shamir"` with
  `t < s`, `gaussian_sampler="rounded"` for the schemes above, and ABDP15
  dimensions below the new rule. Both profiles refuse `stat_param` above 256
  and thresholds that are not integers (also `t=True`).
- **Pickles are not portable across versions.** Keep pickled scheme objects
  within one version (e.g. for multiprocessing or Ray); the threshold
  Ring-LWE MCFE key generator, clients and servers refuse a state pickled by
  another version with a clear error (create the object again).
- The threshold LWE layers record `threshold_construction` and
  `security_profile` in their public parameters, and servers refuse
  constructions they do not know or of another sharing. The `ddh` key
  generators refuse a `group` other than `"modp"` instead of ignoring it
  (ristretto255 is the `ddh_ristretto255` variant, see Added).

### Security

Fixes from a cryptographic code review of the schemes and of the new native
code (October 2026), and from the follow-up checks of the fixes.

- **Threshold LWE layers: Lagrange-multiplier leak; v0.3.0 and earlier are
  affected** (`mife/lwe_threshold`, `mcfe/ring_lwe_threshold`,
  `mcfe/lwe_threshold` with `t < s`; severity High, practical impact
  Medium).
  * **Mechanism.** These layers Shamir-shared the functional key for every
    `t < s`. An honest partial decryption then differs from its simulation
    (from the result and a coalition's key shares) by `M nu`, where `nu` is
    the decryption noise and `M` a product of Lagrange coefficients. For
    `s >= 3` and `t < s`, `M = r / d` is not an integer for some corrupted
    set, enrolled set and server, and `d` times the partial minus the
    computable part reveals `nu mod d`, whatever the flooding width.
  * **Who can read it.** With `s = 3, t = 2`, server 2 corrupted and enrolled
    set {1, 3}, `nu mod 4` was read from every tMIFE-LWE partial and every
    tMCFE-Ring-LWE coefficient. Combining enrolled sets raises the modulus
    (144 at `(5, 3)`, about `2^25` at `(10, 6)`, at most `2^25.5` for
    `s <= 10`). Fewer than `t - 1` corrupted servers can suffice, and for
    many `(s, t)` none: the aggregator alone reads `nu` modulo `(s - 1)!` for
    `t = 1`, 6 at `(5, 2)` and 120 at `(7, 2)`. At `(2, 1)` no residue leaks;
    integer multipliers above 1 (up to 4 at `(3, 2)`) multiply the
    statistical distance of the flooding.
  * **Consequences.** With `nu` exact, the tMIFE-LWE functional key would
    follow from the partials by linear algebra. At the `standard` parameters
    the leak is partial -- at most about 25 bits of `nu` per ciphertext for
    `s <= 10`, against noise bounds of about `2^67` (tMIFE-LWE) and `2^71`
    (tMCFE-Ring-LWE) -- and no key or plaintext recovery has been shown. In
    tMCFE-LWE the multipliers narrow the error of its LWE argument, up to
    9-fold at `(3, 2)` and 869-fold at `(5, 3)`.
  * **Not affected:** `t = s`, and the DDH and pairing threshold layers,
    which interpolate exactly in the exponent.
  * **Fix.** For `t < s` the key is shared additively over the
    `(t - 1)`-subsets of the servers (`sharing="replicated"`, the new
    default): piece `T` is held by the servers outside `T` and added by the
    smallest enrolled one, every multiplier is 0 or 1 and the flooding
    argument holds, with `q`, `ring_n` and `lwe_n` unchanged. A server holds
    `C(s - 1, t - 1)` key pieces instead of one share (126 at `(10, 5)`); the
    opt-in `sharing="replicated-seeded"` (see Added) stores at most one full
    piece. Re-key as described in the upgrade notes; the README's Known
    Issues has the details.
- **Exact discrete Gaussians.** The double-precision rounded sampler (shared
  Box-Muller radii, ties to even, nothing beyond 8.57 sigma) is about
  `2^-12` to `2^-4` from i.i.d. `D_{Z,sigma}` per ciphertext and `2^-25` to
  `2^-15` per key, against the `2^-128` budgets of the BMMS21 and ABMPSW20
  proofs. The schemes listed in the upgrade notes now sample with FACCT
  (Zhao, Steinfeld and Sakzad 2020; about `2^-185` per sample). ALS16, the
  DCR schemes and ABDP15 under `toy` still follow the library-wide sampler,
  rounded by default (README, Known Issues).
- **ABDP15 LWE schemes sized by the proof that covers them** (`sife/lwe`,
  `mife/lwe`). Theorem 2 of the PKC 2015 paper, cited so far, does not cover
  noisy LWE keys. The proof is that of the full version (ePrint 2015/017,
  Oct. 2015: Thm. 4.4 with Thms. 6.6 and 6.7), written out in F. Bourse's PhD
  thesis (ENS 2017, Thm. 4.3.5 with Thms. 8.2.2, 8.2.3, 8.3.2). It reduces to
  LWE with error width `sigma' = sigma / (1 + B sqrt(eta))` (`B = 2X`, and
  `4X` per slot of `mife/lwe` in the library's ACFGU18 composition), and
  `standard` now reads the 128-bit lattice-estimator table at `sigma'`
  instead of `sigma`: `lwe_n` grows by 17 to 67 percent for
  `8 <= X = Y <= 1000`, e.g. 896 -> 1280 for `eta = 10`, `X = Y = 50`, and
  1024 -> 1408 for 100 MIFE slots of `eta = 1`; an encryption costs about
  twice as much. No attack is known: the old dimensions still meet the
  estimator for an attack on the public key alone.
- **`mife/lwe_threshold` is refused under `standard`**, like ALS16 and
  dMCFE-Paillier: at `sigma'` its flooding-enlarged `q` needs a dimension at
  the very end of the 128-bit table (5888 to 6144) for a few small bounds and
  beyond it for most others. Use `mife/ddh_threshold`, or
  `mcfe/ring_lwe_threshold` with labels. The opt-in KL accounting (see
  Added) would bring it within the table, but the refusal stays with it.
- **Ring-LWE MIFE / MCFE sized for `3X`.** The ACFGU18 MIFE compiler needs a
  single-input scheme secure for messages of norm `3X` (Fig. 4, footnote 12).
  Up to v0.3.0 the BMMS21 widths were sized for `X`, which met the condition
  only for nine or more clients (with three clients `sigma1` was 0.58 of the
  required width). No attack is known.
- **Threshold key shares bound to their public parameters.** Every key share
  of the threshold LWE layers carries `pp_binding`, a digest of the
  public-parameter fields its partial decryptions depend on (modulus and
  dimension, servers and threshold, flooding distribution, width and
  accounting, label hash, and the formats of the threshold MCFE), and a
  server refuses a share bound to other parameters; the derandomised
  flooding noise is seeded with the digest as well. A share served under
  parameters that differ in one of these fields would answer a request a
  second time under another derivation; for the label hash of the dense
  tMCFE-LWE that gave an exact linear relation on the key share.
- **Wide Gaussians at `bits(sigma) + 320` bits of MPFR precision**
  (`BIGINT_GUARD_BITS`): the DCR keys and masks and all threshold flooding
  were 2 to 19 bits short of their budgets at `+ 128`. The threshold
  Gaussian flooding always uses this sampler, recorded in the decryption
  keys.
- **ML adapter: one ciphertext per client and label under threads** (since
  v0.3.0). `encrypt_gradient` checked `(nid, label)` before encrypting and
  recorded it afterwards, so two concurrent calls for one client and label
  both succeeded and an aggregator could learn `gA - gB`. The pair is now
  reserved under a lock first. A pickled or copied wrapper refuses the pairs
  used so far but does not learn of later ones, so send each client's
  gradient for a label through one wrapper. A pickled wrapper also carries
  the master key and every client's key: ship a worker its client's own
  crypto object (built from `wrapper.pp` and
  `wrapper.kg.get_private_keys(nid)`), not the wrapper.
- **`XofRandom` counters** are claimed atomically: two threads sharing an
  instance could draw the same SHAKE block.
- **The rounded Python sampler no longer uses `SystemRandom.gauss`**, which
  kept the second Box-Muller value in a global: a future secret coefficient
  stayed in memory between calls, and parent and child drew the same sample
  after `fork()`.
- **New code hardened during the review** (no released version affected):
  the precomputations of the offline / online APIs are strictly one-time
  (claimed under a lock, refused in another process, invalidated in a
  forked child, not copyable or picklable); the native code wipes secret
  rows, pads, key pieces and noise material on every path, errors included,
  takes the exact sampler's constant at full precision and checks its
  tables, checks sizes (`ValueError` instead of a panic) and never waits for
  a lock while holding the GIL; binary threshold ciphertexts have a unique
  encoding (values `>= q` refused, tags over the public parameters' digest
  and the bytes), so a client cannot redraw the flooding noise of a key part
  by re-encoding a ciphertext; servers and combiners refuse public
  parameters changed in place and malformed key shares (`FEKeyError`);
  BLS12-381 and ristretto255 decoders accept only canonical encodings, and
  their discrete-log caches are bounded in size.

### Performance

Measured on an Apple M2 Max, one thread, `security_profile="standard"`,
three clients, with the Rust extension (`benchmarks/PERFORMANCE.md` has the
method and more rows):

| workload | v0.3.0 (Python) | this release |
| --- | ---: | ---: |
| MCFE Ring-LWE, 10^4 gradient elements: client / aggregator | 197.5 / 280.0 ms | 18.2 / 7.5 ms; 17.95 / 6.24 ms with binary ciphertexts |
| ... online, after `precompute_gradient` / `prepare_aggregation` (binary ciphertexts) | | 0.25 / 3.16 ms |
| threshold MCFE Ring-LWE, 10^4 elements, `s = 3, t = 2`: client / key shares per round / partial decryption per server / aggregator | 213.5 / 275.9 / 528 / 1348 ms ¹ | 26.7 / 10.7 / 8.5 / 29.1 ms |
| dense-LWE MCFE (`mcfe/lwe`), 200 elements: client / aggregator | 1021 / 1030 ms | 93.1 / 101.4 ms |
| DDH MCFE, per element: client / aggregator / ciphertext | 10.75 / 11.10 ms, 936 B | 0.069 / 0.139 ms, 75 B ² |
| SGP / Quad / MCFE FH-Multi-IPE, one round | 320 / 506 / 889 ms ³ | 30 / 48 / 47 ms |

¹ The Python path at the same 212-bit `q`. ² `mcfe/ddh_ristretto255`
against the 3072-bit `Z_p^*` group. ³ charm-crypto on MNT224 (Docker, same
Mac) against BLS12-381.

- **Native backend** (`pyfe4ai._rust_native`, see Added): the Ring-LWE MIFE
  / MCFE encryption, decryption and key derivation of a whole tensor per
  call, with the GIL released and optional threads (4 threads, binary
  ciphertexts: MCFE client 6.2 ms, aggregator 3.6 ms); the threshold MCFE
  (256-bit words for moduli up to `2^253`, the RNS ring, Shamir and
  replicated dealing, partial decryption and combination); the dense-LWE MCFE label sums; the exact
  FACCT sampler (0.45 to 1.1 us per sample instead of 7 to 12 us) and the
  wide MPFR Gaussians (0.55 to 2 us instead of 8 to 12 us); ristretto255; and
  BLS12-381 pairings (0.9 ms; charm MNT224 2.4 ms) with multi-scalar
  multiplication for every product of powers. The outputs are those of the
  Python code, which the tests check bit for bit; unsupported parameters
  fall back to Python.
- **Threshold MCFE defaults**: ciphertexts of 71 instead of 222 bytes per
  element, a server's key shares per round of 0.89 / 0.44 MB at
  `t = 2` / `t = 3` instead of 6.75 / 3.38 MB (plus the weight part once).
  With the options of v0.3.0 the same round takes 39.1 / 40.9 / 65.4 /
  177.0 ms on the native backend.
- **Replicated sharing natively**: key shares at `(s, t) = (3, 2)` 272 -> 43
  ms, at `(10, 5)` 26.9 -> 2.2 s (tMCFE Ring-LWE, 10^4 elements).
- **Offline / online phases** (see Added) move the randomness and label
  masks out of the round: online, 20 elements, MCFE-DDH / Damgård / Paillier
  clients 212 / 212 / 717 -> 0.67 / 0.67 / 0.39 ms.
- **Cheaper label hash** (SHAKE128 with rejection): MCFE Ring-LWE aggregator
  7.40 -> 5.87 ms (binary ciphertexts). With the opt-in RNS modulus of the
  MIFE / MCFE / dMCFE Ring-LWE schemes the aggregator takes 5.69 ms and its
  online phase 2.65 ms (3.16 ms with the prime).
- **Costs of the security defaults.** FACCT is most of the MCFE client's 18
  ms (the offline phase moves it out of the round); on the Python backend the
  same client takes about 350 ms. ABDP15 key generation under `standard` takes
  about twice as long (`sife/lwe`, `eta = 10`, `X = Y = 50`: `lwe_n` 1280,
  setup 8.3 s; `mife/lwe` with 100 slots: 47 s).
- Python path: `NTT(a)`, `NTT(pk)` and `NTT(sk_y)` cached and decryption
  products summed in the NTT domain (same outputs); dense-LWE MCFE keys
  parsed once per object.

### Added

- **Native backend** in Rust and PyO3 (`pyfe4ai._rust_native`, sources in
  `rust/`; `rust/core` has no dependencies). `pip install` builds it when
  `cargo` is on the `PATH` (in a source checkout also `python
  tools/build_rust.py`; `PYFE4AI_NO_NATIVE=1` skips it); without it the
  package runs its Python implementation. `pyfe4ai.backend`
  selects `"auto"` (default), `"python"` or `"native"` per process
  (`set_backend`), per block (`with backend(...)`) or with
  `PYFE4AI_BACKEND`, and the threads of one call (`set_threads`,
  `PYFE4AI_THREADS`, default 1); `describe()` reports the build for
  benchmark records. The scheme and primitive layers call its operations
  (`pyfe4ai.backend.interface`, on `pyfe4ai.backend.ops()` and
  `pyfe4ai.backend.ring(q, ring_n)`): `pyfe4ai.backend.python_impl` is the
  reference, `pyfe4ai.backend.native_impl` the extension, which hands every
  input its kernels do not take to the reference; the tests check that both
  give the same outputs. Native sampling reads one 32-byte seed from the
  operating system per call and expands it with ChaCha20 (a standard stream
  cipher, not an SP 800-90A DRBG, which matters only for FIPS validation);
  no generator state outlives a call.
- **`pyfe4ai.backend_info()`** (also `pyfe4ai.backend.backend_info()`):
  the backend the calling thread uses (`"native"` or `"python"`) and its
  selection, whether the extension is available, its version, build and
  file (or why it could not be imported), the threads per native call, the
  Gaussian sampler (library-wide and the schemes' recorded default) and the
  parameter cache directory, as a dict of plain values. Importing `pyfe4ai`
  still loads neither the backend nor the extension; calling it does.
- **Notice without the extension**: the first time the library falls back to
  its Python implementation because the extension is not built (under the
  default `"auto"`, or `PYFE4AI_BACKEND=native` set in the environment, which
  still runs Python), it issues one `FEWarning` per process, attributed to
  the application's call: the Python implementation is about 5 to 35 times
  slower on the lattice schemes (one thread, measured with
  `benchmarks/run.py fl-compare`), and the extension is built by installing
  from source with a Rust toolchain on the `PATH` (the notice points to the
  installation documentation and names no file of a source checkout, which a
  wheel does not ship). Not given under an
  explicit `"python"` (`PYFE4AI_BACKEND=python`, `set_backend`, `backend()`),
  nor while the library's own modules are imported; a warnings filter
  silences it (`warnings.filterwarnings("ignore", "the native extension",
  FEWarning)`). `set_backend("native")` and `backend("native")` still raise
  `ImportError` without the extension. The text is
  `pyfe4ai.backend.MISSING_EXTENSION_NOTICE`.
- **BLS12-381** (`pyfe4ai.primitives.pairing.bls12_381`, behind charm's `PairingGroup`
  interface; `group.hash` is RFC 9380 hash_to_curve),
  `pairing_backend.multiexp`, `pow_many` and `deserialize_many`;
  `gt_dlog(..., cache=False)`. charm-crypto is needed only for other curves.
- **DDH schemes over ristretto255** (`sife/`, `mife/`,
  `mcfe/ddh_ristretto255`, or `group="ristretto255"` with the `ddh` variants
  in `FESchemeWrapper`; status *unreviewed*): RFC 9496, labels hashed with
  RFC 9380 `hash_to_ristretto255`, about 126-bit security; curve25519-dalek in
  the extension, a pure-Python fallback (not constant-time) without it.
- **ML adapter for the threshold MCFE** (`mcfe/ring_lwe_threshold`):
  `FESchemeWrapper` runs the decryption servers in-process;
  `prepare_aggregation` and `aggregate_gradients` take `servers=` (default
  the first `t` of `lst_sid`) and hand each server its label key share per
  round and its weight key share once per weights. The steps are also
  separate functions, `partial_decrypt_gradients` (one server) and
  `combine_partial_decryptions`, whose `ThresholdPartial` has `to_dict` /
  `from_dict` (binary values as base64, layout checked).
  `EncryptedGradient.to_dict` writes chunk fields holding bytes as base64
  strings named in the layer's `base64` list. A `PreparedAggregation` holds
  key material (the servers' label key shares). The adapter refuses
  `flooding_accounting="kl"` and the other threshold variants.
- **Offline / online encryption and key preparation**:
  `MCFERingLWE.precompute(label, shapes)` and `encrypt_lst_ndarray(...,
  precomputed=...)`; `precompute(label, shapes)` and `prepare_key(dk, label,
  shapes)` for MCFE-DDH, -Damgård and -Paillier and their decentralized
  variants; `precompute(shapes)` for SIFE- / MIFE-Paillier and MIFE-DDH; ML
  adapter `precompute_gradient`, `encrypt_gradient(precomputed=...)`,
  `prepare_aggregation` and `aggregate_gradients(prepared=...)`. The same
  ciphertexts as the one-shot calls. A precomputation can be used once
  (`pyfe4ai.core.one_time`).
- `ct_format="binary"` for the Ring-LWE MIFE / MCFE ciphertexts (crypto
  config; `FESchemeWrapper(crypto_options=...)`): a versioned compact
  encoding, 37 % of the JSON size; JSON stays their default, and decryption
  reads both.
- Opt-in **RNS modulus** for the Ring-LWE MIFE, MCFE and decentralized MCFE
  (`ring_modulus="rns"`: `q` a product of two NTT primes of the prime's bit
  length; same ciphertext formats, `q_factors` in the public parameters).
  Security review: the documentation page *RNS modulus for the Ring-LWE
  schemes* (`docs/rns_modulus.rst`).
- Opt-in **seed-expanded replicated sharing** for the threshold LWE layers
  (`sharing="replicated-seeded"`): every key piece but one is expanded from
  a secret 32-byte seed with SHAKE-256, so a server stores at most one full
  piece -- the largest tMCFE-Ring-LWE key share under `standard` (3 clients,
  `ring_n` 8192) at `(10, 5)` is 3.4 MB instead of 428 MB, dealt in 2.0
  instead of 30 s. Its key shares hide the key computationally (SHAKE-256
  keyed by the seeds as a PRF) instead of perfectly; full replicated sharing
  stays the default.
- Opt-in **KL accounting of the threshold flooding** for `mife/lwe_threshold`
  and `mcfe/ring_lwe_threshold` with `t = s`
  (`flooding_accounting="kl"`, a mandatory `max_partial_decryptions` budget
  `Q`, and a `PartialDecryptionBudget` per server that the deployment keeps
  across restarts; `pyfe4ai.schemes.threshold.kl`). It gives a weaker
  guarantee -- about `stat_param - 6.85` bits in the bit-security sense of
  Micciancio and Walter (a total statistical distance of about `2^-65` at
  `stat_param = 128`), for the first `Q` partial decryptions of every server
  -- for a smaller `q`: 178 bits for
  `mcfe/ring_lwe_threshold` under `standard` with `N = s Q k = 2^53`
  flooded coefficients (Gaussian flooding, which `"kl"` uses), against 212
  bits with the default uniform flooding. `t < s` and `mcfe/lwe_threshold`
  refuse it. A budget cannot be copied or pickled and counts only in the
  process that made it: in a forked child (also one that later gets the
  parent's pid) `check()` and `consume()` raise `FESchemeError`, since parent
  and child would otherwise each count from the copied value.
- Opt-in **packed layout for `sife/fullysec_ring_lwe`**
  (`ndarray_layout="packed"`, experimental: the leveraging argument is the
  project's own, independently checked, not externally reviewed): one
  ciphertext carries up to `ring_n` inner products, e.g. 4096 elements at 182
  bytes each for `eta = 1`, `X = 100`.
- **Exact sampler API**: `pyfe4ai.primitives.sampling.discrete_gaussian_facct`,
  `sampler="facct"` on `discrete_gaussian_matrix` / `discrete_gaussian_bigint`,
  the `gaussian_sampler()` context manager, `set_gaussian_sampler()` and
  `PYFE4AI_GAUSSIAN_SAMPLER=facct` for the schemes that follow the
  library-wide choice; output platform-independent for a given bit source
  (known-answer tests); not constant-time. `discrete_gaussian_bigint` takes
  an optional higher `precision`.
- `examples/mcfe_ring_lwe_threshold_demo.py`; benchmarks
  `fl-compare`, `offline-potential`, `replicated-sharing`,
  `fullysec-packing` and `sampling` (commands of `benchmarks/run.py`, see
  Code organization), with `benchmarks/PERFORMANCE.md`;
  `tools/params/estimate_rns_modulus.py`.
- Security regression tests (now in `tests/security/`).
- The pairing examples run on the default BLS12-381 (they named MNT224).
- Documentation pages: Installation, Quick start, Choosing a scheme (the
  registry's families, assumptions, capabilities and status, and a
  task-to-scheme table), Configuration options (every scheme's options,
  generated from the config classes), Environment variables and the
  parameter cache, Threshold decryption and the ML adapter, Threads,
  processes and copies, Upgrading from 0.3.0, the RNS modulus review, and
  API pages for the new modules; the pages of the v0.3.0 documentation that
  no longer exist (`api/utils.html`, `api/base.html`,
  `api/config_types.html`, moved source pages) redirect to their new place.
- The project page (`site/`) is redesigned: dark and light themes, where FE
  fits next to other privacy technologies, animated how-it-works and
  architecture diagrams, a scheme matrix generated from the registry
  (`tools/gen_site_matrix.py`, kept in sync by `tests/api/test_site_matrix.py`),
  the Rust and Python backends compared on the same code, a social card.
- A shorter README: what functional encryption is, the quick start and a
  first example up front, the Rust and Python backends compared on the same
  code, and links to the documentation pages; the generated scheme status
  table, the parameters and measured costs per family, the details of the
  known issues and of the fixed threshold leak, and the repository layout
  are collapsible sections. The Docker image of the pairing tests is run with
  `PYFE4AI_TEST_PAIRING_GROUP=MNT224` (it has no Rust extension, so the default
  BLS12-381 would skip them). `CITATION.cff` carries the full title of the
  BibTeX entries.
- CI: a `rust-native` job builds the extension and runs `cargo test` and the
  full suite on the native backend (Python 3.10 and 3.13) and on the Python
  backend (Python 3.10).

### Changed

- **`FESecurityWarning`s are attributed to the application's call** -- the
  first frame outside pyfe4ai, as for `FEWarning` -- instead of a line inside
  the library: the warning of the pairing schemes under `standard` (now
  about BLS12-381's 120 to 126-bit security; it pointed at the library's base
  class), that of a known-insecure scheme (it pointed at the scheme module;
  `core.status.warn_if_known_insecure` takes `stacklevel=None` by default)
  and the new ones of this release (an explicit Shamir sharing with `t < s`,
  a legacy Shamir key share served, a Gaussian sampler overriding that of
  the public parameters). Python's default filter shows each once per call
  site of the application (the pairing warning was shown once per process),
  and a warnings filter on the application's module matches them.
- **Key generators refuse server and client ids that are not a `str` or an
  `int`** (`lst_sid`, `lst_nid`; `pyfe4ai.core.ids.check_id_list`). A list of
  other values -- `bytes`, floats, `None`, `bool`, tuples, numpy integers --,
  a list that mixes `str` and `int` ids, and a value that is not a list or
  tuple (a string, a set, a dict) are now refused with `FEValidationError`
  when the key generator (or `FESchemeWrapper`) is built ("lst_sid must be a
  list of server ids, each a str or an int (convert numpy integers with
  int(), other ids with str())", "lst_sid mixes str and int server ids
  (convert them all with str(), or all with int())", and the same for
  `lst_nid`). v0.3.0 accepted them, and some worked in memory: server ids of
  any of these types in the threshold schemes, client ids in the MIFE and
  MCFE LWE, Ring-LWE, Paillier and Damgård schemes and the ML adapter over
  them (also through JSON for floats, `None`, `bool` and tuples); partial
  decryptions and the wire records refuse them since this release, and
  mixed or non-JSON ids failed elsewhere with a bare `TypeError` (sorting `1`
  and `"a"`, or JSON keys). **Migration:** convert the ids before building
  the key generator -- `[int(s) for s in np_ids]` for numpy integers,
  `[str(s) for s in ids]` for bytes, tuples, floats or a mixed list -- and
  use the same ids afterwards; `str` and `int` lists work as before.
  After setup a numpy integer is read as the `int` it equals wherever an id
  is given (`pyfe4ai.core.ids.as_id`): the server or client named when keys
  are issued, a crypto object's `id`, the enrolled servers of
  `share_decrypt` (e.g. `list(rng.choice(lst_sid, t, replace=False))`),
  `servers=` / `server=` of the ML adapter, `nid=` of `encrypt_gradient`,
  the keys of the weights and of the encrypted gradients the ML adapter
  aggregates, and the ids of partial decryptions and gradients read back;
  key shares,
  partial decryptions and gradients then carry plain ints (with numpy
  integers v0.3.0 combined correctly in memory, but its key shares,
  partials and gradients did not go through `json.dumps`). Other values
  that equal an id -- `1.0`, `True`, `numpy.bool_` -- are no ids after setup
  either: the key generators issue no key share and no encryption key for
  them (`None`, as for an unknown server or client, with the `FEWarning` the
  scheme gives an unknown one; v0.3.0 issued client 1's key for `True` or
  `1.0` in every MIFE / MCFE scheme but the MCFE DDH ones, and in
  `quadratic/miqfe`), a threshold
  server refuses an
  enrolled set that holds one, or an `id` that is one, with
  `FEValidationError` before computing anything (the combiner refused their
  partial decryptions; v0.3.0 combined them), and the ML adapter refuses
  such `servers=` / `server=`, and weights or encrypted gradients keyed by
  them, with `ValueError` (v0.3.0 aggregated weights keyed by `1.0`; weights
  keyed by numpy integers failed with a `TypeError` in
  `mcfe/ring_lwe_threshold`).
- **Ring-LWE key rows: two numpy shapes are refused** (`mcfe/ring_lwe` and
  its threshold and decentralized variants, `mife/ring_lwe`,
  `sife/ring_lwe`, `sife/fullysec_ring_lwe`). The row checks of this release
  take a row as a list, a tuple or a 1-D numpy array, in a list, a tuple or a
  numpy array; v0.3.0 also encrypted with rows of shape `(ring_n, 1)` (a 2-D
  column) and with a 3-D key container, which are now refused with
  `FEKeyError`. The library never writes either form; `numpy.ravel` each row
  (or `.tolist()` the key) to keep using such a key.
- **Stricter parsing of threshold DDH key shares and serialised gradients.**
  A `mife/ddh_threshold` or `mcfe/ddh_threshold` server accepts the values
  of a key share (`d` and `z`; the two values of `d`) only as the decimal
  strings the key generators write (as in v0.3.0): it read them with
  `gmpy2.mpz`, which also took ints, `mpz`, bytes, floats (truncated),
  `True` or text such as `" 12"` and `"1_2"`; these now raise `FEKeyError`.
  `EncryptedGradient.from_dict()` checks the layout and the field types,
  as `ThresholdPartial.from_dict()` does: exactly the keys `nid` (a client
  id: a `str` or an `int`),
  `shape` (a list of non-negative ints), `precision` (a non-negative int),
  `mode` (`"decimal"` or `"binary"`) and `ciphertexts` (a non-empty list of
  layers), and per-element layers `{"shape", "data"}` with one ciphertext
  (a dict) under each index key in the spelling `to_dict()` writes
  (`"(0, 1)"`); extra keys, other types, other spellings of an index
  (`"(0,1)"`, `"( 0, 1)"`, `"(+0, 1)"`) and other entries now raise
  `ValueError`. `EncryptedFeatures.from_dict()` likewise: exactly the keys
  `ciphertext` (a dict), `dim` (a positive int), `precision` (a non-negative
  int) and `mode` (`"decimal"` or `"binary"`); it took any keys and types (a
  missing key: `KeyError`). Everything the library writes reads back as
  before for client ids that are a `str` or an `int` (`lst_nid = [0, 1, 2]`
  included); a gradient whose `nid` is of another type (a `float`, `None`, a
  `bool`, a tuple, which JSON turns into a list) is refused (`ValueError`).
- **Partial decryptions of different ciphertexts raise instead of combining
  to `None`** (`combine_decrypt` of every threshold scheme: tMIFE-DDH,
  tMIFE-LWE, tMCFE-DDH, tMCFE-LWE, tMCFE-Ring-LWE, tMCFE-FH-Multi-IPE). A
  group whose partial decryptions disagree on the ciphertexts they
  decrypted (a server that decrypted another round, a faulty server; for
  tMCFE-FH-Multi-IPE also key shares of two sharings, `key_id`) returned
  `None`, while the ndarray path (`decrypt_lst_ndarray_ct`) raised
  `FESchemeError` ("element ... does not decrypt"). Both now raise
  `FESchemeError` with the one message "partial decryptions disagree on the
  ciphertexts they decrypted"
  (`pyfe4ai.schemes.threshold.roles.DISAGREEING_PARTIALS`); the ndarray path
  reports that message instead of "element ... does not decrypt" for such
  elements. `None` (with an `FEWarning`) stays the answer to a value out of
  range. Code that tested the result of
  `combine_decrypt` for `None` to detect a faulty server catches
  `FESchemeError` instead.
- **`sife/fullysec_ring_lwe` samples exact Gaussians** for its keys and
  encryption noise in both layouts (`gaussian_sampler = "rounded"` restores
  the previous draws). With the rounded sampler its keys were about `2^-47`
  to `2^-40.5` from `D_{Z,sigma1}` for an ideal rounded Gaussian, and about
  `2^-12` with the double-precision path, terms its adaptive proof does not
  budget.
- The pairing-scheme tests run on `PYFE4AI_TEST_PAIRING_GROUP` (default
  BLS12-381) and skip when no backend implements it.
- The NTT root search requires `root^n = -1 (mod q)`, which selects the same
  roots for every prime.
- Discrete-log tables are keyed by value (the old string keys are still
  read).
- Documentation claimed more than the code: the flooding argument of tMCFE
  (Ring-LWE) and tMIFE (LWE) is statistical per answer and gives no bound
  for many answers to varied ciphertexts of a corrupted client, and the
  per-sample `0.02 / sigma^2` figure of the rounded sampler holds for the
  ideal rounded Gaussian only, not for its double-precision implementation.

### Fixed

- **ML adapter: gradients filed under another client gave a wrong aggregate**
  (`aggregate_gradients` of `mcfe/lwe`, `mcfe/ring_lwe`, `mcfe/fullysec_lwe`;
  integrity, low; in v0.3.0 too). `aggregate_gradients` decrypts each
  gradient of `{nid: EncryptedGradient}` as the client its key names and
  never compared the key with the gradient's own `nid`: two gradients filed
  under each other's client gave a silently wrong aggregate in the lattice
  MCFE schemes (the DH and Paillier ones failed to decrypt them, the
  threshold one refused them as not authenticated). `aggregate_gradients`
  and `partial_decrypt_gradients` of every MCFE scheme now refuse a gradient
  whose `nid` is not its key (numpy integer keys and nids read as ints) with
  `ValueError` ("an encrypted gradient is filed under another client than
  the one it names (its nid)"), before anything is decrypted. SIFE, which
  aggregates one client, is unchanged.
- **Threshold LWE layers: two threads could get key shares of two sharings
  of one key** (`mife/lwe_threshold`, `mcfe/lwe_threshold`; integrity,
  medium; in v0.3.0 too). The key generators kept the key shares they issue
  in `dict_dk` with no synchronisation between the check, the dealing and
  the store: two threads asking for the key shares of the same weights for
  the first time both dealt, and servers got shares of two different
  sharings. These key shares carry no sharing id, so the combiner could not
  refuse the mix, and the partial decryptions combined to a wrong value
  without an error (tMCFE-LWE almost always inside the decoding bound,
  tMIFE-LWE about one time in five, otherwise `None`). The key generators
  now keep one sharing per weights (`dict_dk.setdefault`) and every request
  issues from the stored one. Single-threaded issuance, the key shares and
  the pickled state of the key generators are unchanged.
- **Threshold DDH and FH-MCFE layers: the same race** (`mife/ddh_threshold`,
  `mcfe/ddh_threshold`, `mcfe/fh_multi_ipe_pairing_threshold`; availability,
  low; in v0.3.0 too). Two threads asking for the key shares of the same
  weights for the first time could both deal, and the servers got shares of
  two sharings. There the mix does not decode (the discrete logarithm of a
  mixed reconstruction is almost never within the bound): the partial
  decryptions combined to `None`, and the servers had to fetch their key
  shares again. These key generators now also keep one sharing per weights
  (`dict_dk.setdefault`) and issue every key share from it; single-threaded
  issuance, the key shares and the pickled state are unchanged.
- **Ring-LWE encryption keys with fewer than `eta` rows** (`mcfe/ring_lwe`
  and its threshold and decentralized variants, `mife/ring_lwe`; info). An
  encryption key whose pad `u` had fewer rows than `eta` gave a single
  ciphertext without the missing `ct0` rows (refused only by the decryption,
  as a malformed ciphertext), and the packed ndarray encryption and its
  precomputation failed with a bare `IndexError`, as did any path with fewer
  rows of `pk`. All of them now refuse such a key at encryption with
  `FEKeyError` ("the encryption key has fewer than eta rows of pk or u"), in
  both backends. Well-formed keys encrypt as before. The same holds for
  `sife/ring_lwe` (a `pk` with fewer rows: a bare `IndexError` /
  `ValueError`) and `sife/fullysec_ring_lwe` (a `pk` with fewer rows silently
  gave ciphertexts with fewer `ct` rows, refused only by the decryption; also
  its packed and ndarray paths), and for rows of `pk` or `u` that are not
  `ring_n` values in all of these schemes (a ciphertext of another length, or
  an `IndexError`): `FEKeyError` ("the encryption key has a row of … that is
  not ring_n values") before anything is drawn. A row is any 1-D sequence of
  values -- a list, a tuple or a 1-D numpy array, in a list, a tuple or a
  numpy array -- so keys converted to numpy arrays encrypt as before.
- **An encryption key that is not a dict** (`keys["sk"]` given as `None`, a
  list, a string, ...; info). The encryption paths that read the key's
  fields through `.get` or `in` failed on it with a bare `AttributeError`
  or `TypeError` (`mcfe/lwe`, `mcfe/fullysec_lwe` and their threshold and
  decentralized variants, `mife/lwe_threshold`, `mcfe/ring_lwe_threshold`;
  for `None` or an int also `mife/ring_lwe`, `mcfe/ring_lwe` and its
  decentralized variant, and `sife/ring_lwe` and `sife/fullysec_ring_lwe`).
  These schemes now refuse such a key with
  `FEKeyError` ("the encryption key (keys['sk']) is not a dict of its
  fields") in every encryption path (single values, ndarrays, the
  precomputation, a decentralized key share), before anything is drawn. A
  crypto object built without `sk` and keys that are dicts behave as before.
- **Decentralized MCFE over Ring-LWE: key shares from malformed keys or
  shares** (`mcfe/ring_lwe_decentralized`; integrity on the Python backend).
  `derive_function_decryption_key_share` read the client's pad `u` and IPFE
  secret `s` (`eta` polynomials of `ring_n` values): with fewer rows the
  Python backend dropped the missing ones and published a key share whose
  combined key decrypted to wrong values inside the bound, while the native
  backend failed with a bare `ValueError`; rows of another length gave
  `IndexError` / `ValueError`. `combine_function_decryption_key_share` summed
  shares whose `sk_y`, `z` or `z_chunks` entries were not `ring_n` values
  (natively a bare `ValueError`, in Python the shortest length: a wrong
  key). Both now refuse such keys and shares with `FEKeyError` (constant
  messages) before any computation, in both backends. Rows and values held as
  tuples or 1-D numpy arrays are accepted as before.
- Threshold combiners (`combine_decrypt` of every threshold scheme): a
  partial decryption whose `sid` was not a server id (e.g. `bytes`), or whose
  `lst_sid_enrolled` was not a list of server ids, failed with a bare
  `TypeError` while the error message was built (sorting mixed types; its
  text depended on the hash seed), or with an unrelated `FESchemeError`. It
  is now refused with `FEValidationError` and a constant message holding none
  of the caller's values. A server id is a `str` or an `int` (not a `bool`;
  `pyfe4ai.core.ids.is_id`): partial decryptions of integer servers
  (`lst_sid = [1, 2, 3]`) combine as before, and a message that lists the
  contributors and the enrolled set orders ids of both types by `repr`.
- **Integer client ids in the DDH and pairing schemes** (`mife/ddh`,
  `mife/ddh_ristretto255`, `mife/ddh_threshold`, `mife/fh_ipe_pairing`,
  `mife/fh_multi_ipe_pairing`, `mcfe/ddh`, `mcfe/ddh_ristretto255`,
  `mcfe/ddh_threshold`, `mcfe/ddh_decentralized`; in v0.3.0 too). Their key
  generators accepted `lst_nid = [0, 1, 2]`, but issuing a functional key
  failed with a bare `TypeError` (a message built as `"fusion weight of " +
  nid`), and the MCFE DDH key generators issued no encryption key for a
  client id that is not a string (`None` with an `FEWarning`, then
  `FEKeyError` or `TypeError` at encryption, also through the ML adapter).
  Integer client ids now work as in the other schemes; string ids give the
  same keys, ciphertexts and messages as before.
- **Integer server ids and ciphertexts sent as JSON** (the threshold schemes
  that tag ciphertexts: `mife/lwe_threshold`, `mcfe/ring_lwe_threshold`,
  `mcfe/fh_multi_ipe_pairing_threshold`; in v0.3.0 too). A client tags each
  ciphertext for every server (`tags`, keyed by server id); JSON writes the
  key of server `1` as `"1"`, so after a JSON round trip (e.g.
  `EncryptedGradient.to_dict()` / `from_dict()` in the ML adapter) server
  `1` found no tag and refused the ciphertext ("not authenticated"). A server
  with an integer id now also looks for its tag under the id's decimal
  string; the tag still verifies under that server's key only. String ids
  are looked up as before.
- **Server and client ids** (`pyfe4ai.core.ids`). A `lst_sid` or `lst_nid`
  whose ids cannot key a dict -- an unhashable entry (a list, a dict), or a
  value that is not a list (an int, an iterator) -- failed with a bare
  `TypeError` (`unhashable type`, `object of type 'int' has no len()`) in
  the key generator; it is now refused there with `FEValidationError`
  ("lst_sid must be a list of server ids (str or int)", "lst_nid must be a
  list of client ids (str or int)"). Repeated ids keep their message. Error
  messages that list client ids (`aggregate_gradients` and
  `partial_decrypt_gradients` with a prepared key for other clients; the
  key-share combination of `mcfe/ddh_decentralized`, `mcfe/lwe_decentralized`
  and `mcfe/paillier_decentralized` without every client) order ids of both
  types by `repr` instead of raising `TypeError`.
- `EncryptedGradient.to_dict()` failed with `KeyError: ()` on the packed
  ciphertext layers of the Ring-LWE MCFE schemes (`mcfe/ring_lwe` and its
  threshold and decentralized variants; in v0.3.0 too), and `from_dict()`
  could not rebuild them. Packed layers are written as `{"packed": {"shape", "first_chunk",
  "chunks"}}` (the per-element format is unchanged), and `from_dict()` checks
  the packed layout.


## [0.3.0] — 2026-10-13

Privacy fixes: every scheme that was insecure in v0.2.0 now implements a
published construction (four threshold variants add an *experimental*
threshold layer of our own on top of one, and dMCFE-DDH an *experimental*
carry mask), and every scheme carries a
review status. **Keys, ciphertexts and partial decryptions of the affected
schemes are not compatible with v0.2.0.** Read the README *Scheme Status*
table and *Known Issues* before relying on any privacy property.

### Security

- **MCFE-Paillier** implements ABMPSW20 (Abdalla et al., SCN 2020) Fig. 3:
  `c = (1 + N)^x H(l)^s mod N^2` with a full-domain hash into `Z_{N^2}^*`,
  `s ~ D_{Z,sigma}` with `sigma > sqrt(kappa + 2n log2(2X)) N^{5/2}`, and the
  single aggregated key `sum y s`. Previously a single ciphertext revealed a
  client's `<x_i, y_i>` to the key holder, and keys were brute-forceable.
- **MCFE-LWE / MCFE-FullySec-LWE** implement ABMPSW20 Fig. 4
  (`c = round_q0(Z . H(l) + floor(q/K) x)`, aggregated key `sum y Z`) with
  parameters derived from the Appendix C.3 constraints (selective and
  adaptive choice of `m0` respectively). Previously the key holder learned
  `x_i mod l` and `x_i` up to a few candidates.
- **MCFE-Damgard** implements ABMPSW20 Fig. 2 (`D_k`-MDDH, `k = mddh_k`,
  default 1, where it coincides with CDGPP18). Previously two ciphertexts of
  one client under two labels revealed its plaintexts.
- **tMCFE-DDH** is CDGPP18 with the aggregated key Shamir-shared over `Z_q`;
  any `t` servers interpolate `[H(l)]^d` in the exponent. Previously the
  combiner could strip each client's MD5-scalar label mask.
- **tMCFE-LWE** is ABMPSW20 Fig. 4 with a Shamir-shared key and
  noise-flooded partial decryptions (each is an LWE sample under the
  server's share instead of an exact linear function of it). The noise is
  derived from a per-server secret, the label and the server's Lagrange
  coefficient for the enrolled set, so repeated requests cannot be
  averaged. The threshold layer is our own, so the
  scheme's status is *experimental*.
- **Paillier parameter caches** (SIFE, MIFE, MCFE, dMCFE) no longer store
  the primes `p, q`: the factorization decrypts SIFE ciphertexts directly
  and MCFE ciphertexts from two labels. Caches written by earlier versions
  are regenerated with a fresh `N`.
- **Labels**: ndarray element labels were plain JSON strings, so a chosen
  user label could reproduce an element's label (two ciphertexts under one
  label leak `x - x'`); user and element labels are now hashed in disjoint
  domains (`pyfe4ai.schemes.mcfe.labels`).
- Threshold key shares record a digest of their fusion weights and servers
  refuse ciphertexts presented under other weights.
- **SIFE-Paillier** samples keys from `D_{Z,sigma}`, `sigma > sqrt(kappa)
  N^{5/2}` (ALS16); keys used to be drawn from a range small enough to
  brute-force from the public key.
- **MIFE** Damgard, Paillier, LWE, FullySec-LWE and Ring-LWE follow
  ACFGU18 (CRYPTO 2018) Fig. 4: each slot encrypts `x_i + u_i mod L` under
  its single-input IPFE with a one-time pad `u_i`, the functional key adds
  `z = sum <u_i, y_i>`, and decryption decodes only the sum (ALS16 Figs. 7, 9
  and 8, ABDP15, and BMMS21 Sec. 6 as the per-slot IPFEs). Previously the
  key holder learned every client's `<x_i, y_i>`. MIFE-Paillier keys are
  Gaussian (they used to be brute-forceable).
- **tMIFE-LWE** Shamir-shares the padded MIFE-LWE key and floods each
  partial decryption with `D_{Z, 2^kappa B}` (`B` bounds the decryption
  noise; `q` enlarged), derandomised per request (*experimental*).
- **dMCFE-DDH, dMCFE-LWE, dMCFE-Paillier** follow ABMPSW20 App. D.1, Fig. 14
  (DMCFE from MCFE): encryption and decryption are those of the reviewed
  MCFE, and each client publishes an MCFE2 (DCR, Fig. 3) encryption of its
  key contribution under the label `H(y)`; zero-sum MCFE2 keys make the
  shares combine to exactly the MCFE1 functional key. Previously the
  combiner could strip each client's label mask, and dMCFE-Paillier keys
  were brute-forceable.
- **MCFE-Ring-LWE** implements BMMS21 (PKC 2022) Sec. 6, the
  identity-based MCFE-compiler: clients encrypt `x_i + u_i + H(u'_i, l)` and
  the key for `(y, l)` carries the label's pad term, so keys are bound to a
  label. **dMCFE-Ring-LWE** follows BMMS21's identity-based DMCFE (ABKW19 +
  GDSum, realised with pairwise PRF zero-sum masks). **tMCFE-Ring-LWE**
  Shamir-shares the identity-based key and floods partial decryptions
  (*experimental*). Previously all three masked inputs with a small public
  label scalar.
- **FH-MCFE** implements AGT21b (TCC 2021) Sec. 6.2 as recapped in NPS24
  (IACR CiC 2024) Sec. 2: one function-hiding IPFE per client
  (`pyfe4ai.schemes.mcfe.fh_ipe`, ACFGU18 Fig. 12 with `n = 1` and LV16
  padding), ciphertexts carry `H1(tag)` and every functional key embeds a
  fresh zero sharing. **dMCFE-FH-Multi-IPE** implements NPS24 Fig. 1
  (selective FH-DMCFE): the zero sharing lives in the encryption keys and
  each client derives its own key from an explicit `tag-f` and its own
  weights (`H2(tag-f)`), deterministically, one key per client and `tag-f`.
  **tMCFE-FH-Multi-IPE** Shamir-shares the FH-MCFE key exponents (servers
  hold their shares as group elements); partial decryptions are combined in
  `G_T` (*experimental*). Previously all three masked inputs with a public label
  scalar and ran over the symmetric group `SS512`, where SXDH fails; the
  family now defaults to `MNT224` and rejects symmetric groups.
- **All pairing-based schemes** (SIFE FH-IPE and partial FH-IPE, MIFE
  FH-IPE and FH-Multi-IPE, quadratic Quad, SGP and MIQFE, the FH-MCFE
  family) default to the asymmetric group `MNT224` instead of the symmetric
  `SS512` and reject symmetric groups: their constructions assume SXDH or a
  generic asymmetric bilinear group, and DDH is easy in a symmetric one.
- **Review of the remaining schemes** against their papers:
  - SIFE-DDH, SIFE-DDH-Dynamic and MIFE-DDH published ciphertext components
    as the integer product of two residues mod `p`; trial division (or
    factoring) recovered the plaintext from the ciphertext alone. Every
    element is now reduced mod `p`, and keys mod `q` (a key with a large
    weight used to reveal the master secret / the MIFE pads).
  - SIFE partial-FH-IPE (Gay20 Fig. 8) handed the master secret key
    `(b, U, V)` to every encryptor, so any client decrypted everything and
    recovered every key's weights. `get_private_keys` now returns `None` and
    `Enc'` is run by the key generator (`sec_encrypt`). The default subspace
    dimension equalled `eta` (a square `M` reveals `V`); it is now 1 (see
    below) and `M` is resampled until it has full rank.
  - SIFE FH-IPE (KLMMRW18) had no privacy for `eta = 1` (`B* = 1`) and let
    anyone recognise zero vectors; vectors are now padded to `(x, 1, 0)`,
    `(y, 0, 1)`.
  - MIFE FH-IPE ran independent per-slot instances and decoded every slot,
    revealing each `<x_i, y_i>` and allowing slot keys of different
    functional keys to be recombined; it now implements ACFGU18 Fig. 12.
  - MIFE in federated learning: MIFE has no labels, so one functional key
    combines any ciphertexts of a client and reveals differences between
    its values. `encrypt_gradient` / `aggregate_gradients` refuse MIFE
    schemes (use MCFE).
  - tMIFE-DDH is rebuilt on MIFE-DDH with the functional key Shamir-shared
    mod `q` (as tMCFE-DDH); key shares are bound to their weights.
  - Quadratic Quad now implements Gay20 Fig. 4 (it encrypted `x (x) y` with
    an IPFE before): ciphertexts of `4n + 2m + 4` G1 and `m` G2 elements.
  - Gaussian samples wider than `2^40` (FullySec-LWE keys and noise) were
    rounded doubles whose low bits were all zero; they now use the
    arbitrary-precision sampler.
  - charm serialises the identity of G1 into a point outside the group;
    `pyfe4ai.utils.pairing_backend.PairingGroup` writes it explicitly.
- **Independent verification** of the rebuilt schemes found:
  - Function-hiding keys (FH-MCFE, FH-DMCFE, tMCFE-FH, MIFE FH-IPE)
    carried `weights_id`, an unsalted SHA-256 of `y`: any key holder could
    brute-force `y` and link keys for the same function. Keys now carry a
    random `key_id` (FH-DMCFE shares only `tag_f`); decryption no longer
    needs or checks `y`, and threshold servers do not need it either.
    Clients receive their slot key without the outer `A'` (only key
    generation uses it).
  - SIFE partial-FH-IPE keys reveal `M^T y`, which for small
    `eta - subspace_dim` usually determines a bounded integer `y`; the
    default `subspace_dim` is now 1 and the leakage is documented.
  - tMIFE-DDH applied key shares to unchecked ciphertext elements: an
    element outside the order-q subgroup leaked one bit of a server's share
    through the Legendre symbol. Servers (and MIFE-DDH decryption) now
    require subgroup elements. All threshold servers refuse a key share
    issued to another server.
- **DOT18 and DSGPP18 reviews:**
  - Quadratic SGP handed the master secret key `(s, t)` to every encryptor;
    as in DSGPP18 Fig. 2 the public key is now `(g1^s, g2^t)`, encryption
    uses it only and `get_private_keys` returns `None`. Floats were
    truncated silently; inputs are validated.
  - MIFE FH-Multi-IPE (DOT18 Sec. 3.1) produced deterministic keys for
    `n = 1` with `k = 1`; it now requires `n >= 2`, `k >= 1` and
    `len(lst_nid) == n`, checks that every slot is present, and its
    decryption helpers no longer ask for `y`.
  - Quadratic MI-SGP had no published basis (per-client copies of SGP): the
    key holder learned every client's `x_i^T F_i y_i` and could mix sub-keys.
    It is replaced by `quadratic/miqfe`, the MIFE for quadratic functions of
    Agrawal, Goyal, Tomida (TCC 2022, Sec. 5): per-user encryption keys made
    of master ciphertexts (a corrupted user learns its own key, not the master
    secret), function
    class `sum_{i<k} c[(i,j,k,l)] x_i[j] x_k[l]` (cross-user terms), built from
    the TAO20 FH-IPFE and the paper's SK-MCFE schemes (Figs. 1 and 9).
- **SIFE-Paillier and MIFE-Paillier** decryption returned whatever the
  decryption equation produced. The ciphertext `ct0 = 1 + N`, `ct1 = 1`
  turns `ct0^{-k}` into `-k mod N`, so anyone shown the output of a
  decryption (e.g. an inference client) learnt the functional key.
  Decryption now checks ciphertext lengths and ranges and returns `None`
  unless the result is a valid encoding within `+-eta X Y`
  (`modular_utils.check_zn2_elements`, `decode_paillier`).
- **dMCFE-DDH** reduced every client's key contribution mod `q` before the
  MCFE2 layer, whose decryption is the *integer* sum: anyone holding the
  published shares read the carry (`0..n-1`) of that sum, a comparison
  oracle on the clients' secrets. ABMPSW20 states Fig. 14 for MCFEs without
  a discrete log in decryption only. Contributions are now masked with
  `q rho_i`, `rho_i < 2^(stat_param + bits(n))` derived from a new per-client
  key and `H(y)`; the scheme becomes *experimental* (our own argument).
- **dMCFE-LWE** reduced every contribution mod `q` as well, so the integer
  sum also told how many `y_i t_i` were negative in each coordinate. The
  contributions are now sent over the integers, as the functional key
  `sum y_i Z_i in Z^(n0 + m0)` of ABMPSW20 Fig. 4 / Fig. 14.
- **SIFE-LWE and SIFE-Ring-LWE** encoded a plaintext as `trunc(x q / p)`
  instead of `floor(q / p) x`. The two differ by a small term that is not
  linear in `x`, while ABDP15's proof relies on the linear ciphertext
  homomorphism of its PKE and BMMS21's last game on `floor(q/K)` times the
  message; the residue was hidden only statistically by the ciphertext
  noise. Both now use `floor(q / p) x mod q` (`center_lwe_vector`,
  `center_matrix`); found while an independent review of the new
  `sife/fullysec_ring_lwe` flagged the same encoding there. Ciphertexts
  change; decryption is unaffected.
- **tMIFE-LWE** (experimental) enlarged `q` for its flooding noise but kept
  the `m` of the base modulus, so the binary `r` of a ciphertext had about
  half the length the leftover hash lemma needs for `A^T r` to be close to
  uniform (toy defaults: `m = 753` where `2139` is needed); ABDP15's
  semantic-security argument then fails. `m` and `q` are now iterated to a
  fixed point; cached parameters are regenerated.
- **tMIFE-LWE** (experimental) servers decrypted any ciphertexts they were
  handed. A partial decryption is linear in `ct0`, so a combiner submitting
  `ct0 = c e_j` for chosen `c` read the shared functional key off the
  partials coordinate by coordinate (the flooding hides a fixed noise term,
  not a chosen multiple of the key). Clients now tag every ciphertext with
  one HMAC-SHA256 per server, under per-(client, server) keys sampled by
  `setup`, and a server refuses ciphertexts whose tag for it does not verify.
  A corrupted client can still choose its own slot's ciphertext, which
  reveals only that slot's key part.
- **tMCFE-Ring-LWE** (experimental) servers decrypted any ciphertexts they
  were handed; a partial decryption is linear in `ct1`, so a combiner
  recovered the functional-key parts `S_i y_i` exactly in a few queries
  with chosen `ct1`. As for tMIFE-LWE, clients now tag every ciphertext (and
  every ndarray chunk) for every server, over the (chunk) label and the
  ciphertext; servers refuse untagged, altered or other-label ciphertexts.
- **tMCFE-FH-Multi-IPE** (experimental) servers decrypted whatever round the
  combiner submitted (FH ciphertexts hide their label). Ciphertexts now
  carry the encoded label, tagged together with the ciphertext for every
  server, and `share_decrypt` takes the label the server agrees to decrypt.
- **tMIFE-LWE and tMCFE-Ring-LWE** seeded the flooding noise with the JSON of
  the request, so the same ciphertexts with an extra field, another server's
  tag or (Ring-LWE) coefficients written as `v + q` drew fresh noise, and
  averaging such partials removes it. The noise is now seeded with a digest
  of the values the key part depends on (`ct0` for tMIFE-LWE; `ct1` and the
  label or chunk for tMCFE-Ring-LWE), so neither the encoding, nor extra
  fields, nor the other half of a ciphertext re-tagged by a corrupted client
  draws fresh noise (`threshold_utils.ciphertexts_digest`); the enrolled set
  enters only through the server's Lagrange coefficient (two sets with the
  same coefficient drew different noise), and tMCFE-Ring-LWE's noise keys
  no longer change when a key is re-shared for another `n_chunks`. A
  corrupted client varying its own slot still draws fresh noise (averaging
  needs about `2^(2 stat_param)` partials; documented); tMCFE-Ring-LWE
  also refuses ciphertexts of the wrong shape
  (`ring_lwe_utils.canonical_ring_ciphertext`). Tags use the shared
  `threshold_utils.client_server_mac_keys`, `tag_ciphertext` and
  `check_ciphertext_tags`.
- **tMCFE-DDH** servers decrypted whatever label the submitted ciphertexts
  carried (the key is label-independent), so they could not restrict
  decryption to the rounds they mean to serve: a combiner could have any
  round decrypted at any time. `share_decrypt` now takes the label the
  server agrees to decrypt and refuses ciphertexts under any other.
- **tMCFE-FH-Multi-IPE** (experimental) handed every server Shamir shares of
  the FH-MCFE key exponents `e_i` in `Z_p`. The key hides `y` only as
  `[e_i]_2`: `t` colluding servers (one if `t = 1`) interpolated `e_i` and
  solved for the weights. Servers now hold their shares in the exponent
  (`[e^(k)]_2`, `[z^(k)]_T`) and raise their pairing product to their
  Lagrange coefficient; `t` servers interpolate the FH-MCFE key itself.
- **dMCFE-FH-Multi-IPE** used `tag-f = (tag_f, H(y))` over all clients'
  weights, so a client's key share depended on the others' weights: a
  corrupted client derived its share for a guess of the honest clients'
  weights and learnt whether the guess was right from whether decryption
  succeeded. As in NPS24 Fig. 1, a client's share now depends on an explicit
  `tag_f` and its own `y_i` only; a client object refuses a second weight
  vector under a `tag_f` it already used.
- **ML adapter**: `FESchemeWrapper` holds the master key, and
  `aggregate_gradients` issued a key for any weights, so weights `(1, 0)` or
  a subset of the clients decrypted one client's gradient; labels could be
  reused. It now needs a ciphertext and a non-zero weight for every enrolled
  client (`allow_partial=True` relaxes this), refuses a second encryption by
  a client under one label and a second weight vector for one label, and is
  documented as a single-trust-domain simulation.
- **`standard` profile**: the statistical parameter `stat_param` kept its
  default 64 and accepted any explicit value (`stat_param = 1` gave
  flooding at statistical distance about 1/2), although the profile claims
  128 bits and refuses weaker explicit values. It is now 128 (the `kappa` of
  the Ring-LWE schemes) and lower values are refused: a distance of
  `2^-128` per sample instead of `2^-64`. ABMPSW20 moduli grow by about 64
  bits (`mcfe/lwe` picks `n0` of about 7200 to 8200 instead of 4600 to
  5600), tMCFE-Ring-LWE moves to `ring_n = 16384`, and tMIFE-LWE to
  `lwe_n` of about 6000, for which `WIDE_LWE_128_LOG_RATIO` now extends to
  `n = 6144` (same estimator and method).
- **`standard` profile**: a config that was a `Mapping` but not a `dict`
  (e.g. `MappingProxyType`) skipped the profile while the key generator
  recorded `security_profile = "standard"` (`sife/ddh` ran on a 128-bit
  group). Every `Mapping` is now resolved.
- **Parameter cache**: cached discrete-log groups and DCR moduli were used
  without any check (a planted 5-bit group or a prime "RSA modulus" was
  accepted, also under `standard`). DL groups are now checked for primality,
  size, a safe-prime structure (a cached cofactor `r` with a small `q`
  passed a first version of the check), the order of their generators and,
  at RFC 3526 sizes, for being the RFC prime; DCR moduli for size,
  compositeness and prime factors below 2^16, Paillier bases for not being
  `1 mod N` (`crypto_utils.is_dl_group`, `is_dcr_modulus`). Everything else
  a cache holds is now either re-derived on load or expanded from a stored
  seed: the Ring-LWE parameters and public polynomial `a`
  (`ring_lwe_utils.seeded_polynomial`; `a = 0` used to be accepted), the
  ABDP15 / tMIFE-LWE parameters including `sigma_f` (`lwe_n = 1`,
  `sigma_q = 0`, `m = 8` or `sigma_f = 1` used to be accepted), the ALS16
  parameters and matrix `A`, the Paillier base `g = H(seed)^(2N)`
  (`crypto_utils.paillier_base`; `g = N^2 - 1` used to reveal the
  plaintexts) and the Damgard element `h`, hashed into the group (a planted
  `h = g` had a known discrete logarithm).
  A file that fails, or does not parse (e.g. after an interrupted write), is
  regenerated, and files are written atomically. Since no check can tell
  whether someone knows the factors of a DCR modulus, the `standard` profile
  never loads or stores the Paillier moduli and the dMCFE `N2` (they are
  generated for every key generator); `toy` keeps the cache.
- **Ring-LWE parameters (SIFE, MIFE, MCFE, tMCFE, dMCFE)**: `bmms21_parameters`
  cites BMMS21 Sec. 4.2 but used `sigma = 1` and `sigma1 = 2 sqrt(l) X`,
  which miss its smoothing conditions (the mhe-RLWE condition of G1 -> G2
  needs `sigma sqrt(1 - ...) > eta(Z^(n + n l))`, about 5.6, and had 0.71;
  G3 -> G4 needs `sigma' >= sqrt(2) eta(Z^n)` and had `sigma' = 1`). The
  widths now follow Sec. 4.2 (`ring_lwe_utils.bmms21_selective_parameters`),
  which adds about 10 bits to `q`. The `standard` profile checked the
  moduli against the Homomorphic Encryption Standard's bound, which assumes
  errors of width 3.2 (the standard SIFE-Ring-LWE had `sigma1 = 2`) and which
  the lattice estimator puts at about 125 bits; it now uses
  `RING_LWE_128_LOG_Q`, estimated with the same tool and rule as the LWE
  tables for widths 2 to 16 and `n = 1024` to `32768`, read at the smallest
  width among the RLWE problems of the proof (about 8). Cached parameters
  are regenerated.
- **Threshold schemes** assume honest-but-curious servers; this is now stated
  in the README, `SECURITY.md` and `threshold_utils`. Nothing proves a
  partial decryption correct, so `combine_decrypt` and
  `decrypt_lst_ndarray_ct` of every threshold scheme accept partial
  decryptions for several enrolled sets and raise `FESchemeError` if their
  results disagree (`threshold_utils.combine_consistently`).

### Added

- `security_profile` config key for every key generator
  (`pyfe4ai.schemes.profiles`). `"toy"` (default) leaves configs unchanged,
  so all defaults stay as they were. `"standard"` presets 128-bit-oriented
  sizes: a 3072-bit DL group (RFC 3526 MODP group 15), a Paillier `N` of
  about 3072 bits (`bit_length = 1536`), Ring-LWE `kappa = 128` with `ring_n = "auto"`
  (smallest dimension whose derived `q` meets `RING_LWE_128_LOG_Q`, a
  lattice-estimator table read at the smallest RLWE width of the scheme's
  proof, checked again after derivation, flooding included)
  and the BN254 pairing group (about 100-bit, with a `FESecurityWarning`).
  The ABMPSW20 MCFE-LWE family (`mcfe/lwe`, `fullysec_lwe`, `lwe_threshold`,
  `lwe_decentralized`) gets `lwe_n = "auto"`: the smallest dimension whose
  derived `q` meets `lwe_utils.DENSE_LWE_128_LOG_Q`, a lattice-estimator
  table for LWE(n0, q, ceil(2 sqrt(n0))) with a uniform secret (the
  assumption of the scheme's proof), regenerated by
  `tools/estimate_dense_lwe.py`; under `standard` its decentralised variant
  combines key shares under a DCR modulus of at least 3072 bits.
  Explicit values below the profile, and the schemes without a usable
  secure parameter set (SIFE / MIFE `fullysec_lwe` and dMCFE-Paillier),
  raise `FEValidationError`.
- ABDP15 LWE IPFE (`sife/lwe`, `mife/lwe`) under `standard`: `lwe_n = "auto"`
  picks the smallest dimension whose `(q, sigma)` meets
  `lwe_utils.WIDE_LWE_128_LOG_RATIO`, a lattice-estimator table of the
  largest `log2(q / sigma)` per dimension and error width for the LWE problem
  of the public key `A S + E` (regenerated by `tools/estimate_wide_lwe.py`);
  explicit dimensions are checked against it. New config key `matrix_mode`
  (key generators and crypto objects; forwarded by the ML adapter):
  `"memory"` keeps the expanded public matrix (n = 1088: 0.1 s per
  encryption, 2.7 GB), `"stream"` expands it for every batch (3.4 s, 0.5 GB).
  `pyfe4ai.utils.lwe_matrix` (`SeededMatrix`, `LimbMatrix`),
  `pyfe4ai.schemes.abdp15_lwe`, `sampling_utils.rand_bit_matrix`.
  tMIFE-LWE gets the same `lwe_n = "auto"` at its flooding-enlarged `q`
  (about 6000 for `X = Y = 50` with `stat_param = 128`; the table covers
  dimensions up to 6144), and `standard` fixes its `matrix_mode` to
  `"stream"` (its `A` would take more than 400 GB in memory): key generation
  38 minutes, one encryption 572 s, 10.6 s each in batches of 64. `"memory"` mode refuses a matrix larger than the
  machine's physical memory.
- `sife/fullysec_ring_lwe`: the adaptively secure Ring-LWE IPFE of BMMS21
  (Bermudo Mera, Karmakar, Marc, Soleimanian, PKC 2022, Sec. 5), the ring
  counterpart of ALS16. The paper takes `m = 3` key polynomials, but under
  its own constraints (Appendix C.1: the Ring-LHL width `sigma'` grows like
  `q^(2/m)`, the decryption noise like `q^(4/m)`) no modulus exists for
  `m <= 4`; `m = "auto"` takes the smallest `m >= 5` that admits one (within
  the 128-bit Ring-LWE bound under `standard`). Widths follow Theorems 1 and 2
  and Appendix C.1 for signed inputs, with complexity leveraging over
  `(2X + 1)^(2 eta)`; one vector per ciphertext. `standard`: eta = 10,
  X = Y = 50 gives n = 8192, m = 8 (encrypt 2.4 s, decrypt 0.5 s).
  `ring_lwe_utils.bmms21_adaptive_parameters`, `bmms21_adaptive_log2_q`,
  `bmms21_adaptive_choice`.
- `lwe_n = "auto"` for the MCFE-LWE family; `lwe_utils.DENSE_LWE_128_LOG_Q`,
  `check_dense_lwe`, `dense_lwe_n`, `resolve_lwe_n`;
  `profiles.STANDARD_DCR_PRIME_BITS`; `modular_utils.pow_signed_many`
  (fixed-base exponentiation of one base to many exponents).
- `ring_n = "auto"`; `ring_lwe_utils.RING_LWE_128_LOG_Q` (regenerated by
  `tools/estimate_ring_lwe.py`), `ring_lwe_bound`, `check_ring_lwe`,
  `ring_lwe_auto_n`, `resolve_ring_n`, `bmms21_selective_parameters`;
  `crypto_utils.RFC3526_PRIMES`.
- `pyfe4ai.utils.validation.int_vector`: scheme inputs must be integers
  (integral floats accepted); non-integral values raise
  `FEValidationError` instead of being truncated.
- `pyfe4ai.utils.ring_lwe_utils.bmms21_parameters`, `check_ring_n` and
  `DEFAULT_RING_N`; `FHIPE.keygen(..., r=...)`.
- `dlog_bound` crypto option for SIFE-DDH, MIFE-DDH, MCFE-DDH and
  tMCFE-DDH (results beyond the default `10^(precision + 2)` decrypt to
  `None`).
- `pyfe4ai.schemes.status` (`SchemeStatus`, `get_scheme_status`, exported
  from `pyfe4ai`): status (`reviewed` / `experimental` / `unreviewed` /
  `known-insecure`), fidelity, reference and issue for all registered
  schemes; key generators and crypto objects of known-insecure schemes emit
  `pyfe4ai.FESecurityWarning`; `FESchemeWrapper.status`;
  `markdown_table()` renders the README table, which a test keeps in sync.
- `XofRandom` (SHAKE-256 bit source for derandomised sampling) and an `rng`
  argument for `discrete_gaussian_bigint`.
- `discrete_gaussian_bigint` (arbitrary-width rounded Gaussian),
  `hash_to_zn2_star`, `hash_to_zq_vector`, `abmpsw20_lwe_parameters`,
  `round_to_q0`, `decode_rounded_inner_product`.
- Config keys `stat_param` (ABMPSW20 schemes, SIFE-Paillier; default 64) and
  `mddh_k` (MCFE-Damgard).
- `pyfe4ai.utils.pairing_backend.check_asymmetric` (detects symmetric
  groups by pairing two `G1` elements) and `DEFAULT_PAIRING_GROUP`.
- `pyfe4ai.schemes.mcfe.fh_ipe` (`FHIPE`),
  `pyfe4ai.schemes.mcfe.decentralize` (MCFE2 and zero-sum keys for
  Fig. 14), `labels.chunk_label`, `MCFERingLWE.key_chunks` (the ML adapter
  passes the resulting `n_chunks` when requesting Ring-LWE keys).
- `tag_f` argument of the dMCFE-FH-Multi-IPE key derivation.

### Changed (breaking)

- tMCFE-DDH: `share_decrypt(dict_ct, credentials, dk, lst_sid_enrolled,
  label)`, `compute_lst_ndarray_ct(..., lst_sid_enrolled, label)` and
  `decrypt_lst_ndarray_ct(partials, label)` take the label to decrypt;
  `combine_decrypt(partials, label=None)` checks it when given.
- Exports and registry: `HybridAlphaMIFE` and `HybridAlphaMIFEKeyGenerator`
  are removed (see *Removed*); `MultiInputQuadraticSGP` and
  `MultiInputQuadraticSGPKeyGenerator` are replaced by `MultiInputQuadratic`
  and `MultiInputQuadraticKeyGenerator`, the ML adapter's registry key
  `("quadratic", "multi_input_sgp")` by `("quadratic", "miqfe")` and
  `config_types.MultiInputSGPConfig` by `MultiInputQuadraticConfig`. The
  static method `ThresholdMIFE.L` is removed (use
  `threshold_utils.lagrange_coefficient_at_zero`).
- tMCFE-FH-Multi-IPE: key shares hold `k` as `G2` elements and `z` as a `GT`
  element (serialised) instead of integers, plus `mac_keys`; client keys
  carry `mac_keys`; ciphertexts are `{ct, label, tags}`;
  `share_decrypt(dict_ct, credentials, dk, lst_sid_enrolled, label)`,
  `compute_lst_ndarray_ct(..., lst_sid_enrolled, label)`,
  `decrypt_lst_ndarray_ct(partials, label)`, `combine_decrypt(partials,
  label=None)`; partial decryptions carry `label`.
- tMCFE-Ring-LWE: client keys and key shares carry `mac_keys`, ciphertexts
  and ndarray chunks `tags`.
- dMCFE-FH-Multi-IPE: `derive_function_decryption_key_share(weights, tag_f)`
  takes this client's weights (or a dict, of which only its entry is used)
  and a required non-empty `tag_f`.
- tMIFE-LWE: client keys carry `mac_keys` (`{sid: key}`), key shares
  `mac_keys` (`{nid: key}`) and ciphertexts `tags` (`{sid: tag}`);
  ciphertexts without valid tags are refused.
- MCFE-Paillier: `sk = {s}`, `dk = {k}`, `ct = {c}`. MCFE-LWE /
  FullySec-LWE: `sk = {z}`, `dk = {sk_y}`, `ct = {c}`; the config keys
  `bound_u` and `label_modulus` are ignored and parameters are no longer
  cached in `./config`. MCFE-Damgard: `sk = {s}`, `dk = {d}`, `ct = {c}`, no
  `h` in the public parameters.
- tMCFE-DDH: `sk = {s}`, `dk = {d, sid, lst_sid}` (label-independent),
  `ct = {c, label}`, partial decryption `{c_y, u_d, label, sid,
  lst_sid_enrolled}`; key shares also carry `weights_id`. tMCFE-LWE:
  `dk = {sk_y, sid, lst_sid, weights_id, noise_key}`, partial decryption
  `{w, c_y, label, sid, lst_sid_enrolled}`, validated like the DDH threshold
  scheme. The `label` fields hold the encoded label.
- The ndarray helpers of all rebuilt MCFE schemes encrypt each element
  under its own `ElementLabel` (one ciphertext per slot and label); labels
  are hashed through `encode_label`, which also changes MCFE-DDH
  ciphertexts relative to v0.2.0.
- Decrypting under a wrong label returns `None` for MCFE-Paillier and
  MCFE-Damgard and an arbitrary in-range value for the LWE schemes.
- MIFE Damgard / Paillier / LWE / FullySec-LWE / Ring-LWE: client keys
  carry the pad `u`; functional keys carry `z` (`{k1, k2, z}`, `{k, z}`,
  `{sk_y, z}`); decryption needs a ciphertext for every slot of the key.
  tMIFE-LWE key shares carry `noise_key`.
- dMCFE-DDH / -LWE / -Paillier: key shares are MCFE2 ciphertexts
  `{c, nid, weights_id}`, every client must contribute (with zero weights
  if absent), and the combined key is the MCFE1 key.
- MCFE / dMCFE / tMCFE-Ring-LWE: functional keys are bound to a label
  (`credentials` need `label`, optionally `n_chunks`;
  `derive_function_decryption_key_share(fusion_weight, label, n_chunks)`);
  ndarray ciphertexts pack values into chunks of `ring_n` coefficients.
- FH-MCFE family: client keys `{imsk}` (dMCFE adds `t_tilde`, `seed`),
  functional keys `{dk: {nid: {k, z}}, weights_id}`; tMCFE key shares
  `{k, z, sid, lst_sid, weights_id}` and partial decryptions
  `{w, ct_digest, sid, lst_sid_enrolled}`. The config keys `sec_level`,
  `u_bound` and `label_modulus` are ignored and parameters are no longer
  cached.
- Decryption keys of the SIFE schemes (DDH, LWE, Damgard, FullySec-LWE,
  Ring-LWE) carry their weights `y`, and decryption raises
  `FESchemeError` for other weights; MIFE/FH keys carry `weights_id`.
  Ciphertext lengths are checked.
- SIFE-FullySec-LWE: `K = 2 eta X Y + 1`, encoding `floor(q / K) x`
  (caches carry a construction tag and are regenerated).
- SIFE-Ring-LWE / MIFE / MCFE: `ring_n` defaults to 32 (it was claimed to be
  derived but always was 32) and must be a power of two.
- MIFE-DDH: client keys `{h, u}` (no secret slot key), `ct = {t, c}`, keys
  must cover every slot. tMIFE-DDH: shares `{d, z, sid, lst_sid,
  weights_id}`, partial decryptions `{c_y, w, ct_digest, sid,
  lst_sid_enrolled}`. MIFE FH-IPE: `sk = {imsk}`, `ct = {ct}`,
  `dk = {dk, z, weights_id}`, no parameter cache. Quad: `ct = {ct_x, ct_y,
  ct}`, `dk = {f, k}`, no parameter cache.
- SIFE FH-IPE ciphertexts and keys have `eta + 2` components.
- Pairing-based schemes: `pairing_group_param` defaults to `MNT224`;
  `SS512` and `SS1024` raise `FEValidationError`. Parameters, keys and
  ciphertexts created over `SS512` cannot be reused (cached parameters are
  regenerated).

### Changed

- SIFE-LWE, MIFE-LWE and tMIFE-LWE publish the matrix `A` as a 32-byte seed
  (`pp["A_seed"]` replaces the `m x lwe_n` digit matrix `pp["A"]`), expanded
  with SHAKE-128, and encrypt with exact numpy products over 31-bit limbs
  (whole batches in the ndarray helpers); `q` is the largest prime with the
  derived bit length. Public parameters, keys and cached parameters are not
  compatible with earlier versions.
- `hash_to_zq_vector` cuts one SHAKE-256 stream instead of calling SHAKE-256
  once per coordinate (hashing a label of MCFE-LWE at n0 = 8192 drops from
  about 12 ms to 3.6 ms). Its outputs change, so ciphertexts of `mcfe/lwe`,
  `fullysec_lwe`, `lwe_threshold`, `lwe_decentralized`, `mcfe/ring_lwe` and
  `ring_lwe_decentralized` are not compatible with earlier versions.
- MCFE2 key shares of the decentralised MCFE schemes (`ddh_decentralized`,
  `lwe_decentralized`, `paillier_decentralized`) raise one label hash to all
  key coordinates with a fixed-base method (about 4 times faster at 3072
  bits; same outputs).
- Safe primes are generated by sieving candidates `q` and `2q + 1` against
  the primes below 2^16 before the primality tests: a 1536-bit safe prime
  takes seconds instead of tens of seconds (all Paillier setups and the
  dMCFE modulus benefit). The tests themselves are unchanged.
- `group_generator_fe` (DL schemes) returns the RFC 3526 group for 2048- and
  3072-bit requests instead of generating a fresh safe prime; smaller
  sizes, including the default, are generated as before.

### Removed

- `quadratic/multi_input_sgp` (replaced by `quadratic/miqfe`, see above).
- `mife/ddh_hybrid_alpha` (HybridAlpha): it duplicated MIFE-DDH without the
  paper's inference-prevention filter, and the published design leaks
  individual updates (MIFE without labels; a stateless filter that allows
  keys for `S` and `S` minus one client).
- `dlog_solver.PairingDLogCacheMixin`, which had no users (it trusted a
  dlog table read from `./config/crypto`), and the unused helpers
  `crypto_utils.md5_hash` and `group_generator_paillier`.
- The `jsonpickle` dependency (never imported).
- The unused modules `schemes/lwe_base.py`, `schemes/ring_lwe_base.py` and
  `schemes/paillier_base.py` and the helpers `label_scalar_from_hash` and
  `decode_fullysec_lwe_inner_product`.
- The repository-root `config.yaml`, an unused copy of the bundled
  `pyfe4ai/config.yaml`.

### Build

- `Dockerfile.pairing`: the deprecated `continuumio/miniconda3` base is
  replaced by `condaforge/miniforge3:26.5.3-0`, pinned by digest; the PBC
  1.0.0 archive is checked against its SHA-256 before it is built; the image
  runs as an unprivileged user. `environment.yml` uses the `conda-forge`
  channel.

### Fixed

- `benchmarks/benchmark_ndarray_helpers.py` ran every group before applying
  `--group`, so `--group sife` failed without `charm-crypto`, and its warm-up
  rounds ran after the timed ones. It now runs the warm-up and then only the
  selected groups.
- The ndarray helpers truncated `x 10^precision` toward zero (`0.57` became
  `0.56` at precision 2) and turned NaN and infinities into `-2^63`. They now
  round to nearest and refuse non-finite or too large values
  (`validation.scale_to_int`).
- Ring-LWE MIFE / MCFE / dMCFE and FH-MCFE keys truncated fractional weights
  (`0.5` became `0`), and `threshold_utils.fusion_weight_id` gave `1.5` and
  `1` the same digest; weights now go through `validation.int_vector`.
  Ring-LWE MIFE / MCFE plaintext rows of different lengths were cut or
  padded silently and are now refused; so are ciphertexts of the wrong shape
  (short polynomials were truncated by `zip`) and ndarray layers whose
  `first_chunk` is negative or beyond the key (a negative index picked chunk
  keys from the end of the list).
- MIFE-LWE sized its noise for `eta`-dimensional vectors, but decryption adds
  the noise of all `n` slots, so the decryption margin shrank with
  `sqrt(n)`. As in ACFGU18 (footnote 14), the ALS16 / ABDP15 parameters are
  now chosen as if the vectors had dimension `n * eta`; cached parameters are
  regenerated.
- The ABDP15 plaintext modulus `p` was random in its bit range, so
  `lwe_n = "auto"` could pick different dimensions on different runs (the
  README's `n = 832` for `eta = 1` was one such draw; the deterministic
  choice is 768).
  `p` is now the smallest prime of that size.
- SIFE / MIFE FullySec-LWE (ALS16) used `m = 1.01 n log2 q`; ALS16 Theorem 2
  needs `m >= 4 n log2 q`. The recipe now uses `4 n log2 q` (also inside
  the width derivation), sizes the row norm `B_tau` of `tau` with `sqrt(m)`
  instead of `sqrt(n)` (with the larger `m`, the old bound let about 0.1% of
  extreme decryptions fail at toy sizes), uses at least the 12-sigma tail
  cut for its `omega(sqrt(log n))` (`log2 n` alone left dimensions below
  4096 a few sigma of margin) and takes the largest prime of the
  derived size (a random draw could exceed it by one bit); cached parameters
  are regenerated. The `standard` refusal now quotes the resulting sizes
  (`n = 3328` to `4352`, 80 to 145 MB per ciphertext).
- `sife/fullysec_ring_lwe` with an explicit `ring_n` and `m = "auto"` under
  `standard` took `m = 5`, whose `q` exceeds the bound, and refused; it now
  takes the smallest `m` that meets the bound.
- SIFE-Paillier truncated fractional plaintexts and weights (`[1.7, 2.9]`
  encrypted as `[1, 2]`, a weight `0.5` became `0`); the same `abs(int(v))`
  checks were in MIFE/MCFE LWE, Paillier and Damgard, dMCFE-LWE /
  -Paillier and partial FH-IPE. They now refuse non-integral values
  (`validation.strict_int`), and so do MCFE-DDH key derivation, encryption
  and decryption (`gp.mpz(2.5)` was 2); rationals are checked exactly
  (`Fraction(2^60 + 1, 2)` passed through a float). `scale_to_int` refuses a
  negative precision;
  a key generator config that is not a `Mapping` is refused (it could skip
  the security profile).
- MCFE-DDH and tMCFE-DDH put the plaintext into the message of the
  exception for a malformed plaintext, and `int_vector` the offending value;
  messages now name only the problem (and the type).
- SIFE FH-IPE decryption required the weights `y` although its keys hide
  them; `fusion_weight` is now optional (checked if given).
- The logging configuration is read with `yaml.safe_load` semantics
  (`SafeLoader`); dependencies have lower bounds (`gmpy2>=2.2` for
  `prev_prime`, `numpy>=1.22`, `PyYAML>=5.4`).
- The ndarray combiners of the threshold schemes crashed with a `TypeError`
  (or returned NaN, tMCFE-LWE) when an element's partial decryptions
  disagreed, and took the output shape from the first server; they now
  check that all servers' outputs have one structure (lists of arrays) and
  raise `FESchemeError` for malformed outputs and for an element that does
  not decrypt (`threshold_utils.combine_elementwise`).
- The ndarray helpers of the other schemes did the same for an element that
  does not decrypt (result outside the decryption bound, or key and
  ciphertext do not match): a `TypeError` in most schemes, a silent NaN in
  MCFE-Ring-LWE, MIFE FH-Multi-IPE, `quad` and `sgp`. They now raise
  `FESchemeError` naming the element (`ipfe.decoded_layer`), as
  `ml_adapter.compute_linear` does for a result that does not decrypt.
- SIFE-Paillier `decrypt_lst_ndarray_ct` decoded inline without the checks
  of `decrypt` (ciphertexts in `Z_{N^2}^*`, result in range), so a wrong key
  gave wrapped values instead of an error; it now calls `decrypt` per
  element.
- ML adapter: `aggregate_gradients` on a SIFE wrapper returned the first
  client's result when given several; it now refuses more than one. Fractional
  weights were quantised but the result was not scaled back (weights `0.5`
  gave `10^precision` times the sum); the result is now rescaled, and
  fractional weights without a precision, or not representable at it, are
  refused. The policy does not stop very unequal weights, which separate
  two clients' gradients in one aggregate; this is now documented.
  `EncryptedGradient.from_dict` allocated whatever shape it was given; it now
  bounds the shape and requires one entry per element.
- SIFE-FullySec-LWE decoded `+-eta X Y` with a random sign (`K` was
  `2 eta X Y`). SIFE-Damgard could not decrypt in an instance holding the
  encryption key. SIFE-LWE's ndarray helper skipped the `bound_x` check.
  The MIFE Ring-LWE key generator overwrote the SIFE parameter cache.
- Ring-LWE plaintext modulus (SIFE, MIFE, MCFE): `p` was exactly
  `2 l X Y`, so inner products of `+-l X Y` were ambiguous; it is now
  `2 l X Y + 2` (parameter caches are regenerated).
- Safe primes below 64 bits could have one bit too many (`next_prime`
  stepped past the size, about 1% of 16-bit draws), which made a test fail
  intermittently.
- Key generators accepted `n` and a `lst_nid` of another length; bounds,
  noise widths and moduli were then sized for `n` slots (MCFE-LWE with
  `n = 2` and 10 clients decrypted 160 instead of 810). They now raise
  `FEValidationError`, as threshold schemes do for repeated server ids.

### Documentation

- README: *Scheme Status* table, rewritten *Known Issues*, the scheme table
  cites the implemented constructions (ACFGU18 Fig. 4, ABMPSW20, BMMS21
  Sec. 6, AGT21b, NPS24, ACFGU18 Fig. 12, Gay20 Fig. 4); the ALS16 link
  pointed to a different paper (ePrint 2016/011, now 2015/608); landing
  page matrix updated; the docs index no longer claims a uniform
  `setup / keygen / encrypt / decrypt` API.
- README and docs: the usage example's advice (adding `standard` next to an
  explicit `sec_param = 128` is refused), `sife/fullysec_ring_lwe` in the
  scheme table and features, the landing page's scheme count (39), the size
  of the dMCFE-DDH modulus (about 6410 bits with the carry mask), the docs index's group size
  (3072 bits); a Sphinx page for `pyfe4ai.utils.validation`; `config_types`
  lists `stat_param`, `matrix_mode`, `m`, `lwe_n = "auto"` and the crypto
  config's `dlog_bound`; the benchmarks README lists `benchmark_ntt.py`.
- Tests: a bare `pytest` from the repository root works without an install
  (`pythonpath`); the core lane no longer collects pairing tests
  (`test_fh_ipe.py`, `test_pairing_groups.py`); the ACFGU18 pad test no
  longer fails when a padded slot hits the plain value by chance (about 0.3%
  of runs for MIFE FullySec-LWE); the README status table is compared in full
  with `status.markdown_table()`.
- Docs site: a *Security & Status* page whose scheme table and counts are
  rendered from `pyfe4ai.schemes.status` at build time; `GLOSSARY.md`, which
  was never rendered and named config keys that no longer exist
  (`poly_degree`, `group`), is now `glossary.rst`, corrected and extended
  (`security_profile`, `stat_param`, `matrix_mode`, `label`, `tag_f`,
  `mac_keys`); every class is documented once instead of twice; the
  ML-adapter and quantization docstrings render (they were NumPy style),
  as do 16 over-indented `Args:` sections and 57 bullet items; placeholder
  docstrings are replaced; nitpicky build warnings went from 171 to 0.
- Landing page: experimental schemes are marked in the matrix, MIQFE is
  listed, the ML-adapter card no longer claims to wrap any scheme, a
  security-profile card, the toy-parameter warning in the snippet, how to
  install `charm-crypto`, social-preview tags, a navigation bar that fits
  phones, and WCAG AA contrast.
- README, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and
  PR templates: vulnerabilities are reported through GitHub private
  vulnerability reporting; the prerequisites of `charm-crypto`; a checklist
  for adding a scheme; LWE dimensions default to 32–64 (not 16–64); the
  examples and benchmarks READMEs list every script and say which need
  `charm-crypto`.

## [0.2.0] — 2026-10-07

Correctness and security fixes. **Not compatible with v0.1.0 keys or
ciphertexts for MCFE-DDH and the DDH threshold schemes; ciphertexts of the
label-based LWE / Ring-LWE / FH-Multi-IPE MCFE schemes produced by v0.1.0 do
not decrypt correctly with v0.2.0 (label scalar mapping changed).** Several multi-client
schemes still have known privacy issues — read
[Known Issues / Security Notice](README.md#known-issues--security-notice)
before using them.

### Security

- **MCFE-DDH** (`pyfe4ai.MCFE`) re-implemented following CDGPP18: the label is
  hashed to a vector of group elements (SHAKE-256 into the quadratic-residue
  subgroup), every client slot has an independent key, and the functional key
  is the aggregate `d = Σ y_i · s_i`. Previously the label entered as a public
  MD5 scalar and keys carried per-client components, so a functional-key holder
  could recover an individual client's plaintexts. Because CDGPP18 ciphertexts
  are deterministic per label, the ndarray helpers derive a distinct label per
  element.
- **MIFE-DDH**: every input slot now has its own IPFE master key; previously all
  clients shared `w` / `g_a` and one client could unmask another's ciphertext.
- **DDH threshold** (tMIFE-DDH, tMCFE-DDH): Shamir share points start at 1 and
  sharing is done over the group order (point 0 used to be the secret itself,
  so server `sid_0` alone could decrypt); share and combine require at least
  `t` shares from the enrolled set, reject duplicate or unknown partial
  decryptions, and validate `1 ≤ t ≤ s`.
- Discrete-log tables for integer groups are built in memory and no longer
  loaded from disk (the pickle-based cache in the working directory could run
  arbitrary code).
- LWE-family label scalars never map to 0 (about 1 in `label_modulus` labels,
  12.5% with the default of 8, used to remove the mask entirely). The structural leakage of LWE label masking remains; see
  Known Issues.

### Fixed

- MCFE-DDH decryption for `eta ≥ 2` (returned `None`).
- DDH threshold Lagrange coefficients are computed modulo the group order
  instead of with float division and truncation (enrolled subsets with
  non-integer coefficients, e.g. `{sid_1, sid_3}`, failed); `setup` no longer raises `IndexError` and combining no longer
  hard-codes divisors for `eta ≥ 2`.
- `get_decryption_keys` of the five decentralized MCFE schemes raises
  `NotImplementedError` instead of returning the exception class; the ML
  adapter reports unsupported threshold/decentralized variants clearly.
- Pairing and quadratic test modules skip cleanly when `charm-crypto` is not
  installed.

### Changed (breaking)

- MCFE-DDH formats: `sk = {"s"}`, `dk = {"d": [d0, d1]}`, `ct = {"c"}`.
- MCFE-DDH ndarray helpers use per-element derived labels
  (`json.dumps([label, layer, index])`).
- MCFE-DDH `get_decryption_keys` raises `FEValidationError` on an unknown
  client id instead of silently skipping it; `decrypt` validates the length of
  `d`, the ciphertext range, and that ciphertext and weight lengths match.
- Threshold `L()` takes a `modulus` argument; partial decryptions carry `sid`
  and `lst_sid_enrolled`, which `combine_decrypt` validates.
- LWE label scalar mapping changed from `h mod M` to `(h mod (M − 1)) + 1`
  (centered, never 0), so v0.1.0 ciphertexts of the label-based LWE /
  Ring-LWE / FH-Multi-IPE MCFE schemes no longer decrypt; keys are unaffected.
  `label_modulus < 2` raises `FEValidationError`.
- `dlog_solver.load_or_build_dlog_table` ignores its `filepath` argument:
  integer-group tables are no longer read from or written to `./config/crypto`,
  and existing cache files there are ignored.

### Added

- `benchmarks/fl_path_coverage.py`: enumerates federated-learning path support
  over all 39 registry entries (`--output json` available).
- Regression tests for `eta ≥ 2`, `t < s` subsets that exclude `sid_0`,
  single-server rejection, duplicate shares, independent client keys, label
  binding, and the dlog cache.
- README *Known Issues / Security Notice*.

### Documentation

- `sec_param` is documented as a modulus bit length, not a security level.
- README bibliography: TAPFed DOI, venues for Gay20, DOT18 and the Ring-LWE
  construction, complete list of pairing-dependent modules.
- Landing page aligned with the Known Issues.

## [0.1.0] — 2026-08-05

Initial public release.

[Unreleased]: https://github.com/spire-studio/pyfe4ai/compare/v1.0.1...main
[1.0.1]: https://github.com/spire-studio/pyfe4ai/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/spire-studio/pyfe4ai/compare/v0.4.1...v1.0.0
[0.5.0]: https://github.com/spire-studio/pyfe4ai/compare/v0.4.1...b2cc1815674ebb08010d291e658c0c824297bfa7
[0.4.1]: https://github.com/spire-studio/pyfe4ai/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/spire-studio/pyfe4ai/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/spire-studio/pyfe4ai/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/spire-studio/pyfe4ai/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/spire-studio/pyfe4ai/releases/tag/v0.1.0
