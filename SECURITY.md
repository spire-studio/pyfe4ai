# Security Policy

## Status

PyFE4AI is a **research library**. Its schemes are reviewed internally
against their papers (each has a review status), but it has **not undergone
an external security audit** and is **not recommended for production use**;
the [audit package](https://spire-studio.github.io/pyfe4ai/docs/audit.html) is the entry point for one. The default `toy` parameters are not
secure, and nothing is guaranteed to be constant-time (the documentation's
*Side channels* section lists what was checked).

From 1.0 on, the schemes with status *reviewed* form the **stable** tier:
their public API, configuration options and serialized records (keys, key
shares, ciphertexts, partial decryptions, parameter records) stay backward
compatible within 1.x, with a deprecation before any removal in 2.0. The one
exception is a security fix: any release may refuse a scheme, an option or a
kind of record found insecure, with a security advisory and an upgrade note.
Experimental, unreviewed and known-insecure schemes, experimental options and
capabilities (such as the threshold key issuance `distributed_keygen` and the
ML adapter's in-process run of every party, `ml_servers`), the
identity directory `pyfe4ai.ac` and its records, and pickles are not covered
(see `docs/compatibility.rst`).

## Scope

Responsible reporting of security issues is appreciated, especially for:

- cryptographic implementation mistakes, in the Python code or in the Rust
  extension (`rust/`)
- unsafe defaults
- key material leakage
- insecure serialization or parameter handling
- dependency-related vulnerabilities

## Security Model

The [threat model](https://spire-studio.github.io/pyfe4ai/docs/threat_model.html)
gathers, family by family, who is trusted, what each scheme reveals by design
and what is out of scope; the points below are its summary.

- **What is protected.** The schemes protect inputs against the parties named
  in their papers. Every registered scheme carries a review status
  (`pyfe4ai.get_scheme_status(family, variant)`, README *Scheme Status*).
  Twenty-two are *experimental*, our own constructions or arguments, new code
  checked only within the project, a repair from a preprint, published
  constructions whose proofs needed repairs, or a published construction
  moved to another kind of pairing group:
  the threshold layers of `mife/lwe_threshold`, `mcfe/lwe_threshold`,
  `mcfe/ring_lwe_threshold` and `mcfe/fh_multi_ipe_pairing_threshold`, the
  carry masks of `mcfe/ddh_decentralized` and `mcfe/lwe_decentralized`, the bounded-key schemes
  `bcfe/gc_ristretto255` and `bcfe/gc_mlkem`, the bounded-collusion schemes
  `bcfe/gvw12_ristretto255` and `bcfe/gvw12_ristretto255_adaptive`, two ACGU20 schemes whose
  arguments need steps of our own, `sife/cp_ab_pairing_adaptive` (a defect of
  the published construction is known; the library's version does not have it,
  which was checked within the project, not externally) and `mife/cp_ab_pairing` (the
  selective case of Thm. 6.3, which the paper does not write out),
  `sife/kp_ab_pairing_adaptive` (NPP22 Thm. 7's construction as published,
  new code checked only within the project), the multi-authority
  attribute-based `sife/ma_ab_pairing` (Wang's repair of DP23 Sec. 5, whose
  proof is in a preprint, ePrint 2026/2642; static security only), the
  published constructions of DMPT25, `mcfe/ab_uipfe_pairing`,
  `mife/ab_uipfe_pairing` and `mcfe/uipfe_pairing_decentralized`, whose
  published security arguments do not cover the constructions as printed
  (the details will be published once the authors have been notified;
  `docs/security.rst`), the lattice identity-based IPFE `sife/ib_lwe`
  (ACGU20 Sec. 4 has a proof, but our parameters, the derived `Z_id` and the
  computational trapdoor are not covered by it; toy
  parameters only, refused by `standard`), the lattice identity-based
  unbounded IPFE `sife/ib_unbounded_lwe` (CT26 Sec. 5, a preprint whose
  published security argument does not cover the construction as printed; no
  security proof; toy parameters only, refused by `standard`), and the lattice key-policy
  attribute-based IPFE `sife/kp_ab_lwe` (PD21 Sec. 4, LATINCRYPT 2021, whose
  published security argument does not cover the construction as printed;
  an argument of our own for one policy that accepts the challenge's labels;
  toy parameters only, refused by `standard`), and the two pairing identity-based IPFEs of ET25,
  `sife/ib_pairing` (its Sec. 3 transformation over ACGU20 Sec. 3.2 with
  App. C.1, standard model, as ET25 states it; new code, and the form of
  Def. 3.5 the composition needs checked here, not in the papers) and `sife/ib_pairing_rom` (its Sec. 5,
  proved in a symmetric group; on BLS12-381 it rests on an asymmetric DBDH
  assumption of our own reading). The DDH
  schemes over ristretto255 are not yet reviewed. The attribute-based
  `sife/cp_ab_pairing` and `sife/kp_ab_pairing` were checked against their
  papers (*reviewed*, which is not a security audit). Two schemes are *known-insecure*:
  `mcfe/kp_ab_pairing` (NPP22 Sec. 5.2, checked against the paper) and
  `mcfe/kp_ab_pairing_per_client` (the version in which each client has an
  attribute set of its own, Sec. 5.4). Their key generators and crypto objects
  emit a `FESecurityWarning`, and `security_profile="standard"` refuses them, as
  it refuses every known-insecure scheme (see Known Issues).
- **Network and parties.** The library adds no defence against active network
  attackers and assumes authenticated channels between parties; the threshold
  key issuance also needs them to be confidential (below).
- **Circuit schemes, key issuance and identity directory (*experimental*).**
  Their security arguments are the project's own, reviewed and checked again
  within the project, neither published nor externally reviewed, and they hold
  only under these conditions:
  - `bcfe/gc_ristretto255` assumes an **honest encryptor**: a malicious one can
    garble another circuit or cause a selective failure and learn bits of a key
    holder's `w`, so do not send results, or whether a decryption worked, back
    to encryptors. `max_keys` bounds the keys issued in all, not a collusion
    (any number of issued keys may collude); key holders learn their own `w`;
    the labels are classical (harvest now, decrypt later). Results are not
    authenticated: a malicious encryptor makes a key holder decrypt any value.
  - `bcfe/gc_mlkem` is the same scheme with the labels also encrypted under
    ML-KEM-768 (a hybrid: they stay hidden if either strong Diffie-Hellman or
    ML-KEM-768 holds), designed against harvest now, decrypt later for the
    labels but not proved post-quantum: its argument is in the classical
    random-oracle model, and its 128-bit labels and slot secrets cap a quantum
    search at about 2^64 steps. Everything else above holds for it too, and
    its slot lists are still signed with Ed25519 (a forgery needs a quantum
    computer at the time of the encryption).
  - `bcfe/gvw12_ristretto255` and `bcfe/gvw12_ristretto255_adaptive` (GVW12
    Sec. 5) also assume an **honest encryptor** and protect only coalitions of
    **at most `q` keys** (`q + 1` keys may recover `x`); the non-adaptive one
    claims nothing for a ciphertext older than a key. They cover circuits of
    data degree at most 16 only, and their ciphertexts grow faster than `q^4`
    up to about `q = 6` (every ciphertext holds all `N` instances): reference
    prototypes, not for federated learning. The bound is per coalition: keep the key sets of
    issued keys and the PRF key confidential, and authenticate ciphertexts if
    their integrity matters (outputs can be flipped without an error). Key holders
    learn their own `w`, and whoever holds the master key decrypts every
    ciphertext.
  - The **threshold key issuance** of `sife/cp_ab_pairing`
    (`distributed_keygen`) needs mutually **authenticated, confidential
    channels** (mTLS or an equivalent) between the requester and each key
    server: whoever reads the `t` partial keys of a request, or replays it,
    gets the key. It assumes static corruption of fewer than `t` servers, and
    the approval rule must decide on the weights `y`, not only the attributes.
    The issuance of `sife/kp_ab_pairing_adaptive` has the same conditions with
    `2 tau + 1` of `s` servers: at most `tau` corrupted servers, and the users,
    chosen before setup; the rule decides on the policy and `y`; every one of
    the `2 tau + 1` servers must answer correctly (run `s >= 3 tau + 1` to
    issue while `tau` are down).
  - The **identity directory** (`pyfe4ai.ac`) is **key escrow**: the key centre
    holds every identity's master key and authenticates nobody. Ciphertexts
    name their identity in the clear, and a directory is checked only against
    an `expected_digest` the encryptor obtained over a trusted channel.
- **Threshold schemes.** Decryption servers are honest-but-curious: partial
  decryptions carry no proof of correctness (redundant enrolled sets can
  detect a deviating server). In the LWE threshold layers
  (`mife/lwe_threshold`, `mcfe/ring_lwe_threshold`, `mcfe/lwe_threshold`) the
  key is shared with a replicated sharing for `t < s` (Shamir sharing leaks,
  see below) and the partial decryptions are flooded with derandomised noise;
  key shares are bound to their public parameters. Key shares and partial
  decryptions of `mcfe/ring_lwe_threshold` carry a `sharing_id` that must be
  stored and transmitted with them: combiners refuse partials of two sharings
  of one key, but partials without an id combine only with each other, so a
  layer that drops the id on all sides would let two sharings be mixed and
  decode to a wrong sum.
- **Parameters.** Default parameters are toy-sized and not secure. Use
  `security_profile="standard"`, which aims at 128-bit security except for
  the pairing-based schemes (BLS12-381, see below) and refuses the ALS16
  schemes (`sife/fullysec_lwe`, `mife/fullysec_lwe`), `mife/lwe_threshold`
  and `mcfe/paillier_decentralized`, which have no parameter set that is both
  secure and usable, and every known-insecure scheme. Parameter records cached
  in the parameter cache directory (the per-user cache directory, or
  `PYFE4AI_CACHE_DIR`) are checked or re-derived on load, but a DCR modulus
  with known factors cannot be detected under `toy`: use a cache directory
  nobody else can write to.
- **Sampling and randomness.** The lattice MIFE / MCFE schemes sample exact
  discrete Gaussians (FACCT) by default; ALS16, the DCR schemes and ABDP15
  under `toy` follow the library-wide sampler, which rounds a continuous
  Gaussian unless `"facct"` is selected. The Python code reads randomness from
  the operating system; the Rust extension expands one 32-byte OS seed per
  call with ChaCha20 (not an SP 800-90A DRBG, which matters only for FIPS
  validation).
- **Side channels.** Treat every scheme as unprotected against timing, cache
  and power analysis; nothing is guaranteed to be constant-time. CPython and
  big-integer arithmetic are not constant-time, neither is the pure-Python
  ristretto255 fallback, and the BLS12-381 group of the native extension
  (arkworks) multiplies by scalars in variable time, also by secret scalars. In
  the native lattice core only the paths listed in the documentation's *Side
  channels* section were checked, which is not a guarantee. Among them, the
  exact Gaussian sampler (FACCT) does not branch on the values it returns
  (since 1.0; the samples are unchanged): it branches on the values it draws
  only at its decisions (a redraw of `y`, a rejected candidate, `-0`, and about
  once in 2^99 tests the deferral to the exact threshold), so its time follows
  the number of candidates and the order of its decisions, which do not depend
  on the values it returns, and replaying one sample's decisions with other
  values did not change it measurably (the code of 0.4.0 to 0.5.0 differed by
  about 4 %). In the native garbling of `bcfe/gc_ristretto255`, without the
  processor's data-independent-timing mode (DIT) the shape of the time
  distribution depended on the secret seed, while the means stayed within the
  control. Since 1.0 the garbling sets DIT where the processor has it (aarch64,
  such as Apple silicon), and with it the same tests on an Apple M4 Max were
  clean; on x86-64 it runs without such a mode. The mechanism was not found,
  and whether this could be exploited was not evaluated (see [Side
  channels](https://spire-studio.github.io/pyfe4ai/docs/security.html#side-channels)).
- **ML adapter.** `FESchemeWrapper` runs the key generator and holds the
  master key: one trust domain, meant for experiments, not for deployments.
  For the threshold and decentralized MCFE with the capability `ml_servers`
  (*experimental*, also for reviewed schemes) it also runs the decryption
  servers or the clients' key derivation in the same process, so neither the
  threshold nor the decentralization protects anything there.

The README's *Known Issues / Security Notice* is a summary of the limitations;
[Security & status](https://spire-studio.github.io/pyfe4ai/docs/security.html)
has the conditions of every scheme.

## Known Issues

- **BLS12-381 is below the 128-bit target.** The pairing-based schemes default
  to BLS12-381, which gives about 120-126 bits of security after the exTNFS
  attacks on its 381-bit field (Barbulescu and Duquesne, J. Cryptol. 2019).
  Under `standard` their key generators emit a `FESecurityWarning` saying so.
  No strict 128-bit pairing curve is offered.
- **`mcfe/kp_ab_pairing` and `mcfe/kp_ab_pairing_per_client` are
  known-insecure.** A privacy defect of the published construction (NPP22,
  Nguyen, Phan and Pointcheval, ePrint 2022/215, Sec. 5.2 Fig. 3 and
  Sec. 5.4) is known. The authors were notified on 2026-12-21. The policy of
  these schemes should not be relied on, and the
  ML adapter's policy-gated aggregation, which runs on `mcfe/kp_ab_pairing`,
  is for experiments only. `sife/kp_ab_pairing` (Sec. 4) is not affected.
  The fixed-tag MIFE variant of NPP22 (Remark 16) is not provided.
- **Experimental threshold layers** (tMIFE-LWE, tMCFE-LWE, tMCFE-Ring-LWE,
  tMCFE-FH-Multi-IPE), the dMCFE-DDH and dMCFE-LWE carry masks and `bcfe/gc_ristretto255`
  have no published security proof; see their module docstrings, and the
  Security Model above for the conditions of the bounded-key scheme, the
  threshold key issuance and the identity directory.
- **Rules that callers must keep.** In MCFE a client encrypts only once per
  label, and in most MCFE and MIFE schemes every client (or slot) with a nonzero
  weight in a key must also have a ciphertext; otherwise a key holder can learn
  more than the weighted sum. Most scheme classes check neither
  ([Every client of a key encrypts](https://spire-studio.github.io/pyfe4ai/docs/security.html#complete-labels)).
- The other limitations are in the
  [threat model](https://spire-studio.github.io/pyfe4ai/docs/threat_model.html)
  and [Security & status](https://spire-studio.github.io/pyfe4ai/docs/security.html).

## Fixed Issues in Released Versions

- **v0.5.0 and earlier: a client's key could be opened through its key shares**
  in `mcfe/ddh_decentralized`, `mcfe/lwe_decentralized` and
  `mcfe/paillier_decentralized` (since v0.3.0). The clients accepted weights
  written under keys other than the client ids given at setup, so whoever
  requested key shares could obtain a client's key. Only setups whose client ids
  are integers, or strings that JSON also writes for another key (such as `"1"`,
  `"true"` or `"null"`), are affected; ids such as `"nid_0"` are not. Fixed in
  v1.0.0, which refuses such weights. **If your ids are affected, run the setup
  again:** the fix does not repair a key that was already exposed.
- **v0.5.0 and earlier: key shares of `mcfe/lwe_decentralized` without a carry
  mask** (since v0.3.0; no attack known). The combined key shares revealed more
  than the functional key. Fixed in v1.0.0 by a mask; the scheme is now
  *experimental*, because the argument for the mask is our own, and earlier keys
  are refused: run the setup again.
- **v0.5.0 and earlier: packed ciphertexts of `sife/ring_lwe` and
  `mife/ring_lwe` outside the proof** (no attack known). A ciphertext packs
  up to `ring_n` vectors, but `sigma1` was derived for one plaintext
  difference per ciphertext, so packing with `eta >= 3` was not covered.
  Fixed in v1.0.0 by a packing factor on `sigma1` (`docs/security.rst`,
  *Packed Ring-LWE ciphertexts*); cached parameter records of the earlier
  derivation are regenerated, and public parameters it made under `standard`
  (and those of v0.3.0 and earlier, which record no profile) encrypt one
  vector per ciphertext only: set up new keys to pack. The MCFE Ring-LWE
  schemes are not affected, given their per-label conditions (at most one
  ciphertext per client and label; under a label with keys, a ciphertext of
  every client with a nonzero weight in a key; `docs/security.rst`, *Every
  client of a key encrypts*).
- **v0.3.0 and earlier: Lagrange-multiplier leak in the threshold LWE layers**
  (`mife/lwe_threshold`, `mcfe/ring_lwe_threshold`, `mcfe/lwe_threshold`
  with `t < s`; severity High, practical impact Medium). These versions
  Shamir-shared the functional key for every `t < s`. For `s >= 3` and
  `t < s`, some products of Lagrange coefficients are non-integers `r / d`,
  and an honest partial decryption then reveals the decryption noise modulo
  `d`, whatever the flooding width -- to `t - 1` corrupted servers, for some
  `(s, t)` to fewer, and for some (e.g. `t = 1`, `(5, 2)`, `(7, 2)`) to the
  aggregator alone. At the `standard` parameters the leak is partial (at most
  about 25 bits of the noise per ciphertext for `s <= 10`), and no key or
  plaintext recovery has been shown. `t = s` and the DDH and pairing
  threshold layers are not affected. Fixed in v0.4.0 by a replicated key
  sharing, the default for `t < s`; Shamir sharing with `t < s` is refused
  under `standard`. **Re-key:** with `t < s` every partial decryption under
  v0.3.0 key shares still leaks, so finish with v0.3.0 only the rounds that
  must finish under the old keys, then issue new client keys and key shares
  with the fixed version (it refuses v0.3.0 key shares). The upgrade guide of the
  documentation and `CHANGELOG.md` give the details. No separate security advisory was
  published.
- **Also fixed in v0.4.0** (see the Security section of `CHANGELOG.md`):
  two concurrent `encrypt_gradient` calls of the ML adapter for one client
  and label both succeeded, which revealed the difference of two gradients;
  the double-precision rounded Gaussian sampler was far from the discrete
  Gaussians the lattice proofs assume, and the MPFR Gaussians of the DCR
  schemes and of the threshold flooding were 2 to 19 bits short of their
  budgets; the Ring-LWE MIFE / MCFE widths were sized for messages of norm
  `X` instead of `3X`; the ABDP15 LWE dimensions were read at the public
  key's error width instead of the reduction's; threshold key shares were not
  bound to their public parameters. No attack is known for the parameter
  issues.
- **v0.2.0 and earlier** contain schemes that were found insecure; they were
  fixed in v0.3.0 (see its section of `CHANGELOG.md`).

## Supported Versions

Security fixes go into `main` and the next release; only the latest release
(currently v1.0.1) is supported. v0.3.0 and earlier are affected by the
Lagrange-multiplier leak of the threshold LWE layers described above, and
v0.2.0 and earlier contain schemes that were found insecure; upgrade to
v1.0.1 (the fixes are in v0.4.0 and later) and re-key as the upgrade notes in
`CHANGELOG.md` describe.

## Reporting a Vulnerability

Please do not open a public GitHub issue for undisclosed security
vulnerabilities.

Instead, report it privately through GitHub's private vulnerability
reporting: open the repository's **Security** tab and choose **Report a
vulnerability**, or go directly to
<https://github.com/spire-studio/pyfe4ai/security/advisories/new>. Only the
maintainers can see the report.

When reporting, please include:

- a clear description of the issue
- affected files and scheme(s) (`family/variant`, e.g. `mcfe/ring_lwe`) and
  the `security_profile` used
- the pyfe4ai version or commit, and the output of
  `pyfe4ai.backend_info()` (whether the Rust extension was built and used,
  threads, Gaussian sampler, parameter cache directory)
- steps to reproduce
- impact assessment
- any proof-of-concept or patch suggestion, if available

You can expect the report to be reviewed and triaged, but response times may
vary because this repository is maintained as a research project rather than a
commercial service.

## Disclosure

Please allow reasonable time for investigation and remediation before public
disclosure.

If the issue is confirmed and fixed, a public note can be added later through a
commit, release note, or repository advisory process.
