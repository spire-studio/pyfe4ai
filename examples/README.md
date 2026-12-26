# Example Guide

This folder contains small runnable entry points for the main scheme families.
All examples use the toy default parameters (fast, **not secure**); pass
`"security_profile": "standard"` in a key generator config for 128-bit-oriented
parameters (see *Security Profiles* in the top-level README).

## Core Examples

- `sife_minimal.py`: baseline DDH-style single-input example
- `mife_minimal.py`: baseline DDH-style multi-input example
- `mcfe_threshold_demo.py`: threshold DDH-style multi-client example

## LWE Examples

- `lwe_minimal.py`: minimal `SIFE/LWE`
- `mife_lwe_minimal.py`: minimal `MIFE/LWE`
- `mcfe_lwe_minimal.py`: minimal `MCFE/LWE`
- `mcfe_lwe_decentralized_demo.py`: decentralized `dMCFE/LWE`
- `mcfe_lwe_threshold_demo.py`: threshold `tMCFE/LWE` (experimental threshold layer)
- `mcfe_ring_lwe_threshold_demo.py`: threshold `tMCFE/Ring-LWE` (experimental threshold layer):
  federated rounds with the default split key shares (a weight key share per
  server once, a label key share per round), then the same through the ML
  adapter with ciphertexts and partial decryptions sent as JSON
- `mife_lwe_threshold_demo.py`: threshold `tMIFE/LWE` (experimental threshold layer)
- `ac_identity_directory_minimal.py`: the identity directory `pyfe4ai.ac`
  (experimental): a key centre runs one `sife/fullysec_ring_lwe` instance per
  identity and publishes a directory; an encryptor checks it against its
  digest and encrypts for `alice`; alice's key decrypts, bob's is refused;
  adding an identity changes the digest but not earlier ciphertexts and keys
- `sife_ib_lwe_minimal.py`: `sife/ib_lwe`, identity-based inner-product FE from LWE
  (ACGU20 Sec. 4; experimental, toy parameters only): encryption with the public
  parameters alone, a key of another identity refused, anonymous ciphertexts
- `sife_ib_unbounded_lwe_minimal.py`: `sife/ib_unbounded_lwe`, identity-based
  unbounded inner-product FE from LWE (CT26 Sec. 5, a preprint; experimental, toy
  parameters only, no security proof): vectors of two lengths for one identity, a
  key of another identity or another length refused
- `sife_kp_ab_lwe_minimal.py`: `sife/kp_ab_lwe`, key-policy attribute-based
  inner-product FE from LWE (PD21 Sec. 4, LATINCRYPT 2021; experimental, toy
  parameters
  only): a universe of three labels, a ciphertext for two of them, a key whose
  policy they satisfy and one whose policy they do not

## ML / Privacy-Preserving AI

- `ml_encrypted_inference.py`: encrypted linear inference `<x, w>` with
  `SIFE/DDH` through the ML adapter
- `ml_fl_aggregation.py`: federated gradient aggregation with `MCFE/DDH`
  through the ML adapter (one wrapper plays every party: for experiments only)

On real data, with `security_profile="standard"` (they need scikit-learn,
`pip install scikit-learn`, for its bundled data sets and the plaintext
models, and the native extension to run in seconds; each compares the
encrypted result with the same model in the clear):

- `ml_fl_training_breast_cancer.py`: three hospitals train a logistic
  regression on the Wisconsin breast-cancer data with `mcfe/ring_lwe`: 200
  rounds of encrypted gradients, the server decrypting their sum only; against
  the same rounds in the clear and scikit-learn on the pooled data (one wrapper
  plays every party: for experiments only)
- `ml_inference_breast_cancer.py`: diagnosis of 114 patients with a
  scikit-learn logistic regression, two ways: `sife/ring_lwe` gives the model
  owner each patient's risk score (one ciphertext for the whole batch),
  `bcfe/gc_ristretto255` (experimental) gives it the 0 / 1 decision only (one
  ciphertext per patient)
- `ml_inference_digits.py`: scikit-learn's 8 x 8 handwritten digits, two
  ways: `sife/ring_lwe` with ten functional keys gives the server ten class
  scores per image (360 images in one ciphertext), `bcfe/gc_ristretto255`
  (experimental) with a 64-16-10 network the digit only (about a second and
  5 MB per image natively, so 20 images by default; `--mlp-images 360` for all)

## Bounded-Key FE (experimental)

`bcfe/gc_ristretto255`: a key for the secret parameter `w` of a public circuit
`C(w, x)` (`pyfe4ai.circuits`) decrypts `C(w, x)` from a ciphertext of `x`; at
most `max_keys` keys in all, and a key opens only ciphertexts made after it
was issued. The key holder learns its own `w`. Read *Bounded-key FE* in
`docs/security.rst` before use. They run on the Python backend too (about a
second; the network of `bcfe_ml_inference.py` about 12 seconds).

- `bcfe_credit_scoring.py`: a logistic-regression credit decision; the
  authority issues the key (issuance policy, authenticated requester id), an
  applicant encrypts its features, the scoring service decrypts the decision
  only; a key issued later does not open the earlier ciphertexts
- `bcfe_holder_generated_keys.py`: keys made by their holder (`key_mode="h2"`):
  `key_holder` / `request`, the authority's `authorize`, and `finish` with
  SS10's CheckAuth, which refuses a forged grant; then a linear score
- `bcfe_ml_inference.py`: encrypted inference of a small classifier (4
  features, 8 hidden ReLU units, 3 classes) through `pyfe4ai.ml.CircuitModel`:
  the model owner gets the key of its float weights, the data owner encrypts
  its float features with the authority's key pinned, the model owner
  decrypts the predicted class only (compared with the float model); a key
  issued later does not open the earlier ciphertext

## Pairing-Based Examples (need a pairing backend)

These run on BLS12-381, the default pairing group, which the Rust extension
provides (it is in the wheels for Linux and macOS; from source, `pip install`
builds it when `cargo` is on the `PATH`, or `python tools/build_rust.py` does;
`pyfe4ai.backend_info()` shows whether it is available). Other curves, such as MNT224 or BN254 (`"pairing_group_param"`
in the key generator config), need `charm-crypto-framework`:
`pip install -e ".[pairing]"` (needs GMP, OpenSSL and PBC first) or the
`docker/Dockerfile.pairing` image; see *Quick Start* and *Pairing-Based
Schemes* in the top-level README.

- `mife_fh_multi_ipe_minimal.py`: `MIFE/FHMultiIPE` example
- `mcfe_fh_multi_ipe_minimal.py`: `MCFE/FHMultiIPE` example
- `mcfe_fh_multi_ipe_decentralized_demo.py`: decentralized `dMCFE/FHMultiIPE` example
- `mcfe_fh_multi_ipe_threshold_demo.py`: threshold `tMCFE/FHMultiIPE` example (experimental threshold layer)
- `quadratic_sgp_minimal.py`: minimal `Quadratic/SGP` example for `x^T F y`
- `quadratic_quad_minimal.py`: minimal `Quadratic/Quad` example for public-key style `x^T F y`
- `sife_cp_ab_pairing_minimal.py`: ciphertext-policy attribute-based IPFE
  `sife/cp_ab_pairing` (ACGU20): a ciphertext under a policy, `<x, y>` for a key whose
  attributes satisfy it, a refusal for one whose attributes do not; also an
  identity-equality policy (`id:alice`)
- `sife_cp_ab_pairing_keyissue_demo.py`: threshold key issuance for
  `sife/cp_ab_pairing` (experimental): a dealer shares the master key among
  three key servers, two of them issue a key after their approval rule (which
  decides on the attributes and the weights), the requester checks and
  combines the partial keys; a refused request and an altered partial key
- `sife_cp_ab_pairing_adaptive_minimal.py`: the adaptively secure ciphertext-policy scheme
  `sife/cp_ab_pairing_adaptive` (ACGU20 Sec. 3.2 with App. C.4;
  *experimental*): `<x, y>` for a key whose attributes satisfy the policy, a refusal
  otherwise, and the sizes, which grow with `eta`
- `mife_cp_ab_pairing_minimal.py`: multi-input IPFE with a policy per slot
  `mife/cp_ab_pairing` (ACGU20 Sec. 6 over Sec. 3.1; *experimental*): a weighted sum
  over three slots, a refused key, and the mixing of two rounds that its lack of
  labels allows (why it is not for federated aggregation)
- `sife_ib_pairing_minimal.py`: identity-based IPFE `sife/ib_pairing` (ET25 Sec. 3
  over ACGU20 Sec. 3.2 with App. C.1, standard model; *experimental*): encrypt for an
  identity string with the public parameters alone, `<x, y>` for a key of that identity,
  a refusal for another identity's key, and the sizes
- `sife_ib_pairing_rom_minimal.py`: identity-based IPFE `sife/ib_pairing_rom` (ET25
  Sec. 5 on BLS12-381, tight in the random-oracle model; *experimental*): encrypt for an
  identity string with the public parameters alone, `<x, y>` for a key of that identity,
  a refusal for another identity's key, and the sizes
- `ml_inference_identity.py`: identity-gated linear inference through the ML adapter
  (`encrypt_features(..., identity=)`, `compute_linear(..., identity=)`) with
  `sife/ib_pairing` (*experimental*): the score for a key of the features' identity, a
  refusal for another identity's key
- `ml_inference_policy.py`: policy-gated linear inference through the ML adapter
  (`encrypt_features(..., policy=)`, `compute_linear(..., attributes=)`) with
  `sife/cp_ab_pairing_adaptive` (*experimental*)
- `sife_kp_ab_pairing_minimal.py`: key-policy attribute-based IPFE `sife/kp_ab_pairing`
  (NPP22 Sec. 4): attributes in the ciphertext, the policy in the key
- `mcfe_kp_ab_pairing_minimal.py`: multi-client FE with access control
  `mcfe/kp_ab_pairing` (NPP22 Sec. 5.2; *known-insecure*, it shows the scheme's use and
  prints its `FESecurityWarning`): three clients encrypt under one tag with the
  round's attributes, and a key whose policy the attributes satisfy gives the
  weighted sum
- `ml_fl_aggregation_policy.py`: policy-gated gradient aggregation with
  `mcfe/kp_ab_pairing` (*known-insecure*) through the ML adapter (`encrypt_gradient(..., attributes=)`,
  `aggregate_gradients(..., policy=)`); for small vectors and statistics (see
  `docs/api/ml.rst`), not for large models

Run any example from the repository root after `pip install -e .` (see the
top-level README), for example:

```bash
conda run -n pyfe4ai python examples/mife_lwe_minimal.py
```

The benchmarks run through `python benchmarks/run.py <command>`; see
`benchmarks/README.md` for the commands.
