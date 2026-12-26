<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/spire-studio/pyfe4ai/main/assets/branding/lockup-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/spire-studio/pyfe4ai/main/assets/branding/lockup.svg">
    <img src="https://raw.githubusercontent.com/spire-studio/pyfe4ai/main/assets/branding/lockup.png" alt="PyFE4AI" width="340">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/spire-studio/pyfe4ai/releases"><img src="https://img.shields.io/github/v/release/spire-studio/pyfe4ai?color=green" alt="Latest release"></a>
  <a href="https://github.com/spire-studio/pyfe4ai/actions/workflows/tests.yml"><img src="https://github.com/spire-studio/pyfe4ai/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://github.com/spire-studio/pyfe4ai/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://github.com/spire-studio/pyfe4ai/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-orange" alt="License: Apache 2.0"></a>
  <a href="https://spire-studio.github.io/pyfe4ai/docs/"><img src="https://img.shields.io/badge/docs-Sphinx-blueviolet?logo=readthedocs&logoColor=white" alt="Documentation"></a>
</p>

<p align="center">
  <a href="https://spire-studio.github.io/pyfe4ai/"><strong>Project page</strong></a> ·
  <a href="https://spire-studio.github.io/pyfe4ai/docs/"><strong>Documentation</strong></a> ·
  <a href="https://github.com/spire-studio/pyfe4ai/blob/main/CHANGELOG.md"><strong>Changelog</strong></a> ·
  <a href="https://github.com/spire-studio/pyfe4ai/issues"><strong>Issues</strong></a>
</p>

# PyFE4AI

<a id="key-features"></a>
PyFE4AI is a Python library of functional encryption (FE) schemes, written for
research on FE and privacy-preserving machine learning. In functional
encryption, a functional key reveals one chosen function of encrypted data and
nothing else about it: for example, the weighted sum of several clients' model
updates, but no single update.

PyFE4AI implements 62 FE schemes: 58 inner-product and quadratic schemes built
on published constructions (single-input, multi-input, multi-client,
decentralized, threshold and function-hiding, under DDH, DCR, LWE, Ring-LWE and
pairings), and four bounded-key schemes for circuits (*experimental*). One
entry point, `pyfe4ai.create()`, builds them all. An adapter covers federated
gradient aggregation and encrypted linear inference, and an optional Rust core
speeds up the lattice schemes.

> [!WARNING]
> **Research prototype, not externally audited. Not recommended for production
> use.**
>
> - The default `toy` parameters are **not secure**. Pass
>   `security_profile="standard"` (see [Security Profiles](#security-profiles)).
> - Every scheme has a review status. Most were checked within the project
>   against their papers; the others are experimental or not yet reviewed, and
>   two are known to be insecure (see [Scheme Status](#scheme-status)).
> - Nothing is guaranteed to be constant-time
>   ([Side channels](https://spire-studio.github.io/pyfe4ai/docs/security.html#side-channels) lists what was checked).
>
> Read the [Known Issues](#known-issues--security-notice) before relying on any
> privacy property. The
> [audit package](https://spire-studio.github.io/pyfe4ai/docs/audit.html) is the entry point for an external audit.

**Contents:** [Quick Start](#quick-start) · [Usage](#usage) ·
[Stability and Upgrading](#stability-and-upgrading) ·
[Implemented Schemes](#implemented-schemes) · [Scheme Status](#scheme-status) ·
[Security Profiles](#security-profiles) · [Performance](#performance) ·
[Known Issues](#known-issues--security-notice) ·
[Pairing-Based Schemes](#pairing-based-schemes) · [Development](#development) ·
[Documentation](#documentation) · [Citing](#citing)

## Quick Start

PyFE4AI needs Python 3.10 or later:

```bash
pip install pyfe4ai
```

The wheels for Linux (x86-64 and ARM64, glibc 2.28 or later) and macOS (Apple
silicon and Intel) contain the optional Rust extension. It runs the Ring-LWE,
dense-LWE and threshold hot paths with the same outputs as the Python code, and
provides ristretto255 and BLS12-381, the default group of the pairing-based
schemes. On other platforms `pip` installs the source distribution, which
builds the extension only with a Rust toolchain (`cargo`, 1.87 or later) on the
`PATH`. Without the extension the library runs its Python implementation, about
5 to 40 times slower on the lattice schemes, and says so once with an
`FEWarning`. Windows is not tested.

To work on the library, install it from a clone:

```bash
git clone https://github.com/spire-studio/pyfe4ai.git
cd pyfe4ai
conda env create -f environment.yml   # Python and gmpy2 from conda-forge
conda activate pyfe4ai
pip install -e ".[test]"              # editable, with pytest
python -m pytest -m core -q           # the tests that need no pairing backend
```

`pyfe4ai.backend_info()` reports which implementation runs.
[Installation](https://spire-studio.github.io/pyfe4ai/docs/install.html) covers the build options and
[Environment variables](https://spire-studio.github.io/pyfe4ai/docs/environment.html) the runtime settings; pairing
curves other than BLS12-381 need charm-crypto (see
[Pairing-Based Schemes](#pairing-based-schemes)).

## Usage

Every scheme is built from its id with `pyfe4ai.create()`, which returns the
scheme's key generator (built from the config, not yet set up) and its crypto
class, whose objects encrypt (with `pp` and `sk`) and decrypt (with `pp` and
a functional key):

```python
import pyfe4ai

x = [2, 1, 3]
y = [4, 5, 6]

# Key generation. sec_param is the bit length of the DDH modulus, not a
# security level: 128 keeps the demo fast but is NOT secure. For a 3072-bit
# group, replace "sec_param": 128 with "security_profile": "standard" (see
# Security Profiles; an explicit sec_param below 3072 is then refused).
kg, SIFEDDH = pyfe4ai.create("sife/ddh", {"sec_param": 128, "eta": len(x)})
kg.setup()
pp = kg.get_public_parameters()
sk = kg.get_private_keys()
dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": y})

# Encrypt (needs pp + sk)
encryptor = SIFEDDH({"precision": 3, "keys": {"pp": pp, "sk": sk}})
ct = encryptor.encrypt(x)

# Decrypt (needs pp + dk)
decryptor = SIFEDDH({"precision": 3, "keys": {"pp": pp}})
result = decryptor.decrypt(ct, dk, y)
print("<x, y> =", result)   # → 31
```

For federated learning, the ML adapter encrypts each client's gradient and
decrypts only the aggregate:

```python
from pyfe4ai.ml import FESchemeWrapper, aggregate_gradients, encrypt_gradient

grads = {"alice": [0.12, -0.50], "bob": [0.30, 0.25], "carol": [-0.10, 0.40]}

# Toy parameters again; add "security_profile": "standard" for real ones.
config = {"eta": 1, "n": 3, "lst_nid": list(grads), "bound_x": 1000, "bound_y": 1}
fe = FESchemeWrapper("mcfe", "ring_lwe", config, precision=3)

cts = {nid: encrypt_gradient(g, fe, nid=nid, label="round-1")
       for nid, g in grads.items()}
total = aggregate_gradients(cts, fe, {nid: 1 for nid in grads}, label="round-1")
print(total)   # → [0.32 0.15]
```

The adapter plays every party in one process, so it is for experiments, not
for deployments.

`pyfe4ai.list_schemes()` lists the scheme ids, and
`pyfe4ai.get_scheme("mcfe/ring_lwe")` gives a scheme's classes, capabilities
and review status. `capabilities="threshold"` or `"access_control"` filters the
list. The classes can also be imported by name, for example
`from pyfe4ai.schemes.sife import SIFEDDH, SIFEDDHKeyGenerator`.

Next steps: [Quick start](https://spire-studio.github.io/pyfe4ai/docs/quickstart.html) continues with several clients
and real parameters, [Choosing a scheme](https://spire-studio.github.io/pyfe4ai/docs/choosing.html) explains the
families, and [`examples/`](https://github.com/spire-studio/pyfe4ai/blob/main/examples/README.md) has a runnable script per
family.

## Stability and Upgrading

**Stability.** Schemes with status *reviewed* form the **stable** tier: within
1.x their public API, configuration options and serialized records stay
backward compatible, every 1.x release reads the records that 1.0 wrote, and a
removal in 2.0 is announced first with an `FEDeprecationWarning`. The one
exception is a security fix, which may refuse insecure schemes, options or
records in any release. All other schemes, the options and capabilities marked
experimental (such as `distributed_keygen` and `ml_servers`), the identity
directory `pyfe4ai.ac` and pickles are not covered; see the
[compatibility policy](https://spire-studio.github.io/pyfe4ai/docs/compatibility.html).

**Upgrading from 0.4 or 0.5.** Check these points first:

- `mcfe/lwe_decentralized` is now *experimental* and refuses to derive key
  shares from earlier keys: run the setup again.
- `mcfe/ddh_decentralized`, `mcfe/lwe_decentralized` and
  `mcfe/paillier_decentralized` accept weights only under the client ids given
  at setup. This is a security fix: if your client ids are integers, or strings
  such as `"1"` or `"true"`, a client's key may have been exposed, so run the
  setup again.
- With `eta >= 3`, keys of earlier versions may refuse to pack several vectors
  into one ciphertext of `sife/ring_lwe` or `mife/ring_lwe`: set up new keys.
- An option that no scheme declares, such as a misspelt `security_profile`,
  raises `FEConfigError`. Version 0.4 ignored it, so a misspelt
  `security_profile` ran with the `toy` parameters.

Versions before 1.0 promised no compatibility, so new keys and key shares are
the safe choice for the other schemes too. The
[upgrade guide](https://spire-studio.github.io/pyfe4ai/docs/upgrading.html) has the details, and the steps from 0.3.0
and earlier.

## Implemented Schemes

The first table has the 46 schemes of earlier versions. The second, folded, has
the 16 schemes new in 1.0, all *experimental*. *Pairing* marks the schemes that
need a pairing group.

| Family | Instantiations | Paper(s) |
|--------|---------------|----------|
| **SIFE** (single-input) | DDH, DDH-Dynamic, LWE | [ABDP15](https://eprint.iacr.org/2015/017.pdf) (PKC '15) |
| | DDH over ristretto255 *(unreviewed)* | ABDP15 in the ristretto255 group ([RFC 9496](https://www.rfc-editor.org/rfc/rfc9496)) |
| | Damgård-DDH, FullySec-LWE, Paillier | [ALS16](https://eprint.iacr.org/2015/608.pdf) (CRYPTO '16) |
| | Ring-LWE | [BMMS21](https://eprint.iacr.org/2021/046.pdf) (PKC '22), Sec. 4 |
| | FullySec-Ring-LWE (adaptive) | BMMS21, Sec. 5 |
| | FH-IPE *(pairing)* | [KLMMRW](https://eprint.iacr.org/2016/440.pdf) (SCN '18) |
| | Partial-FH-IPE *(pairing)* | [Gay20](https://eprint.iacr.org/2020/093.pdf) (PKC '20) |
| | CP-AB-IPFE, attribute-based *(pairing)* | [ACGU20](https://eprint.iacr.org/2020/577.pdf) (ASIACRYPT '20), Sec. 3.1 |
| | KP-AB-IPFE, attribute-based *(pairing)* | [NPP22](https://eprint.iacr.org/2022/215.pdf) (ASIACRYPT '22), Sec. 4, selective version (no proof of its own) |
| **MIFE** (multi-input) | DDH, Damgård-DDH, LWE, FullySec-LWE, Paillier | [ACFGU18](https://eprint.iacr.org/2017/972.pdf) (CRYPTO '18), Fig. 4 + ALS16 / ABDP15 |
| | DDH over ristretto255 *(unreviewed)* | ACFGU18 Fig. 4 + ABDP15 in ristretto255 |
| | Ring-LWE | ACFGU18 Fig. 4 as in [BMMS21](https://eprint.iacr.org/2021/046.pdf), Sec. 6 |
| | FH-IPE *(pairing)* | ACFGU18, Fig. 18 |
| | FH-Multi-IPE *(pairing)* | [DOT18](https://eprint.iacr.org/2018/061.pdf) (PKC '18), Sec. 3.1 |
| **MCFE** (multi-client) | DDH | [CDGPP18](https://eprint.iacr.org/2017/989.pdf) (ASIACRYPT '18) |
| | DDH over ristretto255 *(unreviewed)* | CDGPP18 in ristretto255, labels hashed with [RFC 9380](https://www.rfc-editor.org/rfc/rfc9380) |
| | Damgård-DDH (MDDH), Paillier (DCR), LWE, FullySec-LWE | [ABMPSW20](https://inria.hal.science/hal-02948657) (SCN '20), Figs. 2–4 of the HAL version (ePrint 2020/788 numbers them differently) |
| | Ring-LWE | BMMS21, Sec. 6 (identity-based MCFE) |
| | FH-Multi-IPE *(pairing)* | [AGT21b](https://doi.org/10.1007/978-3-030-90453-1_8) (TCC '21), Sec. 4.2 |
| | KP-AB, attribute-based *(pairing, known-insecure)* | NPP22, Sec. 5.2 (see [Known Issues](#known-issues--security-notice)) |
| | KP-AB with an attribute set per client *(pairing, known-insecure)* | NPP22, Sec. 5.4 (see [Known Issues](#known-issues--security-notice)) |
| **Decentralized** | dMCFE-DDH *(experimental carry mask)*, dMCFE-LWE *(experimental carry mask)*, dMCFE-Paillier | ABMPSW20 (HAL version), App. D, Fig. 14 (DMCFE from MCFE) |
| | dMCFE-Ring-LWE | BMMS21, Sec. 6 ([ABKW19](https://eprint.iacr.org/2019/020.pdf) + GDSum) |
| | dMCFE-FH-Multi-IPE *(pairing)* | [NPS24](https://doi.org/10.62056/andkp2fgx) (IACR CiC '24), Fig. 1 |
| **Threshold** | tMIFE (DDH, LWE), tMCFE (DDH, LWE, Ring-LWE, FH-Multi-IPE) | [Xu+24](https://doi.org/10.1109/TDSC.2024.3350206) (IEEE TDSC '24) ¹ |
| **Quadratic** | SGP | [DSGPP18](https://eprint.iacr.org/2018/206.pdf) (ePrint), Fig. 2 |
| | Multi-input quadratic FE (cross-user terms) | [AGT22](https://eprint.iacr.org/2022/1168.pdf) (TCC '22), Sec. 5 |
| | Quad (public-key) | [Gay20](https://eprint.iacr.org/2020/093.pdf) (PKC '20), Fig. 4 |

> ¹ The threshold variants add a secret-sharing layer on top of the MIFE or
> MCFE scheme; there is no separate paper for each combination. The layers of
> tMIFE-LWE, tMCFE-LWE, tMCFE-Ring-LWE and tMCFE-FH-Multi-IPE are our own
> (*experimental*); tMIFE-DDH and tMCFE-DDH interpolate the published key in the
> exponent. All assume honest-but-curious decryption servers (see
> [Threshold decryption and the ML adapter](https://spire-studio.github.io/pyfe4ai/docs/threshold_ml.html)).

<details>
<summary><strong>16 more experimental schemes, new in 1.0</strong> (attribute-based, identity-based, circuits)</summary>

| Family | Instantiations | Paper(s) |
|--------|---------------|----------|
| **SIFE** | CP-AB-IPFE, adaptive, attribute-based *(pairing, experimental)* | ACGU20, Sec. 3.2 + App. C.4 ² |
| | KP-AB-IPFE, adaptive, attribute-based *(pairing, experimental)* | NPP22, Sec. 4 Fig. 1 with the boxed components (Thm. 7) ² |
| | MA-AB-IPFE, multi-authority attribute-based *(pairing, experimental)* | [DP23](https://eprint.iacr.org/2023/565) (PKC '23), Sec. 5, with the repair of [Wan26](https://eprint.iacr.org/2026/2642) (preprint), App. A.3 ³ |
| | IB-IPFE, identity-based *(lattice, toy only, experimental)* | ACGU20, Sec. 4 (GPV IBE + ALS, random-oracle model) ⁴ |
| | IB-IPFE, identity-based, standard model *(pairing, experimental)* | [ET25](https://eprint.iacr.org/2025/398) (PKC '25), Sec. 3, over ACGU20, Sec. 3.2 + App. C.1 ⁵ |
| | IB-IPFE, identity-based, tight in the random-oracle model *(pairing, experimental)* | ET25, Sec. 5, in a type-3 group ⁵ |
| | IB-UIPFE, identity-based unbounded *(lattice, toy only, experimental)* | [CT26](https://eprint.iacr.org/2026/062) (preprint), Sec. 5 (standard model; no security proof) ⁴ |
| | KP-AB-IPFE, attribute-based, circuit policies *(lattice, toy only, experimental)* | [PD21](https://eprint.iacr.org/2021/178) (LATINCRYPT '21), Sec. 4 (BGG+14 + ALS; one policy that accepts the challenge labels) ⁴ |
| **MIFE** | CP-AB-IPFE with a policy per slot, attribute-based *(pairing, experimental)* | ACGU20, Sec. 6 (Fig. 13 over Sec. 3.1) ² |
| | AB-UIPFE without labels, weak multi-input notion *(pairing, experimental)* | [DMPT25](https://eprint.iacr.org/2025/423) (ePrint '25), App. A.1 (not for FL: no labels) ⁶ |
| **MCFE** | AB-UIPFE, attribute-based, vectors of any length, an attribute set per client *(pairing, experimental)* | DMPT25, Sec. 6.1, with the slotted IPFE of [LL20](https://eprint.iacr.org/2020/318) (EUROCRYPT '20) ⁶ |
| **Decentralized** | Dynamic decentralized UIPFE, user sets per key and ciphertext *(pairing, experimental)* | DMPT25, Sec. 7.1, with the AoNE of [CDSGPP20](https://eprint.iacr.org/2020/197) (CRYPTO '20), Sec. 5.2 ⁶ |
| **BCFE** (bounded keys, circuits) | Garbled circuits over ristretto255, one slot per issued function *(experimental)* | [SS10](https://doi.org/10.1145/1866307.1866359) (CCS '10), Sec. 3.3 + half-gates [ZRE15](https://eprint.iacr.org/2014/756.pdf) (EUROCRYPT '15) ⁷ |
| | The same with labels also under ML-KEM-768 (hybrid with ristretto255; not proved post-quantum) *(experimental)* | as above + ML-KEM ([FIPS 203](https://doi.org/10.6028/NIST.FIPS.203)) ⁷ |
| | GVW12 bounded collusion over SS10 instances; stateless; non-adaptive *(experimental)* | [GVW12](https://eprint.iacr.org/2012/521.pdf) (CRYPTO '12), Sec. 5 over SS10 Sec. 3.3 + ZRE15 ⁸ |
| | GVW12 bounded collusion over GVW12 Sec. 4.3 instances; stateless; adaptive *(experimental)* | GVW12, Sec. 5 over Sec. 4.1–4.3 + ZRE15 ⁸ |

> ² For `sife/cp_ab_pairing_adaptive`, a defect of the published construction is
> known, and the details will be published once the authors have been notified.
> The library's version does not have this defect; this was checked within the
> project, not externally.
> `mife/cp_ab_pairing` has no labels: not for federated aggregation. See
> [Adaptive attribute-based schemes](https://spire-studio.github.io/pyfe4ai/docs/security.html#ab-adaptive-security).
>
> ³ DP23 as published is broken: Wan26 (a preprint) found the attack, and the
> authors of DP23 confirm it in an erratum. `sife/ma_ab_pairing` implements the
> repair of Wan26, with static security only. See
> [Multi-authority attribute-based IPFE](https://spire-studio.github.io/pyfe4ai/docs/security.html#ma-ab-security).
>
> ⁴ Toy parameters only: `security_profile="standard"` refuses these three
> lattice schemes. For CT26 and PD21, the published security argument does not
> cover the construction as printed. With `sife/kp_ab_lwe`, issue keys for only
> one policy that accepts a ciphertext's labels; keys of two or more are not
> safe. See
> [Issues in published constructions](https://spire-studio.github.io/pyfe4ai/docs/security.html#published-issues).
>
> ⁵ The key generator holds every identity's keys. For `sife/ib_pairing` a
> condition of the composition was checked here, not in the papers;
> `sife/ib_pairing_rom` needs an asymmetric DBDH assumption of our own reading.
> See [Identity-based IPFE over pairings](https://spire-studio.github.io/pyfe4ai/docs/security.html#ib-pairing).
>
> ⁶ The published security arguments of these three schemes do not cover the
> constructions as printed; the details will be published once the authors have
> been notified.
>
> ⁷ Keys for circuits `C(w, x)`, at most `max_keys` issued in all. The changes
> to SS10 and the security arguments are our own. See
> [Bounded-key FE](https://spire-studio.github.io/pyfe4ai/docs/security.html#bcfe-security).
>
> ⁸ Any number of keys, but secure only against coalitions of at most `q` of
> them, and only for circuits of data degree at most 16. Large and slow:
> reference prototypes. See
> [Bounded-collusion FE](https://spire-studio.github.io/pyfe4ai/docs/security.html#bounded-collusion-fe-gvw12).

</details>

Two more *experimental* features build on these schemes. With **threshold key
issuance** (`distributed_keygen`, for `sife/cp_ab_pairing` and
`sife/kp_ab_pairing_adaptive`), several key servers issue a functional key
together, and none holds the master key. The **identity directory**
`pyfe4ai.ac` gives identity-based access control on lattices, with one
`sife/fullysec_ring_lwe` instance per identity.

## Scheme Status

Every scheme has a review status, declared in the registry
[`pyfe4ai/core/registry.py`](https://github.com/spire-studio/pyfe4ai/blob/main/pyfe4ai/core/registry.py) and available at runtime
as `pyfe4ai.get_scheme_status("family/variant")`:

- **reviewed**: checked against the cited construction; no defect known.
  *faithful* = the published construction as written; *adapted* = the
  published construction with the documented deviation in the last column.
- **experimental**: implemented and tested here, but its security is not fully
  backed by a published argument (the construction, a step of the argument or
  the parameters are our own, the published argument does not cover the
  construction as printed, or the paper is a preprint), or its code is new.
  The last column says which applies.
- **unreviewed**: not yet checked against its paper; no defect is known,
  but none was looked for systematically either.
- **known-insecure**: a concrete privacy defect is known; the scheme computes
  correct results but does not give the privacy it claims. Use it only for
  functionality or performance experiments. Its key generator and crypto
  objects emit a `pyfe4ai.FESecurityWarning`, and `security_profile="standard"`
  refuses it.

Currently 35 reviewed, 22 experimental, 3 unreviewed and 2 known-insecure out
of 62 registered schemes. Experimental:

- the threshold layers of `mife/lwe_threshold`, `mcfe/lwe_threshold`,
  `mcfe/ring_lwe_threshold` and `mcfe/fh_multi_ipe_pairing_threshold`, and the
  carry masks of `mcfe/ddh_decentralized` and `mcfe/lwe_decentralized`;
- attribute-based: `sife/cp_ab_pairing_adaptive`, `sife/kp_ab_pairing_adaptive`,
  `mife/cp_ab_pairing`, `sife/ma_ab_pairing`, `mcfe/ab_uipfe_pairing`,
  `mife/ab_uipfe_pairing` and `sife/kp_ab_lwe`;
- identity-based: `sife/ib_pairing`, `sife/ib_pairing_rom`, `sife/ib_lwe` and
  `sife/ib_unbounded_lwe`;
- dynamic decentralized: `mcfe/uipfe_pairing_decentralized`;
- circuits: `bcfe/gc_ristretto255`, `bcfe/gc_mlkem`, `bcfe/gvw12_ristretto255`
  and `bcfe/gvw12_ristretto255_adaptive`.

Unreviewed: the DDH schemes over ristretto255 (`*/ddh_ristretto255`, selected
with `group="ristretto255"`), new code. Known-insecure: `mcfe/kp_ab_pairing`
(NPP22 Sec. 5.2) and `mcfe/kp_ab_pairing_per_client`, the version in which each
client has an attribute set of its own (Sec. 5.4); see Known Issues.

<details>
<summary><strong>Status, construction and deviations of every scheme</strong> (62 rows, rendered by <code>pyfe4ai.core.status.markdown_table()</code>; a test keeps it in sync)</summary>

The *Tier* column is the scheme's tier in the 1.x compatibility policy, derived from its status (`pyfe4ai.core.stability`): *reviewed* schemes are **stable**, *experimental* and *unreviewed* ones **experimental**, and a stable scheme's experimental options or capabilities are named next to its tier (see the [compatibility policy](https://spire-studio.github.io/pyfe4ai/docs/compatibility.html)).

| Scheme | Status | Fidelity | Tier | Construction | Notes |
|---|---|---|---|---|---|
| `sife/ddh` | reviewed | faithful | stable | ABDP15 Construction 1 (DDH) | signed x, y; decryption bound dlog_bound (default 10^(precision + 2)) |
| `sife/ddh_ristretto255` | unreviewed | unknown | experimental | ABDP15 Construction 1 (DDH) in ristretto255 | ristretto255 (RFC 9496, about 126-bit security: Pollard rho in a group of order 2^252) instead of a 3072-bit Z_p^* subgroup; group arithmetic in Rust (curve25519-dalek) with the native extension, else in pure Python and not constant-time; new code, not yet reviewed |
| `sife/lwe` | reviewed | adapted | stable | ABDP15 full version (ePrint 2015/017), LWE | the LWE instantiation as revised in the full version (no r-ary decomposition); its selective IND-CPA proof is the full version's Thm. 4.4 with Thms. 6.6 and 6.7 (Bourse 2017 Thm. 4.3.5 with 8.2.2, 8.2.3, 8.3.2), not PKC Thm. 2, which does not cover noisy LWE keys; it reduces to LWE with errors sigma / (1 + 2X sqrt(eta)), the width standard reads the 128-bit table at; signed X/Y-bounded inputs with centred decoding; GoFE parameter recipe; pk noise E <- D_{Z,sigma_q} exactly (FACCT) under standard, the library-wide sampler under toy; A expanded from a public seed (SHAKE-128) |
| `sife/paillier` | reviewed | faithful | stable | ALS16 (DCR) | D_{Z,sigma} realised as a high-precision rounded Gaussian |
| `sife/damgard` | reviewed | faithful | stable | ALS16 DDH (ACFGU18 Fig. 7, k = 1) | h = g^a with a discarded |
| `sife/ring_lwe` | reviewed | adapted | stable | BMMS21 Sec. 4 (selective) + Remark 1 batching | signed messages and weights (p = 2lXY + 2, centred decoding); widths from the Sec. 4.2 constraints (the paper's Table 1 misses its smoothing conditions); one ciphertext packs up to ring_n vectors, covered by sigma1 times sqrt(min(eta - 1, ring_n)) for eta >= 3 (unchanged for eta <= 2; this project's derivation of the packed case, Remark 1 gives none); single NTT prime q; ring_n defaults to the toy value 32 |
| `sife/fullysec_ring_lwe` | reviewed | adapted | stable; experimental: ndarray_layout=`packed` | BMMS21 Sec. 5 (adaptive) | m >= 5 key polynomials instead of m = 3, which admits no modulus under the paper's App. C.1 constraints (sigma' >= q^(2/m) from Ring-LHL); signed inputs (p = 2lXY + 2, leveraging over (2X+1)^(2l)); one vector per ciphertext. Experimental: ndarray_layout = "packed" (up to ring_n vectors per ciphertext, leveraging over the span of the differences) rests on this project's own argument, independently checked, not externally reviewed |
| `sife/fullysec_lwe` | reviewed | adapted | stable | ALS16 LWE (ACFGU18 Fig. 8) | signed inputs (K = 2 eta X Y + 1, centred decoding); GoFE parameter recipe with m = 4 n log2 q (ALS16 Theorem 2); D_{Z,sigma} realised as a rounded Gaussian |
| `sife/ib_lwe` | experimental | adapted | experimental | ACGU20 Sec. 4 (Fig. 11): GPV IBE + ALS (WFL19) | identity-based IPFE from LWE, AD-IND in the random-oracle model (ACGU20 Thm. 4.10, loss Q^2), toy parameters only; MP12 computational trapdoor, Klein gadget sampling and convolution perturbation (pyfe4ai.primitives.lattice.trapdoor) with a constant-time arbitrary-centre sampler; Z_id derived from a PRF key of the master key, so every key of an identity uses the same Z_id; widths and min-entropy by the project's own estimate (ib_lwe_params); identity in the ciphertext unless anonymous=True |
| `sife/ib_unbounded_lwe` | experimental | adapted | experimental | CT26 Sec. 5 (Pi_3, strict): identity-based unbounded IPFE, preprint | identity-based IPFE from LWE for vectors of any length up to max_length, standard model, no security proof (the published security argument does not cover the construction as printed; the authors were notified on 2026-12-21); explicit constants for the O(.) and lambda^omega(1) of the paper, MP12 computational trapdoors padded to the leftover-hash bound, the Lemma A.4 width for the inner ALS layer (ib_unbounded_lwe_params); identities hashed to 256 bits; the coins of the keys derived from a PRF key of the master key; toy parameters only; ciphertexts name their identity |
| `sife/kp_ab_lwe` | experimental | adapted | experimental | PD21 Sec. 4 (BGG+14 + ALS): key-policy attribute-based IPFE, LATINCRYPT 2021 | key-policy attribute-based IPFE from LWE; the published security argument (PD21 Thm. 6) does not cover the construction as printed (the authors were notified on 2026-12-21); by the project's own argument co-selective for one policy that accepts the challenge labels and any number of its keys, keys of two or more such policies outside it; MP12 computational trapdoor with uniform padding columns for the leftover-hash steps; monotone formulas of pyfe4ai.policy compiled to and/or circuits of depth <= max_depth over a fixed universe; R_f derived from a PRF key and B_f; noise widths in kp_ab_lwe_params; toy parameters only; ciphertexts carry their labels |
| `sife/ddh_dynamic` | reviewed | adapted | stable | ABDP15 Construction 1, variable length | vectors of length <= eta handled as zero padding (prefix keys, truncated ciphertexts) |
| `sife/fh_ipe_pairing` | reviewed | adapted | stable | KLMMRW18 Sec. 3 | vectors padded to (x, 1, 0) / (y, 0, 1), so eta = 1 and zero vectors are safe; keys in G1, ciphertexts in G2; generic bilinear group model; the encryption key is master-secret equivalent |
| `sife/part_fh_ipe_pairing` | reviewed | adapted | stable | Gay20 Fig. 8 (CPA, k = 1) | M is a random full-rank public matrix (subspace_dim < eta, default 1), published with V^T M in the clear; keys leak M^T y, which for small eta - subspace_dim often determines a bounded y; public Enc needs bounded t; Enc' is run by the key generator; no QANIZK |
| `sife/cp_ab_pairing` | reviewed | adapted | stable; experimental: distributed_keygen | ACGU20 Sec. 3.1 Fig. 1 + App. B.2 (read-once MSP) | selective (SEL-SIM, one challenge ciphertext); ciphertexts malleable, not authenticated; a = (1, a2) for the paper's (a, 1); rows of attributes outside the policy are omitted; a repeated attribute takes copies (max_copies); the Decode of App. B.2 with its sign corrected |
| `sife/kp_ab_pairing` | reviewed | faithful | stable | NPP22 Sec. 4 Fig. 1 (selective version) | selective version (the paper proves the adaptive one, Thm. 7, and gives no proof of this one); ciphertexts malleable, not authenticated; attributes hashed to Z_q; [y]_2 is computed by the decryptor, not sent in the key |
| `sife/cp_ab_pairing_adaptive` | experimental | adapted | experimental | ACGU20 Sec. 3.2 Fig. 7 + App. C.4 (read-once MSP) | adaptive IND (Thm. 3.6: one challenge ciphertext, several by a hybrid; no simulation security); a defect of the published construction is known (the details will be published once the authors have been notified); ciphertexts not authenticated (CPA) and re-randomisable; ciphertexts of 2 + 3 eta (rows + 1) elements of G1 and public parameters linear in eta (max_columns + universe slots), so for small eta; rows of attributes outside the policy omitted; a repeated attribute takes copies (max_copies); msk kept as the scalars b, W_i b; the discrete log of a decryption has a base of its own (eta bound_x bound_y up to 2^36); no threshold key issuance |
| `sife/kp_ab_pairing_adaptive` | experimental | faithful | experimental | NPP22 Sec. 4 Fig. 1 with the boxed components (adaptive) | the version that NPP22 Thm. 7 proves adaptively IND-CPA from SXDH (one challenge ciphertext, several by a hybrid); bases of dimension eta + 7 and eta + 3, so ciphertexts, keys and decryption grow with eta per label and per row: for small eta; a label on several rows of a policy takes one copy per row (max_copies, default 1); only the first three rows of each basis are drawn, with their joint distribution in a random dual pair; ciphertexts malleable, not authenticated; attributes (label, copy) hashed to Z_q; [y]_2 computed by the decryptor; threshold key issuance by 2 tau + 1 of s key servers (tau corrupted tolerated, no t-of-s: the key is quadratic in the master key and the randomness) |
| `sife/ma_ab_pairing` | experimental | adapted | experimental | DP23 Sec. 5 (small universe) with the repair of Wan26 App. A.3 (Thm. 4) | DP23 as published is broken (Wan26); this is Wang's repair, from a preprint, its proof re-derived here, not peer reviewed; static security only (corruption, policy, challenge and every key request fixed first), random oracles, asymmetric DBDH; the identity is (gid, u), both inputs of H3, so keys for two u of one gid do not combine; the index list is fixed to (1, ..., eta) and H3 takes it too; one attribute per authority, once in a policy; ciphertexts of eta (1 + l d) GT elements, not for FL; malleable, not authenticated; BLS12-381 only |
| `sife/ib_pairing` | experimental | adapted | experimental | ET25 Sec. 3 (IND-to-SIM) over ACGU20 Sec. 3.2 Fig. 7 with the encoding of App. C.1 | identity-based IPFE, AD-SIM for one challenge ciphertext in the standard model from SXDH and a PRF (ET25 Thm. 1 over ACGU20 Thm. 3.6, the scheme of ET25 Sec. 1.2 and Table 1, which state an O(Q) loss; with identities hashed to Z_p, Adv <= Adv_PRF + Adv_CR(identity map) + Adv_DDH(G1) + 4 Q Adv_DDH(G2) + (Q + 2) / p for Q keys); Fig. 7 in dimension eta + 1, encrypting (x, 0), keys for (y, <r_id, y>) with r_id from a PRF; the composition needs App. C.1 to meet Def. 3.5 over all of Z_p with w0 revealed (checked here; the papers do not state it); identities mapped to Z_p by SHAKE-256; ciphertexts of 2 + 3 (eta + 1) elements of G1 and public parameters linear in eta; the discrete log of a decryption has a base of its own (eta bound_x bound_y up to 2^36); malleable, not authenticated, naming their identity (not anonymous); key escrow |
| `sife/ib_pairing_rom` | experimental | adapted | experimental | ET25 Sec. 5 (Pi_DBDH) in a type-3 group | identity-based IPFE, AD-SIM for one challenge ciphertext in the random-oracle model, tight (ET25 Thm. 3: Adv <= Adv_PRF + Adv_DBDH, up to negligible terms); moved from the paper's symmetric group to BLS12-381 with H(id), h2 and the keys in G1 and g2^s, h1 in G2, which needs DBDH-a12 (given g1, g2, g1^a, g2^a, g1^b, g2^c, e(g1, g2)^(abc) is pseudorandom; our assumption, implied by DBDH with every exponent in both groups); one RFC 9380 hash_to_curve per coordinate of H(id) (coordinates with known relations would leak x without a key); keys deterministic per identity and y (r_id from a PRF); ciphertexts of one G2 and eta + 1 GT elements, malleable, not authenticated, naming their identity (not anonymous); key escrow; BLS12-381 only |
| `mife/ddh` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ABDP15 (DDH) | ACFGU18 instantiates Fig. 4 with ALS16; here the selectively secure ABDP15 IPFE in every slot, so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue) |
| `mife/ddh_ristretto255` | unreviewed | unknown | experimental | ACFGU18 Fig. 4 + ABDP15 (DDH) in ristretto255 | ristretto255 (RFC 9496, about 126-bit security: Pollard rho in a group of order 2^252) instead of a 3072-bit Z_p^* subgroup; group arithmetic in Rust (curve25519-dalek) with the native extension, else in pure Python and not constant-time; new code, not yet reviewed; the ABDP15 IPFE of every slot is selectively secure, so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue) |
| `mife/lwe` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ABDP15 (LWE) | ACFGU18 instantiates Fig. 4 with ALS16; here the selectively secure ABDP15 IPFE (same two-step decryption; full-version proof, see sife/lwe), so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue), with parameters for dimension n * eta (footnote 14); the slot challenges of the ACFGU18 reduction differ by up to 4X, so standard reads the 128-bit table at sigma / (1 + 4X sqrt(eta)); slots share A, expanded from a public seed (SHAKE-128); pk noise exact (FACCT) under standard |
| `mife/paillier` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ALS16 (DCR, Fig. 9) | slots share N and g; D_{Z,sigma} realised as a high-precision rounded Gaussian |
| `mife/damgard` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ALS16 (DDH, Fig. 7) | slots share the group and h (the matrix A of Fig. 7) |
| `mife/ring_lwe` | reviewed | adapted | stable | BMMS21 Sec. 6 MIFE-compiler (ACFGU18) | slots share a; parameters sized for dimension n * eta, with the Sec. 4.2 widths for bound 3X (ACFGU18 Fig. 4, footnote 12) and sigma1 times a packing factor for ciphertexts of up to ring_n vectors; the IPFE of every slot (BMMS21 Sec. 4) is selectively secure, so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue) |
| `mife/fullysec_lwe` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ALS16 (LWE, Fig. 8) | slots share A; parameters derived for dimension n * eta and bound 3X (ACFGU18 footnote 14), m = 4 n log2 q |
| `mife/fh_ipe_pairing` | reviewed | adapted | stable | ACFGU18 Fig. 18 (Fig. 12 over Fig. 7, k = 1) | one r per key shared by all slots; per-slot FH-IPFE as in mcfe/fh_ipe (LV16 padding of App. B); asymmetric pairing (default BLS12-381); keys carry a random id, never a digest of y |
| `mife/fh_multi_ipe_pairing` | reviewed | adapted | stable | DOT18 Sec. 3.1 (bounded, k-LIN, k = sec_level) | n >= 2 enforced (zero sharing r_i); no Remark B.1 SKE layer, so hiding assumes every slot contributes a ciphertext; slot i's client holds B^_i and can decode its own slot of a key; keys are group elements only, decryption does not need y |
| `mife/ab_uipfe_pairing` | experimental | faithful | experimental | DMPT25 App. A.1.1 (weak MI-AB-UIPFE) over Sec. 5.1 with the slotted IPFE of LL20 App. A Constr. 52; k = 1 | no labels: a key holder combines any ciphertexts of a slot (not for FL: it reads the change of a client's input between rounds); Thm. 10 (security against legitimate keys, a proof sketch); the published security argument does not cover the construction as printed (the details will be published once the authors have been notified); App. A.2 (any keys) not implemented; no ndarray helpers |
| `mife/ddh_threshold` | reviewed | adapted | stable | ACFGU18 Fig. 4 + ABDP15 + Shamir (TAPFed setting) | the functional key (d_i, z) is Shamir-shared mod q; any t servers interpolate in the exponent (threshold-ElGamal style), as mcfe/ddh_threshold; the ABDP15 IPFE of every slot is selectively secure, so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue); the threshold layer rests on the standard simulation of partial decryptions (static corruption of fewer than t servers, honest-but-curious) and has no proof of correctness or robustness; the theorem of TAPFed (Thm. 1) is about another construction |
| `mife/lwe_threshold` | experimental | ad-hoc | experimental | MIFE-LWE + replicated / Shamir sharing + smudging | MIFE layer as published; the threshold layer (statistical flooding, derandomised noise, enlarged q, clients' HMAC tags on ciphertexts so that servers only decrypt ciphertexts made by the clients, replicated key sharing for t < s, where Shamir shares let partials reveal the decryption noise modulo small integers) is our own; the opt-in sharing='replicated-seeded' expands all key pieces but one from secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 keyed by the seeds as a PRF); full replicated sharing stays the default for t < s; standard refuses it (at the reduction width of mife/lwe it needs the very end of the 128-bit table, 5888 to 6144, for a few small bounds and more for most others) |
| `mife/cp_ab_pairing` | experimental | adapted | experimental | ACGU20 Sec. 6 Fig. 13 over Sec. 3.1 Fig. 1 + App. B.2 (sife/cp_ab_pairing) | selective IND (Thm. 6.3 with the SEL-SIM of Thm. 3.2; the paper writes out the adaptive proof only, and Sec. 3.2 lacks the fixed decryption base and the Add that the transformation needs), only when every honest slot of a key has a ciphertext; one policy per slot, fixed at setup; KeyGen refuses attributes that fail a slot's policy (Fig. 13); private-key encryption per slot (the pad u_j); no labels: a key opens every combination of its slots' ciphertexts, so ciphertexts of different rounds mix and the difference of a client's inputs leaks -- not for federated aggregation (the ML adapter refuses MIFE for it); slots share g1, g2; ciphertexts malleable, not authenticated |
| `mcfe/ddh` | reviewed | faithful | stable | CDGPP18 |  |
| `mcfe/ddh_ristretto255` | unreviewed | unknown | experimental | CDGPP18 in ristretto255 | ristretto255 (RFC 9496, about 126-bit security: Pollard rho in a group of order 2^252) instead of a 3072-bit Z_p^* subgroup; labels hashed with RFC 9380 hash_to_ristretto255; group arithmetic in Rust (curve25519-dalek) with the native extension, else in pure Python and not constant-time; new code, not yet reviewed |
| `mcfe/lwe` | reviewed | adapted | stable | ABMPSW20 (HAL) Fig. 4, selective parameters | signed messages and weights (K = 2nXY + 1, centred decoding); t <- D_{Z,sigma_t} exactly (FACCT) by default, rounded selectable under toy |
| `mcfe/paillier` | reviewed | faithful | stable | ABMPSW20 (HAL) Fig. 3 | D_{Z,sigma} realised as a high-precision rounded Gaussian |
| `mcfe/damgard` | reviewed | faithful | stable | ABMPSW20 (HAL) Fig. 2 (D_k-MDDH) | k = mddh_k (default 1, where it equals CDGPP18) |
| `mcfe/ring_lwe` | reviewed | adapted | stable | BMMS21 Sec. 6 MCFE-compiler (identity-based) | functional keys are bound to a label; ndarray values are packed into one ciphertext per chunk, each chunk with its own label pad; parameters as mife/ring_lwe (widths for bound 3X) without its packing factor |
| `mcfe/fullysec_lwe` | reviewed | adapted | stable | ABMPSW20 (HAL) Fig. 4, adaptive parameters | signed messages and weights (K = 2nXY + 1, centred decoding); t <- D_{Z,sigma_t} exactly (FACCT) by default, rounded selectable under toy; m0 grows with n log2(2X + 1) |
| `mcfe/fh_multi_ipe_pairing` | reviewed | adapted | stable | AGT21b Sec. 4.2, Fig. 1 (Sec. 6.2 of the full version; as recapped in NPS24 Sec. 2) | FH-IPFE = ACFGU18 Fig. 12 (n = 1, SXDH) with LV16 padding; asymmetric pairing (default BLS12-381); keys carry a random id, never a digest of y |
| `mcfe/fh_multi_ipe_pairing_threshold` | experimental | ad-hoc | experimental | AGT21b FH-MCFE + Shamir | FH-MCFE layer as published; the key exponents Shamir-shared in the exponent ([e^(k)]_2, [z^(k)]_T), partial decryptions in G_T and labelled, client-tagged ciphertexts are our own; FH-IPFE = ACFGU18 Fig. 12 (n = 1, SXDH) with LV16 padding; asymmetric pairing (default BLS12-381); keys carry a random id, never a digest of y |
| `mcfe/fh_multi_ipe_pairing_decentralized` | reviewed | adapted | stable; experimental: ml_servers | NPS24 Fig. 1 (selective FH-DMCFE) | explicit tag-f, each client's key depends on (tag-f, y_i) only and is derived deterministically; one key per client and tag-f (enforced per client object); FH-IPFE = ACFGU18 Fig. 12 (n = 1, SXDH) with LV16 padding; asymmetric pairing (default BLS12-381); keys carry a random id, never a digest of y |
| `mcfe/ddh_threshold` | reviewed | adapted | stable; experimental: ml_servers | CDGPP18 + Shamir (TAPFed setting) | the aggregated key is Shamir-shared; any t servers interpolate in the exponent (threshold-ElGamal style); the threshold layer rests on the standard simulation of partial decryptions (static corruption of fewer than t servers, honest-but-curious) and has no proof of correctness or robustness; the theorem of TAPFed (Thm. 1) is about another construction |
| `mcfe/ddh_decentralized` | experimental | ad-hoc | experimental | ABMPSW20 (HAL) Fig. 14 (MCFE1 = CDGPP18) + carry mask | Fig. 14 is stated for MCFEs without a discrete log in decryption; contributions are reduced mod q and masked by q rho_i (rho_i from a per-client key and H(y)) so that the carry of their sum stays hidden -- our own argument; MCFE2 = ABMPSW20 (HAL) Fig. 3 (DCR); the zero-sum MCFE2 keys (pairwise masks) are sampled in-process; static corruption only (the model of Thm. 38 of the HAL version of ABMPSW20) |
| `mcfe/lwe_threshold` | experimental | ad-hoc | experimental | ABMPSW20 (HAL) Fig. 4 + replicated / Shamir sharing + flooding | MCFE layer as published; the threshold layer (replicated key sharing for t < s, Shamir for t = s) and its LWE-based flooding argument are our own (see the module docstring); the opt-in sharing='replicated-seeded' expands all key pieces but one from secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 keyed by the seeds as a PRF); full replicated sharing stays the default for t < s |
| `mcfe/lwe_decentralized` | experimental | ad-hoc | experimental | ABMPSW20 (HAL) Fig. 14 (MCFE1 = Fig. 4) + carry mask | selective parameters, as mcfe/lwe; the uniform part s of each contribution is reduced mod q and masked by q rho_i (rho_i from a per-client key and H(y)) so that the carry of its integer sum stays hidden, the short part t is sent over Z -- our own argument (the shares then tell no more than the functional key mod q of mcfe/lwe, up to the PRF of the mask keys and 2^-stat_param); MCFE2 = ABMPSW20 (HAL) Fig. 3 (DCR); the zero-sum MCFE2 keys (pairwise masks) are sampled in-process; static corruption only (the model of Thm. 38 of the HAL version of ABMPSW20) |
| `mcfe/ring_lwe_threshold` | experimental | ad-hoc | experimental | BMMS21 identity-based MCFE + replicated / Shamir sharing + smudging | MCFE layer as published; the threshold layer (statistical flooding, derandomised noise, enlarged q, clients' HMAC tags on ciphertexts, replicated key sharing for t < s, where Shamir shares let partials reveal the decryption noise modulo small integers) is our own; the opt-in sharing='replicated-seeded' expands all key pieces but one from secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 keyed by the seeds as a PRF); full replicated sharing stays the default for t < s; by default binary ciphertexts (format 2: ct0 cut to the batch length and every value strictly below q, tags over the parameters' digest and the bytes, binary partials and key shares), an RNS modulus (q a product of at least three NTT primes, each above s) and split key shares (sk_y once per weights, the label terms per round); ct_format='json', ring_modulus='prime' and key_shares='full' select the formats of earlier versions |
| `mcfe/ring_lwe_decentralized` | reviewed | adapted | stable; experimental: ml_servers | BMMS21 Sec. 6 identity-based DMCFE (ABKW19 + GDSum) | GDSum realised as pairwise PRF zero-sum masks (its full specification is only in the ePrint version); pairwise secrets sampled in-process |
| `mcfe/paillier_decentralized` | reviewed | adapted | stable; experimental: ml_servers | ABMPSW20 (HAL) Fig. 14 (MCFE1 = Fig. 3) | MCFE2 = ABMPSW20 (HAL) Fig. 3 (DCR); the zero-sum MCFE2 keys (pairwise masks) are sampled in-process; static corruption only (the model of Thm. 38 of the HAL version of ABMPSW20) |
| `mcfe/kp_ab_pairing` | known-insecure | faithful | known-insecure | NPP22 Sec. 5.2 Fig. 3 | see [Known Issues](#known-issues--security-notice) |
| `mcfe/kp_ab_pairing_per_client` | known-insecure | adapted | known-insecure | NPP22 Sec. 5.4 | see [Known Issues](#known-issues--security-notice) |
| `mcfe/ab_uipfe_pairing` | experimental | faithful | experimental | DMPT25 Sec. 6.1 (over Sec. 5.1, Sec. 4.1) with the slotted IPFE of LL20 App. A Constr. 52; k = mbar = 1 | selective IND (Thm. 8), standard model (SXDH and a PRF); the published security argument does not cover the construction as printed (the details will be published once the authors have been notified); per-client attribute sets, each must satisfy the policy; every client must encrypt (the masks sum to zero over all clients); one ciphertext per client and label (a client's crypto object refuses a second); a key covers every label; ciphertexts not authenticated; 41 G1 per coordinate and 15 per attribute, 41 G2 per weighted index and 15 per policy row and client |
| `mcfe/uipfe_pairing_decentralized` | experimental | faithful | experimental | DMPT25 Sec. 7.1 (DD-UIPFE) over Sec. 4.1, LL20 App. A Constr. 52, the AoNE of CDSGPP20 Sec. 5.2 and a DH NIKE; k = m = 1 | dynamic decentralized: no functional-key authority, but the setup that makes every party's keys is a trusted dealer; user sets chosen per key and per ciphertext among the parties registered at setup (no join after setup); the published security argument does not cover the construction as printed (the details will be published once the authors have been notified); checked within the project with every ciphertext before any key (keys first not covered); random oracles (hash of the key mask to G2, of the AoNE to G1); one ciphertext per party and (U, L); AoNE shares checked as BLS signatures on their tags, payloads malleable; 20 G1 per coordinate, 20 G2 per weighted index |
| `quadratic/quad` | reviewed | adapted | stable | Gay20 Fig. 4 over Fig. 8 (CPA) | signed inputs (discrete log in [-n m B^3, n m B^3]); CPA variant (no QANIZK); asymmetric pairing (default BLS12-381) |
| `quadratic/sgp` | reviewed | adapted | stable | DSGPP18 Fig. 2 | public key pk = (g1^s, g2^t) as in the paper; signed inputs with one bound B for x, y and F (discrete log in [-n^2 B^3, n^2 B^3]); generic bilinear group model |
| `quadratic/miqfe` | reviewed | adapted | stable | AGT22 Sec. 5 (MIFE for quadratic functions) | cross-user terms only (Def. 2.9); per-user encryption keys made of master ciphertexts; building blocks TAO20 FH-IPFE, Fig. 9 and Fig. 1 as in the paper; PRF = HMAC-SHA512; pos-security (every user contributes); k = mddh_k >= 2 |
| `bcfe/gc_ristretto255` | experimental | adapted | experimental | SS10 §3.3 (one single-key instance per issued function) + ZRE15 half-gates | total issuance bounded by max_keys (one slot per issued function), not the collusion bound of GVW12 / AV19; keys decrypt only ciphertexts made after their slot existed; IND security (not SIM), classical only (ristretto255 hashed-ElGamal labels); the key holder learns w (the slot list does not show it to encryptors); data bits hardwired into the garbling by default (data_wires = "labels" gives SS10's input labels); unselected slot public keys hashed to the group (h'), so no unselected secret key exists; half-gates with a per-(ciphertext, slot) instance salt; honest encryptor assumed; our own security argument, not externally reviewed |
| `bcfe/gc_mlkem` | experimental | adapted | experimental | SS10 §3.3 + ZRE15 half-gates, labels under hashed ElGamal (ristretto255) and ML-KEM-768 (FIPS 203) | bcfe/gc_ristretto255 with a hybrid label KEM: every position holds a ristretto255 point and an ML-KEM-768 key, the label mask a random oracle of both shared secrets, so labels stay hidden if either strong DH or ML-KEM-768 holds (hybrid, not proved post-quantum: the argument is in the classical random oracle model and 128-bit labels and slot secrets cap a quantum search at about 2^64 steps; the slot list signature stays Ed25519); unselected ML-KEM keys hashed to a uniform t (h'); 1216-byte entries and 1104-byte label ciphertexts per position; otherwise as bcfe/gc_ristretto255; our own security argument, not externally reviewed |
| `bcfe/gvw12_ristretto255` | experimental | adapted | experimental | GVW12 Sec. 5 (bounded collusions from single-key FE) over SS10 Sec. 3.3 single-key instances + ZRE15 half-gates | stateless authority, any number of keys, coalitions of at most q keys; (q, many)-NA-SIM: keys before the ciphertexts (later keys decrypt older ciphertexts, with no claim for them); circuits of data degree at most 16 only (GVW12 Sec. 5; Sec. 6 not implemented), evaluated on shares in GF(2^k); our parameter bounds replace Lemma B.1; deterministic keys (PRF on w); sizes grow steeply with q (N instances); classical only; the key holder learns w; honest encryptor assumed; reviewed internally, not externally |
| `bcfe/gvw12_ristretto255_adaptive` | experimental | adapted | experimental | GVW12 Sec. 5 over GVW12 Sec. 4.3 single-key instances (Sec. 4.1 non-committing bit encryption) + ZRE15 half-gates | stateless authority, any number of keys, coalitions of at most q keys; (q, one)-AD-SIM and (q, many)-AD-IND: keys before or after the ciphertexts; the whole randomized encoding under non-committing bit encryption (2 hashed-ElGamal bit ciphertexts per table bit, 512 per key bit); circuits of data degree at most 16 only; very large (millions of scalar multiplications per ciphertext for toy circuits); classical only; the key holder learns w; honest encryptor assumed; reviewed internally, not externally |

</details>

## Security Profiles

Every key generator accepts a `security_profile` entry in its config
([`pyfe4ai/core/profiles.py`](https://github.com/spire-studio/pyfe4ai/blob/main/pyfe4ai/core/profiles.py)). The default,
`"toy"`, keeps the small default parameters -- fast, and **not secure**.
`"standard"` fills in parameters aiming at 128-bit classical security and
rejects explicit values below them with `FEValidationError`:

```python
import pyfe4ai

kg, SIFEDDH = pyfe4ai.create("sife/ddh", {"eta": 3, "security_profile": "standard"})  # 3072-bit group
```

Key generators keep their parameters in a parameter cache, one record per
scheme type: setting up another configuration of the same scheme (here
`standard` after the toy example above) replaces the record and says so with
an `FEWarning`. Give each configuration its own `cache_dir` to keep both (see
[the parameter cache](https://spire-studio.github.io/pyfe4ai/docs/environment.html#the-parameter-cache)).

| Family | `standard` |
|---|---|
| Discrete log: DDH, Damgård / MDDH | the 3072-bit RFC 3526 MODP group 15 |
| DDH over ristretto255 (`*/ddh_ristretto255`, unreviewed) | the group is fixed (about 126-bit: Pollard rho in a group of order about 2^252); the profile sets nothing |
| DCR: Paillier | N ≈ 3072 bits, two 1536-bit safe primes generated for every key generator |
| Ring-LWE (SIFE, MIFE, MCFE, tMCFE, dMCFE, adaptive SIFE) | `ring_n = "auto"`: the smallest ring dimension whose modulus meets a lattice-estimator bound for 128 bits |
| Dense LWE (`mcfe/lwe`, `fullysec_lwe`, `lwe_threshold`, `lwe_decentralized`) | `lwe_n = "auto"` from a lattice-estimator table for the LWE of the scheme's proof |
| LWE with a public matrix (`sife/lwe`, `mife/lwe`) | `lwe_n = "auto"`, read at the error width of the LWE problem the proof reduces to; `matrix_mode` trades memory for time |
| Pairings: FH-IPE, FH-MCFE family, quadratic FE | BLS12-381: about **120–126-bit** after the exTNFS attacks, below the target; a `FESecurityWarning` says so |
| Refused (`FEValidationError`) | `sife/fullysec_lwe`, `mife/fullysec_lwe` (ALS16), `sife/ib_lwe`, `sife/ib_unbounded_lwe`, `sife/kp_ab_lwe` (toy only), `mife/lwe_threshold`, `mcfe/paillier_decentralized`: no parameter set that is both secure and usable; and every *known-insecure* scheme (`mcfe/kp_ab_pairing`, `mcfe/kp_ab_pairing_per_client`): `standard` is for security |

The statistical parameter `stat_param` (rounding and leftover-hash slack,
flooding, masks) is 128 under `standard`; lower explicit values are refused.
The profile sizes the hardness assumptions only; the caveats under
[Known Issues](#known-issues--security-notice) still apply. The
documentation's [Security & Status](https://spire-studio.github.io/pyfe4ai/docs/security.html)
and [Configuration options](https://spire-studio.github.io/pyfe4ai/docs/configuration.html)
pages list every option under each profile.

<details>
<summary><strong>Parameters and measured costs per family</strong></summary>

| Family | `standard` parameters | Measured cost (one thread; 2 clients unless stated) |
|---|---|---|
| Discrete log: DDH, Damgård / MDDH (SIFE, MIFE, MCFE, tMIFE, tMCFE) | `sec_param = modulus_length = 3072`: RFC 3526 MODP group 15 (NIST SP 800-57 Part 1: 3072 bits for 128-bit security) | setup < 0.1 s; encrypt and aggregate < 1 s |
| `mcfe/ddh_decentralized` | as above; key shares (masked with `stat_param` = 128 bits against carries) are combined under a DCR modulus of about 6410 bits | setup ≈ 2 min (two 3207-bit safe primes); key share 0.7 s |
| DCR: Paillier (SIFE, MIFE, MCFE) | `bit_length = 1536`: two 1536-bit safe primes, N ≈ 3072 bits, generated for every key generator (a cached modulus could have known factors) | setup a few seconds (two 1536-bit safe primes) |
| Ring-LWE (SIFE, MIFE, MCFE, tMCFE, dMCFE) | κ = `sec_param` = 128 and `ring_n = "auto"`: the smallest n in {1024, …, 32768} whose derived q (including the threshold flooding) meets a lattice-estimator bound for Ring-LWE with Gaussian secret and errors (`ring_lwe_utils.RING_LWE_128_LOG_Q`, rows by width 2–16; regenerate with `tools/params/estimate_ring_lwe.py`), read at the smallest RLWE width of the scheme's proof -- about 8 with the BMMS21 Sec. 4.2 widths, giving log2 q ≤ 31 / 57 / 111 / 218 / 435 / 872 (the Homomorphic Encryption Standard's 27 / 54 / 109 / 218 / 438 / 881 is about 125 bits by the same estimator); an explicit `ring_n` is checked against the same bound | Python backend, SIFE / MIFE (eta = 10, X = Y = 50): n = 4096; one ciphertext holds up to 4096 vectors at the same cost, encrypt 0.4–0.5 s (0.12 ms per vector when full), decrypt 0.04 s (SIFE) / 0.08 s (MIFE). Federated rounds of 10^4 gradient elements, Python backend / Rust extension (`benchmarks/run.py fl-compare` on an Apple M2 Max: one thread, 3 clients, precision 2, i.e. X = 100, Y = 1): `ring_lwe` (n = 4096, JSON ciphertexts, the default) 345 / 20.8 ms per client and 157 / 7.5 ms to aggregate; `ring_lwe_threshold` with its defaults (binary ciphertexts, a 212-bit RNS q of four factors, split key shares; n = 8192, s = 3, t = 2) 493 / 29.9 ms per client, 274 / 8.0 ms per partial decryption and 686 / 27.8 ms for every party of the round on one machine; the offline phase, binary ciphertexts, more threads, other threshold options and the decentralized MCFE are in `benchmarks/PERFORMANCE.md`. Functional keys of the MCFE variants are bound to a label (round) |
| Adaptively secure Ring-LWE: `sife/fullysec_ring_lwe` (BMMS21 Sec. 5) | as Ring-LWE, plus `m = "auto"`: the smallest number m ≥ 5 of key polynomials whose q meets the same bound (the paper's m = 3 admits no modulus under its own constraints, see the module docstring); widths from Theorems 1–2 and Appendix C.1 with complexity leveraging over (2X+1)^(2·eta); exact FACCT Gaussians by default (`gaussian_sampler`); experimental `ndarray_layout = "packed"`: up to n vectors per ciphertext, leveraging over the span of the differences | eta = 4, X = Y = 4: n = 4096, m = 17, setup 0.25 s, encrypt 0.12 s, decrypt 66 ms; eta = 10, X = Y = 50: n = 8192, m = 8, setup 1.0 s, encrypt 0.31 s, decrypt 0.13 s; packed eta = 1, X = 100, Y = 1: n = 4096, m = 12, 4096 elements per ciphertext (182 bytes each), setup 75 ms, encrypt 82 ms, decrypt 46 ms per ciphertext (Rust extension, exact sampler) |
| Dense LWE: the ABMPSW20 MCFE family (`mcfe/lwe`, `fullysec_lwe`, `lwe_threshold`, `lwe_decentralized`) | `lwe_n = "auto"`: the smallest n0 in {4096, 4608, …, 16384} whose derived q meets a [lattice-estimator](https://github.com/malb/lattice-estimator) bound for LWE(n0, q, ⌈2√n0⌉) with a uniform secret -- the assumption of the scheme's proof (`lwe_utils.DENSE_LWE_128_LOG_Q`, e.g. log2 q ≤ 118 / 173 / 227 for n0 = 4096 / 6144 / 8192; regenerate with `tools/params/estimate_dense_lwe.py`); an explicit `lwe_n` is checked against the same table. No public matrix: a label is hashed to n0 + m0 values. `lwe_decentralized` combines key shares under a DCR modulus of ≥ 3072 bits, so its key derivation is not post-quantum | n0 = 7168–8192 for small bounds (stat_param 128); Python backend: about 2.7 ms per element and client to encrypt and 2.8 ms per element to aggregate (543 / 551 ms for 200 elements, one label per element, Apple M2 Max); with the Rust extension 92.6 / 100.1 ms for 200 elements (client / aggregator, 3 clients); dMCFE key share ≈ 90 s per client |
| LWE with a public matrix: ABDP15 (`sife/lwe`, `mife/lwe`) | `lwe_n = "auto"`: the smallest n in {512, 576, …, 6144} whose (q, σ′) meets a lattice-estimator bound on log2(q/σ′) for wide-error LWE with a uniform secret (`lwe_utils.WIDE_LWE_128_LOG_RATIO`, rows by width; regenerate with `tools/params/estimate_wide_lwe.py`), read at σ′ = σ/(1 + B√eta), the error width of the LWE problem that the security proof reduces to (B = 2X, or 4X per MIFE slot; ABDP15 full version, Thm. 4.4 with the width derived in the proof of its Thm. 6.6 = Bourse 2017, Thm. 8.2.2; its Sec. 6.2 parameter list states the stronger (ℓB + 1)σ′), not at the public key's own σ, which gives 17–67% larger dimensions for 8 ≤ X = Y ≤ 1000; an explicit `lwe_n` is checked the same way. A (m ≈ n·log2 q rows) is published as a 32-byte seed and expanded with SHAKE-128. `matrix_mode` (key generator and crypto configs, forwarded by the ML adapter): `"memory"` keeps A expanded, `"stream"` expands it again for every batch | n = 1280 / 1536 for X = Y = 50 / 256 and eta = 10 (A: 1.3·10^8 / 2.2·10^8 entries; 896 / 1088 when the table was read at σ); MIFE is sized as if its vectors had dimension n·eta (ACFGU18, footnote 14), e.g. n = 1408 for 100 slots of dimension eta = 1 with X = Y = 50 (1664 for eta = 10). Encryptor alone, n = 1536: `"memory"` 0.24 s per encryption and 5.3 GB, `"stream"` 6.9 s and 0.7 GB (0.11 s and 3.4 s at the former n = 1088); the ndarray helpers encrypt in batches of 64 (eta = 1, n = 1088: 6.6 vs 44 ms per element). Key generation (setup, the noise of the keys sampled exactly) 8.3 s / 17 s for X = Y = 50 / 256, 47 s for the 100 MIFE slots. The public key is m × eta per slot (46 MB of JSON for eta = 10), so keep eta small. `mife/lwe_threshold` (experimental) is refused, see below |
| Pairing: FH-IPE, FH-MCFE family, quadratic FE | BLS12-381 (Rust extension; the `toy` default too): about **120–126-bit** security after the exTNFS attacks, below the target; a `FESecurityWarning` says so | `report` benchmark profile: SGP 30 ms, Quad 48 ms, MCFE FH-Multi-IPE 47 ms end to end |
| Refused | `sife/fullysec_lwe`, `mife/fullysec_lwe` (ALS16), `sife/ib_lwe`, `sife/ib_unbounded_lwe`, `sife/kp_ab_lwe`, `mife/lwe_threshold`, `mcfe/paillier_decentralized` | `FEValidationError`: no parameter set that is both secure and usable. `sife/kp_ab_lwe` (PD21 Sec. 4): with noise flooding at 2^-128 the LWE problem of its proof needs n of 5952 to 6144, the end of the estimator table, at depth 0 with small bounds, and a dimension beyond the table (n > 6144) with larger bounds and from depth 1, where the trapdoor block of the public key would hold more than 200 GB and a ciphertext more than 60 MB per label of the universe; for attribute-based access control use `sife/kp_ab_pairing`. `sife/ib_unbounded_lwe` (CT26 Sec. 5): with noise flooding at 2^-128 the LWE problem of its proof (q/χ of about 2^357) needs a dimension beyond the estimator table (n > 6144), where the trapdoor blocks of the public key would hold more than 1.2 TB and a ciphertext more than 0.3 GB per coordinate. `sife/ib_lwe` (ACGU20 Sec. 4) at a 128-bit dimension (n = 2176–3328 for eta = 10–1000, X = Y = 16–255): the trapdoor block of the public key, which no seed can replace, has 4.2–18 GB, a ciphertext 3.8–11 MB and a functional key 1–3.3 MB; for identity-based access control use the identity directory `pyfe4ai.ac`. ALS16 at a 128-bit dimension (lattice estimator, n = 3328–4352 for X = Y ≤ 50 and eta ≤ 10, with m = 4n·log2 q as its Theorem 2 requires): A has 1–2·10^10 entries and a ciphertext 2.9–4.5·10^6 coordinates of 219–258 bits (80–145 MB); its LWE-to-mheLWE reduction loses about n^6 in the noise ratio, so the parameters cannot be tightened -- for adaptive security use `sife/fullysec_ring_lwe`, otherwise the Ring-LWE scheme of the same family. tMIFE-LWE: read at σ′, the LWE of its flooding-enlarged q (stat_param 128, two clients) needs a dimension at the very end of the table (5888–6144, A: 6.5–7.8·10^9 entries) for a few small bounds, e.g. X = Y ∈ {1, 2, 3, 8, 10} at eta = 1, and beyond it for most others (X = Y = 4–6, X = Y ≥ 12, most eta ≥ 2; about 6500 for X = Y = 50, q of 217 bits; read at σ it took 5952, with key generation 38 min and one encryption 572 s in `"stream"` mode); use `mife/ddh_threshold`, or `mcfe/ring_lwe_threshold` with labels. The opt-in KL-divergence accounting of the flooding (`flooding_accounting = "kl"`, t = s and an explicit `max_partial_decryptions` budget, a weaker guarantee: about stat_param − 6.85 bits in the bit-security sense of Micciancio and Walter, a total statistical distance of about 2^-65 at stat_param = 128, for the first `max_partial_decryptions` partial decryptions of every server) would bring it to about 4864 at σ′ for s = t = 3 and 2^40 flooded values (A: 4.1·10^9 entries, `"stream"` mode), but `standard` refuses tMIFE-LWE with either accounting; "kl" applies to it under `toy`. dMCFE-Paillier needs a DCR modulus above 15000 bits for combining key shares |

</details>

## Performance

The Rust extension and the Python implementation compute the same values; the
test suite compares them bit for bit. The table shows one federated-learning
round with version 1.0.0: three clients, `security_profile="standard"`, one
thread, gradients with two decimal digits (bounds X = 100, Y = 1). Times are
medians of seven runs in a Linux virtual machine on an Apple M4 Pro.

| Scheme and gradient size | Step | Python | Rust |
|---|---|---:|---:|
| Ring-LWE MCFE (`mcfe/ring_lwe`), 10,000 elements | encryption, per client | 307 ms | 15.5 ms |
| | aggregation | 156 ms | 6.1 ms |
| Threshold MCFE (`mcfe/ring_lwe_threshold`), 10,000 elements, any 2 of 3 servers | encryption, per client | 434 ms | 22.5 ms |
| | partial decryption, per server | 256 ms | 6.3 ms |
| | key shares, partial decryptions and combination, on one machine | 624 ms | 20.9 ms |
| Dense-LWE MCFE (`mcfe/lwe`), 200 elements | encryption, per client | 434 ms | 65.2 ms |
| | aggregation | 441 ms | 71.9 ms |

To run it yourself: `python benchmarks/run.py fl-compare --families ring_lwe
ring_lwe_threshold lwe --backend native` (or `python`). `PYFE4AI_THREADS=k` lets
one native call use `k` threads.
[`benchmarks/PERFORMANCE.md`](https://github.com/spire-studio/pyfe4ai/blob/main/benchmarks/PERFORMANCE.md) covers the offline and
online phases, the ciphertext formats, several threads and more schemes.

## Known Issues / Security Notice

Before you rely on a scheme, read the
[threat model](https://spire-studio.github.io/pyfe4ai/docs/threat_model.html) and
[Security & status](https://spire-studio.github.io/pyfe4ai/docs/security.html), which have the details. In short:

- **Defaults.** The `toy` parameters are not secure, and nothing is guaranteed to
  be constant-time.
- **Known-insecure.** A privacy defect of the published construction of
  `mcfe/kp_ab_pairing` and `mcfe/kp_ab_pairing_per_client`
  [is known](https://spire-studio.github.io/pyfe4ai/docs/security.html#published-issues). Use them, and the ML adapter's
  policy-gated aggregation, which runs on the first, for experiments only.
- **Rules for callers.** In MCFE a client encrypts only once per label, and in
  most schemes every client with a nonzero weight in a key
  [must encrypt](https://spire-studio.github.io/pyfe4ai/docs/security.html#complete-labels). MIFE has no labels: use
  MCFE for federated learning.
- **Trust.** The key authority is trusted, threshold servers are assumed
  honest-but-curious, and keys and ciphertexts are not authenticated. The ML
  adapter plays every party in one process (`ml_servers` too).
- **Experimental schemes** have conditions of their own. `bcfe/gc_ristretto255`,
  `bcfe/gc_mlkem`, `bcfe/gvw12_ristretto255` and
  `bcfe/gvw12_ristretto255_adaptive` assume an honest encryptor, threshold key
  issuance (`distributed_keygen`) needs confidential channels, and the
  identity-based schemes and the identity directory mean key escrow.

Fixed issues are listed in [`SECURITY.md`](https://github.com/spire-studio/pyfe4ai/blob/main/SECURITY.md) and
[`CHANGELOG.md`](https://github.com/spire-studio/pyfe4ai/blob/main/CHANGELOG.md).

## Pairing-Based Schemes

Every scheme with `pairing` in its id and the quadratic schemes (`quadratic/sgp`,
`quadratic/quad`, `quadratic/miqfe`) need a pairing group. The default is
BLS12-381 from the Rust extension. The constructions assume an asymmetric
(type-3) group, so symmetric groups (`SS512`, `SS1024`) are rejected with
`FEValidationError`. `sife/ma_ab_pairing` and `sife/ib_pairing_rom` run on
BLS12-381 only.

Prefer BLS12-381 for ciphertexts from parties you do not trust: the extension
checks the encoding and the subgroup of every group element it reads, and
charm does not ([Security & status](https://spire-studio.github.io/pyfe4ai/docs/security.html)). Up to v0.3.0 the default
was `MNT224`, whose keys and ciphertexts BLS12-381 cannot read.

Other curves (`pairing_group_param`, e.g. `MNT224` or `BN254`) need
`charm-crypto-framework`, which is built from source and needs GMP, OpenSSL
and [PBC 1.0.0](https://crypto.stanford.edu/pbc/) first (e.g.
`brew install gmp openssl@3 pbc` on macOS; on Linux, build PBC as in
[`docker/Dockerfile.pairing`](https://github.com/spire-studio/pyfe4ai/blob/main/docker/Dockerfile.pairing)):

```bash
pip install -e ".[test,pairing]"
PYFE4AI_TEST_PAIRING_GROUP=MNT224 python -m pytest -m extended -q   # the pairing tests on MNT224
```

The Docker image has all of them (it does not build the Rust extension, so
select a charm curve for the pairing tests):

```bash
docker build -f docker/Dockerfile.pairing -t pyfe4ai-pairing .
docker run --rm -e PYFE4AI_TEST_PAIRING_GROUP=MNT224 pyfe4ai-pairing
```

## Development

<a id="running-tests"></a>
**Tests.** `python -m pytest -q` runs everything; `-m core` the tests that
need no pairing backend, `-m extended` the pairing-based and quadratic
schemes, `-m "not slow"` all but the slowest, `-m threshold` (or another
group) one directory of `tests/`. With the Rust extension built, run the
suite on both backends and the Rust core's own tests:

```bash
PYFE4AI_BACKEND=native python -m pytest -q
PYFE4AI_BACKEND=python python -m pytest -q   # the reference implementation
(cd rust/core && cargo test --release && cargo build --release)
```

CI runs the core lane without the extension and, in the `rust-native` job,
`cargo test` and the full suite on the native backend (Python 3.10 and 3.13)
and on the Python backend (Python 3.10); the `full-research` job (manual
dispatch, before a release) adds charm-crypto and the pairing tests on
MNT224. The marks and test groups are described in
[`CONTRIBUTING.md`](https://github.com/spire-studio/pyfe4ai/blob/main/CONTRIBUTING.md).

<a id="examples"></a>
**Examples and benchmarks.** [`examples/`](https://github.com/spire-studio/pyfe4ai/blob/main/examples/README.md) has a minimal
runnable script per family (`python examples/sife_minimal.py`), all with toy
parameters; the benchmarks run through `python benchmarks/run.py <command>`
([`benchmarks/README.md`](https://github.com/spire-studio/pyfe4ai/blob/main/benchmarks/README.md)).

<a id="naming-convention"></a>
**Naming.** A scheme `family/variant` lives in
`pyfe4ai/schemes/<family>/<variant>.py` (`damgard_ddh.py` for `damgard`), and
its classes are named after the id: `Threshold` or `Decentralized` for those
variants, then the family, then the rest of the variant in CamelCase, and
`KeyGenerator` for the key generator (`mcfe/ring_lwe_threshold`:
`ThresholdMCFERingLWE`, `ThresholdMCFERingLWEKeyGenerator`).

<a id="repository-layout"></a>
<details>
<summary><strong>Repository layout</strong></summary>

- `pyfe4ai/`: installable Python package
  - `core/`: what every scheme shares
    - `registry.py`: the registry of the schemes (classes, kind, review status, capabilities, refusals) and `create()`
    - `base.py`: key-generator and crypto base classes, the parameter cache; `circuit_base.py`: the same for the circuit schemes
    - `config.py`: the config class of every scheme and the rules that combine options
    - `formats/`, `versions.py`: the serialized objects and their version markers
    - `ids.py`: the rules for server and client ids (`lst_sid`, `lst_nid`: a `str` or an `int`, one type per list)
    - `status.py`: review status of every registered scheme (the table above); `stability.py`: the stability tiers of the 1.x compatibility policy
    - `profiles.py`: `security_profile` (`"toy"` / `"standard"`)
    - `one_time.py`: one-time precomputations of the offline / online encryption
    - `forksafe.py`: the library's one fork handler (what a forked child renews; threads, copies and the process-wide state: `docs/threading.rst`)
    - `exceptions.py`: `FEError` exception hierarchy; `constants.py`: scheme types and defaults
  - `schemes/`: the schemes
    - `sife/`: single-input families
    - `mife/`: multi-input families
    - `mcfe/`: multi-client families
    - `quadratic/`: quadratic functional encryption families
    - `bcfe/`: bounded-key and bounded-collusion FE for circuits
    - `common/`: DDH and EC-DDH base classes, `abdp15_lwe.py` (shared ABDP15 parameters and seeded public matrix of SIFE- and MIFE-LWE)
    - `threshold/`: shared modules of the threshold schemes: `sharing.py` (Shamir, replicated and seeded replicated sharing), `binding.py` (`pp_binding`, construction ids, client MAC tags, sharing ids, state versions), `codec.py` (JSON and binary encodings, strict parsing), `store.py` (key-share stores and caches), `roles.py` (server checks, flooding noise, combination), `kl.py` (KL accounting of the flooding)
  - `primitives/`: cryptographic building blocks
    - `lattice/`: LWE / Ring-LWE parameters and NTT (`lwe_utils.py`, `ring_lwe_utils.py`), seeded public LWE matrices (`lwe_matrix.py`), arithmetic mod q (`matrix_utils.py`)
    - `sampling.py`: discrete Gaussian samplers; `hashing.py`: hashing to groups and to `Z_q` (label hashes)
    - `groups/`: safe-prime and DCR groups (`integer_groups.py`), ristretto255, modular arithmetic, in-memory dlog table + BSGS (`dlog_solver.py`)
    - `pairing/`: pairing layer (BLS12-381 from the Rust extension, other curves from charm-crypto)
    - for the circuit schemes: half-gates garbling (`garbling.py`), label encryption (`bcfe_*.py`, `mlkem.py`), slot-list signatures (`ed25519.py`), binary fields (`gf2k.py`)
  - `policy/`: access policies of the attribute-based schemes; `ac/`: the identity directory (experimental); `circuits/`: boolean circuits for `bcfe`
  - `backend/`: native (Rust) or Python implementation, threads
  - `ml/`: ML integration (encrypted inference, FL aggregation, threshold servers) and `quantization.py` (float ↔ integer)
  - `_validation.py`: strict integer checks and rounding of scheme inputs
- `rust/`: sources of the native extension (`rust/native`, PyO3) and of its computation core (`rust/core`)
- `docs/`: Sphinx documentation (see [Documentation](#documentation))
- `tests/`: end-to-end and regression tests, by topic (`api/`, `config/`, `params/`, `backend/`, `native/`, `sampling/`, `lattice/`, `primitives/`, `threshold/`, `offline/`, `state/`, `ml/`, `hardening/`, `policy/`, `examples/`), the schemes by family (`sife/`, `mife/`, `mcfe/`, `quadratic/`, `bcfe/`), the security regressions (`security/`) and the records that 1.x must keep reading (`compat/`); pytest marks select groups (see [`CONTRIBUTING.md`](https://github.com/spire-studio/pyfe4ai/blob/main/CONTRIBUTING.md))
- `examples/`: minimal runnable usage examples
- `benchmarks/`: the benchmarks, one command each of `benchmarks/run.py` (`python benchmarks/run.py --help`)
- `tools/`: `build_rust.py` (builds the native extension); `third_party_licenses.py` (writes `NOTICE-THIRD-PARTY`); `check_dist.py` and `smoke_test.py` (check the release files and an installed package); `gen_site_matrix.py` (the scheme matrix of the project page, from the registry); `ct_bcfe.py` and `gen_ct_data.py` (timing tests of the native code); `params/` (`estimate_dense_lwe.py`, `estimate_wide_lwe.py`, `estimate_ring_lwe.py`, `estimate_rns_modulus.py` regenerate the LWE and Ring-LWE security tables with SageMath and the lattice estimator)
- `site/`: project landing page (published with the docs to GitHub Pages)
- `pyproject.toml`: package metadata and the dependencies (extras `test`, `pairing`, `doc`)
- `environment.yml`: Conda environment (Python and the conda-forge packages); the dependencies come from `pyproject.toml` (`pip install -e ".[test]"`)
- `docker/Dockerfile.pairing`: Docker-based pairing-enabled test environment

</details>

## Documentation

<a id="api-documentation"></a>
The documentation, at **<https://spire-studio.github.io/pyfe4ai/docs/>**, is
rebuilt on every push to `main`:
[Installation](https://spire-studio.github.io/pyfe4ai/docs/install.html) ·
[Quick start](https://spire-studio.github.io/pyfe4ai/docs/quickstart.html) ·
[Choosing a scheme](https://spire-studio.github.io/pyfe4ai/docs/choosing.html) ·
[Security & Status](https://spire-studio.github.io/pyfe4ai/docs/security.html) ·
[Configuration options](https://spire-studio.github.io/pyfe4ai/docs/configuration.html) ·
[Environment variables and the parameter cache](https://spire-studio.github.io/pyfe4ai/docs/environment.html) ·
[Threshold decryption and the ML adapter](https://spire-studio.github.io/pyfe4ai/docs/threshold_ml.html) ·
[Threads, processes and copies](https://spire-studio.github.io/pyfe4ai/docs/threading.html) ·
[Glossary](https://spire-studio.github.io/pyfe4ai/docs/glossary.html) ·
[Upgrading](https://spire-studio.github.io/pyfe4ai/docs/upgrading.html) ·
[API reference](https://spire-studio.github.io/pyfe4ai/docs/api/index.html).
To build it locally: `pip install -e ".[doc]"`, then `cd docs && make html`
(the pages land in `docs/_build/html/`).

## Disclaimer

PyFE4AI supports research and proof-of-concept implementations; it has
**not** undergone a security audit and **should not be used in production**
or wherever real-world security guarantees are required. Its implementations
are not hardened against side channels (timing, cache, power), the parameters
of the examples and tests are chosen for speed, not strength, and the
[parameter cache](https://spire-studio.github.io/pyfe4ai/docs/environment.html#the-parameter-cache)
is trusted: use a directory that nobody else can write to.

## Citing

If you use PyFE4AI in your research, please cite it:

```bibtex
@software{pyfe4ai2026,
  author  = {{Spire Studio}},
  title   = {{PyFE4AI}: Python-based Functional Encryption
             for {AI} Security and Privacy},
  year    = {2026},
  version = {1.0.1},
  license = {Apache-2.0},
  url     = {https://github.com/spire-studio/pyfe4ai}
}
```

Citation metadata is also in [`CITATION.cff`](https://github.com/spire-studio/pyfe4ai/blob/main/CITATION.cff) -- GitHub's
**"Cite this repository"** button in the sidebar gives APA and BibTeX.

## License

Apache License 2.0; see [`LICENSE`](https://github.com/spire-studio/pyfe4ai/blob/main/LICENSE). The licenses of the Rust crates
that the extension links are in [`NOTICE-THIRD-PARTY`](https://github.com/spire-studio/pyfe4ai/blob/main/NOTICE-THIRD-PARTY).

## Project Policies

- Contributing: [`CONTRIBUTING.md`](https://github.com/spire-studio/pyfe4ai/blob/main/CONTRIBUTING.md)
- Security reporting (privately, not in public issues): [`SECURITY.md`](https://github.com/spire-studio/pyfe4ai/blob/main/SECURITY.md)
- Code of conduct: [`CODE_OF_CONDUCT.md`](https://github.com/spire-studio/pyfe4ai/blob/main/CODE_OF_CONDUCT.md)
