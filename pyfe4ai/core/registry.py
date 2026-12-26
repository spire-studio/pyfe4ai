"""The registry of the schemes: one entry per scheme, the single source of
what the library records about it.

Every registered scheme has an id ``"family/variant"`` -- ``"sife/ddh"``,
``"mcfe/ring_lwe"``, ``"mcfe/ring_lwe_threshold"`` -- and a :class:`Scheme`
entry in :data:`SCHEMES` with

* its module and its classes: the key generator and the crypto class, named
  after the id (:func:`class_name`; imported on first use), and the config
  class of :mod:`pyfe4ai.core.config`;
* its kind (:data:`KINDS`): the family of parameters the security profiles
  size, and the reason the ``standard`` profile refuses it, if it does
  (:func:`pyfe4ai.core.config.resolve` applies both; the minima and presets
  of each kind are in :mod:`pyfe4ai.core.config`);
* its review status (:class:`SchemeStatus`);
* its capabilities (:data:`CAPABILITIES`).

The other tables of the library are derived from it: the status table
(:data:`pyfe4ai.core.status.SCHEME_STATUS`) with the README and
documentation tables rendered from it, the kinds of the security profiles
(:data:`pyfe4ai.core.profiles.SCHEME_KIND`), the schemes of the ML adapter
(:class:`pyfe4ai.ml.FESchemeWrapper`: classes, labels, the servers it runs,
the group variants) and the benchmark scripts. ``tests/api/test_registry.py``
checks the entries against the code.

:func:`create` builds a scheme's key generator by id and returns it with the
scheme's crypto class; :func:`get_scheme` and :func:`list_schemes` query the
registry. All three are exported by :mod:`pyfe4ai`::

    import pyfe4ai

    kg, MCFE = pyfe4ai.create("mcfe/ring_lwe", n=3, bound_x=10, bound_y=10)
    pyfe4ai.list_schemes("mcfe", capabilities="threshold")
    pyfe4ai.get_scheme("mcfe/ring_lwe").capabilities

**Class names.** The classes of a scheme are named after its id, one name
per class: ``Threshold`` or ``Decentralized`` for the variants with that
suffix, the family (``SIFE``, ``MIFE``, ``MCFE``, ``Quadratic``), then the
rest of the variant in CamelCase with its acronyms in capitals; the key
generator adds ``KeyGenerator``, the config class ``Config``:
``sife/ddh`` -- ``SIFEDDH``, ``SIFEDDHKeyGenerator``, ``SIFEDDHConfig``;
``mcfe/ring_lwe_threshold`` -- ``ThresholdMCFERingLWE``;
``mcfe/ddh_decentralized`` -- ``DecentralizedMCFEDDH``;
``mife/fh_multi_ipe_pairing`` -- ``MIFEFHMultiIPEPairing``;
``quadratic/miqfe`` -- ``QuadraticMIQFE``.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from pyfe4ai.core.exceptions import FEValidationError

# ---------------------------------------------------------------------------
# review status

REVIEWED = "reviewed"
EXPERIMENTAL = "experimental"
UNREVIEWED = "unreviewed"
KNOWN_INSECURE = "known-insecure"
#: The review status values, best first.
STATUSES = (REVIEWED, EXPERIMENTAL, UNREVIEWED, KNOWN_INSECURE)

FAITHFUL = "faithful"
ADAPTED = "adapted"
AD_HOC = "ad-hoc"
UNKNOWN = "unknown"
#: The fidelity values.
FIDELITIES = (FAITHFUL, ADAPTED, AD_HOC, UNKNOWN)


@dataclass(frozen=True)
class SchemeStatus:
    """Review status of one registered scheme.

    ``status``
        ``"reviewed"``: the implementation was checked against the cited
        construction and no security defect is known. ``"experimental"``:
        implemented and checked here, but either not covered by a published
        security argument as it stands (the construction, a step of the
        argument or the parameters are the project's own, the published
        argument does not cover the construction as printed, or the paper is
        a preprint), or published and proved with new code that was checked
        only within the project. ``"unreviewed"``: not yet checked against
        its paper; no defect is known, but none was looked for
        systematically either. ``"known-insecure"``: a concrete privacy defect is
        known (see ``issue``); the scheme computes correct results but must only
        be used for functionality or performance experiments: its key
        generators and crypto objects emit a
        :class:`~pyfe4ai.core.exceptions.FESecurityWarning`, and the
        ``standard`` security profile refuses it (its ``refused`` is derived
        from the issue, and the refusal is that of the other refused schemes,
        ``FEValidationError``).

    ``fidelity``
        ``"faithful"``: the published construction as written.
        ``"adapted"``: the published construction with documented deviations or
        extensions (see ``note``). ``"ad-hoc"``: a composition with no published
        construction behind it. ``"unknown"``: not assessed (the three
        ``ddh_ristretto255`` schemes); a scheme that is unreviewed can have any
        other fidelity.

    ``module`` is the scheme's module, ``reference`` the construction it
    implements. All schemes additionally share the caveats of the README
    (research prototype, toy default parameters, no side-channel hardening).
    """

    module: str
    status: str
    fidelity: str
    reference: str
    note: str = ""
    issue: str = ""


# ---------------------------------------------------------------------------
# kinds, capabilities and refusals

DL = "dl"
EC = "ec"
DCR = "dcr"
LWE = "lwe"
LWE_ABDP15 = "lwe_abdp15"
LWE_MATRIX = "lwe_matrix"
RING_LWE = "ring_lwe"
PAIRING = "pairing"
#: The kinds of scheme the security profiles size parameters for (see
#: :mod:`pyfe4ai.core.profiles`).
KINDS = {
    DL: "discrete log in a safe-prime group (DDH, Damgard / MDDH)",
    EC: "DDH over ristretto255 (a fixed group)",
    DCR: "decisional composite residuosity (Paillier)",
    LWE: "dense LWE without a public matrix (the ABMPSW20 MCFE family)",
    LWE_ABDP15: "LWE with a seeded public matrix (the ABDP15 IPFE)",
    LWE_MATRIX: "LWE with a public matrix, ALS16 (its identity-based forms, ACGU20 Sec. 4 and CT26 Sec. 5, and "
    "its key-policy attribute-based form, PD21 Sec. 4)",
    RING_LWE: "Ring-LWE",
    PAIRING: "asymmetric pairings",
}

LABELS = "labels"
THRESHOLD = "threshold"
DECENTRALIZED = "decentralized"
PAIRING_GROUP = "pairing"
ML_SERVERS = "ml_servers"
BINARY_CT = "binary_ct"
RNS = "rns"
ACCESS_CONTROL = "access_control"
DISTRIBUTED_KEYGEN = "distributed_keygen"
#: The capabilities a scheme may have, with what they mean. ``labels``,
#: ``threshold``, ``decentralized`` and ``pairing`` follow from the id and the
#: kind; the others are declared per scheme.
CAPABILITIES = {
    LABELS: "ciphertexts are bound to a label (the MCFE family); the scheme states whether its functional keys are too",
    THRESHOLD: "functional keys are shared among s servers; t partial decryptions decrypt "
    "(share_decrypt, combine_decrypt)",
    DECENTRALIZED: "the clients derive shares of each functional key, which the decryptor combines "
    "(derive_function_decryption_key_share, combine_function_decryption_key_share)",
    PAIRING_GROUP: "runs over a pairing group (pairing_group_param; BLS12-381 by default)",
    ML_SERVERS: "the ML adapter runs the parties of the multi-party protocol in-process, one process holding every "
    "party's secrets: the decryption servers of a threshold MCFE, the clients' key derivation of a decentralized one "
    "(pyfe4ai.ml: aggregate_gradients, prepare_aggregation); experimental, for experiments only: without the threshold "
    "or decentralization guarantee",
    BINARY_CT: "binary ciphertexts (crypto option ct_format='binary', or the public parameters' format)",
    RNS: "an RNS modulus, a product of NTT primes (key generator option ring_modulus='rns')",
    ACCESS_CONTROL: "the ciphertext or the key carries an access policy or an attribute set (from "
    "pyfe4ai.policy); decryption succeeds only if the attributes satisfy the policy, within the security "
    "proof of the scheme (see its note)",
    DISTRIBUTED_KEYGEN: "functional keys are issued jointly by key servers, none of which holds the master key after "
    "setup: t of s for sife/cp_ab_pairing (pyfe4ai.schemes.sife.cp_ab_pairing_keyissue), 2 tau + 1 of s for "
    "sife/kp_ab_pairing_adaptive (pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue); Dealer, KeyServer, "
    "KeyCombiner; experimental",
}
IDENTITY = "identity"
CAPABILITIES[IDENTITY] = (
    "identity-based: ciphertexts are made for an identity (a str) from the public parameters alone, and a functional "
    "key, issued for an identity, decrypts only the ciphertexts of that identity (encrypt(x, identity=...), "
    "credentials identity); the key generator holds every identity's keys (key escrow)"
)
BOUNDED_KEYS = "bounded_keys"
CAPABILITIES[BOUNDED_KEYS] = (
    "the key generator is stateful: every distinct function issued gets a slot of its own, up to max_keys slots in "
    "all; a ciphertext is encrypted to the slots that exist when it is made, so a key decrypts only ciphertexts made "
    "after its slot"
)

BOUNDED_COLLUSION = "bounded_collusion"
CAPABILITIES[BOUNDED_COLLUSION] = (
    "the key generator is stateless and issues any number of keys; security holds for a coalition of at most q keys "
    "(option q), as in GVW12, per coalition (one chosen independently of the key sets of other keys); a coalition of "
    "more keys may recover the data"
)

_REFUSED_TMIFE_LWE = (
    "read at the width sigma / (1 + 4 X sqrt(eta)) of its security "
    "reduction, the LWE of its flooding-enlarged q (stat_param 128) needs a dimension at the very "
    "end of the 128-bit table (5888 to 6144, a public matrix of 6.5 to 7.8*10^9 entries) for a few "
    "small bounds, e.g. X = Y in {1, 2, 3, 8, 10} at eta = 1, and beyond it for most others "
    "(X = Y = 4 to 6, X = Y >= 12, most eta >= 2; about 6500 for X = Y = 50); use "
    "mife/ddh_threshold, or mcfe/ring_lwe_threshold with labels"
)
_REFUSED_ALS16 = (
    "at a 128-bit dimension (lwe_n = 3328 to 4352 for X = Y <= 50, eta <= 10) its "
    "public matrix has 1 to 2*10^10 entries and every ciphertext m = 4 n log2 q = 2.9 to 4.5*10^6 "
    "coordinates of 219 to 258 bits (80 to 145 MB); use sife/fullysec_ring_lwe for adaptive "
    "security, or the Ring-LWE scheme of the same family"
)
_REFUSED_IB_LWE = (
    "toy only: at a 128-bit dimension (lwe_n = 2176 to 3328 for eta = 10 to 1000, X = Y = 16 to 255; "
    "ib_lwe_params.ib_lwe_standard_point) the trapdoor block G - Abar R of the public key, which no seed can "
    "replace, has 4.2 to 18 GB, every ciphertext 3.8 to 11 MB and every functional key 1 to 3.3 MB; "
    "use the identity directory of pyfe4ai.ac (one sife/fullysec_ring_lwe instance per identity)"
)
_REFUSED_IB_UNBOUNDED_LWE = (
    "toy only: with noise flooding at 2^-128 the LWE problem of its proof (q / chi of about 2^357) needs a "
    "dimension beyond the estimator table (n > 6144; ib_unbounded_lwe_params.ib_unbounded_lwe_standard_point), "
    "where the trapdoor blocks of the public key would hold more than 1.2 TB and a ciphertext more than 0.3 GB "
    "per coordinate; it also has no security proof (see docs/security.rst); use the identity directory of "
    "pyfe4ai.ac"
)
_REFUSED_KP_AB_LWE = (
    "toy only: with noise flooding at 2^-128 the LWE problem of its proof needs lwe_n of 5952 to 6144, the end "
    "of the estimator table, at depth 0 with small bounds, and a dimension beyond the table (n > 6144) with larger "
    "bounds and from depth 1 (kp_ab_lwe_params.kp_ab_lwe_standard_point); the trapdoor block of the public key would hold more than "
    "200 GB and a ciphertext more than 60 MB per label of the universe; use sife/kp_ab_pairing"
)
_REFUSED_DMCFE_PAILLIER = (
    "its key shares would be combined under a DCR modulus "
    "of more than 15000 bits; use mcfe/ddh_decentralized"
)

# ---------------------------------------------------------------------------
# class names

#: The family part of the class names.
FAMILIES = {"sife": "SIFE", "mife": "MIFE", "mcfe": "MCFE", "quadratic": "Quadratic"}
#: How each word of a variant is written in a class name.
_WORDS = {
    "ddh": "DDH", "lwe": "LWE", "ring": "Ring", "fullysec": "FullySec", "ristretto255": "Ristretto255",
    "dynamic": "Dynamic", "fh": "FH", "ipe": "IPE", "multi": "Multi", "part": "Part", "pairing": "Pairing",
    "paillier": "Paillier", "damgard": "Damgard", "quad": "Quad", "sgp": "SGP", "miqfe": "MIQFE",
    "cp": "CP", "kp": "KP", "ab": "AB", "per": "Per", "client": "Client",
}
# ACGU20 Sec. 3.2: the adaptively secure ciphertext-policy scheme
_WORDS["adaptive"] = "Adaptive"
# 1.1: the lattice identity-based IPFE
_WORDS["ib"] = "IB"
_WORDS["unbounded"] = "Unbounded"
# 0.6: the bounded-key family (circuit FE with a cap on the keys issued) and the word of its variant
FAMILIES["bcfe"] = "BCFE"
_WORDS["gc"] = "GC"
# 1.x: the multi-authority attribute-based IPFE
_WORDS["ma"] = "MA"
_WORDS["uipfe"] = "UIPFE"
_WORDS["mlkem"] = "MLKEM"
# the stateless bounded-collusion variants of the family (GVW12 Sec. 5; "adaptive" is above)
_WORDS["gvw12"] = "GVW12"
# the pairing identity-based IPFE of ET25 Sec. 5, proved in the random-oracle model
_WORDS["rom"] = "ROM"
_MODIFIERS = ("threshold", "decentralized")


def class_name(scheme: str, role: str = "") -> str:
    """The name of a class of *scheme* (``"family/variant"``): the crypto
    class for ``role=""``, else the name with *role* appended
    (``"KeyGenerator"``, ``"Config"``); see the module docstring.

    Raises:
        KeyError: For a family or a variant word without a spelling.
    """
    family, variant = scheme.split("/")
    words = variant.split("_")
    prefix = words.pop().capitalize() if words[-1] in _MODIFIERS else ""
    return prefix + FAMILIES[family] + "".join(_WORDS[w] for w in words) + role


# ---------------------------------------------------------------------------
# the entries


@dataclass(frozen=True)
class Scheme:
    """A registered scheme (see the module docstring).

    The classes are imported when first read: :attr:`key_generator`,
    :attr:`crypto`, :attr:`config`.
    """

    family: str
    variant: str
    #: The scheme's module.
    module: str
    #: See :data:`KINDS`.
    kind: str
    status: SchemeStatus
    #: See :data:`CAPABILITIES`.
    capabilities: frozenset
    #: Why the ``standard`` profile refuses the scheme; empty if it does not. A known-insecure scheme is refused, and
    #: its reason is derived from its issue (``_scheme``).
    refused: str = ""
    #: The group of a scheme that instantiates another variant of its family
    #: in a group of its own (the ML adapter's ``group`` option), such as
    #: ``ristretto255`` for ``ddh_ristretto255``.
    group: str | None = None
    #: The variant that such a scheme instantiates (``ddh`` for
    #: ``ddh_ristretto255``).
    instance_of: str | None = None

    @property
    def id(self) -> str:
        """``"family/variant"``."""
        return "{}/{}".format(self.family, self.variant)

    @property
    def key(self) -> tuple[str, str]:
        """``(family, variant)``, the key of the derived tables."""
        return self.family, self.variant

    @property
    def crypto_name(self) -> str:
        return class_name(self.id)

    @property
    def key_generator_name(self) -> str:
        return class_name(self.id, "KeyGenerator")

    @property
    def config_name(self) -> str:
        return class_name(self.id, "Config")

    @property
    def key_generator(self) -> type:
        """The key generator class (imports the module)."""
        return getattr(importlib.import_module(self.module), self.key_generator_name)

    @property
    def crypto(self) -> type:
        """The crypto class, whose objects encrypt, decrypt or serve (imports the module)."""
        return getattr(importlib.import_module(self.module), self.crypto_name)

    @property
    def config(self) -> type:
        """The config class (:mod:`pyfe4ai.core.config`)."""
        from pyfe4ai.core import config

        return config.config_class(self.key)

    def has(self, *capabilities: str) -> bool:
        """Whether the scheme has every one of *capabilities*.

        Raises:
            FEValidationError: For a name not in :data:`CAPABILITIES`.
        """
        return set(_capabilities(capabilities)) <= self.capabilities


_S = "pyfe4ai.schemes."


def _scheme(scheme_id: str, kind: str, status: str, fidelity: str, reference: str, *, note: str = "",
            issue: str = "", module: str | None = None, capabilities: Iterable[str] = (), refused: str = "",
            group: str | None = None, instance_of: str | None = None) -> Scheme:
    family, variant = scheme_id.split("/")
    if status == KNOWN_INSECURE:
        # the standard profile is for security: it refuses a scheme that is known to be insecure, for the reason that
        # makes it so, which is derived here (one mechanism: the refusal, and the tables that read ``refused``)
        if not issue:
            raise ValueError("{}: a known-insecure scheme needs its issue".format(scheme_id))
        if refused:
            raise ValueError("{}: the refusal of a known-insecure scheme is derived from its issue".format(scheme_id))
        refused = "known to be insecure: " + issue
    module = _S + (module or "{}.{}".format(family, variant))
    caps = set(capabilities)
    if family == "mcfe":
        caps.add(LABELS)
    if variant.endswith("_threshold"):
        caps.add(THRESHOLD)
    if variant.endswith("_decentralized"):
        caps.add(DECENTRALIZED)
    if kind == PAIRING:
        caps.add(PAIRING_GROUP)
    return Scheme(
        family, variant, module, kind, SchemeStatus(module, status, fidelity, reference, note=note, issue=issue),
        frozenset(caps), refused=refused, group=group, instance_of=instance_of,
    )


_FH_IPE_NOTE = (
    "FH-IPFE = ACFGU18 Fig. 12 (n = 1, SXDH) with LV16 padding; asymmetric "
    "pairing (default BLS12-381); keys carry a random id, never a digest of y"
)
_FIG14_NOTE = (
    "MCFE2 = ABMPSW20 (HAL) Fig. 3 (DCR); the zero-sum MCFE2 keys (pairwise masks) "
    "are sampled in-process; static corruption only (the model of Thm. 38 of the HAL "
    "version of ABMPSW20)"
)
#: ACFGU18 Thm. 3 composes a many-AD-IND IPFE; with a selectively secure one in the slots.
_SEL_ANALOGUE = (
    "so the guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state this analogue)"
)

_R255_NOTE = (
    "ristretto255 (RFC 9496, about 126-bit security: Pollard rho in a group of order 2^252) "
    "instead of a 3072-bit Z_p^* subgroup; {}group arithmetic in Rust (curve25519-dalek) "
    "with the native extension, else in pure Python and not constant-time; new code, "
    "not yet reviewed"
)

#: Every registered scheme, in the order of the tables derived from them.
#:
#: :meta hide-value:
SCHEMES: tuple[Scheme, ...] = (
    # --- single-input -------------------------------------------------------
    _scheme(
        "sife/ddh", DL, REVIEWED, FAITHFUL, "ABDP15 Construction 1 (DDH)",
        note="signed x, y; decryption bound dlog_bound (default 10^(precision + 2))",
    ),
    _scheme(
        "sife/ddh_ristretto255", EC, UNREVIEWED, UNKNOWN, "ABDP15 Construction 1 (DDH) in ristretto255",
        note=_R255_NOTE.format(""),
        group="ristretto255", instance_of="ddh",
    ),
    _scheme(
        "sife/lwe", LWE_ABDP15, REVIEWED, ADAPTED, "ABDP15 full version (ePrint 2015/017), LWE",
        note="the LWE instantiation as revised in the full version (no r-ary "
        "decomposition); its selective IND-CPA proof is the full version's Thm. 4.4 "
        "with Thms. 6.6 and 6.7 (Bourse 2017 Thm. 4.3.5 with 8.2.2, 8.2.3, 8.3.2), "
        "not PKC Thm. 2, which does not cover noisy "
        "LWE keys; it reduces to LWE with errors sigma / (1 + 2X sqrt(eta)), the width "
        "standard reads the 128-bit table at; signed X/Y-bounded inputs with centred "
        "decoding; GoFE parameter recipe; pk noise E <- D_{Z,sigma_q} exactly (FACCT) under "
        "standard, the library-wide sampler under toy; A expanded from a public seed (SHAKE-128)",
    ),
    _scheme(
        "sife/paillier", DCR, REVIEWED, FAITHFUL, "ALS16 (DCR)",
        note="D_{Z,sigma} realised as a high-precision rounded Gaussian",
    ),
    _scheme(
        "sife/damgard", DL, REVIEWED, FAITHFUL, "ALS16 DDH (ACFGU18 Fig. 7, k = 1)",
        note="h = g^a with a discarded",
        module="sife.damgard_ddh",
    ),
    _scheme(
        "sife/ring_lwe", RING_LWE, REVIEWED, ADAPTED, "BMMS21 Sec. 4 (selective) + Remark 1 batching",
        note="signed messages and weights (p = 2lXY + 2, centred decoding); widths "
        "from the Sec. 4.2 constraints (the paper's Table 1 misses its smoothing "
        "conditions); one ciphertext packs up to ring_n vectors, covered by sigma1 times sqrt(min(eta - 1, "
        "ring_n)) for eta >= 3 (unchanged for eta <= 2; this project's derivation of the packed case, Remark 1 "
        "gives none); single NTT prime q; "
        "ring_n defaults to the toy value 32",
    ),
    _scheme(
        "sife/fullysec_ring_lwe", RING_LWE, REVIEWED, ADAPTED, "BMMS21 Sec. 5 (adaptive)",
        note="m >= 5 key polynomials instead of m = 3, which admits no modulus under "
        "the paper's App. C.1 constraints (sigma' >= q^(2/m) from Ring-LHL); signed "
        "inputs (p = 2lXY + 2, leveraging over (2X+1)^(2l)); one vector per ciphertext. "
        "Experimental: ndarray_layout = \"packed\" (up to ring_n vectors per ciphertext, "
        "leveraging over the span of the differences) rests on this project's own "
        "argument, independently checked, not externally reviewed",
    ),
    _scheme(
        "sife/fullysec_lwe", LWE_MATRIX, REVIEWED, ADAPTED, "ALS16 LWE (ACFGU18 Fig. 8)",
        note="signed inputs (K = 2 eta X Y + 1, centred decoding); GoFE parameter "
        "recipe with m = 4 n log2 q (ALS16 Theorem 2); D_{Z,sigma} realised as a "
        "rounded Gaussian",
        refused=_REFUSED_ALS16,
    ),
    _scheme(
        "sife/ib_lwe", LWE_MATRIX, EXPERIMENTAL, ADAPTED, "ACGU20 Sec. 4 (Fig. 11): GPV IBE + ALS (WFL19)",
        note="identity-based IPFE from LWE, AD-IND in the random-oracle model (ACGU20 Thm. 4.10, loss Q^2), toy "
        "parameters only; MP12 computational trapdoor, Klein gadget sampling and convolution perturbation "
        "(pyfe4ai.primitives.lattice.trapdoor) with a constant-time arbitrary-centre sampler; Z_id derived from "
        "a PRF key of the master key, so every key of an identity uses the same Z_id; widths and min-entropy by "
        "the project's own estimate (ib_lwe_params); identity in the ciphertext unless "
        "anonymous=True",
        refused=_REFUSED_IB_LWE,
    ),
    _scheme(
        "sife/ib_unbounded_lwe", LWE_MATRIX, EXPERIMENTAL, ADAPTED,
        "CT26 Sec. 5 (Pi_3, strict): identity-based unbounded IPFE, preprint",
        note="identity-based IPFE from LWE for vectors of any length up to max_length, standard model, no security "
        "proof (the published security argument does not cover the construction as printed; the authors were "
        "notified on 2026-12-21); explicit constants for the O(.) and lambda^omega(1) of "
        "the paper, MP12 computational trapdoors padded to the leftover-hash bound, the Lemma A.4 width for the "
        "inner ALS layer (ib_unbounded_lwe_params); identities hashed to 256 bits; the coins of the keys derived "
        "from a PRF key of the master key; toy parameters only; ciphertexts name their identity",
        refused=_REFUSED_IB_UNBOUNDED_LWE,
    ),
    _scheme(
        "sife/kp_ab_lwe", LWE_MATRIX, EXPERIMENTAL, ADAPTED,
        "PD21 Sec. 4 (BGG+14 + ALS): key-policy attribute-based IPFE, LATINCRYPT 2021",
        note="key-policy attribute-based IPFE from LWE; the published security argument (PD21 Thm. 6) does not "
        "cover the construction as printed (the authors were notified on 2026-12-21); "
        "by the project's own argument co-selective for one policy that accepts the challenge labels and any "
        "number of its keys, keys of two or more such policies outside it; MP12 computational trapdoor with "
        "uniform padding columns for the leftover-hash steps; "
        "monotone formulas of pyfe4ai.policy compiled to and/or circuits of depth <= max_depth over a fixed "
        "universe; R_f derived from a PRF key and B_f; noise widths in kp_ab_lwe_params; toy parameters only; "
        "ciphertexts carry their labels",
        refused=_REFUSED_KP_AB_LWE, capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "sife/ddh_dynamic", DL, REVIEWED, ADAPTED, "ABDP15 Construction 1, variable length",
        note="vectors of length <= eta handled as zero padding (prefix keys, truncated "
        "ciphertexts)",
    ),
    _scheme(
        "sife/fh_ipe_pairing", PAIRING, REVIEWED, ADAPTED, "KLMMRW18 Sec. 3",
        note="vectors padded to (x, 1, 0) / (y, 0, 1), so eta = 1 and zero vectors are "
        "safe; keys in G1, ciphertexts in G2; generic bilinear group model; the "
        "encryption key is master-secret equivalent",
    ),
    _scheme(
        "sife/part_fh_ipe_pairing", PAIRING, REVIEWED, ADAPTED, "Gay20 Fig. 8 (CPA, k = 1)",
        note="M is a random full-rank public matrix (subspace_dim < eta, default 1), "
        "published with V^T M in the clear; keys leak M^T y, which for small "
        "eta - subspace_dim often determines a bounded y; public Enc needs bounded "
        "t; Enc' is run by the key generator; no QANIZK",
    ),
    _scheme(
        "sife/cp_ab_pairing", PAIRING, REVIEWED, ADAPTED, "ACGU20 Sec. 3.1 Fig. 1 + App. B.2 (read-once MSP)",
        note="selective (SEL-SIM, one challenge ciphertext); ciphertexts malleable, not authenticated; "
        "a = (1, a2) for the paper's (a, 1); rows of attributes outside the policy are omitted; a repeated "
        "attribute takes copies (max_copies); the Decode of App. B.2 with its sign corrected",
        capabilities=(ACCESS_CONTROL, DISTRIBUTED_KEYGEN),
    ),
    _scheme(
        "sife/kp_ab_pairing", PAIRING, REVIEWED, FAITHFUL, "NPP22 Sec. 4 Fig. 1 (selective version)",
        note="selective version (the paper proves the adaptive one, Thm. 7, and gives no proof of this one); "
        "ciphertexts malleable, not authenticated; attributes hashed to Z_q; "
        "[y]_2 is computed by the decryptor, not sent in the key",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "sife/cp_ab_pairing_adaptive", PAIRING, EXPERIMENTAL, ADAPTED,
        "ACGU20 Sec. 3.2 Fig. 7 + App. C.4 (read-once MSP)",
        note="adaptive IND (Thm. 3.6: one challenge ciphertext, several by a hybrid; no simulation security); a "
        "defect of the published construction is known (the details will be published once the authors have been "
        "notified); ciphertexts "
        "not authenticated (CPA) and re-randomisable; ciphertexts of 2 + 3 eta (rows + 1) elements of G1 and public parameters "
        "linear in eta (max_columns + universe slots), so for small eta; rows of attributes outside the policy "
        "omitted; a repeated attribute takes copies (max_copies); msk kept as the scalars b, W_i b; the discrete log "
        "of a decryption has a base of its own (eta bound_x bound_y up to 2^36); no threshold key issuance",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "sife/kp_ab_pairing_adaptive", PAIRING, EXPERIMENTAL, FAITHFUL,
        "NPP22 Sec. 4 Fig. 1 with the boxed components (adaptive)",
        note="the version that NPP22 Thm. 7 proves adaptively IND-CPA from SXDH (one challenge ciphertext, several by "
        "a hybrid); bases of dimension eta + 7 and eta + 3, so ciphertexts, keys and decryption grow with eta per label "
        "and per row: for small eta; a label on several rows of a policy takes one copy per row (max_copies, default "
        "1); only the first three rows of each basis "
        "are drawn, with their joint distribution in a random dual pair; ciphertexts malleable, not authenticated; "
        "attributes (label, copy) hashed to Z_q; [y]_2 computed by the decryptor; threshold key issuance by 2 tau + 1 "
        "of s key servers (tau corrupted tolerated, no t-of-s: the key is quadratic in the master key and the "
        "randomness)",
        capabilities=(ACCESS_CONTROL, DISTRIBUTED_KEYGEN),
    ),
    _scheme(
        "sife/ma_ab_pairing", PAIRING, EXPERIMENTAL, ADAPTED,
        "DP23 Sec. 5 (small universe) with the repair of Wan26 App. A.3 (Thm. 4)",
        note="DP23 as published is broken (Wan26); this is Wang's repair, from a preprint, its proof re-derived "
        "here, not peer reviewed; static security only (corruption, policy, challenge and every key request fixed "
        "first), random oracles, asymmetric DBDH; the identity is (gid, u), both inputs of H3, so keys for two u of "
        "one gid do not combine; the index list is fixed to (1, ..., eta) and H3 takes it too; one attribute per authority, once in a policy; ciphertexts of eta (1 + l d) GT "
        "elements, not for FL; malleable, not authenticated; BLS12-381 only",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "sife/ib_pairing", PAIRING, EXPERIMENTAL, ADAPTED,
        "ET25 Sec. 3 (IND-to-SIM) over ACGU20 Sec. 3.2 Fig. 7 with the encoding of App. C.1",
        note="identity-based IPFE, AD-SIM for one challenge ciphertext in the standard model from SXDH and a PRF "
        "(ET25 Thm. 1 over ACGU20 Thm. 3.6, the scheme of ET25 Sec. 1.2 and Table 1, which state an O(Q) loss; with "
        "identities hashed to Z_p, Adv <= Adv_PRF + Adv_CR(identity map) + Adv_DDH(G1) + 4 Q Adv_DDH(G2) + (Q + 2) / p "
        "for Q keys); Fig. 7 in "
        "dimension eta + 1, encrypting (x, 0), keys for (y, <r_id, y>) with r_id from a PRF; the composition needs "
        "App. C.1 to meet Def. 3.5 over all of Z_p with w0 revealed (checked here; the papers do not state it); "
        "identities mapped to Z_p by SHAKE-256; ciphertexts of 2 + 3 (eta + 1) elements of G1 and public parameters "
        "linear in eta; the discrete log of a decryption has a base of its own (eta bound_x bound_y up to 2^36); "
        "malleable, not authenticated, naming their identity (not anonymous); key escrow",
        capabilities=(IDENTITY,),
    ),
    _scheme(
        "sife/ib_pairing_rom", PAIRING, EXPERIMENTAL, ADAPTED, "ET25 Sec. 5 (Pi_DBDH) in a type-3 group",
        note="identity-based IPFE, AD-SIM for one challenge ciphertext in the random-oracle model, tight (ET25 Thm. 3: "
        "Adv <= Adv_PRF + Adv_DBDH, up to negligible terms); moved from the paper's symmetric group to BLS12-381 with "
        "H(id), h2 and the keys in G1 and g2^s, h1 in G2, which needs DBDH-a12 (given g1, g2, g1^a, g2^a, g1^b, g2^c, "
        "e(g1, g2)^(abc) is pseudorandom; our assumption, implied by DBDH with every exponent in both groups); one RFC 9380 "
        "hash_to_curve per coordinate of H(id) (coordinates with known relations would leak x without a key); keys "
        "deterministic per identity and y (r_id from a PRF); ciphertexts of one G2 and eta + 1 GT elements, "
        "malleable, not authenticated, naming their identity (not anonymous); key escrow; BLS12-381 only",
        capabilities=(IDENTITY,),
    ),
    # --- multi-input --------------------------------------------------------
    _scheme(
        "mife/ddh", DL, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ABDP15 (DDH)",
        note="ACFGU18 instantiates Fig. 4 with ALS16; here the selectively secure "
        "ABDP15 IPFE in every slot, so the guarantee is the selective analogue of "
        "ACFGU18 Thm. 3 (which assumes a many-AD-IND IPFE; the paper does not state "
        "this analogue)",
    ),
    _scheme(
        "mife/ddh_ristretto255", EC, UNREVIEWED, UNKNOWN, "ACFGU18 Fig. 4 + ABDP15 (DDH) in ristretto255",
        note=_R255_NOTE.format("") + "; the ABDP15 IPFE of every slot is selectively secure, " + _SEL_ANALOGUE,
        group="ristretto255", instance_of="ddh",
    ),
    _scheme(
        "mife/lwe", LWE_ABDP15, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ABDP15 (LWE)",
        note="ACFGU18 instantiates Fig. 4 with ALS16; here the selectively secure "
        "ABDP15 IPFE (same two-step decryption; full-version proof, see sife/lwe), so the "
        "guarantee is the selective analogue of ACFGU18 Thm. 3 (which assumes a many-AD-IND "
        "IPFE; the paper does not state this analogue), with "
        "parameters for dimension n * eta (footnote 14); the slot challenges of the "
        "ACFGU18 reduction differ by up to 4X, so standard reads the 128-bit table at "
        "sigma / (1 + 4X sqrt(eta)); slots share A, expanded from a public seed (SHAKE-128); "
        "pk noise exact (FACCT) under standard",
    ),
    _scheme(
        "mife/paillier", DCR, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ALS16 (DCR, Fig. 9)",
        note="slots share N and g; D_{Z,sigma} realised as a high-precision rounded Gaussian",
    ),
    _scheme(
        "mife/damgard", DL, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ALS16 (DDH, Fig. 7)",
        note="slots share the group and h (the matrix A of Fig. 7)",
        module="mife.damgard_ddh",
    ),
    _scheme(
        "mife/ring_lwe", RING_LWE, REVIEWED, ADAPTED, "BMMS21 Sec. 6 MIFE-compiler (ACFGU18)",
        note="slots share a; parameters sized for dimension n * eta, with the Sec. 4.2 "
        "widths for bound 3X (ACFGU18 Fig. 4, footnote 12) and sigma1 times a packing factor for "
        "ciphertexts of up to ring_n vectors; the IPFE of every slot (BMMS21 "
        "Sec. 4) is selectively secure, " + _SEL_ANALOGUE,
        capabilities=(BINARY_CT, RNS,),
    ),
    _scheme(
        "mife/fullysec_lwe", LWE_MATRIX, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ALS16 (LWE, Fig. 8)",
        note="slots share A; parameters derived for dimension n * eta and bound 3X "
        "(ACFGU18 footnote 14), m = 4 n log2 q",
        refused=_REFUSED_ALS16,
    ),
    _scheme(
        "mife/fh_ipe_pairing", PAIRING, REVIEWED, ADAPTED, "ACFGU18 Fig. 18 (Fig. 12 over Fig. 7, k = 1)",
        note="one r per key shared by all slots; per-slot FH-IPFE as in mcfe/fh_ipe "
        "(LV16 padding of App. B); asymmetric pairing (default BLS12-381); keys carry "
        "a random id, never a digest of y",
    ),
    _scheme(
        "mife/fh_multi_ipe_pairing", PAIRING, REVIEWED, ADAPTED, "DOT18 Sec. 3.1 (bounded, k-LIN, k = sec_level)",
        note="n >= 2 enforced (zero sharing r_i); no Remark B.1 SKE layer, so hiding "
        "assumes every slot contributes a ciphertext; slot i's client holds B^_i and "
        "can decode its own slot of a key; keys are group elements only, "
        "decryption does not need y",
    ),
    _scheme(
        "mife/ab_uipfe_pairing", PAIRING, EXPERIMENTAL, FAITHFUL,
        "DMPT25 App. A.1.1 (weak MI-AB-UIPFE) over Sec. 5.1 with the slotted IPFE of LL20 App. A Constr. 52; k = 1",
        note="no labels: a key holder combines any ciphertexts of a slot (not for FL: it reads the change of a "
        "client's input between rounds); Thm. 10 (security against legitimate keys, a proof sketch); the published "
        "security argument does not cover the construction as printed (the details will be published once the "
        "authors have been notified); App. A.2 (any keys) not implemented; no ndarray helpers",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "mife/ddh_threshold", DL, REVIEWED, ADAPTED, "ACFGU18 Fig. 4 + ABDP15 + Shamir (TAPFed setting)",
        note="the functional key (d_i, z) is Shamir-shared mod q; any t servers "
        "interpolate in the exponent (threshold-ElGamal style), as mcfe/ddh_threshold; the "
        "ABDP15 IPFE of every slot is selectively secure, " + _SEL_ANALOGUE + "; the threshold layer rests on the standard simulation of partial decryptions (static corruption of fewer than t servers, honest-but-curious) and has no proof of correctness or robustness; the theorem of TAPFed (Thm. 1) is about another construction",
    ),
    _scheme(
        "mife/lwe_threshold", LWE_ABDP15, EXPERIMENTAL, AD_HOC, "MIFE-LWE + replicated / Shamir sharing + smudging",
        note="MIFE layer as published; the threshold layer (statistical flooding, "
        "derandomised noise, enlarged q, clients' HMAC tags on ciphertexts so that "
        "servers only decrypt ciphertexts made by the clients, replicated key sharing "
        "for t < s, where Shamir shares let partials reveal the decryption noise "
        "modulo small integers) is our own"
        "; the opt-in sharing='replicated-seeded' expands all key pieces but one from "
        "secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 "
        "keyed by the seeds as a PRF); full replicated sharing stays the default for t < s"
        "; standard refuses it (at the reduction width of mife/lwe it needs the very end of the 128-bit "
        "table, 5888 to 6144, for a few small bounds and more for most others)",
        refused=_REFUSED_TMIFE_LWE,
    ),
    _scheme(
        "mife/cp_ab_pairing", PAIRING, EXPERIMENTAL, ADAPTED,
        "ACGU20 Sec. 6 Fig. 13 over Sec. 3.1 Fig. 1 + App. B.2 (sife/cp_ab_pairing)",
        note="selective IND (Thm. 6.3 with the SEL-SIM of Thm. 3.2; the paper writes out the adaptive proof only, and "
        "Sec. 3.2 lacks the fixed decryption base and the Add that the transformation needs), only when every honest "
        "slot of a key has a ciphertext; one policy per slot, "
        "fixed at setup; KeyGen refuses attributes that fail a slot's policy (Fig. 13); private-key encryption per "
        "slot (the pad u_j); no labels: a key opens every combination of its slots' ciphertexts, so ciphertexts of "
        "different rounds mix and the difference of a client's inputs leaks -- not for federated aggregation "
        "(the ML adapter refuses MIFE for it); slots share g1, g2; ciphertexts malleable, not authenticated",
        capabilities=(ACCESS_CONTROL,),
    ),
    # --- multi-client -------------------------------------------------------
    _scheme(
        "mcfe/ddh", DL, REVIEWED, FAITHFUL, "CDGPP18",
    ),
    _scheme(
        "mcfe/ddh_ristretto255", EC, UNREVIEWED, UNKNOWN, "CDGPP18 in ristretto255",
        note=_R255_NOTE.format("labels hashed with RFC 9380 hash_to_ristretto255; "),
        group="ristretto255", instance_of="ddh",
    ),
    _scheme(
        "mcfe/lwe", LWE, REVIEWED, ADAPTED, "ABMPSW20 (HAL) Fig. 4, selective parameters",
        note="signed messages and weights (K = 2nXY + 1, centred decoding); "
        "t <- D_{Z,sigma_t} exactly (FACCT) by default, rounded selectable under toy",
    ),
    _scheme(
        "mcfe/paillier", DCR, REVIEWED, FAITHFUL, "ABMPSW20 (HAL) Fig. 3",
        note="D_{Z,sigma} realised as a high-precision rounded Gaussian",
    ),
    _scheme(
        "mcfe/damgard", DL, REVIEWED, FAITHFUL, "ABMPSW20 (HAL) Fig. 2 (D_k-MDDH)",
        note="k = mddh_k (default 1, where it equals CDGPP18)",
        module="mcfe.damgard_ddh",
    ),
    _scheme(
        "mcfe/ring_lwe", RING_LWE, REVIEWED, ADAPTED, "BMMS21 Sec. 6 MCFE-compiler (identity-based)",
        note="functional keys are bound to a label; ndarray values are packed into "
        "one ciphertext per chunk, each chunk with its own label pad; parameters as "
        "mife/ring_lwe (widths for bound 3X) without its packing factor",
        capabilities=(BINARY_CT, RNS,),
    ),
    _scheme(
        "mcfe/fullysec_lwe", LWE, REVIEWED, ADAPTED, "ABMPSW20 (HAL) Fig. 4, adaptive parameters",
        note="signed messages and weights (K = 2nXY + 1, centred decoding); "
        "t <- D_{Z,sigma_t} exactly (FACCT) by default, rounded selectable under toy; m0 grows with n log2(2X + 1)",
    ),
    _scheme(
        "mcfe/fh_multi_ipe_pairing", PAIRING, REVIEWED, ADAPTED, "AGT21b Sec. 4.2, Fig. 1 (Sec. 6.2 of the full version; as recapped in NPS24 Sec. 2)",
        note=_FH_IPE_NOTE,
    ),
    _scheme(
        "mcfe/fh_multi_ipe_pairing_threshold", PAIRING, EXPERIMENTAL, AD_HOC, "AGT21b FH-MCFE + Shamir",
        note="FH-MCFE layer as published; the key exponents Shamir-shared in the "
        "exponent ([e^(k)]_2, [z^(k)]_T), partial decryptions in G_T and labelled, "
        "client-tagged ciphertexts are our own; " + _FH_IPE_NOTE,
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/fh_multi_ipe_pairing_decentralized", PAIRING, REVIEWED, ADAPTED, "NPS24 Fig. 1 (selective FH-DMCFE)",
        note="explicit tag-f, each client's key depends on (tag-f, y_i) only and is "
        "derived deterministically; one key per client and tag-f (enforced per client "
        "object); " + _FH_IPE_NOTE,
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/ddh_threshold", DL, REVIEWED, ADAPTED, "CDGPP18 + Shamir (TAPFed setting)",
        note="the aggregated key is Shamir-shared; any t servers interpolate in the "
        "exponent (threshold-ElGamal style); the threshold layer rests on the standard simulation of partial decryptions (static corruption of fewer than t servers, honest-but-curious) and has no proof of correctness or robustness; the theorem of TAPFed (Thm. 1) is about another construction",
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/ddh_decentralized", DL, EXPERIMENTAL, AD_HOC, "ABMPSW20 (HAL) Fig. 14 (MCFE1 = CDGPP18) + carry mask",
        note="Fig. 14 is stated for MCFEs without a discrete log in decryption; "
        "contributions are reduced mod q and masked by q rho_i (rho_i from a per-client "
        "key and H(y)) so that the carry of their sum stays hidden -- our own argument; "
        + _FIG14_NOTE,
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/lwe_threshold", LWE, EXPERIMENTAL, AD_HOC, "ABMPSW20 (HAL) Fig. 4 + replicated / Shamir sharing + flooding",
        note="MCFE layer as published; the threshold layer (replicated key sharing "
        "for t < s, Shamir for t = s) and its LWE-based flooding argument are our "
        "own (see the module docstring)"
        "; the opt-in sharing='replicated-seeded' expands all key pieces but one from "
        "secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 "
        "keyed by the seeds as a PRF); full replicated sharing stays the default for t < s",
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/lwe_decentralized", LWE, EXPERIMENTAL, AD_HOC, "ABMPSW20 (HAL) Fig. 14 (MCFE1 = Fig. 4) + carry mask",
        note="selective parameters, as mcfe/lwe; the uniform part s of each contribution is reduced mod q and "
        "masked by q rho_i (rho_i from a per-client key and H(y)) so that the carry of its integer sum stays "
        "hidden, the short part t is sent over Z -- our own argument (the shares then tell no more than the "
        "functional key mod q of mcfe/lwe, up to the PRF of the mask keys and 2^-stat_param); " + _FIG14_NOTE,
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/ring_lwe_threshold", RING_LWE, EXPERIMENTAL, AD_HOC, "BMMS21 identity-based MCFE + replicated / Shamir sharing + smudging",
        note="MCFE layer as published; the threshold layer (statistical flooding, "
        "derandomised noise, enlarged q, clients' HMAC tags on ciphertexts, "
        "replicated key sharing for t < s, where Shamir shares let partials reveal "
        "the decryption noise modulo small integers) is our own"
        "; the opt-in sharing='replicated-seeded' expands all key pieces but one from "
        "secret 256-bit seeds and hides the key shares only computationally (SHAKE-256 "
        "keyed by the seeds as a PRF); full replicated sharing stays the default for t < s"
        "; by default binary ciphertexts (format 2: ct0 cut to the batch length and every value strictly below q, tags over the parameters' digest and the bytes, binary partials and key shares), an RNS modulus (q a product of at least three NTT primes, each above s) and split key shares (sk_y once per weights, the label terms per round); ct_format='json', ring_modulus='prime' and key_shares='full' select the formats of earlier versions",
        capabilities=(ML_SERVERS, BINARY_CT, RNS,),
    ),
    _scheme(
        "mcfe/ring_lwe_decentralized", RING_LWE, REVIEWED, ADAPTED, "BMMS21 Sec. 6 identity-based DMCFE (ABKW19 + GDSum)",
        note="GDSum realised as pairwise PRF zero-sum masks (its full specification "
        "is only in the ePrint version); pairwise secrets sampled in-process",
        capabilities=(ML_SERVERS, BINARY_CT, RNS,),
    ),
    _scheme(
        "mcfe/paillier_decentralized", DCR, REVIEWED, ADAPTED, "ABMPSW20 (HAL) Fig. 14 (MCFE1 = Fig. 3)",
        note=_FIG14_NOTE,
        refused=_REFUSED_DMCFE_PAILLIER,
        capabilities=(ML_SERVERS,),
    ),
    _scheme(
        "mcfe/kp_ab_pairing", PAIRING, KNOWN_INSECURE, FAITHFUL, "NPP22 Sec. 5.2 Fig. 3",
        note="random oracle (tags hash to G1); one attribute set per tag, shared by all clients; one ciphertext "
        "per client and tag; every client must encrypt, no all-or-nothing layer (Remark 10); ciphertexts not "
        "authenticated; a key covers every tag; kept for functionality and performance experiments",
        issue="a privacy defect of the published construction is known; the authors were notified on 2026-12-21",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "mcfe/kp_ab_pairing_per_client", PAIRING, KNOWN_INSECURE, ADAPTED, "NPP22 Sec. 5.4",
        note="each client has its own attribute set and the tag alone is hashed; a fifth dimension of H_i; the msk "
        "also holds h*_{i,5}, which the paper's list omits; kept for functionality and performance experiments",
        issue="privacy defects of the published construction are known; the authors were notified on 2026-12-21",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "mcfe/ab_uipfe_pairing", PAIRING, EXPERIMENTAL, FAITHFUL,
        "DMPT25 Sec. 6.1 (over Sec. 5.1, Sec. 4.1) with the slotted IPFE of LL20 App. A Constr. 52; k = mbar = 1",
        note="selective IND (Thm. 8), standard model (SXDH and a PRF); the published security argument does not "
        "cover the construction as printed (the details will be published once the authors have been notified); "
        "per-client attribute sets, each must satisfy the policy; every client must encrypt (the masks sum to zero "
        "over all clients); one ciphertext per client and label (a client's crypto object refuses a second); a "
        "key covers every label; ciphertexts not authenticated; 41 G1 per coordinate and 15 per attribute, 41 G2 "
        "per weighted index and 15 per policy row and client",
        capabilities=(ACCESS_CONTROL,),
    ),
    _scheme(
        "mcfe/uipfe_pairing_decentralized", PAIRING, EXPERIMENTAL, FAITHFUL,
        "DMPT25 Sec. 7.1 (DD-UIPFE) over Sec. 4.1, LL20 App. A Constr. 52, the AoNE of CDSGPP20 Sec. 5.2 and a DH NIKE; "
        "k = m = 1",
        note="dynamic decentralized: no functional-key authority, but the setup that makes every party's keys is a "
        "trusted dealer; user sets chosen per key and per ciphertext among the parties registered at setup (no join "
        "after setup); the published security argument does not cover the construction as printed (the details "
        "will be published once the authors have been notified); checked within the project with every ciphertext "
        "before any key (keys first not covered); random oracles (hash of the key mask to G2, of the AoNE to G1); "
        "one ciphertext per party and (U, L); AoNE shares checked as BLS signatures on their tags, payloads "
        "malleable; 20 G1 per coordinate, 20 G2 per weighted index",
    ),
    # --- quadratic ----------------------------------------------------------
    _scheme(
        "quadratic/quad", PAIRING, REVIEWED, ADAPTED, "Gay20 Fig. 4 over Fig. 8 (CPA)",
        note="signed inputs (discrete log in [-n m B^3, n m B^3]); CPA variant "
        "(no QANIZK); asymmetric pairing (default BLS12-381)",
    ),
    _scheme(
        "quadratic/sgp", PAIRING, REVIEWED, ADAPTED, "DSGPP18 Fig. 2",
        note="public key pk = (g1^s, g2^t) as in the paper; signed inputs with one "
        "bound B for x, y and F (discrete log in [-n^2 B^3, n^2 B^3]); generic "
        "bilinear group model",
    ),
    _scheme(
        "quadratic/miqfe", PAIRING, REVIEWED, ADAPTED, "AGT22 Sec. 5 (MIFE for quadratic functions)",
        note="cross-user terms only (Def. 2.9); per-user encryption keys made of master "
        "ciphertexts; building blocks TAO20 FH-IPFE, Fig. 9 and Fig. 1 as in the paper; "
        "PRF = HMAC-SHA512; pos-security (every user contributes); k = mddh_k >= 2",
    ),
    # --- bounded keys (0.6) ---------------------------------------------------
    _scheme(
        "bcfe/gc_ristretto255", EC, EXPERIMENTAL, ADAPTED,
        "SS10 §3.3 (one single-key instance per issued function) + ZRE15 half-gates",
        note="total issuance bounded by max_keys (one slot per issued function), not the collusion bound of "
        "GVW12 / AV19; keys decrypt only ciphertexts made after their slot existed; IND security (not SIM), "
        "classical only (ristretto255 hashed-ElGamal labels); the key holder learns w (the slot list does not "
        "show it to encryptors); data bits hardwired into the garbling by default (data_wires = \"labels\" gives SS10's "
        "input labels); unselected slot public keys hashed to the group (h'), so no unselected secret key exists; "
        "half-gates with a per-(ciphertext, slot) instance salt; honest encryptor assumed; our own security "
        "argument, not externally reviewed",
        capabilities=(BOUNDED_KEYS,),
    ),
    _scheme(
        "bcfe/gc_mlkem", EC, EXPERIMENTAL, ADAPTED,
        "SS10 §3.3 + ZRE15 half-gates, labels under hashed ElGamal (ristretto255) and ML-KEM-768 (FIPS 203)",
        note="bcfe/gc_ristretto255 with a hybrid label KEM: every position holds a ristretto255 point and an "
        "ML-KEM-768 key, the label mask a random oracle of both shared secrets, so labels stay hidden if either "
        "strong DH or ML-KEM-768 holds (hybrid, not proved post-quantum: the argument is in the classical random "
        "oracle model and 128-bit labels and slot secrets cap a quantum search at about 2^64 steps; the slot list "
        "signature stays Ed25519); unselected ML-KEM keys hashed to a uniform t (h'); 1216-byte entries and 1104-byte "
        "label ciphertexts per position; otherwise as bcfe/gc_ristretto255; our own security argument, not externally "
        "reviewed",
        capabilities=(BOUNDED_KEYS,),
    ),
    _scheme(
        "bcfe/gvw12_ristretto255", EC, EXPERIMENTAL, ADAPTED,
        "GVW12 Sec. 5 (bounded collusions from single-key FE) over SS10 Sec. 3.3 single-key instances + ZRE15 "
        "half-gates",
        note="stateless authority, any number of keys, coalitions of at most q keys; (q, many)-NA-SIM: keys before "
        "the ciphertexts (later keys decrypt older ciphertexts, with no claim for them); circuits of data degree at "
        "most 16 only (GVW12 Sec. 5; Sec. 6 not implemented), evaluated on shares in GF(2^k); our parameter bounds "
        "replace Lemma B.1; deterministic keys (PRF on w); sizes grow steeply with q (N instances); classical only; the "
        "key holder learns w; honest encryptor assumed; reviewed internally, not externally",
        capabilities=(BOUNDED_COLLUSION,),
    ),
    _scheme(
        "bcfe/gvw12_ristretto255_adaptive", EC, EXPERIMENTAL, ADAPTED,
        "GVW12 Sec. 5 over GVW12 Sec. 4.3 single-key instances (Sec. 4.1 non-committing bit encryption) + ZRE15 "
        "half-gates",
        note="stateless authority, any number of keys, coalitions of at most q keys; (q, one)-AD-SIM and (q, many)-"
        "AD-IND: keys before or after the ciphertexts; the whole randomized encoding under non-committing bit "
        "encryption (2 hashed-ElGamal bit ciphertexts per table bit, 512 per key bit); circuits of data degree at "
        "most 16 only; very large (millions of scalar multiplications per ciphertext for toy circuits); classical "
        "only; the key holder learns w; honest encryptor assumed; reviewed internally, not externally",
        capabilities=(BOUNDED_COLLUSION,),
    ),
)

_BY_KEY = {scheme.key: scheme for scheme in SCHEMES}
_BY_MODULE = {scheme.module: scheme for scheme in SCHEMES}


def _key(scheme) -> tuple:
    if isinstance(scheme, str):
        family, sep, variant = scheme.partition("/")
        return (family, variant) if sep else (scheme,)
    return tuple(scheme) if isinstance(scheme, (tuple, list)) else (scheme,)


def get_scheme(scheme: str | tuple[str, str]) -> Scheme:
    """The registry entry of *scheme*: an id ``"family/variant"`` or a
    ``(family, variant)`` pair.

    Raises:
        FEValidationError: If the scheme is not registered.
    """
    try:
        return _BY_KEY[_key(scheme)]
    except (KeyError, TypeError):
        raise FEValidationError(
            "unknown scheme {!r}; registered: {}".format(scheme, ", ".join(s.id for s in SCHEMES))
        ) from None


def scheme_for_module(module: str) -> Scheme | None:
    """The scheme whose module is *module*, if any."""
    return _BY_MODULE.get(module)


def _capabilities(capabilities) -> tuple:
    names = (capabilities,) if isinstance(capabilities, str) else tuple(capabilities)
    unknown = [c for c in names if c not in CAPABILITIES]
    if unknown:
        raise FEValidationError("unknown capabilities {}; one of {}".format(unknown, ", ".join(CAPABILITIES)))
    return names


def list_schemes(family: str | None = None, *, capabilities: str | Iterable[str] = (), status: str | None = None,
                 kind: str | None = None) -> list[str]:
    """The ids of the registered schemes, in registry order, optionally only
    those of *family*, with all of *capabilities* (:data:`CAPABILITIES`), of
    review *status* (:data:`STATUSES`) or of *kind* (:data:`KINDS`).

    Raises:
        FEValidationError: For an unknown family, capability, status or kind.
    """
    if family is not None and family not in FAMILIES:
        raise FEValidationError("unknown family {!r}; one of {}".format(family, ", ".join(FAMILIES)))
    if status is not None and status not in STATUSES:
        raise FEValidationError("unknown status {!r}; one of {}".format(status, ", ".join(STATUSES)))
    if kind is not None and kind not in KINDS:
        raise FEValidationError("unknown kind {!r}; one of {}".format(kind, ", ".join(KINDS)))
    wanted = set(_capabilities(capabilities))
    return [
        s.id for s in SCHEMES
        if (family is None or s.family == family) and wanted <= s.capabilities
        and (status is None or s.status.status == status) and (kind is None or s.kind == kind)
    ]


class CreatedScheme(NamedTuple):
    """What :func:`create` returns: ``key_generator, crypto = create(...)``."""

    #: The scheme's key generator, built from the config; not set up yet.
    key_generator: Any
    #: The scheme's crypto class, whose objects encrypt (clients, with ``pp``
    #: and ``sk``), decrypt (with ``pp`` and a functional key) or, for the
    #: threshold schemes, decrypt partially and combine.
    crypto: type


def create(scheme: str | tuple[str, str], config: Mapping | None = None, **options) -> CreatedScheme:
    """Build the key generator of *scheme* and return it with the scheme's
    crypto class.

    ``create("mcfe/ring_lwe", config)`` is ``MCFERingLWEKeyGenerator(config)``
    together with ``MCFERingLWE``: the key generator is built exactly as by
    its class (the config is converted to the scheme's config class and
    completed by its security profile, see :mod:`pyfe4ai.core.config`), and
    not set up: call its ``setup()``, then hand out the public parameters
    and keys::

        kg, SIFEDDH = pyfe4ai.create("sife/ddh", eta=3)
        kg.setup()
        pp = kg.get_public_parameters()
        client = SIFEDDH({"keys": {"pp": pp, "sk": kg.get_private_keys()}})

    Args:
        scheme: The scheme's id ``"family/variant"`` (:func:`list_schemes`),
            or ``(family, variant)``.
        config: The key generator's config (a mapping); ``None`` for an
            empty one (the scheme's defaults, ``toy`` profile).
        **options: Config entries, added to *config* (and replacing its
            entries of the same name).

    Returns:
        :class:`CreatedScheme` ``(key_generator, crypto)``.

    Raises:
        FEValidationError: For an unknown scheme, a config that is not a
            mapping, or a config the key generator refuses.
        FEConfigError: For an option that no scheme has, or an option of
            another scheme under the ``standard`` profile.
    """
    entry = get_scheme(scheme)
    if options:
        if config is not None and not isinstance(config, Mapping):
            raise FEValidationError(
                "a key generator config must be a mapping, got {}".format(type(config).__name__)
            )
        config = {**(config or {}), **options}
    elif config is None:
        config = {}
    return CreatedScheme(entry.key_generator(config), entry.crypto)
