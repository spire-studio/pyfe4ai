"""
Typed configurations of the key generators, and the rules that combine
their options.

A key generator takes its configuration as a mapping of options. When it is
built, the mapping is converted into the config class of its scheme (a
:class:`dict` subclass, so a config is used as a dict everywhere) and the
security profile is applied (:func:`resolve`): unknown profiles, schemes the
``standard`` profile refuses (the ``refused`` reason of their entry in
:mod:`pyfe4ai.core.registry`) and values weaker than its minima
(:data:`STANDARD_MINIMA`) are refused there, before ``__init__`` runs.
Each config class declares the options of its scheme (:class:`Option`: what
it holds, its default, the values it accepts), so ``config.ring_n`` reads an
option with its default, and the page *Configuration options* of the
documentation is rendered from these declarations (:func:`options_rst`). A
key that no scheme declares is refused, so that a misspelt option does not
quietly become its default; an option of another scheme draws a warning, and
is refused under ``standard`` (:func:`check_options`).

The rules that combine the options of the threshold schemes -- the key
sharing for ``t < s``, the flooding accounting, the key-share layout -- are
here too (:func:`resolve_sharing`, :func:`flooding_config`,
:func:`check_kl_threshold`, :func:`check_kl_flooding`,
:func:`check_kl_sharing`, :func:`threshold_key_shares`,
:func:`check_no_flooding_options`); the schemes call them where their checks
were, so that a config is accepted or refused exactly as before, with the
same exception. Every other refusal stays with the code that sizes the
parameters (bounds against a modulus, ring and LWE dimensions under
``standard``, RNS factors against ``s``); :data:`COMBINATIONS` lists all of
them for the documentation.

Crypto objects (encryptors, servers, decryptors) take their config as given;
their options are documented with their scheme (``CRYPTO``).
"""

from __future__ import annotations

from typing import Any, ClassVar

from pyfe4ai.core.profiles import MAX_STAT_PARAM
from pyfe4ai.core.profiles import PROFILES
from pyfe4ai.core.profiles import SCHEME_KIND
from pyfe4ai.core.profiles import STANDARD
from pyfe4ai.core.profiles import STANDARD_DCR_PRIME_BITS
from pyfe4ai.core.profiles import STANDARD_STAT_PARAM
from pyfe4ai.core.profiles import TOY
from pyfe4ai.core.exceptions import FEConfigError, FESecurityWarning, FEValidationError, FEWarning, warn_at_caller
from pyfe4ai.core.registry import SCHEMES, get_scheme

# ---------------------------------------------------------------------------
# option values shared by several schemes

#: Ways the LWE / Ring-LWE threshold layers share a functional key (option
#: ``sharing``): ``"shamir"``, ``"replicated"`` or the opt-in
#: ``"replicated-seeded"`` (see :mod:`pyfe4ai.schemes.threshold.sharing` and
#: :func:`resolve_sharing`).
SHARING_SCHEMES = ("shamir", "replicated", "replicated-seeded")

#: Accountings of the flooding noise (option ``flooding_accounting``; see
#: :mod:`pyfe4ai.schemes.threshold.kl`): per sample (the default) or the
#: opt-in KL bound of a run.
PER_SAMPLE = "per-sample"
KL = "kl"
FLOODING_ACCOUNTINGS = (PER_SAMPLE, KL)

#: Flooding distributions of the partial decryptions of the threshold MCFE
#: over Ring-LWE (option ``flooding``), and its default.
FLOODINGS = ("uniform", "gaussian")
DEFAULT_FLOODING = "uniform"

#: How the threshold MCFE over Ring-LWE issues key shares (option
#: ``key_shares``): ``"split"`` (the default for the Shamir and replicated
#: sharings) -- a weight part per weights and a label part per label -- or
#: ``"full"`` (whole key shares per label, as in versions <= 0.3.0; the only
#: kind of the replicated-seeded sharing).
KEY_SHARES = ("split", "full")

#: ``ct_format`` of the threshold MCFE over Ring-LWE when its config has none.
DEFAULT_CT_FORMAT = "binary"
#: ``ring_modulus`` of the threshold MCFE over Ring-LWE when its config has none.
DEFAULT_RING_MODULUS = "rns"

# ---------------------------------------------------------------------------
# options and config classes

_REQUIRED = object()


class Derived:
    """A default that the key generator derives (from other options, the
    environment or its parameters); *text* says how."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


class Option:
    """An option of a key generator's config.

    Args:
        doc: What the option holds.
        default: Its value when the config has none: a value, or a
            :class:`Derived` description.
        allowed: The values accepted: a tuple of choices or a description.
        standard: What the ``standard`` profile changes, beyond its minima
            and presets (:data:`STANDARD_MINIMA`, :data:`STANDARD_PRESETS`).
    """

    def __init__(self, doc: str, *, default: Any = None, allowed: Any = None, standard: str | None = None) -> None:
        self.doc = doc
        self.default = default
        self.allowed = allowed
        self.standard = standard
        self.name = ""

    def __set_name__(self, owner, name: str) -> None:
        self.name = name

    def __call__(self, **changes) -> "Option":
        """This option with another *default*, *allowed*, *standard* or *doc*."""
        out = Option(self.doc, default=self.default, allowed=self.allowed, standard=self.standard)
        for key, value in changes.items():
            if key not in ("doc", "default", "allowed", "standard"):
                raise TypeError("Option has no {!r}".format(key))
            setattr(out, key, value)
        return out

    def __get__(self, config, owner=None):
        if config is None:
            return self
        if isinstance(self.default, Derived):
            return config.get(self.name)
        return config.get(self.name, self.default)

    def __repr__(self) -> str:
        return "Option({!r}, default={!r})".format(self.name, self.default)


class SchemeConfig(dict):
    """The config of a key generator: a :class:`dict` of options whose
    declared options also read as attributes, with their defaults.

    Subclasses (one per scheme, with family bases) declare their options as
    :class:`Option` attributes and name the scheme in ``SCHEME``; ``CRYPTO``
    documents the options of the scheme's crypto objects.
    """

    #: ``(family, variant)`` of the scheme, or ``None`` for a base class.
    SCHEME: ClassVar[tuple[str, str] | None] = None
    #: Declared options, by name (every option of the class and its bases).
    OPTIONS: ClassVar[dict[str, Option]] = {}
    #: Options of the scheme's crypto objects, by name.
    CRYPTO: ClassVar[dict[str, Option]] = {}

    security_profile = Option(
        "``toy`` (small, fast, **not secure**) or ``standard`` (see :mod:`pyfe4ai.core.profiles`)",
        default=TOY, allowed=PROFILES,
    )
    sec_param = Option(
        "the DDH modulus bits, the Ring-LWE kappa, or only recorded (the scheme says which)", default=128,
    )
    stat_param = Option(
        "statistical parameter of the schemes that use one", default=Derived("unused"),
        allowed="an int of at most {}".format(MAX_STAT_PARAM),
    )
    n = Option("number of clients (slots)", default=None)
    s = Option("number of decryption servers (threshold schemes)", default=None)
    lst_nid = Option(
        "client ids", default=Derived("``nid_0`` ... ``nid_{n-1}`` when ``n`` is given"),
        allowed="``n`` distinct ids (``str`` or ``int``, see :mod:`pyfe4ai.core.ids`)",
    )
    cache_dir = Option(
        "parameter cache directory", default=Derived("``PYFE4AI_CACHE_DIR`` or the per-user cache directory"),
        allowed="a non-empty path",
    )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        options: dict[str, Option] = {}
        for klass in reversed(cls.__mro__):
            for name, value in vars(klass).items():
                if isinstance(value, Option):
                    options[name] = value
        cls.OPTIONS = options
        if cls.SCHEME is not None and "SCHEME" in vars(cls):
            if cls.SCHEME in _CONFIGS:
                raise TypeError("two config classes for {}".format(cls.SCHEME))
            _CONFIGS[cls.SCHEME] = cls

    def __repr__(self) -> str:
        return "{}({})".format(type(self).__name__, dict.__repr__(self))


SchemeConfig.OPTIONS = {name: value for name, value in vars(SchemeConfig).items() if isinstance(value, Option)}

#: Config class of every registered scheme, by ``(family, variant)``.
_CONFIGS: dict[tuple[str, str], type[SchemeConfig]] = {}


def config_class(scheme: tuple | None) -> type[SchemeConfig]:
    """The config class of *scheme* (``(family, variant)``); :class:`SchemeConfig`
    for a key generator that is not a registered scheme."""
    return _CONFIGS.get(scheme, SchemeConfig)


def config_classes() -> dict[tuple[str, str], type[SchemeConfig]]:
    """The config class of every registered scheme, by ``(family, variant)``."""
    return dict(_CONFIGS)


# ---------------------------------------------------------------------------
# the security profiles

#: Minimum value of each size option under ``standard``, by scheme kind;
#: also its default there. ``stat_param`` is ignored by the schemes that do
#: not use it.
STANDARD_MINIMA = {
    "dl": {"sec_param": 3072, "modulus_length": 3072, "stat_param": STANDARD_STAT_PARAM},
    # ristretto255 is fixed (about 126-bit security); nothing to size
    "ec": {},
    "dcr": {"bit_length": STANDARD_DCR_PRIME_BITS, "stat_param": STANDARD_STAT_PARAM},
    "ring_lwe": {"sec_param": 128, "stat_param": STANDARD_STAT_PARAM},
    "lwe": {"stat_param": STANDARD_STAT_PARAM},
    "lwe_abdp15": {"stat_param": STANDARD_STAT_PARAM},
}
#: Options the ``standard`` profile sets when the config has none, by scheme
#: kind: the dimension is then derived from the 128-bit tables.
STANDARD_PRESETS = {"ring_lwe": {"ring_n": "auto"}, "lwe": {"lwe_n": "auto"}, "lwe_abdp15": {"lwe_n": "auto"}}
#: The pairing group of the ``standard`` profile (the only one it accepts).
STANDARD_PAIRING_GROUP = "BLS12-381"

#: Settings the ``standard`` profile fixes for single schemes, with the reason
#: (``{scheme: ({key: value}, reason)}``).
STANDARD_FIXED: dict = {}

def _copy(config):
    return type(config)(config) if isinstance(config, SchemeConfig) else dict(config)


def resolve(config: dict, scheme: tuple | None) -> dict:
    """Return *config* completed with the presets of its ``security_profile``.

    The key generators call it on their config, converted to the scheme's
    config class (see the module docstring).

    Args:
        config: A key generator's configuration; returned unchanged (the same
            object) for the ``toy`` profile, otherwise copied.
        scheme: ``(family, variant)`` of the key generator, or ``None`` if it
            is not a registered scheme.

    Raises:
        FEValidationError: For an unknown profile, a scheme the profile does
            not support or refuses (``refused`` in the registry, which also
            holds for a known-insecure scheme: the ``toy`` profile builds it,
            with a :class:`~pyfe4ai.core.exceptions.FESecurityWarning` from
            the key generator, and ``standard`` does not), or an explicit
            value weaker than the profile's.

    Warns:
        FESecurityWarning: For a pairing scheme under ``standard``
            (BLS12-381, about 120 to 126-bit security), attributed to the
            application's call (the first frame outside pyfe4ai, see
            :func:`~pyfe4ai.core.exceptions.warn_at_caller`): Python's
            default filter shows it once per call site of the application.
    """
    profile = config.get("security_profile", TOY)
    if profile not in PROFILES:
        raise FEValidationError("unknown security_profile {!r}; use one of {}".format(profile, PROFILES))
    if profile == TOY:
        return config
    kind = SCHEME_KIND.get(scheme)
    if kind is None:
        raise FEValidationError("no '{}' parameters for {}".format(profile, scheme))
    reason = get_scheme(scheme).refused
    if reason:
        raise FEValidationError(
            "no '{}' parameter set for {}/{}: {}".format(profile, scheme[0], scheme[1], reason)
        )
    out = _copy(config)
    if kind == "pairing":
        group = out.setdefault("pairing_group_param", STANDARD_PAIRING_GROUP)
        if group != STANDARD_PAIRING_GROUP:
            raise FEValidationError(
                "the '{}' profile uses pairing group {}, got {!r}".format(profile, STANDARD_PAIRING_GROUP, group)
            )
        # attributed to the application's call (the first frame outside pyfe4ai),
        # however deep the library's frames above resolve() are
        warn_at_caller(
            "{}/{}: BLS12-381 gives about 120 to 126-bit security after the exTNFS "
            "attacks, below the 128-bit target of the '{}' profile".format(*scheme, profile),
            FESecurityWarning,
        )
        return out
    for key, minimum in STANDARD_MINIMA[kind].items():
        value = out.setdefault(key, minimum)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise FEValidationError(
                "the '{}' profile needs {} >= {}, got {!r}".format(profile, key, minimum, value)
            )
    for key, value in STANDARD_PRESETS.get(kind, {}).items():
        out.setdefault(key, value)
    fixed, why = STANDARD_FIXED.get(scheme, ({}, ""))
    for key, value in fixed.items():
        if out.setdefault(key, value) != value:
            raise FEValidationError(
                "the '{}' profile needs {}={!r} for {}/{}: {}".format(
                    profile, key, value, scheme[0], scheme[1], why
                )
            )
    return out


# ---------------------------------------------------------------------------
# option combinations of the threshold schemes


def validate_sharing(sharing) -> str:
    """Return *sharing* if it is one of :data:`SHARING_SCHEMES`, else raise."""
    if sharing not in SHARING_SCHEMES:
        raise FEValidationError(
            "sharing must be one of {}, not {!r}".format(SHARING_SCHEMES, sharing)
        )
    return sharing


def resolve_sharing(config: dict, s, t, scheme: str) -> str:
    """The key sharing of a threshold LWE / Ring-LWE layer for *config*.

    ``config["sharing"]`` if given, else ``"replicated"`` for ``t < s`` and
    ``"shamir"`` for ``t = s`` (where the two are equally sound and Shamir
    gives the outputs of versions <= 0.3.0). An explicit ``"shamir"`` with
    ``t < s`` -- the sharing of versions <= 0.3.0, whose partial decryptions
    reveal the decryption noise modulo small integers (see
    :mod:`pyfe4ai.schemes.threshold.sharing`) -- is refused under the
    ``standard`` profile and draws a
    :class:`~pyfe4ai.core.exceptions.FESecurityWarning` otherwise.

    Args:
        config: The key generator's (profile-resolved) config.
        s: Number of servers.
        t: Threshold (checked later by
            :func:`~pyfe4ai.schemes.threshold.sharing.validate_threshold`).
        scheme: Name of the scheme, for messages.

    Raises:
        FEValidationError: For a threshold that is not an integer (also a
            ``bool``), an unknown sharing, or ``"shamir"`` with ``t < s``
            under ``standard``.
    """
    if isinstance(t, bool) or not isinstance(t, int):
        raise FEValidationError("invalid threshold t={!r}: need an integer".format(t))
    below = isinstance(s, int) and not isinstance(s, bool) and t < s
    sharing = config.get("sharing")
    if sharing is None:
        return "replicated" if below else "shamir"
    validate_sharing(sharing)
    if sharing == "shamir" and below:
        message = (
            "{}: Shamir sharing with t = {} < s = {} lets partial decryptions reveal the "
            "decryption noise modulo small integers (versions <= 0.3.0); use "
            "sharing='replicated' (the default for t < s)".format(scheme, t, s)
        )
        if config.get("security_profile") == STANDARD:
            raise FEValidationError(message)
        warn_at_caller(message, FESecurityWarning)  # at the application's call, however it got here
    return sharing


def flooding_config(config: dict) -> tuple[str, int | None]:
    """``(flooding_accounting, max_partial_decryptions)`` of a key generator config.

    Raises:
        FEValidationError: For an unknown accounting, ``"kl"`` without a
            positive integer ``max_partial_decryptions``, or a limit given
            with the per-sample accounting (it would not change any
            parameter there).
    """
    accounting = config.get("flooding_accounting", PER_SAMPLE)
    if accounting not in FLOODING_ACCOUNTINGS:
        raise FEValidationError(
            "unknown flooding_accounting {!r}; use one of {}".format(accounting, FLOODING_ACCOUNTINGS)
        )
    limit = config.get("max_partial_decryptions")
    if accounting == PER_SAMPLE:
        if limit is not None:
            raise FEValidationError(
                "max_partial_decryptions applies to flooding_accounting='kl' only"
            )
        return accounting, None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise FEValidationError(
            "flooding_accounting='kl' needs max_partial_decryptions, the number of partial "
            "decryptions each server may produce (a positive int), got {!r}".format(limit)
        )
    return accounting, limit


def check_kl_threshold(t: int, s: int) -> None:
    """Refuse ``"kl"`` for ``t < s`` (see :mod:`pyfe4ai.schemes.threshold.kl`).

    Raises:
        FEValidationError: Unless ``t == s``.
    """
    if t != s:
        raise FEValidationError(
            "flooding_accounting='kl' needs t = s (got t = {}, s = {}): for t < s the Lagrange "
            "coefficients of some enrolled sets make an honest partial decryption reveal the "
            "decryption noise modulo a small integer, whatever the flooding width".format(t, s)
        )


def check_kl_flooding(flooding: str, sharing: str) -> None:
    """Refuse ``"kl"`` (threshold MCFE over Ring-LWE) but for Gaussian
    flooding of Shamir key shares, which is what the KL bound accounts for.

    Raises:
        FEValidationError: Unless ``flooding == "gaussian"`` and ``sharing == "shamir"``.
    """
    if flooding != "gaussian" or sharing != "shamir":
        raise FEValidationError(
            "flooding_accounting='kl' accounts for Gaussian flooding of Shamir key shares "
            "(t = s): got flooding={!r}, sharing={!r}".format(flooding, sharing)
        )


def check_kl_sharing(sharing: str) -> None:
    """Refuse ``"kl"`` (threshold MIFE over LWE) but for Shamir key shares.

    Raises:
        FEValidationError: Unless ``sharing == "shamir"``.
    """
    if sharing != "shamir":
        raise FEValidationError(
            "flooding_accounting='kl' accounts for the flooding of Shamir key shares (t = s), "
            "not sharing={!r}".format(sharing)
        )


def threshold_key_shares(config: dict, sharing: str) -> str:
    """The ``key_shares`` of the threshold MCFE over Ring-LWE: the config's,
    else ``"full"`` for the replicated-seeded sharing and ``"split"`` otherwise.

    Raises:
        FEValidationError: For a value not in :data:`KEY_SHARES`, or
            ``"split"`` with the replicated-seeded sharing.
    """
    key_shares = config.get("key_shares", "full" if sharing == "replicated-seeded" else "split")
    if key_shares not in KEY_SHARES:
        raise FEValidationError(
            "key_shares must be one of {}, not {!r}".format(", ".join(KEY_SHARES), key_shares))
    if key_shares == "split" and sharing == "replicated-seeded":
        raise FEValidationError("split key shares need the sharing 'shamir' or 'replicated'; "
                                "use key_shares='full' with 'replicated-seeded'")
    return key_shares


def check_no_flooding_options(config: dict) -> None:
    """Refuse the flooding-accounting options for the threshold MCFE over LWE,
    whose flooding is part of an LWE argument, not a statistical step.

    Raises:
        FEValidationError: For ``flooding_accounting`` other than the default,
            or any ``max_partial_decryptions``.
    """
    if config.get("flooding_accounting", PER_SAMPLE) != PER_SAMPLE or "max_partial_decryptions" in config:
        raise FEValidationError(
            "mcfe/lwe_threshold has no statistical flooding: flooding_accounting and "
            "max_partial_decryptions do not apply"
        )


# ---------------------------------------------------------------------------
# the options, as templates the config classes specialise

ETA = Option("inputs per client (the length of each inner product)", default=1, allowed="a positive int")
BOUND_X = Option("bound X on the plaintext entries", default=4, allowed="a positive int")
BOUND_Y = Option("bound Y on the weights", default=4, allowed="a positive int")
BOUND = Option("bound on the plaintext entries and the weights", default=100, allowed="a positive int")
GROUP = Option("the group (fixed by the scheme)", default="modp", allowed=("modp",))
MODULUS_LENGTH = Option(
    "bits of the modulus ``p`` of the Damgard / MDDH group", default=Derived("``sec_param``"),
    allowed="an int >= 3 large enough that ``2 n eta bound^2 < q``",
)
BIT_LENGTH = Option(
    "bits of each safe prime of the Paillier modulus ``N``", default=128,
    allowed="an int >= 6 large enough that ``N`` exceeds the inner products",
)
LWE_N = Option("LWE dimension", default=32, allowed="``auto`` (the 128-bit table) or a positive int")
MATRIX_MODE = Option(
    "how the seeded public matrix ``A`` is held: expanded once, or per batch", default="memory",
    allowed=("memory", "stream"),
)
GAUSSIAN_SAMPLER = Option(
    "sampler of the Gaussian key noise", default="facct", allowed=("rounded", "facct"),
    standard="``rounded`` refused",
)
LIBRARY_SAMPLER = GAUSSIAN_SAMPLER(
    default=Derived("the library-wide sampler (``rounded`` unless ``PYFE4AI_GAUSSIAN_SAMPLER``, "
                    "``set_gaussian_sampler`` or a ``gaussian_sampler()`` block says otherwise); "
                    "``facct`` under ``standard``"),
)
RING_MODULUS = Option(
    "ring modulus: an NTT prime, or a product of NTT primes (RNS)", default="prime", allowed=("prime", "rns"),
)
RING_N = Option(
    "ring dimension", default=Derived("32 (also for ``None``)"),
    allowed="``auto`` (the 128-bit table) or a power of two >= 2",
)
LABEL_HASH = Option(
    "hash of the labels onto the key space", default="shake128-rejection",
    allowed=("shake256-wide", "shake256-rejection", "shake128-rejection"),
)
PAIRING_GROUP_PARAM = Option(
    "pairing group", default="BLS12-381",
    allowed="an asymmetric pairing group (other than BLS12-381: needs charm-crypto)",
)
T = Option("threshold: partial decryptions needed to decrypt", default=2, allowed="``1 <= t <= s``")
S = Option("number of decryption servers", default=Derived("``len(lst_sid)``, else 1"), allowed="``len(lst_sid)``")
LST_SID = Option(
    "server ids", default=Derived("``sid_0`` ... ``sid_{s-1}``"),
    allowed="``s`` distinct ids (``str`` or ``int``, see :mod:`pyfe4ai.core.ids`)",
)
SHARING = Option(
    "how the functional keys are shared among the servers",
    default=Derived("``replicated`` for ``t < s``, else ``shamir``"), allowed=SHARING_SCHEMES,
    standard="``shamir`` with ``t < s`` refused",
)
FLOODING_ACCOUNTING = Option(
    "accounting of the flooding noise: per sample, or the opt-in KL bound of a run", default=PER_SAMPLE,
    allowed=FLOODING_ACCOUNTINGS,
)
MAX_PARTIAL_DECRYPTIONS = Option(
    "partial decryptions each server may produce (``flooding_accounting = 'kl'`` only)", default=None,
    allowed="a positive int with ``kl``; absent otherwise",
)
STAT_PARAM = Option(
    "statistical parameter (rounding, flooding, masks, key widths)", default=64,
    allowed="an int of at most {}".format(MAX_STAT_PARAM),
)


class DDHConfig(SchemeConfig):
    """Options of the DDH schemes over ``Z_p^*``."""

    sec_param = SchemeConfig.sec_param(doc="bits of the safe prime ``p`` (not a security level)")
    group = GROUP
    eta = ETA


class RistrettoConfig(SchemeConfig):
    """Options of the DDH schemes over ristretto255 (a fixed group)."""

    sec_param = SchemeConfig.sec_param(doc="recorded only (the group is fixed)")
    group = GROUP(default="ristretto255", allowed=("ristretto255",))
    eta = ETA


class DamgardDDHConfig(SchemeConfig):
    """Options of the Damgard / MDDH schemes."""

    modulus_length = MODULUS_LENGTH
    bound = BOUND
    eta = ETA


class PaillierConfig(SchemeConfig):
    """Options of the Paillier (DCR) schemes."""

    sec_param = SchemeConfig.sec_param(doc="recorded only (``bit_length`` sizes ``N``)")
    stat_param = STAT_PARAM
    bit_length = BIT_LENGTH
    bound_x = BOUND_X(default=100)
    bound_y = BOUND_Y(default=100)
    eta = ETA


class LWEConfig(SchemeConfig):
    """Options of the LWE schemes."""

    sec_param = SchemeConfig.sec_param(doc="recorded only (``lwe_n`` sets the hardness)")
    eta = ETA
    bound_x = BOUND_X(default=20)
    bound_y = BOUND_Y(default=20)
    lwe_n = LWE_N


class ABDP15Config(LWEConfig):
    """Options of the ABDP15 IPFE with a seeded public matrix (SIFE, MIFE and threshold MIFE over LWE)."""

    matrix_mode = MATRIX_MODE
    gaussian_sampler = LIBRARY_SAMPLER


class RingLWEConfig(SchemeConfig):
    """Options of the Ring-LWE schemes."""

    sec_param = SchemeConfig.sec_param(doc="kappa of the BMMS21 widths and noise bound")
    eta = ETA
    bound_x = BOUND_X
    bound_y = BOUND_Y
    ring_modulus = RING_MODULUS
    ring_n = RING_N
    gaussian_sampler = GAUSSIAN_SAMPLER


class PairingIPEConfig(SchemeConfig):
    """Options of the pairing-based inner-product schemes."""

    sec_param = SchemeConfig.sec_param(doc="unused (the pairing group fixes the security)")
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)


class ThresholdConfig(SchemeConfig):
    """Options of the threshold schemes (with their scheme's options)."""

    t = T
    s = S
    lst_sid = LST_SID


class ThresholdSharingConfig(ThresholdConfig):
    """Options of the threshold LWE / Ring-LWE layers, which share keys in several ways."""

    sharing = SHARING


_DLOG = {"dlog_bound": Option(
    "bound on ``|<x, y>|`` (after scaling) of the final discrete log",
    default=Derived("``10^(precision + 2)``"), allowed="a non-negative int",
)}
_RING_CRYPTO = {"gaussian_sampler": Option(
    "sampler of the encryption noise", default=Derived("the public parameters' sampler, else ``facct``"),
    allowed=("rounded", "facct"),
)}
_CT_FORMAT = {"ct_format": Option(
    "ciphertext format: JSON lists, or the binary format 1", default="json", allowed=("json", "binary"),
)}
_MATRIX = {"matrix_mode": MATRIX_MODE}
_LEGACY_SHAMIR = {"legacy_shamir": Option(
    "a server's handling of a Shamir key share with ``t < s`` of versions <= 0.3.0",
    default="refuse", allowed=("refuse", "warn"), standard="refused whatever the option",
)}
_BUDGET = {"partial_budget": Option(
    "the server's budget of partial decryptions (``flooding_accounting = 'kl'``)", default=None,
    allowed="a ``PartialDecryptionBudget`` of at most the public parameters' limit",
)}


class CryptoConfig(dict):
    """Options of every crypto object (encryptor, server, decryptor); the
    config classes of the schemes list their own (``CRYPTO``)."""

    OPTIONS: ClassVar[dict[str, Option]] = {
        "keys": Option("``{'pp': public parameters}`` plus ``'sk'`` (encryptors) or a key", default=None,
                       allowed="a non-empty mapping"),
        "id": Option("the client or server id", default=None),
        "type": Option("unused", default=None),
        "precision": Option("decimal digits kept when values are scaled to integers", default=0,
                            allowed="a non-negative int"),
        "cache_dir": SchemeConfig.cache_dir,
    }


# ---------------------------------------------------------------------------
# SIFE


class SIFEDDHConfig(DDHConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ddh.SIFEDDHKeyGenerator`."""

    SCHEME = ("sife", "ddh")
    CRYPTO = _DLOG
    eta = ETA(default=5)


class SIFEDDHRistretto255Config(RistrettoConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ddh_ristretto255.SIFEDDHRistretto255KeyGenerator`."""

    SCHEME = ("sife", "ddh_ristretto255")
    CRYPTO = _DLOG
    eta = ETA(default=5)


class SIFELWEConfig(ABDP15Config):
    """Config of :class:`~pyfe4ai.schemes.sife.lwe.SIFELWEKeyGenerator`."""

    SCHEME = ("sife", "lwe")
    CRYPTO = _MATRIX
    eta = ETA(default=5)
    bound_x = BOUND_X(default=20, allowed="a non-negative int")


class SIFEPaillierConfig(PaillierConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.paillier.SIFEPaillierKeyGenerator`."""

    SCHEME = ("sife", "paillier")
    eta = ETA(default=5)


class SIFEDamgardConfig(DamgardDDHConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.damgard_ddh.SIFEDamgardKeyGenerator`."""

    SCHEME = ("sife", "damgard")
    eta = ETA(default=5)


class SIFERingLWEConfig(RingLWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ring_lwe.SIFERingLWEKeyGenerator`."""

    SCHEME = ("sife", "ring_lwe")
    CRYPTO = _RING_CRYPTO
    eta = ETA(default=5)
    ring_modulus = RING_MODULUS(allowed=("prime",))


class SIFEFullySecRingLWEConfig(RingLWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.fullysec_ring_lwe.SIFEFullySecRingLWEKeyGenerator`."""

    SCHEME = ("sife", "fullysec_ring_lwe")
    CRYPTO = _RING_CRYPTO
    eta = ETA(default=5)
    ring_modulus = RING_MODULUS(allowed=("prime",))
    m = Option("number of key polynomials", default="auto",
               allowed="``auto`` (the smallest admitting a modulus) or an int >= 5")
    ndarray_layout = Option("ndarray ciphertexts: one per element, or packed (one per ``ring_n`` elements)",
                            default="elementwise", allowed=("elementwise", "packed"))


class SIFEFullySecLWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.fullysec_lwe.SIFEFullySecLWEKeyGenerator`."""

    SCHEME = ("sife", "fullysec_lwe")
    eta = ETA(default=5)
    lwe_n = LWE_N(default=64, allowed="an int >= 2")
    bound_x = BOUND_X(default=20, allowed="a non-negative int")
    bound_y = BOUND_Y(default=20, allowed="a non-negative int")


class SIFEIBLWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ib_lwe.SIFEIBLWEKeyGenerator` (toy only)."""

    SCHEME = ("sife", "ib_lwe")
    CRYPTO = {"anonymous": Option(
        "leave the identity out of the ciphertexts (anonymous; a key of another identity then decrypts to a "
        "meaningless value instead of an error)", default=False, allowed=(False, True),
    )}
    eta = ETA(default=4)
    lwe_n = LWE_N(default=64, allowed="an int >= 8")
    bound_x = BOUND_X(default=16, allowed="a non-negative int")
    bound_y = BOUND_Y(default=16, allowed="a non-negative int")
    lwe_sigma = Option("the LWE error width of the security reduction (sizes the ciphertext noise)", default=4,
                       allowed="an int >= 1")


class SIFEIBUnboundedLWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ib_unbounded_lwe.SIFEIBUnboundedLWEKeyGenerator` (toy only)."""

    SCHEME = ("sife", "ib_unbounded_lwe")
    lwe_n = LWE_N(default=16, allowed="an int >= 4")
    max_length = Option("the longest vector a ciphertext or key may have (sizes q)", default=8,
                        allowed="an int >= 1")
    bound_x = BOUND_X(default=8, allowed="a non-negative int")
    bound_y = BOUND_Y(default=8, allowed="a non-negative int")
    lwe_sigma = Option("the LWE error width chi of the security argument (sizes the noise)", default=4,
                       allowed="an int >= 1")
    stat_param = Option("the flooding and leftover-hash slack kappa, in bits (a toy value; 128 gives a modulus of "
                        "334 bits at lwe_n = 16 and the other defaults)", default=16, allowed="an int >= 8")


class SIFEKPABLWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.kp_ab_lwe.SIFEKPABLWEKeyGenerator` (toy only)."""

    SCHEME = ("sife", "kp_ab_lwe")
    universe = Option("the attribute labels of the setup (a ciphertext holds one row of m values per label)",
                      default=None, allowed="required: 1 to 64 labels, each a ``str`` (see "
                      ":mod:`pyfe4ai.policy.attributes`)")
    lwe_n = LWE_N(default=8, allowed="an int >= 4")
    max_depth = Option("the largest multiplicative depth of a policy's circuit (sizes q: about log2(4 n k m) bits "
                       "per level)", default=2, allowed="an int from 0 to 8")
    eta = ETA(default=4)
    bound_x = BOUND_X(default=8, allowed="a non-negative int")
    bound_y = BOUND_Y(default=8, allowed="a non-negative int")
    lwe_sigma = Option("the LWE error width chi of the security argument (sizes the noise)", default=4,
                       allowed="an int from 1 to 2^32")
    stat_param = Option("the flooding and leftover-hash slack kappa, in bits (a toy value; with 128 the 128-bit "
                        "dimension is at the end of the estimator table at depth 0 with small bounds and beyond it "
                        "otherwise)", default=16, allowed="an int >= 8")


class SIFEDDHDynamicConfig(DDHConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ddh_dynamic.SIFEDDHDynamicKeyGenerator`."""

    SCHEME = ("sife", "ddh_dynamic")
    CRYPTO = _DLOG
    eta = ETA(default=5, doc="the largest number of inputs (keys may cover a prefix)")


class SIFEFHIPEPairingConfig(PairingIPEConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.fh_ipe_pairing.SIFEFHIPEPairingKeyGenerator`."""

    SCHEME = ("sife", "fh_ipe_pairing")
    eta = ETA(default=5)


class SIFEPartFHIPEPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.part_fh_ipe_pairing.SIFEPartFHIPEPairingKeyGenerator`."""

    SCHEME = ("sife", "part_fh_ipe_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5, allowed="an int above ``subspace_dim``")
    bound = BOUND(default=Derived("``bound_x``, else 16"), doc="bound on the plaintext entries and the weights")
    bound_x = BOUND_X(default=16, doc="the default of ``bound``")
    subspace_dim = Option("dimension ``k`` of the plaintext subspace", default=1, allowed="``1 <= k < eta``")
    coeff_bound = Option("bound on the subspace coefficients of a public encryption", default=1,
                         allowed="a positive int with ``k coeff_bound <= bound``")


class SIFECPABPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.cp_ab_pairing.SIFECPABPairingKeyGenerator`."""

    SCHEME = ("sife", "cp_ab_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5)
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    universe = Option("the attribute labels of the setup (the labels of every policy and every key)", default=None,
                      allowed="required: at least one label, each a ``str`` (see :mod:`pyfe4ai.policy.attributes`)")
    max_copies = Option("copies of each label that a policy may use (a repeated attribute takes copies)", default=4,
                        allowed="a positive int")
    max_columns = Option("columns of a policy's span program (1 for ``or``, one per child of ``and``, ``t`` for a "
                         "threshold gate; a gate nested in another adds one less than that); each column takes one "
                         "entry of the public parameters", default=16, allowed="a positive int")
    max_rows = Option("rows of a policy's span program (the limit on the policy's size)", default=64,
                      allowed="a positive int")


class SIFEKPABPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.kp_ab_pairing.SIFEKPABPairingKeyGenerator`."""

    SCHEME = ("sife", "kp_ab_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5)
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_rows = Option("rows of a policy's span program (the limit on the policy's size)", default=64,
                      allowed="a positive int")
    max_attributes = Option("labels that a ciphertext may carry (the limit on the size of a set of attributes)",
                            default=64, allowed="a positive int")


class SIFECPABPairingAdaptiveConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.cp_ab_pairing_adaptive.SIFECPABPairingAdaptiveKeyGenerator`."""

    SCHEME = ("sife", "cp_ab_pairing_adaptive")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5, doc="dimension of the vectors (the ciphertext and the public parameters grow linearly in it: "
                             "keep it small)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    universe = SIFECPABPairingConfig.universe
    max_copies = SIFECPABPairingConfig.max_copies
    max_columns = Option("columns of a policy's span program, as for ``sife/cp_ab_pairing``; each column takes "
                         "``eta`` entries of the public parameters", default=16, allowed="a positive int")
    max_rows = SIFECPABPairingConfig.max_rows


class SIFEKPABPairingAdaptiveConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.kp_ab_pairing_adaptive.SIFEKPABPairingAdaptiveKeyGenerator`."""

    SCHEME = ("sife", "kp_ab_pairing_adaptive")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5, doc="dimension of the vectors (the bases have eta + 7 and eta + 3 dimensions: ciphertexts, "
                             "keys and decryption grow with it per label and per row; keep it small)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_rows = SIFEKPABPairingConfig.max_rows
    max_attributes = SIFEKPABPairingConfig.max_attributes
    max_copies = Option("rows of a policy that one label may be on: each row takes a copy of the label, an attribute "
                        "of its own, and a ciphertext carries every copy of each of its labels", default=1,
                        allowed="a positive int, at most ``max_rows``")


class SIFEMAABPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ma_ab_pairing.SIFEMAABPairingKeyGenerator`."""

    SCHEME = ("sife", "ma_ab_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = Option("pairing group", default="BLS12-381",
                                 allowed=("BLS12-381",))
    eta = ETA(default=4, allowed="a positive int, at most 4096")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_columns = Option("the width ``d`` of every ciphertext and key (DP23's ``s_max``): the columns a policy's span "
                         "program may have; a ciphertext holds ``eta (1 + rows d)`` GT elements", default=4,
                         allowed="an int from 2 to 64")
    max_rows = Option("rows of a policy's span program (the authorities a policy may name)", default=16,
                      allowed="a positive int, at most 64")


class SIFEIBPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ib_pairing.SIFEIBPairingKeyGenerator`."""

    SCHEME = ("sife", "ib_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    eta = ETA(default=5, doc="dimension of the vectors (the ciphertext and the public parameters grow linearly in it)",
              allowed="a positive int, at most 4096")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)


class SIFEIBPairingROMConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.sife.ib_pairing_rom.SIFEIBPairingROMKeyGenerator`."""

    SCHEME = ("sife", "ib_pairing_rom")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = Option("pairing group (RFC 9380 hashing into G1)", default="BLS12-381",
                                 allowed=("BLS12-381",))
    eta = ETA(default=5, doc="dimension of the vectors (a ciphertext holds eta + 1 GT elements of 576 bytes)",
              allowed="a positive int, at most 4096")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)


# ---------------------------------------------------------------------------
# MIFE


class MIFEDDHConfig(DDHConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.ddh.MIFEDDHKeyGenerator`."""

    SCHEME = ("mife", "ddh")
    CRYPTO = _DLOG
    eta = ETA(allowed="a positive int, or one per client (a dict keyed by ``lst_nid``)")


class MIFEDDHRistretto255Config(RistrettoConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.ddh_ristretto255.MIFEDDHRistretto255KeyGenerator`."""

    SCHEME = ("mife", "ddh_ristretto255")
    CRYPTO = _DLOG
    eta = ETA(allowed="a positive int, or one per client (a dict keyed by ``lst_nid``)")


class MIFELWEConfig(ABDP15Config):
    """Config of :class:`~pyfe4ai.schemes.mife.lwe.MIFELWEKeyGenerator`."""

    SCHEME = ("mife", "lwe")
    CRYPTO = _MATRIX
    bound_x = BOUND_X(default=20, allowed="a non-negative int")


class MIFEPaillierConfig(PaillierConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.paillier.MIFEPaillierKeyGenerator`."""

    SCHEME = ("mife", "paillier")


class MIFEDamgardConfig(DamgardDDHConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.damgard_ddh.MIFEDamgardKeyGenerator`."""

    SCHEME = ("mife", "damgard")


class MIFERingLWEConfig(RingLWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.ring_lwe.MIFERingLWEKeyGenerator`."""

    SCHEME = ("mife", "ring_lwe")
    CRYPTO = {**_RING_CRYPTO, **_CT_FORMAT}


class MIFEFullySecLWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.fullysec_lwe.MIFEFullySecLWEKeyGenerator`."""

    SCHEME = ("mife", "fullysec_lwe")
    lwe_n = LWE_N(default=64, allowed="an int >= 2")
    bound_x = BOUND_X(default=20, allowed="a non-negative int")
    bound_y = BOUND_Y(default=20, allowed="a non-negative int")


class MIFEFHIPEPairingConfig(PairingIPEConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.fh_ipe_pairing.MIFEFHIPEPairingKeyGenerator`."""

    SCHEME = ("mife", "fh_ipe_pairing")


class MIFEFHMultiIPEPairingConfig(PairingIPEConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.fh_multi_ipe_pairing.MIFEFHMultiIPEPairingKeyGenerator`."""

    SCHEME = ("mife", "fh_multi_ipe_pairing")
    n = SchemeConfig.n(allowed="an int >= 2")
    sec_level = Option("``k`` of the k-Lin assumption", default=2, allowed="a positive int")


class MIFEABUIPFEPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.ab_uipfe_pairing.MIFEABUIPFEPairingKeyGenerator`."""

    SCHEME = ("mife", "ab_uipfe_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(allowed="required: a positive int, the number of slots (``FEConfigError`` without it)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_dim = Option("entries of the longest vector a slot encrypts, and the highest index a key weights",
                     default=4096, allowed="a positive int; n * max_dim * bound_x * bound_y at most 2^48")
    max_rows = Option("rows of a policy's span program (the limit on the policy's size)", default=64,
                      allowed="a positive int")
    max_attributes = Option("labels that a ciphertext may carry (the limit on the size of a set of attributes)",
                            default=64, allowed="a positive int")


class ThresholdMIFEDDHConfig(MIFEDDHConfig, ThresholdConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.ddh_threshold.ThresholdMIFEDDHKeyGenerator`."""

    SCHEME = ("mife", "ddh_threshold")


class ThresholdMIFELWEConfig(MIFELWEConfig, ThresholdSharingConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.lwe_threshold.ThresholdMIFELWEKeyGenerator`."""

    SCHEME = ("mife", "lwe_threshold")
    CRYPTO = {**_MATRIX, **_LEGACY_SHAMIR, **_BUDGET}
    stat_param = STAT_PARAM
    flooding_accounting = FLOODING_ACCOUNTING
    max_partial_decryptions = MAX_PARTIAL_DECRYPTIONS


# ---------------------------------------------------------------------------
# MCFE


class MIFECPABPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.mife.cp_ab_pairing.MIFECPABPairingKeyGenerator`."""

    SCHEME = ("mife", "cp_ab_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(allowed="required: a positive int")
    eta = ETA(default=5)
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    universe = SIFECPABPairingConfig.universe
    max_copies = SIFECPABPairingConfig.max_copies
    max_columns = SIFECPABPairingConfig.max_columns
    max_rows = SIFECPABPairingConfig.max_rows
    policies = Option("the policy of every slot, fixed at setup (a ``Formula`` or its text): one for all slots, or "
                      "a dict from each id of ``lst_nid`` to its policy", default=None,
                      allowed="required; each policy within ``universe``, ``max_columns``, ``max_rows`` and "
                              "``max_copies``")


class MCFEDDHConfig(DDHConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ddh.MCFEDDHKeyGenerator`."""

    SCHEME = ("mcfe", "ddh")
    CRYPTO = _DLOG
    eta = ETA(allowed="a positive int, or one per client (a dict of ``n`` entries)")


class MCFEDDHRistretto255Config(RistrettoConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ddh_ristretto255.MCFEDDHRistretto255KeyGenerator`."""

    SCHEME = ("mcfe", "ddh_ristretto255")
    CRYPTO = _DLOG
    eta = ETA(allowed="a positive int, or one per client (a dict keyed by ``lst_nid``)")


class MCFELWEConfig(LWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.lwe.MCFELWEKeyGenerator`."""

    SCHEME = ("mcfe", "lwe")
    stat_param = STAT_PARAM
    gaussian_sampler = GAUSSIAN_SAMPLER
    label_hash = LABEL_HASH


class MCFEPaillierConfig(PaillierConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.paillier.MCFEPaillierKeyGenerator`."""

    SCHEME = ("mcfe", "paillier")


class MCFEDamgardConfig(DamgardDDHConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.damgard_ddh.MCFEDamgardKeyGenerator`."""

    SCHEME = ("mcfe", "damgard")
    mddh_k = Option("``k`` of the MDDH assumption", default=1, allowed="a positive int")


class MCFERingLWEConfig(RingLWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ring_lwe.MCFERingLWEKeyGenerator`."""

    SCHEME = ("mcfe", "ring_lwe")
    CRYPTO = {**_RING_CRYPTO, **_CT_FORMAT}
    label_hash = LABEL_HASH


class MCFEFullySecLWEConfig(MCFELWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.fullysec_lwe.MCFEFullySecLWEKeyGenerator`."""

    SCHEME = ("mcfe", "fullysec_lwe")


class MCFEFHMultiIPEPairingConfig(PairingIPEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.fh_multi_ipe_pairing.MCFEFHMultiIPEPairingKeyGenerator`."""

    SCHEME = ("mcfe", "fh_multi_ipe_pairing")
    bound_x = BOUND_X(default=10)
    bound_y = BOUND_Y(default=10)


class ThresholdMCFEFHMultiIPEPairingConfig(MCFEFHMultiIPEPairingConfig, ThresholdConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.fh_multi_ipe_pairing_threshold.ThresholdMCFEFHMultiIPEPairingKeyGenerator`."""

    SCHEME = ("mcfe", "fh_multi_ipe_pairing_threshold")


class DecentralizedMCFEFHMultiIPEPairingConfig(MCFEFHMultiIPEPairingConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.fh_multi_ipe_pairing_decentralized.DecentralizedMCFEFHMultiIPEPairingKeyGenerator`."""

    SCHEME = ("mcfe", "fh_multi_ipe_pairing_decentralized")
    n = SchemeConfig.n(allowed="an int >= 2 (checked by ``setup``)")


class ThresholdMCFEDDHConfig(MCFEDDHConfig, ThresholdConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ddh_threshold.ThresholdMCFEDDHKeyGenerator`."""

    SCHEME = ("mcfe", "ddh_threshold")
    eta = ETA
    s = S(default=Derived("``len(lst_sid)``, else 3"))


class DecentralizedMCFEDDHConfig(MCFEDDHConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ddh_decentralized.DecentralizedMCFEDDHKeyGenerator`."""

    SCHEME = ("mcfe", "ddh_decentralized")
    n = SchemeConfig.n(allowed="an int >= 2")
    stat_param = STAT_PARAM
    eta = ETA(allowed="a positive int (one for every client)")


class ThresholdMCFELWEConfig(MCFELWEConfig, ThresholdSharingConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.lwe_threshold.ThresholdMCFELWEKeyGenerator`."""

    SCHEME = ("mcfe", "lwe_threshold")
    CRYPTO = _LEGACY_SHAMIR
    s = S(default=Derived("``len(lst_sid)``, else 3"))
    flooding_accounting = FLOODING_ACCOUNTING(allowed=(PER_SAMPLE,))
    max_partial_decryptions = MAX_PARTIAL_DECRYPTIONS(allowed="none (the option is refused)")


class DecentralizedMCFELWEConfig(MCFELWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.lwe_decentralized.DecentralizedMCFELWEKeyGenerator`."""

    SCHEME = ("mcfe", "lwe_decentralized")


class ThresholdMCFERingLWEConfig(MCFERingLWEConfig, ThresholdSharingConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ring_lwe_threshold.ThresholdMCFERingLWEKeyGenerator`."""

    SCHEME = ("mcfe", "ring_lwe_threshold")
    CRYPTO = {**_RING_CRYPTO, "ct_format": _CT_FORMAT["ct_format"](
        default=Derived("the public parameters' format"), doc="ciphertext format (must be the public parameters')",
    ), **_LEGACY_SHAMIR, **_BUDGET}
    stat_param = STAT_PARAM
    ring_modulus = RING_MODULUS(default=DEFAULT_RING_MODULUS)
    flooding_accounting = FLOODING_ACCOUNTING
    max_partial_decryptions = MAX_PARTIAL_DECRYPTIONS
    flooding = Option("distribution of the flooding noise of the partial decryptions",
                      default=Derived("``uniform``; ``gaussian`` with ``flooding_accounting = 'kl'``"),
                      allowed=FLOODINGS)
    ct_format = Option("ciphertext format (published in the public parameters): binary format 2, or JSON lists",
                       default=DEFAULT_CT_FORMAT, allowed=("json", "binary"))
    key_shares = Option("key shares: a weight part and a label part, or whole key shares per label",
                        default=Derived("``full`` with ``replicated-seeded``, else ``split``"), allowed=KEY_SHARES)


class DecentralizedMCFERingLWEConfig(MCFERingLWEConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ring_lwe_decentralized.DecentralizedMCFERingLWEKeyGenerator`."""

    SCHEME = ("mcfe", "ring_lwe_decentralized")
    n = SchemeConfig.n(allowed="an int >= 2")


class DecentralizedMCFEPaillierConfig(MCFEPaillierConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.paillier_decentralized.DecentralizedMCFEPaillierKeyGenerator`."""

    SCHEME = ("mcfe", "paillier_decentralized")
    n = SchemeConfig.n(allowed="an int >= 2")


class MCFEKPABPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.kp_ab_pairing.MCFEKPABPairingKeyGenerator`."""

    SCHEME = ("mcfe", "kp_ab_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(allowed="required: a positive int (``FEConfigError`` without it)")
    eta = ETA(allowed="1 (each client encrypts one scalar under a tag)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_rows = Option("rows of a policy's span program (the limit on the policy's size)", default=64,
                      allowed="a positive int")
    max_attributes = Option("labels that a ciphertext may carry (the limit on the size of a set of attributes)",
                            default=64, allowed="a positive int")


class MCFEKPABPairingPerClientConfig(MCFEKPABPairingConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.kp_ab_pairing_per_client.MCFEKPABPairingPerClientKeyGenerator`."""

    SCHEME = ("mcfe", "kp_ab_pairing_per_client")


class MCFEABUIPFEPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.ab_uipfe_pairing.MCFEABUIPFEPairingKeyGenerator`."""

    SCHEME = ("mcfe", "ab_uipfe_pairing")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(allowed="required: a positive int (``FEConfigError`` without it)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_dim = Option("entries of the longest vector a client encrypts, and the highest index a key weights",
                     default=4096, allowed="a positive int; n * max_dim * bound_x * bound_y at most 2^48")
    max_rows = Option("rows of a policy's span program (the limit on the policy's size)", default=64,
                      allowed="a positive int")
    max_attributes = Option("labels that a ciphertext may carry (the limit on the size of a set of attributes)",
                            default=64, allowed="a positive int")


class DecentralizedMCFEUIPFEPairingConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized.DecentralizedMCFEUIPFEPairingKeyGenerator`."""

    SCHEME = ("mcfe", "uipfe_pairing_decentralized")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(allowed="required: a positive int, the parties registered at setup (``FEConfigError`` "
                       "without it)")
    bound_x = BOUND_X(default=16)
    bound_y = BOUND_Y(default=16)
    max_dim = Option("entries of the longest vector a party encrypts, and the highest index a key weights",
                     default=4096, allowed="a positive int; n * max_dim * bound_x * bound_y at most 2^48")


# ---------------------------------------------------------------------------
# quadratic FE


class QuadraticQuadConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.quadratic.quad.QuadraticQuadKeyGenerator`."""

    SCHEME = ("quadratic", "quad")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(doc="length of ``x``", default=2, allowed="a positive int")
    m = Option("length of ``y``", default=Derived("``n``"), allowed="a positive int")
    bound = BOUND(default=16, doc="bound on the entries of ``x``, ``y`` and the function matrix")


class QuadraticSGPConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.quadratic.sgp.QuadraticSGPKeyGenerator`."""

    SCHEME = ("quadratic", "sgp")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(doc="length of ``x`` and ``y``", default=Derived("``eta``, else 2"), allowed="a positive int")
    eta = ETA(default=2, doc="the default of ``n``")
    bound = BOUND(default=16, doc="bound on the entries of ``x``, ``y`` and the function matrix")


class QuadraticMIQFEConfig(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.quadratic.miqfe.QuadraticMIQFEKeyGenerator`."""

    SCHEME = ("quadratic", "miqfe")
    sec_param = PairingIPEConfig.sec_param
    pairing_group_param = PAIRING_GROUP_PARAM
    n = SchemeConfig.n(doc="number of users", allowed="an int >= 2 (required)")
    m = Option("inputs per user", default=2, allowed="a positive int")
    bound_x = BOUND_X(default=8)
    bound_c = Option("bound on the coefficients of the quadratic function", default=8, allowed="a positive int")
    mddh_k = Option("``k`` of the bilateral MDDH assumption", default=2, allowed="an int >= 2")


# ---------------------------------------------------------------------------
# bounded-key FE (0.6)


class BCFEGCRistretto255Config(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.bcfe.gc_ristretto255.BCFEGCRistretto255KeyGenerator`."""

    SCHEME = ("bcfe", "gc_ristretto255")
    sec_param = SchemeConfig.sec_param(doc="recorded only (the group and the 128-bit labels are fixed)")
    circuit = Option("the public circuit ``C(w, x)`` with its layouts (a library circuit of "
                     ":mod:`pyfe4ai.circuits`); the scheme garbles ``guard(C)``", default=None,
                     allowed="required: a ``pyfe4ai.circuits.ParamCircuit`` (``FEConfigError`` without it)")
    max_keys = Option("the cap on the slots (keys of distinct functions or requesters) the setup issues in all",
                      default=16, allowed="an int in ``[1, 2^63)``; ``set_max_keys`` may raise it after setup, never "
                      "below the slots listed")
    data_wires = Option("how the data bits enter the garbling: known to the garbler (folded into the tables), or as "
                        "input labels in the ciphertext (SS10's form; 1.3 to 1.6 times the size for the library "
                        "circuits)", default="hardwired",
                        allowed=("hardwired", "labels"))
    key_mode = Option("who makes a slot's selected key pairs: the authority, which keeps or hands out the key "
                      "(``issue_key``, h1), or the key holder, which sends its public keys (``authorize``, h2)",
                      default="h1", allowed=("h1", "h2"))
    keep_issued_keys = Option("h1: the authority keeps each key it issues and hands it out again on a repeated "
                              "request of the same requester and function", default=True, allowed="a bool")
    issuance_policy = Option("who may get a key: a policy over the requester's attributes, checked before any slot "
                             "is taken (not a cryptographic access control)", default=None,
                             allowed="a ``pyfe4ai.policy`` formula, or ``None`` (every requester)")
    gc_hash = Option("the gate hash of the garbling", default="shake128", allowed=("shake128",))
    label_bits = Option("the length of the wire labels in bits", default=128, allowed=(128,))
    CRYPTO = {
        "authority_vk": Option("the authority's pinned Ed25519 verification key (its ``verification_key``, obtained "
                               "over a channel the encryptor trusts): ``encrypt`` uses only a slot list signed under "
                               "it, and never one older than, or diverging from, a list the same object already encrypted to", default=None,
                               allowed="``None``, 64 lowercase hex digits or 32 bytes of a valid key"),
        "security_profile": Option("the encryptor's rule for a slot list that is not authenticated: ``standard`` "
                                   "refuses to encrypt without a pinned ``authority_vk``, ``toy`` warns",
                                   default="toy", allowed=("toy", "standard")),
        "min_slot_list_version": Option("``encrypt`` refuses a slot list of a lower version (an older list replayed); "
                                        "it binds only with a pinned ``authority_vk`` (a forger signs any version)",
                                        default=0, allowed="an int in ``[0, 2^63)``"),
    }


class BCFEGCMLKEMConfig(BCFEGCRistretto255Config):
    """Config of :class:`~pyfe4ai.schemes.bcfe.gc_mlkem.BCFEGCMLKEMKeyGenerator`: the options of
    ``bcfe/gc_ristretto255``."""

    SCHEME = ("bcfe", "gc_mlkem")


class BCFEGVW12Ristretto255Config(SchemeConfig):
    """Config of :class:`~pyfe4ai.schemes.bcfe.gvw12_ristretto255.BCFEGVW12Ristretto255KeyGenerator`."""

    SCHEME = ("bcfe", "gvw12_ristretto255")
    sec_param = SchemeConfig.sec_param(doc="recorded only (the group and the 128-bit labels are fixed)")
    stat_param = SchemeConfig.stat_param(
        doc="sigma: the combinatorial events of GVW12 Sec. 5.2 (key sets that intersect too much, zero-sharings "
        "that are not fresh) fail with probability at most ``2^-sigma``; sets the number of instances",
        default=Derived("40 (``toy``), 128 (``standard``)"), allowed="an int in ``[1, 256]``",
        standard="at least 128")
    circuit = Option("the public circuit ``C(w, x)`` with its layouts; its data degree must be at most 16",
                     default=None, allowed="required: a ``pyfe4ai.circuits.ParamCircuit`` (``FEConfigError`` "
                     "without it)")
    q = Option("the collusion bound: coalitions of at most ``q`` keys are covered", default=2,
               allowed="an int in ``[1, 16]``")
    data_wires = Option("how the shares enter the garbling of each instance", default="hardwired",
                        allowed=("hardwired", "labels"))
    max_bytes = Option("refuse a setting whose public key, ciphertext or key exceeds this many bytes",
                       default=256 * 2 ** 20, allowed="an int in ``[1, 2^40]``")
    max_group_ops = Option("refuse a setting whose setup, encryption or decryption exceeds this many variable-base "
                           "scalar multiplications", default=2 ** 24, allowed="an int in ``[1, 2^40]``")


class BCFEGVW12Ristretto255AdaptiveConfig(BCFEGVW12Ristretto255Config):
    """Config of :class:`~pyfe4ai.schemes.bcfe.gvw12_ristretto255_adaptive.BCFEGVW12Ristretto255AdaptiveKeyGenerator`
    (the options of ``bcfe/gvw12_ristretto255``)."""

    SCHEME = ("bcfe", "gvw12_ristretto255_adaptive")


# ---------------------------------------------------------------------------
# option names


#: Keys of versions <= 0.2.0 that the key generators of those versions read and
#: these ignore.
LEGACY_OPTIONS = frozenset({"bound_u", "label_modulus", "u_bound"})

#: The name of every option of a key generator or a crypto object of any scheme.
_ALL_OPTIONS = frozenset(
    name for klass in (*_CONFIGS.values(), CryptoConfig) for name in (*klass.OPTIONS, *getattr(klass, "CRYPTO", ()))
)


def check_options(config: dict, scheme: tuple | None, subclass: bool = False) -> None:
    """Check the names of the options of a key generator's *config*.

    A misspelt option would otherwise leave its default in place without a
    word, and for ``security_profile`` that default is ``toy``. A config may
    be shared between schemes, or with the scheme's crypto objects, so a name
    that some scheme declares stays accepted, except under ``standard``: that
    profile has no floor under every setting, and ``m=4`` on a threshold
    scheme would leave ``t`` at its default.

    Args:
        config: The key generator's configuration.
        scheme: ``(family, variant)`` of the key generator, or ``None`` if it
            is not a registered scheme: its options are its own, and not
            checked.
        subclass: The key generator extends the one of *scheme* and may read
            options of its own, which it has no way to declare, so that a
            name unknown here is only warned of.

    Raises:
        FEConfigError: For a key that no scheme declares, or an option of
            another scheme under ``standard``.

    Warns:
        FEWarning: For an option of another scheme, or a key of
            :data:`LEGACY_OPTIONS`: this key generator ignores it.
    """
    if scheme is None:
        return
    klass = config_class(scheme)
    shared = config.get("security_profile") != STANDARD
    for key in config:
        if key in klass.OPTIONS or key in klass.CRYPTO:
            continue
        if subclass or key in LEGACY_OPTIONS or (shared and key in _ALL_OPTIONS):
            warn_at_caller("{}/{} has no option {!r}".format(scheme[0], scheme[1], key), FEWarning)
        else:
            raise FEConfigError("{}/{} has no option {!r}; its options are {}".format(
                scheme[0], scheme[1], key, ", ".join(sorted(klass.OPTIONS))))


# ---------------------------------------------------------------------------
# refused and constrained combinations (documentation)


class Combination:
    """A combination of options a key generator or crypto object refuses (or
    accepts with a warning), for the documentation.

    Args:
        schemes: The schemes (``family/variant``, or a kind such as ``ring_lwe``).
        when: The combination.
        outcome: What happens (the exception, or the warning), and when.
    """

    def __init__(self, schemes: str, when: str, outcome: str) -> None:
        self.schemes = schemes
        self.when = when
        self.outcome = outcome


#: The combinations of options that are refused or constrained, besides the
#: profile's minima (:data:`STANDARD_MINIMA`) and refusals (the registry's
#: ``refused``).
COMBINATIONS = (
    Combination("pairing schemes", "``security_profile = 'standard'`` with ``pairing_group_param`` "
                "other than ``BLS12-381``", "``FEValidationError``; with ``BLS12-381`` a "
                "``FESecurityWarning`` (about 120 to 126-bit security)"),
    Combination("``sife/lwe``, ``mife/lwe``, the MCFE LWE schemes (``mcfe/lwe``, ``fullysec_lwe``, "
                "``lwe_threshold``, ``lwe_decentralized``), the Ring-LWE schemes",
                "``security_profile = 'standard'`` with ``gaussian_sampler = 'rounded'`` (also a crypto "
                "object's, for public parameters made under ``standard``)", "``FEValidationError``"),
    Combination("Ring-LWE schemes", "``security_profile = 'standard'`` with an explicit ``ring_n`` whose "
                "modulus falls below the 128-bit table, or bounds too large for any tabulated dimension",
                "``FEValidationError``"),
    Combination("LWE schemes", "``security_profile = 'standard'`` with an explicit ``lwe_n`` below the "
                "128-bit table, or bounds too large for any tabulated dimension", "``FEValidationError``"),
    Combination("``sife/ring_lwe``, ``sife/fullysec_ring_lwe``", "``ring_modulus`` other than ``prime``",
                "``FEValidationError``"),
    Combination("``mcfe/ring_lwe``, ``mcfe/ring_lwe_decentralized``", "``ring_modulus = "
                "'rns'`` with a modulus that two NTT primes below 2^62 cannot hold (above about 124 bits; large "
                "bounds; ``mife/ring_lwe`` then takes three or more)", "``FEValidationError``"),
    Combination("``sife/fullysec_ring_lwe``", "``m <= 4``", "``FEValidationError``"),
    Combination("``mife/lwe_threshold``, ``mcfe/lwe_threshold``, ``mcfe/ring_lwe_threshold``",
                "``sharing = 'shamir'`` with ``t < s``", "``FEValidationError`` under ``standard``, "
                "else a ``FESecurityWarning``"),
    Combination("``mife/lwe_threshold``, ``mcfe/ring_lwe_threshold``", "``flooding_accounting = 'kl'`` "
                "with ``t != s``, or without a positive ``max_partial_decryptions``; "
                "``max_partial_decryptions`` with ``per-sample``", "``FEValidationError``"),
    Combination("``mife/lwe_threshold``", "``flooding_accounting = 'kl'`` with a sharing other than "
                "``shamir``", "``FEValidationError``"),
    Combination("``mcfe/ring_lwe_threshold``", "``flooding_accounting = 'kl'`` with "
                "``flooding = 'uniform'`` or a sharing other than ``shamir``", "``FEValidationError``"),
    Combination("``mcfe/ring_lwe_threshold``", "``key_shares = 'split'`` with "
                "``sharing = 'replicated-seeded'``", "``FEValidationError``"),
    Combination("``mcfe/ring_lwe_threshold``", "``ring_modulus = 'rns'`` with a factor of the modulus "
                "not above ``s``", "``FEValidationError``"),
    Combination("``mcfe/ring_lwe_threshold`` (crypto)", "``ct_format`` other than the public "
                "parameters'", "``FEValidationError``"),
    Combination("``mcfe/lwe_threshold``", "any ``flooding_accounting`` other than ``per-sample``, or "
                "``max_partial_decryptions``", "``FEValidationError``"),
    Combination("threshold schemes", "``t`` outside ``1 .. s`` (also the defaults ``t = 2``, ``s = 1``), "
                "or ``s`` other than ``len(lst_sid)``", "``FEValidationError``"),
    Combination("threshold LWE / Ring-LWE servers (crypto)", "a Shamir key share with ``t < s`` (versions "
                "<= 0.3.0) without ``legacy_shamir = 'warn'``, or under ``standard``",
                "``FESchemeError`` at the partial decryption"),
    Combination("``mife/lwe_threshold``, ``mcfe/ring_lwe_threshold`` servers (crypto)",
                "``flooding_accounting = 'kl'`` public parameters without a ``partial_budget``, or one above "
                "their ``max_partial_decryptions``", "``FESchemeError`` / ``FEValidationError``"),
    Combination("DDH schemes", "``group`` other than the scheme's (``modp``, or ``ristretto255``)",
                "``FEValidationError``"),
    Combination("``mcfe/ddh``", "``eta`` as a dict whose length is not ``n``", "``FEValidationError``"),
    Combination("``mcfe/ddh_decentralized``", "``eta`` as a dict", "``FEValidationError``"),
    Combination("decentralised MCFE (DDH, DCR, LWE, Ring-LWE, FH)", "``n < 2``",
                "``FEValidationError`` at ``setup``"),
    Combination("``mife/fh_multi_ipe_pairing``", "``n = 1``", "``FEKeyError``"),
    Combination("``quadratic/miqfe``", "no ``n``", "``FEValidationError``"),
    Combination("Damgard and Paillier schemes", "bounds too large for the modulus (``2 n eta bound^2`` "
                "not below ``q``, or ``N``): raise ``modulus_length`` / ``bit_length``",
                "``FEValidationError`` (``ValueError`` for ``sife/paillier``)"),
    Combination("``mcfe/damgard``", "``mddh_k < 1``", "``FEValidationError``"),
    Combination("``sife/part_fh_ipe_pairing``", "``subspace_dim`` not in ``1 .. eta - 1``; "
                "``bound < subspace_dim * coeff_bound`` (at a public encryption)", "``FEValidationError``"),
    Combination("``sife/cp_ab_pairing``", "no ``universe``; ``eta * bound_x * bound_y`` above ``2^48``",
                "``FEConfigError`` (no ``universe``); ``FEValidationError`` (the bound)"),
    Combination("``sife/cp_ab_pairing_adaptive``", "no ``universe``; ``eta * bound_x * bound_y`` above ``2^36`` "
                "(the discrete log of each decryption has a base of its own)",
                "``FEConfigError`` (no ``universe``); ``FEValidationError`` (the bound)"),
    Combination("``sife/kp_ab_pairing``", "``eta * bound_x * bound_y`` above ``2^48``", "``FEValidationError``"),
    Combination("``sife/kp_ab_pairing_adaptive``", "``eta * bound_x * bound_y`` above ``2^48``; ``max_copies`` "
                "above ``max_rows``", "``FEValidationError``"),
    Combination("``mife/cp_ab_pairing``", "no ``n``, ``universe`` or ``policies``; ``policies`` as a dict that "
                "does not name every id of ``lst_nid``; a policy outside the limits; ``n * eta * bound_x * bound_y`` "
                "above ``2^48``", "``FEConfigError`` (a missing option); ``FEValidationError`` (the others)"),
    Combination("``mcfe/kp_ab_pairing`` and ``mcfe/kp_ab_pairing_per_client``",
                "no ``n``; ``eta`` other than 1; ``n * bound_x * bound_y`` above ``2^48``",
                "``FEConfigError`` (no ``n``); ``FEValidationError`` (the others)"),
    Combination("a known-insecure scheme (``mcfe/kp_ab_pairing``, ``mcfe/kp_ab_pairing_per_client``)",
                "``security_profile = 'toy'`` "
                "(``standard`` refuses it, see above)", "built, with a ``FESecurityWarning`` from the key generator "
                "and the crypto objects"),
    Combination("the other pairing and quadratic schemes", "a discrete-log bound above ``2^48`` (e.g. "
                "``eta bound_x bound_y``, ``n m bound^3``)", "``ValueError`` at decryption (quadratic "
                "schemes: ``None`` and a warning)"),
)
# the stateless bounded-collusion schemes
COMBINATIONS = COMBINATIONS + (
    Combination("``bcfe/gvw12_ristretto255`` and ``bcfe/gvw12_ristretto255_adaptive``",
                "no ``circuit``; a circuit of data degree above 16; ``q``, ``stat_param``, ``max_bytes``, "
                "``max_group_ops`` out of range (``stat_param`` below 128 under ``standard``); public key, "
                "ciphertext, key or work above ``max_bytes`` / ``max_group_ops``",
                "``FEConfigError`` (no ``circuit``); ``FEValidationError`` (the others, with the sizes)"),
)
# 0.6: the bounded-key scheme
COMBINATIONS = COMBINATIONS + (
    Combination("``bcfe/gc_ristretto255``", "no ``circuit``; a ``circuit`` that is not a ``ParamCircuit``, "
                "``max_keys`` not a positive int, ``keep_issued_keys`` not a bool, an ``issuance_policy`` that is "
                "not a formula, or a value of ``data_wires``, ``key_mode``, ``gc_hash``, ``label_bits`` not listed",
                "``FEConfigError`` (no ``circuit``); ``FEValidationError`` (the others)"),
    Combination("``bcfe/gc_ristretto255`` (crypto objects)", "``security_profile = 'standard'`` without "
                "``authority_vk``; an unsigned slot list (``bcfe_version`` 1) or one of another key with "
                "``authority_vk``; ``security_profile = 'toy'`` without ``authority_vk``",
                "``FEConfigError`` at ``encrypt``; ``FEValidationError``; a ``FESecurityWarning`` at ``encrypt``"),
)


# ---------------------------------------------------------------------------
# the documentation page


def _value(value) -> str:
    if isinstance(value, Derived):
        return value.text
    if value is None:
        return "--"
    return "``{!r}``".format(value)


def _allowed(allowed) -> str:
    if allowed is None:
        return ""
    if isinstance(allowed, tuple):
        return ", ".join("``{}``".format(a) for a in allowed)
    return allowed


def _standard(cls: type[SchemeConfig], name: str, option: Option) -> str:
    kind = SCHEME_KIND.get(cls.SCHEME)
    parts = []
    if kind in STANDARD_MINIMA and name in STANDARD_MINIMA[kind]:
        parts.append(">= ``{}`` (its default)".format(STANDARD_MINIMA[kind][name]))
    if name in STANDARD_PRESETS.get(kind, {}):
        parts.append("``{!r}``".format(STANDARD_PRESETS[kind][name]))
    if kind == "pairing" and name == "pairing_group_param":
        parts.append("``{}`` only".format(STANDARD_PAIRING_GROUP))
    if option.standard:
        parts.append(option.standard)
    return "; ".join(parts)


def _table(rows: list[tuple[str, ...]], header: tuple[str, ...]) -> list[str]:
    out = [".. list-table::", "   :header-rows: 1", ""]
    for row in [header] + rows:
        out.append("   * - " + row[0])
        out.extend("     - " + cell for cell in row[1:])
    out.append("")
    return out


def _heading(text: str, mark: str) -> list[str]:
    return [text, mark * len(text), ""]


def options_rst() -> str:
    """The page *Configuration options* of the documentation, from the
    declarations of this module (``docs/configuration.rst``)."""
    lines = _heading("Configuration options", "=")
    lines += [
        ".. This page is generated by pyfe4ai.core.config.options_rst(); "
        "tests/config/test_config.py checks that it is current.",
        "",
        "A key generator takes its configuration as a mapping of options; it is converted into the config "
        "class of its scheme (:mod:`pyfe4ai.core.config`) and completed by its security profile before the key "
        "generator is built. Crypto objects take their config as given. A key generator refuses a key that no "
        "scheme declares (``FEConfigError``), so that a misspelt ``security_profile`` does not give the ``toy`` "
        "profile. It ignores, with a ``FEWarning`` that names it, an option of another scheme and a key of versions "
        "<= 0.2.0 (" + ", ".join("``{}``".format(key) for key in sorted(LEGACY_OPTIONS)) + "). Under ``standard`` an "
        "option of another scheme is refused too: ``m=4`` on a threshold scheme would leave ``t`` at its default. A "
        "subclass of a key generator may read options of its own, so a key that its scheme does not declare only "
        "draws the warning: there a misspelt ``security_profile`` does leave the ``toy`` profile.",
        "",
    ]
    lines += _heading("Server and client ids", "-")
    lines += [
        "A server id (an entry of ``lst_sid``) or a client id (an entry of ``lst_nid``) is a ``str`` or an ``int`` "
        "(not a ``bool``; :mod:`pyfe4ai.core.ids`), and one list holds ids of one of the two types. A key generator "
        "(and ``FESchemeWrapper``) refuses with ``FEValidationError`` a list of other values (``bytes``, floats, "
        "``None``, ``bool``, tuples, numpy integers), a list that mixes ``str`` and ``int`` ids (JSON names ``1`` "
        "and ``\"1\"`` alike) and a value that is not a list or tuple (a string, a set, a dict): convert numpy "
        "integers with ``int()``, other ids with ``str()``. Partial decryptions, key shares, ``EncryptedGradient`` "
        "and ``ThresholdPartial`` carry ids of these two types only.",
        "",
        "After setup, wherever an id is given -- the server or client named when keys are issued, a crypto "
        "object's ``id``, the enrolled servers of ``share_decrypt``, ``servers=`` and ``server=`` of the ML "
        "adapter, ``nid=`` of ``encrypt_gradient``, the keys of the weights and encrypted gradients the adapter "
        "aggregates, the ids of partial decryptions and gradients read back -- a "
        "numpy integer (``numpy.integer``) is read as the ``int`` it equals (``list(rng.choice(lst_sid, t, "
        "replace=False))`` gives such ids), so that key shares, partial decryptions and gradients carry plain "
        "ints. Other values that equal an id (``1.0``, ``True``, ``numpy.bool_``) are no ids: the key generators "
        "issue no key share and no encryption key for them (``None``, as for an unknown server or client), a "
        "server refuses an enrolled set that "
        "holds one, or an ``id`` that is one, and the ML adapter refuses such servers and such keys -- before anything is "
        "computed.",
        "",
        "JSON writes an integer that keys an object as a string (``1`` becomes ``\"1\"``). The ML adapter reads "
        "integer ids back from the JSON of its records (``EncryptedGradient``, ``ThresholdPartial``), and a "
        "threshold server finds its tag in a ciphertext that went through JSON; an application that moves other "
        "objects keyed by ids through JSON itself (key shares, the ciphertexts of a request as "
        "``{nid: ciphertext}``) uses string ids.",
        "",
    ]
    lines += _heading("Security profiles", "-")
    rows = []
    refused_ids = {s.key for s in SCHEMES if s.refused}
    for kind in sorted({k for k in SCHEME_KIND.values()}):
        members = [s for s, k in SCHEME_KIND.items() if k == kind]
        if all(s.refused for s in SCHEMES if s.kind == kind) or (kind not in STANDARD_MINIMA and kind != "pairing"):
            standard = "refused"
            listed = members
        else:
            # a scheme that ``standard`` refuses does not meet the minima of its kind: it is not in the row, but in the
            # list of refused schemes below the table
            listed = [s for s in members if s not in refused_ids]
            if kind == "pairing":
                standard = "``pairing_group_param = '{}'`` only, with a ``FESecurityWarning``".format(
                    STANDARD_PAIRING_GROUP)
            else:
                standard = "; ".join(["``{}`` >= ``{}``".format(k, v) for k, v in STANDARD_MINIMA[kind].items()]
                                     + ["``{} = {!r}``".format(k, v)
                                        for k, v in STANDARD_PRESETS.get(kind, {}).items()]) or "nothing to set"
        rows.append((kind, ", ".join("``{}/{}``".format(*s) for s in listed), standard))
    lines += [
        "``security_profile = 'toy'`` (the default) uses the config as given. ``'standard'`` sets the minima "
        "below where the config has no value and refuses weaker ones (``FEValidationError``); see "
        ":mod:`pyfe4ai.core.profiles`. A scheme that ``standard`` refuses outright is not in the row of its kind, "
        "which holds the schemes that it accepts, but in the list below the table (a kind of which every scheme "
        "is refused is shown whole, as ``refused``).",
        "",
    ]
    lines += _table(rows, ("kind", "schemes", "under ``standard``"))
    lines += ["Refused under ``standard`` (``FEValidationError``):", ""]
    refused: dict[str, list[str]] = {}
    for scheme in SCHEMES:
        if scheme.refused:
            refused.setdefault(scheme.refused, []).append("``{}``".format(scheme.id))
    for reason, names in refused.items():
        lines.append("* {}: {}.".format(", ".join(names), reason))
    lines.append("")
    lines += _heading("Refused and constrained combinations", "-")
    lines += _table([(c.schemes, c.when, c.outcome) for c in COMBINATIONS], ("schemes", "options", "outcome"))
    lines += _heading("Options of every key generator", "-")
    lines += _table([(name, o.doc, _value(o.default), _allowed(o.allowed)) for name, o in SchemeConfig.OPTIONS.items()],
                    ("option", "meaning", "default", "accepted"))
    lines += ["Crypto objects take:", ""]
    lines += _table([(name, o.doc, _value(o.default), _allowed(o.allowed)) for name, o in CryptoConfig.OPTIONS.items()],
                    ("option", "meaning", "default", "accepted"))
    lines += _heading("Options of each scheme", "-")
    lines += ["The options of every key generator above, where a scheme changes them, and the scheme's own.", ""]
    from pyfe4ai.core import stability

    for scheme, cls in _CONFIGS.items():
        scheme_id = "{}/{}".format(*scheme)
        experimental = stability.EXPERIMENTAL_OPTIONS.get(scheme_id, {})
        lines += _heading("``{}``".format(scheme_id), "~")
        lines += [":class:`~pyfe4ai.core.config.{}`; kind ``{}``; tier ``{}`` (:doc:`compatibility`).".format(
            cls.__name__, SCHEME_KIND.get(scheme), stability.tier(scheme_id)), ""]
        rows = []
        for name, option in cls.OPTIONS.items():
            if option is SchemeConfig.OPTIONS.get(name) and not _standard(cls, name, option):
                continue
            doc = option.doc
            if name in experimental:
                doc += "; **experimental** value{}: {} (not covered by the compatibility policy)".format(
                    "s" if len(experimental[name]) > 1 else "",
                    ", ".join("``{}``".format(v) for v in sorted(experimental[name])))
            rows.append((name, doc, _value(option.default), _standard(cls, name, option),
                         _allowed(option.allowed)))
        lines += _table(rows, ("option", "meaning", "default", "``standard``", "accepted"))
        if cls.CRYPTO:
            lines += ["Crypto objects also take:", ""]
            lines += _table([(name, o.doc, _value(o.default), _allowed(o.allowed)) for name, o in cls.CRYPTO.items()],
                            ("option", "meaning", "default", "accepted"))
    return "\n".join(lines).rstrip() + "\n"
