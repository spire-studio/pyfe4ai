"""
Key-Policy Attribute-Based Inner-Product Functional Encryption over Pairings, adaptively secure
| "Multi-Client Functional Encryption with Fine-Grained Access Control"
| By Ky Nguyen, Duong Hieu Phan and David Pointcheval, ASIACRYPT 2022
| (ePrint 2022/215, revision of 2022-09-18) -- Sec. 4 Fig. 1 **with** the boxed components,
| with the monotone span programs of :mod:`pyfe4ai.policy`.

* type:     public-key encryption of a vector under a set of attribute labels; a functional key for a vector ``y``
  and a policy opens ``<x, y>`` when the labels satisfy the policy
* setting:  asymmetric pairing group (default BLS12-381), SXDH
* status:   experimental (registry)

This is the version of Fig. 1 that NPP22 **proves**: Thm. 7 shows it adaptively IND-CPA secure from SXDH, for one
challenge ciphertext and any number of keys, with ``Adv <= (2 eta K (P (6 P + 3) + 2) + 5) Adv_SXDH`` for ``K`` keys,
``P`` the most attributes in a queried policy (the bound as App. B.3 states it; the main text calls ``P`` the
attributes the adversary uses); several challenge ciphertexts follow by a hybrid argument (public key, with
a loss of their number). The adversary chooses the challenge attributes and messages after seeing the public
parameters and keys. ``sife/kp_ab_pairing`` is the selective version of the same figure (without the boxes), which the
paper does not prove.

The boxed components change the dimensions only: ``(F, F*)`` are dual bases of ``G1^(eta+7)`` and ``G2^(eta+7)``
and ``(H, H*)`` of ``G1^(eta+3)`` and ``G2^(eta+3)``, and every vector the scheme computes has zeros in the added
coordinates; they are the hidden subspaces the proof uses (App. B.3, Fig. 9). So the algorithms are those of the
selective version:

* Setup: ``mu, z`` in ``Z_q^*``, ``S, U`` in ``(Z_q^*)^eta``; the public parameters hold ``h1 + mu h2``, ``h3``,
  ``f1, f2, f3`` and ``[s_i + mu u_i]_1``; the master key ``z``, ``S``, ``U`` and ``f1*, f2*, f3*``,
  ``h1*, h2*, h3*``.
* KeyGen(y, P): for the span program ``M`` of ``P``, a random ``a0`` and the shares ``a_j = (M (a0, r))_j``, and a
  random ``pi_j`` per row: ``k*_j = (pi_j (j, 1), a_j z, 0, ..., 0)_F*`` and
  ``k*_ipfe = (<S, y>, <U, y>, a0 z, 0, ..., 0)_H*``.
* Enc(x, S): ``c_j = (sigma_j (1, -j), psi, 0, ..., 0)_F`` per label ``j`` of ``S``,
  ``t_i = [omega (s_i + mu u_i) + x_i]_1``, ``c_ipfe = omega (h1 + mu h2) + psi h3``.
* Dec: ``sum_j w_j e(c_j, k*_j) + e(prod_i t_i^(y_i), g2) - e(c_ipfe, k*_ipfe) = [<x, y>]_T`` for the
  reconstruction coefficients ``w_j``, and a bounded discrete log in the base ``e(g1, g2)``.

**Copies of a label.** As in ``sife/cp_ab_pairing``, a label on several rows of a policy takes one *copy*
per row, ``(label, 1)``, ``(label, 2)``, ..., each an attribute of its own (hashed to ``Z_q`` with its copy number,
:func:`copy_to_zq`), and a ciphertext carries every copy, up to ``max_copies``, of each of its labels. Every
attribute is then on one row at most. ``max_copies`` defaults to 1: a policy with a
repeated label is refused unless the key generator is configured for more copies, which multiply the ciphertext.

Only the first three vectors of each basis are ever used (published, or kept in the master key); the others exist in
the proof only. They are therefore not drawn: :func:`~pyfe4ai.primitives.pairing.dpvs.random_dual_rows` draws the
first three rows of ``F`` and ``F*`` (and of ``H``, ``H*``) with exactly the joint distribution that they have in a
uniformly random dual pair, without the ``(eta + 7) x (eta + 7)`` inversion.

Sizes (BLS12-381: 48 bytes per element of G1, 96 per element of G2, before the text encoding of the records): a
ciphertext of ``m`` labels holds ``m c (eta + 7) + 2 eta + 3`` elements of G1 (``c = max_copies``), a key for a policy
of ``r`` rows
``r (eta + 7) + eta + 3`` elements of G2 (the selective version: ``8 m + eta + 4`` and ``8 r + 4``), and a decryption
takes about ``r (eta + 7) + eta + 4`` pairings in one product. Everything but ``t`` grows with ``eta`` per label and
per row: keep ``eta`` small (tens). A decryption decodes and checks every element of the ciphertext before it applies
the policy, up to ``max_attributes c (eta + 7) + 2 eta + 3``: a service that decrypts ciphertexts from untrusted
parties keeps these limits small.

Ciphertexts are malleable and not authenticated, and the proof is against eavesdroppers only: anyone can multiply
``t_i`` by ``g1``, which adds ``y_i`` to what a key decrypts, or multiply two ciphertexts of one set of attributes,
which adds their inner products. Authenticate ciphertexts where tampering matters.

The policy of a key and the attributes of a ciphertext are public. Keys are trusted input to the decryption: the
``pp_binding`` of a key tells the objects of two setups apart and is not a signature. Threshold key issuance is
available as an experimental capability (``distributed_keygen``,
:mod:`~pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue`): ``s >= 2 tau + 1`` key servers hold shares of the
master key and any ``2 tau + 1`` of them issue a key together, without messages between servers; against at most
``tau`` servers (and any number of users) corrupted before setup the scheme's security is inherited, by the project's
own argument, not published; at least ``tau + 1`` honest servers approve every key, and every one of the ``2 tau + 1``
must answer correctly (``s >= 3 tau + 1`` to issue while ``tau`` are down); see that module for the conditions. A
linear ``t``-of-``s`` issuance, as for ``sife/cp_ab_pairing``, is not offered: whoever holds the exponents of ``f1*,
f2*, f3*`` can move any key row to another attribute, and whoever knows the ratio of the randomness of two rows of
one key can forge rows, so the issuance keeps both in shares and multiplies them, which needs ``2 tau + 1`` servers.
None is offered for ``sife/kp_ab_pairing``. The ``standard`` profile
accepts the scheme on BLS12-381 with the warning of every pairing scheme (about 120 to 126-bit security).

Deviations (those of ``sife/kp_ab_pairing``, and):

* ``g1`` and ``g2`` are random generators drawn at setup.
* ``y_i`` and ``x_i`` may be negative within their bounds; the discrete log covers ``|<x, y>| <= eta bound_x
  bound_y``.
* ``[y_i]_2`` (``m*_i``) is not part of the key: the decryption computes ``e(prod_i t_i^(y_i), g2)``.
* An attribute is a label and a copy number, hashed to ``Z_q`` by :func:`copy_to_zq`; a label on several rows of a
  policy takes one copy per row (above).
* Policies are compiled by :func:`~pyfe4ai.policy.msp.compile_formula`, at most ``max_rows`` rows; a ciphertext
  carries at most ``max_attributes`` labels of at most
  :data:`~pyfe4ai.schemes.common.kp_ab.MAX_LABEL_CHARS` characters.
* Only the first three rows of the four bases are drawn (see above); the master key keeps the exponents of
  ``f1*, f2*, f3*`` and ``h1*, h2*, h3*`` (the same keys as from the group elements of the paper).
"""

from __future__ import annotations

import hashlib
import json
import logging

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.pairing import KPABAdaptiveCiphertext
from pyfe4ai.core.formats.pairing import KPABAdaptiveFunctionalKey
from pyfe4ai.core.formats.pairing import KPABAdaptiveParameters
from pyfe4ai.core.formats.pairing import KPABAdaptiveRecord
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy import (
    ATTR_HASH,
    DEFAULT_MAX_ROWS,
    POLICY_COMPILER,
    attribute_to_zq,
    canonical_encoding,
    from_canonical,
    policy_digest,
    read_once_rows,
)
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.dpvs import combine, encode, random_dual_rows
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, ZR, PairingGroup, multi_pair, multiexp, multiexp_many
from pyfe4ai.primitives.pairing.pairing_backend import pow_many
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, check_asymmetric
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.primitives.pairing.pairing_utils import serialize_matrix_g
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_dlog_limit as _check_dlog_limit
from pyfe4ai.schemes.common.ac_codec import check_length as _check_length
from pyfe4ai.schemes.common.ac_codec import check_marker as _check_marker
from pyfe4ai.schemes.common.ac_codec import copy_parameters as _copy_parameters
from pyfe4ai.schemes.common.ac_codec import decimal as _decimal
from pyfe4ai.schemes.common.ac_codec import load_group as _load_group
from pyfe4ai.schemes.common.ac_codec import positive_int as _positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements as _elements
from pyfe4ai.schemes.common.ac_codec import read_record as _record
from pyfe4ai.schemes.common.ac_codec import require_fields as _require_fields
from pyfe4ai.schemes.common.ac_codec import serialize_vec as _serialize_vec
from pyfe4ai.schemes.common.ac_decoded import DecodedElementsMixin
from pyfe4ai.schemes.common.kp_ab import DEFAULT_MAX_ATTRIBUTES
from pyfe4ai.schemes.common.kp_ab import attribute_pairs, check_policy_labels, check_policy_length
from pyfe4ai.schemes.common.kp_ab import compile_policy, held_attributes, policy_length_limit
from pyfe4ai.schemes.common.kp_ab import read_attributes, read_policy

logger = logging.getLogger(__name__)

_PP_DOMAIN = b"pyfe4ai/sife/kp-ab-adaptive/pp-binding/v1|"
#: Version marker of the construction; NPP22 Fig. 1 with the boxed components, one copy of a label per row.
CONSTRUCTION = "npp22-fig1-boxed-copies/v1"
_COPY_DOMAIN = b"PYFE4AI-NPP22-ADAPTIVE-COPY"
_DEFAULT_MAX_COPIES = 1


def copy_to_zq(label: str, copy: int, q: int) -> int:
    """The attribute in ``Z_q`` of copy *copy* of *label*: ``SHAKE256(domain || len(b) || b || copy)`` read to 64 bytes,
    ``b`` the UTF-8 of the label (a valid label, :func:`~pyfe4ai.policy.attributes.attribute_to_zq` checks it),
    ``len(b)`` and ``copy`` four bytes big-endian each, taken modulo *q*."""
    attribute_to_zq(label, q)       # the checks of a label and a modulus
    data = label.encode("utf-8")
    digest = hashlib.shake_256(_COPY_DOMAIN + len(data).to_bytes(4, "big") + data + copy.to_bytes(4, "big")).digest(64)
    return int.from_bytes(digest, "big") % q


def _copy_name(label: str, copy: int) -> str:
    return "{}#{}".format(label, copy)


def _check_copies(max_copies: int, max_rows: int) -> None:
    """Refuse ``max_copies`` above ``max_rows``: no policy uses more copies of a label than it has rows, and each copy
    multiplies every ciphertext."""
    if max_copies > max_rows:
        raise FEValidationError("max_copies = {} is more than max_rows = {}: no policy can use that many copies".format(
            max_copies, max_rows))


def f_dim(eta: int) -> int:
    """The dimension of ``F`` and ``F*`` of the boxed components: ``eta + 7``."""
    return eta + 7


def h_dim(eta: int) -> int:
    """The dimension of ``H`` and ``H*`` of the boxed components: ``eta + 3``."""
    return eta + 3


class SIFEKPABPairingAdaptiveKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the adaptively secure key-policy attribute-based IPFE over pairings."""

    _scheme_type = CryptoCONST.TYPE_SIFE_KP_AB_ADAPTIVE
    _config_only_record = True  # the record holds the configuration only (see ParameterCacheMixin)

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``eta``, ``bound_x``, ``bound_y``, ``max_rows`` (default
                64), ``max_attributes`` (default 64), ``max_copies`` (rows a label may be on, default 1) and
                ``pairing_group_param`` (default ``"BLS12-381"``).

        Raises:
            FEValidationError: For a limit that is not a positive int, ``eta * bound_x * bound_y`` above
                ``2^48``, or a symmetric pairing group.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        self.eta = _positive_int(config.get("eta", CryptoCONST.SIFE_DEFAULT_ETA), "eta")
        self.bound_x = _positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = _positive_int(config.get("bound_y", 16), "bound_y")
        self.max_rows = _positive_int(config.get("max_rows", DEFAULT_MAX_ROWS), "max_rows")
        self.max_attributes = _positive_int(config.get("max_attributes", DEFAULT_MAX_ATTRIBUTES), "max_attributes")
        self.max_copies = _positive_int(config.get("max_copies", _DEFAULT_MAX_COPIES), "max_copies")
        _check_copies(self.max_copies, self.max_rows)
        _check_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        check_asymmetric(self.pairing_group_param)
        self.max_policy_length = policy_length_limit(self.max_rows)
        self.pp = None
        self.msk = None
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = gp.mpz(int(self.group.order()))

    def _record_fields(self) -> dict:
        return {
            "sec_param": self.sec_param, "eta": self.eta, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "max_rows": self.max_rows, "max_attributes": self.max_attributes,
            "pairing_group_param": self.pairing_group_param, "policy_compiler": POLICY_COMPILER,
            "attr_hash": ATTR_HASH, "construction": CONSTRUCTION, "max_copies": self.max_copies,
        }

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, self._record_fields())

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(KPABAdaptiveRecord.new(**self._record_fields()).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        """Draw the first three rows of the four bases, ``mu``, ``z``, ``S`` and ``U``."""
        group, order = self.group, self.order
        g1 = group.random(G1)
        g2 = group.random(G2)
        h, h_star = random_dual_rows(group, h_dim(self.eta), 3, order)
        f, f_star = random_dual_rows(group, f_dim(self.eta), 3, order)
        mu = gp.mpz(int(random_nonzero_zr(group)))
        z = gp.mpz(int(random_nonzero_zr(group)))
        s = [gp.mpz(int(random_nonzero_zr(group))) for _ in range(self.eta)]
        u = [gp.mpz(int(random_nonzero_zr(group))) for _ in range(self.eta)]

        body = KPABAdaptiveParameters.new(
            eta=self.eta,
            bound_x=str(self.bound_x),
            bound_y=str(self.bound_y),
            max_rows=self.max_rows,
            max_attributes=self.max_attributes,
            pairing_group_param=self.pairing_group_param,
            policy_compiler=POLICY_COMPILER,
            attr_hash=ATTR_HASH,
            construction=CONSTRUCTION,
            max_copies=self.max_copies,
            g1=group.serialize(g1).decode("utf-8"),
            g2=group.serialize(g2).decode("utf-8"),
            h_mask=_serialize_vec(group, encode([1, mu], h[:2], g1, order, group)),
            h3=_serialize_vec(group, pow_many(g1, h[2], group)),
            f=serialize_matrix_g(group, [pow_many(g1, row, group) for row in f]),
            t=_serialize_vec(group, pow_many(g1, [(s_i + mu * u_i) % order for s_i, u_i in zip(s, u)], group)),
        ).to_dict()
        self.pp = KPABAdaptiveParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        # the master key of Fig. 1, with f*_1..3 and h*_1..3 as their exponents; mu and the rows of F, H stay behind
        self.msk = {
            "g2": g2,
            "z": gp.digits(z),
            "s": [gp.digits(value) for value in s],
            "u": [gp.digits(value) for value in u],
            "f_star": [[gp.digits(value) for value in row] for row in f_star],
            "h_star": [[gp.digits(value) for value in row] for row in h_star],
        }
        logger.info("SIFE adaptive key-policy attribute-based IPFE setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Public-key scheme: encryptors need the public parameters only."""
        return None

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive a functional decryption key for the given weights and policy.

        Args:
            sid: Session identifier.
            **kwargs: Must include ``credentials`` with ``fusion_weight`` (list of int) and ``policy`` (a
                :class:`~pyfe4ai.policy.formula.Formula` or its text).

        Raises:
            FEKeyError: Before :meth:`setup`, or without credentials.
            FEValidationError: For credentials that are not a dict with both entries, weights out of bounds, a
                policy outside the limits (as ``sife/kp_ab_pairing``), or a label on more rows than ``max_copies``.
        """
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before deriving a functional key")
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials for key-policy attribute-based IPFE decryption key generation")
        if not isinstance(credentials, dict):
            raise FEValidationError("credentials must be a dict with the entries fusion_weight and policy, got {}"
                                    .format(type(credentials).__name__))
        for entry in ("fusion_weight", "policy"):
            if entry not in credentials:
                raise FEValidationError("credentials need the entry {}".format(entry))
        y = int_vector(credentials["fusion_weight"], "fusion weight", length=self.eta, bound=self.bound_y)
        formula = read_policy(credentials["policy"])
        msp = compile_policy(formula, self.order, self.max_rows)
        check_policy_labels(msp.row_labels)
        rows = read_once_rows(msp, self.max_copies)    # one copy per row: each attribute on one row
        encoding = canonical_encoding(formula)
        check_policy_length(encoding, self.max_policy_length)

        group, order, msk = self.group, int(self.order), self.msk
        g2 = msk["g2"]
        f_star = [[int(v) for v in row] for row in msk["f_star"]]
        h_star = [[int(v) for v in row] for row in msk["h_star"]]
        z = int(msk["z"])
        a0 = int(group.random(ZR))
        shares = msp.shares(a0, [int(group.random(ZR)) for _ in range(msp.num_cols - 1)])
        k_rows = []
        for (label, copy_), share in zip(rows, shares):
            j = copy_to_zq(label, copy_, order)
            pi = int(group.random(ZR))
            # (pi j, pi, share z, 0, ..., 0)_F*
            k_rows.append(encode([pi * j % order, pi, share * z % order], f_star, g2, order, group))
        s_y = sum(int(s_i) * y_i for s_i, y_i in zip(msk["s"], y)) % order
        u_y = sum(int(u_i) * y_i for u_i, y_i in zip(msk["u"], y)) % order
        k_ipfe = encode([s_y, u_y, a0 * z % order], h_star, g2, order, group)

        return KPABAdaptiveFunctionalKey.new(
            policy=encoding,
            policy_digest=policy_digest(formula),
            policy_compiler=POLICY_COMPILER,
            y=[str(value) for value in y],
            k_rows=serialize_matrix_g(group, k_rows),
            k_ipfe=_serialize_vec(group, k_ipfe),
            pp_binding=self.pp["pp_binding"],
        ).to_dict()


class SIFEKPABPairingAdaptive(DecodedElementsMixin, IPFEAbsCrypto):
    """Crypto operations of the adaptively secure key-policy attribute-based IPFE over pairings."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters); encryption is public-key. The object
                keeps a copy of ``pp``.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters that do not agree with their ``pp_binding``, or whose fields
                do not agree with each other.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        pp = self.keys.get("pp") if isinstance(self.keys, dict) else None
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        pp = _copy_parameters(pp)
        self._read_parameters(pp)
        self.pp = pp
        self._init_decoded()
        self.group = _load_group(pp["pairing_group_param"])
        self.order = gp.mpz(int(self.group.order()))

    def _read_parameters(self, pp: dict) -> None:
        """Check *pp*, which comes from outside, and keep what its fields say (the lengths bound later reads)."""
        parameters = _record(KPABAdaptiveParameters, pp, "public parameters")
        _require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        _check_marker(parameters.policy_compiler, POLICY_COMPILER, "the policy_compiler of the public parameters")
        _check_marker(parameters.attr_hash, ATTR_HASH, "the attr_hash of the public parameters")
        _check_marker(parameters.construction, CONSTRUCTION, "the construction of the public parameters")
        if type(parameters.pairing_group_param) is not str:
            raise FEValidationError("pairing_group_param must be a str, got {}".format(
                type(parameters.pairing_group_param).__name__))

        self.eta = _positive_int(parameters.eta, "eta")
        self.bound_x = _positive_int(_decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = _positive_int(_decimal(parameters.bound_y, "bound_y"), "bound_y")
        self.max_rows = _positive_int(parameters.max_rows, "max_rows")
        self.max_attributes = _positive_int(parameters.max_attributes, "max_attributes")
        self.max_copies = _positive_int(parameters.max_copies, "max_copies")
        _check_copies(self.max_copies, self.max_rows)
        _check_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.f_dim, self.h_dim = f_dim(self.eta), h_dim(self.eta)
        _check_length(parameters.h_mask, self.h_dim, "h_mask")
        _check_length(parameters.h3, self.h_dim, "h3")
        _check_length(parameters.f, 3, "f")
        for row in parameters.f:
            _check_length(row, self.f_dim, "f")
        _check_length(parameters.t, self.eta, "t")
        self.max_policy_length = policy_length_limit(self.max_rows)

    def encrypt(self, lst_pt: list, attributes=None) -> dict:
        """Encrypt a vector for a set of attributes.

        Args:
            lst_pt: The ``eta`` integers ``x`` with ``|x_i| <= bound_x``.
            attributes: The labels the ciphertext is for (any collection of valid labels, at most
                ``max_attributes`` distinct ones); the ciphertext lists them sorted and each once, and holds
                ``max_copies`` vectors for each.

        Raises:
            FEValidationError: For a plaintext out of bounds, or attributes that are not a collection of valid
                labels within the limits.
        """
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        labels = held_attributes(attributes, self.max_attributes)
        group, order = self.group, int(self.order)
        g1 = self._generator("g1", G1)
        f = [self._pp_elements(G1, "f", i) for i in range(3)]
        h_mask, h3, t = self._pp_elements(G1, "h_mask"), self._pp_elements(G1, "h3"), self._pp_elements(G1, "t")

        omega, psi = int(group.random(ZR)), int(group.random(ZR))
        c_attr = []
        for label in labels:
            for copy_ in range(1, self.max_copies + 1):
                j, sigma = copy_to_zq(label, copy_, order), int(group.random(ZR))
                # (sigma, -j sigma, psi, 0, ..., 0)_F
                c_attr.append(combine(f, [sigma, -j * sigma % order, psi], group))
        g1_inverse = 1 / g1
        t_masked = multiexp_many([[g1_inverse if x_i < 0 else g1, t_i] for x_i, t_i in zip(x, t)],
                                 [[abs(x_i) % order, omega] for x_i in x], group)
        c_ipfe = combine([h_mask, h3], [omega, psi], group)
        return KPABAdaptiveCiphertext.new(
            attributes=labels,
            attr_hash=ATTR_HASH,
            policy_compiler=POLICY_COMPILER,
            c_attr=serialize_matrix_g(group, c_attr),
            t=_serialize_vec(group, t_masked),
            c_ipfe=_serialize_vec(group, c_ipfe),
            pp_binding=self.pp["pp_binding"],
        ).to_dict()

    def _check_key(self, key: KPABAdaptiveFunctionalKey) -> list[int]:
        _check_length(key.y, self.eta, "y")
        y = [_decimal(value, "y") for value in key.y]
        if any(abs(value) > self.bound_y for value in y):
            raise FEValidationError("y has an entry above the limit bound_y = {}".format(self.bound_y))
        return y

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list | None = None):
        """Decrypt a ciphertext and recover the inner product (the checks and their order of
        ``sife/kp_ab_pairing``, with the dimensions of the boxed components).

        Raises:
            FEKeyError: If the attributes of the ciphertext do not satisfy the policy of the key.
            FEValidationError: For an object made under other public parameters, or one that is malformed.
            ValueError: If the discrete log is not found.
        """
        ct = _record(KPABAdaptiveCiphertext, dct_ct, "ciphertext")
        key = _record(KPABAdaptiveFunctionalKey, dk, "functional key")

        check_binding(self.pp, ct, "ciphertext")
        check_binding(self.pp, key, "functional key")
        _require_fields(ct, "ciphertext")
        _require_fields(key, "functional key")
        _check_marker(ct.policy_compiler, POLICY_COMPILER, "the policy_compiler of the ciphertext")
        _check_marker(ct.attr_hash, ATTR_HASH, "the attr_hash of the ciphertext")
        _check_marker(key.policy_compiler, POLICY_COMPILER, "the policy_compiler of the functional key")

        if type(key.policy) is not str:
            raise FEValidationError("the policy of a functional key must be a str")
        check_policy_length(key.policy, self.max_policy_length)
        formula = from_canonical(key.policy)
        if type(key.policy_digest) is not str or policy_digest(formula) != key.policy_digest:
            raise FEValidationError("the policy_digest of the functional key is not the digest of its policy")
        msp = compile_policy(formula, self.order, self.max_rows)
        rows = read_once_rows(msp, self.max_copies)

        attributes = read_attributes(ct.attributes, self.max_attributes)
        _check_length(key.k_rows, msp.num_rows, "k_rows")
        for row in key.k_rows:
            _check_length(row, self.f_dim, "k_rows")
        _check_length(key.k_ipfe, self.h_dim, "k_ipfe")
        _check_length(ct.c_attr, len(attributes) * self.max_copies, "c_attr")
        for row in ct.c_attr:
            _check_length(row, self.f_dim, "c_attr")
        _check_length(ct.t, self.eta, "t")
        _check_length(ct.c_ipfe, self.h_dim, "c_ipfe")
        y = self._check_key(key)
        if fusion_weight is not None:
            if int_vector(fusion_weight, "fusion weight", length=self.eta) != y:
                raise FEValidationError("the fusion weight is not the y of the functional key")

        weights = msp.reconstruction(attributes)
        if weights is None:
            raise FEKeyError("the attributes {} of the ciphertext do not satisfy the policy of the functional key"
                             .format(clip(repr(attributes), 120)))

        group, order = self.group, int(self.order)
        flat = _elements(group, [item for row in ct.c_attr for item in row], G1, "c_attr")
        c_attr = [flat[i:i + self.f_dim] for i in range(0, len(flat), self.f_dim)]
        t = _elements(group, ct.t, G1, "t")
        c_ipfe = _elements(group, ct.c_ipfe, G1, "c_ipfe")
        k_ipfe = _elements(group, key.k_ipfe, G2, "k_ipfe")
        k_rows = {row: _elements(group, key.k_rows[row], G2, "k_rows") for row in weights}
        g2 = self._generator("g2", G2)

        # row j is paired with the vector of its copy: the names "label#copy" place both
        copies = [_copy_name(label, c) for label in attributes for c in range(1, self.max_copies + 1)]
        lhs, rhs = attribute_pairs(weights, [_copy_name(*row) for row in rows], copies, c_attr, k_rows, group, order,
                                   dim=self.f_dim)
        lhs.append(multiexp(t, [value % order for value in y], group))
        rhs.append(g2)
        lhs.extend(element ** (order - 1) for element in c_ipfe)
        rhs.extend(k_ipfe)
        target = multi_pair(lhs, rhs)
        return bounded_discrete_log_gt(group, self._generator_pair(), target,
                                       self.eta * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the attribute-based IPFE")

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the attribute-based IPFE")

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the attribute-based IPFE")
