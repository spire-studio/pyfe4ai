"""
Decentralized Multi-Authority Attribute-Based Inner-Product Functional Encryption over Pairings (experimental)
| "Decentralized Multi-Authority Attribute-Based Inner-Product FE: Large Universe and Unbounded"
| By Pratish Datta and Tapas Pal, PKC 2023 (ePrint 2023/565) -- Sec. 5, the small-universe scheme,
| with the repair of X. Wang, "Cryptanalysis and Repair of 'Decentralized Multi-authority ABE for NC1
| from BDH'", ePrint 2026/2642 (a preprint), App. A.3, Eq. (24); security: its Thm. 4 (App. A.4).

* type:     public-key encryption of a vector under a monotone policy over
  attribute labels (:mod:`pyfe4ai.policy`), each label controlled by an
  authority of its own; the keys of one identity ``(gid, u)`` from the
  authorities of a set of labels that satisfies the policy open ``<v, u>``
* setting:  BLS12-381 (an asymmetric, type-3 pairing), random oracles into G2

**DP23 as published is broken** (Wang, ePrint 2026/2642; the authors' erratum
confirms it). Wang published a repair, and this module implements only the
repaired scheme.

Global parameters fix the length ``n`` (``eta``) of every vector, its index
list ``I = (1, ..., n)``, the width ``d`` (``max_columns``, DP23's ``s_max``)
and the bounds. They hold no secret and no group element: the generators
``g1``, ``g2`` are those of the group, ``gT = e(g1, g2)``, and three hash
functions into G2 (RFC 9380 ``hash_to_curve``, three DSTs, every input
prefixed by the ``pp_binding``; :func:`h1_message`, :func:`h2_message`,
:func:`h3_message`):

* ``h1[t, k] = H1(t, k, I)``, ``h2[j, k] = H2(j, k, I)`` and
  ``h3[gid, u, j, k] = H3(gid, I, u, j, k)`` for ``k`` in ``I`` and
  ``2 <= j <= d``.
* Authority ``t`` (:class:`SIFEMAABPairingAuthority`), which controls the one
  attribute ``t``: secret ``alpha, y_2, ..., y_d``, public
  ``(g1^alpha, g1^y_2, ..., g1^y_d)``.
* Its key for ``(gid, u)`` (deterministic, one G2 element):
  ``K = prod_k h1[t,k]^(alpha u_k) prod_{j,k} (h2[j,k] h3[gid,u,j,k])^(y_j u_k)``.
* Enc(v, (M, rho)): ``M`` the span program of the policy, ``l`` rows of
  distinct labels, at most ``d`` columns (padded with zeros to ``d``). Draw
  ``B`` in ``Z_r^(d x n)`` with first row ``z``, ``r_i`` per row, and the
  zero sharings ``w^(j,k)`` and ``f^(j)``: vectors whose first entry is 0, one
  for each ``(j, k)`` and each ``j``, every one shared by all rows. Then
  ``C0_k = gT^(v_k + z_k)``, ``C1_ik = gT^((M_i B)_k) e(g1^(alpha_rho(i) r_i), h1[rho(i),k])``,
  ``C2_i = g1^r_i``, ``C3_ijk = e(g1^(M_i w^(j,k) + y_rho(i),j r_i), h2[j,k])`` and
  ``C4_ij = g1^(M_i f^(j) + y_rho(i),j r_i)``.
* Dec: with ``sum_i omega_i M_i = e_1`` over the rows of the key's labels,
  ``R_i = prod_k C1_ik^u_k prod_{j,k} C3_ijk^u_k e(C4_ij, h3[gid,u,j,k])^u_k / e(C2_i, K_rho(i))``
  gives ``prod_i R_i^omega_i = gT^<z, u>``, the zero sharings cancelling, and
  ``prod_k C0_k^u_k`` divided by it is ``gT^<v, u>``; a bounded discrete log
  gives ``<v, u>``. All rows are combined first: ``d - 1 + rows`` pairings.

Security (Wan26 Thm. 4, App. A.4): static IND-CPA in the random oracle model
from DBDH in the asymmetric form ``(g1^a, g1^c, g2^a, g2^b, gT^abc)``, so the
pairing may be of type 3; any set of authorities corrupted, as long as their
attributes alone do not satisfy the policy. The model is static: the
corrupted authorities and their public keys, the policy, the challenge
vectors and *every* key request are fixed before any honest public key, key
or ciphertext is seen (hash queries may come later). Keys requested after a
ciphertext, adaptive corruption, and policies chosen after keys exist or
after the authorities' public keys are published (every encryption of a
usual deployment) are not covered. Wang's
model allows one key tuple per GID; see the deviations. The paper is a
single-author preprint; its proofs were checked here (an independent
re-derivation of Thm. 4, Lemma 2 and Prop. 3) but have not been peer
reviewed, hence the status ``experimental``.

Ciphertexts are malleable and not authenticated (multiplying ``C0_k`` by
``gT`` adds ``u_k`` to what a key decrypts); the policy of a ciphertext and
the ``gid`` and ``u`` of a key are public. Encryptors must obtain authentic
authority public keys (a substituted key makes its authority corrupted), and
an authority must issue keys for a ``gid`` only to its authenticated owner:
whoever holds keys of two GIDs is a collusion. A ciphertext holds
``n (1 + l d)`` GT elements of 576 bytes and ``l d`` G1 elements, and
encryption costs about ``l d n`` exponentiations in GT: not for federated
learning or other long vectors. Like every exponentiation of this library,
none is constant-time.

Deviations:

* H3 takes the index list as well, ``H3(gid, I, u, j, k)`` where the paper
  has ``H3(gid, u, j, k)``. With the index list in the input, the proof of
  Thm. 4 covers several key tuples per GID, with ``(gid, I, u)`` as the
  identity (checked in the independent re-derivation, not in the paper); here ``I``
  is fixed by the global parameters, so the identity is ``(gid, u)``: keys of
  one ``gid`` for different ``u`` never combine.
* The index list is fixed, ``I = (1, ..., n)``: every vector has ``n``
  entries (zeros where unused).
* Each hash input starts with the ``pp_binding``, so two setups share no
  oracle point; the encodings are length-prefixed (:func:`h1_message`).
* The span program is that of :func:`~pyfe4ai.policy.msp.compile_formula`
  (nested Shamir sharing with the Lewko-Waters rules); any matrix of at most
  ``d`` columns with distinct row labels is covered. A label may occur once
  in a policy (``rho`` injective, the small universe of the paper).
* ``C1_ik`` and ``C3_ijk`` are computed from pairings fixed per authority
  (``e(g1^alpha, h1[t,k])``, ``e(g1^y_j, h2[j,k])``, ``e(g1, h2[j,k])``),
  raised to the per-ciphertext exponents: the same values as in the paper.
* ``v`` and ``u`` are signed within their bounds; the discrete log covers
  ``|<v, u>| <= eta bound_x bound_y``. An all-zero ``u`` is refused.
* Only BLS12-381 is accepted (the hash functions are RFC 9380's).
"""

from __future__ import annotations

import copy
import logging
import unicodedata

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core import versions
from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FEValidationError
from pyfe4ai.core.formats.pairing import MAABAuthorityKey
from pyfe4ai.core.formats.pairing import MAABCiphertext
from pyfe4ai.core.formats.pairing import MAABFunctionalKey
from pyfe4ai.core.formats.pairing import MAABKeySet
from pyfe4ai.core.formats.pairing import MAABParameters
from pyfe4ai.policy import (
    DEFAULT_MAX_ROWS,
    POLICY_COMPILER,
    Formula,
    canonical_encoding,
    compile_formula,
    from_canonical,
    parse,
    policy_digest,
    validate_label,
)
from pyfe4ai.policy.attributes import _IGNORABLE as _DEFAULT_IGNORABLE
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, GT, ZR, PairingGroup, multi_pair, multiexp
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, multiexp_many, pair
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_dlog_limit, check_length, check_marker, decimal, positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements, read_record, require_fields, serialize_vec

logger = logging.getLogger(__name__)

#: Version marker of the hash inputs and DSTs below (global parameters ``ma_ab_hash``; :mod:`pyfe4ai.core.versions`).
MA_AB_HASH = versions.MA_AB_HASH
_PP_DOMAIN = b"pyfe4ai/sife/ma-ab/pp-binding/v1|"
#: The RFC 9380 DSTs of H1, H2 and H3 (suite ``BLS12381G2_XMD:SHA-256_SSWU_RO_``).
DST_H1 = b"PYFE4AI-V1-MAABIPFE-SU-WAN26-H1_BLS12381G2_XMD:SHA-256_SSWU_RO_"
DST_H2 = b"PYFE4AI-V1-MAABIPFE-SU-WAN26-H2_BLS12381G2_XMD:SHA-256_SSWU_RO_"
DST_H3 = b"PYFE4AI-V1-MAABIPFE-SU-WAN26-H3_BLS12381G2_XMD:SHA-256_SSWU_RO_"
_DEFAULT_ETA = 4
_DEFAULT_MAX_COLUMNS = 4
_DEFAULT_MAX_ROWS = 16
#: The largest ``eta`` and ``max_columns`` (a ciphertext holds ``eta (1 + rows max_columns)`` GT elements).
MAX_ETA = 4096
MAX_COLUMNS = 64
#: Bytes of the UTF-8 form of a gid, at most.
MAX_GID_BYTES = 1024
#: Characters of an authority's attribute label, at most (it bounds the policy text a ciphertext carries).
MAX_LABEL_CHARS = 256


# ---------------------------------------------------------------------------
# hash inputs (length-prefixed, big-endian; see the module docstring)


def _u32(value: int) -> bytes:
    return value.to_bytes(4, "big")


def _u64(value: int) -> bytes:
    return value.to_bytes(8, "big")


def _bytes(data: bytes) -> bytes:
    return _u32(len(data)) + data


def _index_list(n: int) -> bytes:
    return _u32(n) + b"".join(_u64(k) for k in range(1, n + 1))


def _scalar(value: int, order: int) -> bytes:
    return (value % order).to_bytes(32, "big")


def h1_message(pp_binding: str, attribute: str, k: int, n: int) -> bytes:
    """The input of ``H1(t, k, I)``: ``ctx || bytes(t) || u64(k) || list(I)``, ``ctx = bytes(pp_binding)``."""
    return _bytes(pp_binding.encode("ascii")) + _bytes(attribute.encode("utf-8")) + _u64(k) + _index_list(n)


def h2_message(pp_binding: str, j: int, k: int, n: int) -> bytes:
    """The input of ``H2(j, k, I)``: ``ctx || u32(j) || u64(k) || list(I)``."""
    return _bytes(pp_binding.encode("ascii")) + _u32(j) + _u64(k) + _index_list(n)


def h3_message(pp_binding: str, gid: str, u: list, j: int, k: int, order: int) -> bytes:
    """The input of ``H3(gid, I, u, j, k)``: ``ctx || bytes(gid) || list(I) || u32(n) || scalars(u) || u32(j) ||
    u64(k)``, each ``u_i`` as 32 big-endian bytes of ``u_i mod r``. No authority: the value binds the identity."""
    n = len(u)
    return (_bytes(pp_binding.encode("ascii")) + _bytes(gid.encode("utf-8")) + _index_list(n)
            + _u32(n) + b"".join(_scalar(value, order) for value in u) + _u32(j) + _u64(k))


#: Unicode categories a new gid may not contain: control, format, surrogate, unassigned, private use, line and
#: paragraph separators.
_REFUSED_GID_CATEGORIES = frozenset(("Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp"))


def _gid_text(gid) -> str:
    """*gid* if it is a ``str`` of 1 to :data:`MAX_GID_BYTES` bytes of UTF-8, else ``FEValidationError``: what a
    reader of a key checks, the same under every Unicode version."""
    if type(gid) is not str:
        raise FEValidationError("a gid must be a str, got {}".format(type(gid).__name__))
    try:
        data = gid.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise FEValidationError("a gid must be text that UTF-8 can encode (no lone surrogate)") from exc
    if not 1 <= len(data) <= MAX_GID_BYTES:
        raise FEValidationError("a gid must have 1 to {} bytes of UTF-8, got {}".format(MAX_GID_BYTES, len(data)))
    return gid


def check_gid(gid) -> str:
    """*gid* if an authority may issue a key for it, else ``FEValidationError``.

    A gid is a ``str`` of 1 to :data:`MAX_GID_BYTES` bytes of UTF-8 in Unicode
    normalization form NFC, without control, format, surrogate, unassigned,
    private-use or line- and paragraph-separator code points, and without
    the code points that render as nothing (the rule of the attribute
    labels). It is hashed as it is: two gids that look alike but differ in
    their bytes are two identities, so the authentication of a gid must name
    the same bytes. The rule depends on the Unicode database of the running
    Python (``unicodedata.unidata_version``), so it is applied once, when a
    key is issued; a reader of a key checks only the bytes.
    """
    _gid_text(gid)
    for char in gid:
        if unicodedata.category(char) in _REFUSED_GID_CATEGORIES or _DEFAULT_IGNORABLE.fullmatch(char) is not None:
            raise FEValidationError("a gid must not contain control, format, unassigned, private-use, separator or "
                                    "invisible code points (Unicode {})".format(unicodedata.unidata_version))
    if unicodedata.normalize("NFC", gid) != gid:
        raise FEValidationError("a gid must be in Unicode normalization form NFC")
    return gid


def _check_attribute(label) -> str:
    """*label* if it is a valid attribute label of at most :data:`MAX_LABEL_CHARS` characters."""
    validate_label(label)
    if len(label) > MAX_LABEL_CHARS:
        raise FEValidationError("an authority's attribute label has at most {} characters, got {}".format(
            MAX_LABEL_CHARS, len(label)))
    return label


def _check_limits(eta: int, width: int, max_rows: int) -> None:
    if eta > MAX_ETA:
        raise FEValidationError("eta must be at most {} (each entry costs 1 + rows * max_columns GT elements per "
                                "ciphertext)".format(MAX_ETA))
    if not 2 <= width <= MAX_COLUMNS:
        raise FEValidationError("max_columns must be at least 2 and at most {} (the width d of DP23, s_max)".format(
            MAX_COLUMNS))
    if max_rows > DEFAULT_MAX_ROWS:
        raise FEValidationError("max_rows must be at most {}".format(DEFAULT_MAX_ROWS))


# ---------------------------------------------------------------------------
# global parameters


class _Parameters:
    """What the global parameters say, checked (shared by authorities and crypto objects)."""

    def __init__(self, pp) -> None:
        if not isinstance(pp, dict):
            raise FEKeyError("no global parameters: expected the dict of get_public_parameters()")
        try:
            pp = copy.deepcopy(pp)      # what is checked below stays what is used, whatever the caller's dict does
        except Exception as exc:        # deepcopy raises what the __reduce_ex__ of any object raises
            raise FEValidationError("global parameters must be JSON data: {}".format(exc)) from exc
        record = read_record(MAABParameters, pp, "global parameters")
        require_fields(record, "global parameters")
        if type(record.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != record.pp_binding:
            raise FEValidationError("the global parameters do not agree with their pp_binding")
        check_marker(record.policy_compiler, POLICY_COMPILER, "the policy_compiler of the global parameters")
        check_marker(record.ma_ab_hash, MA_AB_HASH, "the ma_ab_hash of the global parameters")
        if record.pairing_group_param != DEFAULT_PAIRING_GROUP:
            raise FEValidationError("the multi-authority attribute-based IPFE runs on {} only".format(
                DEFAULT_PAIRING_GROUP))
        self.eta = positive_int(record.eta, "eta")
        self.bound_x = positive_int(decimal(record.bound_x, "bound_x"), "bound_x")
        self.bound_y = positive_int(decimal(record.bound_y, "bound_y"), "bound_y")
        self.width = positive_int(record.max_columns, "max_columns")
        self.max_rows = positive_int(record.max_rows, "max_rows")
        _check_limits(self.eta, self.width, self.max_rows)
        check_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.pp = pp
        self.binding = record.pp_binding
        self.group = PairingGroup(DEFAULT_PAIRING_GROUP)
        self.order = int(self.group.order())
        self.g1 = self.group.generator(G1)
        self.g2 = self.group.generator(G2)
        self._h1 = {}
        self._h2 = None

    def h1(self, attribute: str) -> list:
        """``H1(t, k, I)`` for ``k = 1..n``."""
        if attribute not in self._h1:
            self._h1[attribute] = [self.group.hash(h1_message(self.binding, attribute, k, self.eta), G2, dst=DST_H1)
                                   for k in range(1, self.eta + 1)]
        return self._h1[attribute]

    def h2(self) -> list:
        """``H2(j, k, I)``: ``d - 1`` lists (``j = 2..d``) of ``n`` points."""
        if self._h2 is None:
            self._h2 = [[self.group.hash(h2_message(self.binding, j, k, self.eta), G2, dst=DST_H2)
                         for k in range(1, self.eta + 1)] for j in range(2, self.width + 1)]
        return self._h2

    def h3(self, gid: str, u: list) -> list:
        """``H3(gid, I, u, j, k)``: ``d - 1`` lists (``j = 2..d``) of ``n`` points."""
        return [[self.group.hash(h3_message(self.binding, gid, u, j, k, self.order), G2, dst=DST_H3)
                 for k in range(1, self.eta + 1)] for j in range(2, self.width + 1)]

    def weights(self, value, name: str = "fusion weight") -> list[int]:
        """*value* as the ``eta`` signed weights ``u``, within ``bound_y``, not all zero."""
        u = int_vector(value, name, length=self.eta, bound=self.bound_y)
        if not any(u):
            raise FEValidationError("the {} is all zero: its key would decrypt nothing".format(name))
        return u

    def decimal_weights(self, value, name: str) -> list[int]:
        """The weights of a key record (decimal strings)."""
        check_length(value, self.eta, name)
        return self.weights([decimal(item, name) for item in value], name)


class SIFEMAABPairingKeyGenerator(IPFEAbsKeyGenerator):
    """Global setup of the multi-authority attribute-based IPFE.

    The setup draws nothing: the global parameters are the configuration and
    its digest, so anyone can recompute and check them. There is no master
    key; functional keys come from the authorities
    (:class:`SIFEMAABPairingAuthority`), one per attribute.
    """

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the global setup.

        Args:
            config: Scheme configuration. Recognised keys: ``eta`` (the length
                of every vector, default 4), ``bound_x``, ``bound_y``,
                ``max_columns`` (the width ``d`` of every ciphertext and key,
                at least 2, default 4), ``max_rows`` (rows of a policy's span
                program, default 16) and ``pairing_group_param`` (only
                ``"BLS12-381"``).

        Raises:
            FEValidationError: For a limit that is not a positive int,
                ``max_columns < 2``, ``eta * bound_x * bound_y`` above the
                discrete-log limit, or another pairing group.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend(DEFAULT_PAIRING_GROUP)
        self.eta = positive_int(config.get("eta", _DEFAULT_ETA), "eta")
        self.bound_x = positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = positive_int(config.get("bound_y", 16), "bound_y")
        self.max_columns = positive_int(config.get("max_columns", _DEFAULT_MAX_COLUMNS), "max_columns")
        self.max_rows = positive_int(config.get("max_rows", _DEFAULT_MAX_ROWS), "max_rows")
        _check_limits(self.eta, self.max_columns, self.max_rows)
        check_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        if self.pairing_group_param != DEFAULT_PAIRING_GROUP:
            raise FEValidationError("the multi-authority attribute-based IPFE runs on {} only (its hash functions "
                                    "are those of RFC 9380), got {}".format(DEFAULT_PAIRING_GROUP,
                                                                            clip(repr(self.pairing_group_param))))
        self.pp = None

    def setup(self) -> None:
        body = MAABParameters.new(
            eta=self.eta,
            bound_x=str(self.bound_x),
            bound_y=str(self.bound_y),
            max_columns=self.max_columns,
            max_rows=self.max_rows,
            pairing_group_param=self.pairing_group_param,
            policy_compiler=POLICY_COMPILER,
            ma_ab_hash=MA_AB_HASH,
        ).to_dict()
        self.pp = MAABParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        logger.info("SIFE multi-authority attribute-based IPFE setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Public-key scheme: encryptors need the global parameters and the authorities' public keys only."""
        return None

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """There is no central key authority: each authority issues the keys of its attribute.

        Raises:
            FEKeyError: Always; use :meth:`SIFEMAABPairingAuthority.issue`.
        """
        raise FEKeyError("the multi-authority scheme has no master key: each authority issues the keys of its "
                         "attribute (SIFEMAABPairingAuthority.issue)")


# ---------------------------------------------------------------------------
# authorities


class SIFEMAABPairingAuthority:
    """An authority: it controls one attribute and issues the keys of that attribute.

    Anyone can be an authority: it needs the global parameters only. It draws
    its secret ``(alpha, y_2, ..., y_d)`` when made; the secret stays in this
    object, which refuses ``copy``, ``deepcopy`` and pickle, and is not
    exported: an authority does not outlive its process. Made again, it is a
    new authority with a new public key, and the keys of the old one open
    only the ciphertexts made under the old public key.

    Args:
        pp: The global parameters.
        attribute: The attribute label it controls (see
            :mod:`pyfe4ai.policy.attributes`).

    Raises:
        FEKeyError: Without global parameters.
        FEValidationError: For global parameters that do not check, or an
            invalid label.
    """

    def __init__(self, pp: dict, attribute: str) -> None:
        require_pairing_backend(DEFAULT_PAIRING_GROUP)
        self._params = _Parameters(pp)
        self.attribute = _check_attribute(attribute)
        group = self._params.group
        self._alpha = int(random_nonzero_zr(group))
        self._y = [int(random_nonzero_zr(group)) for _ in range(2, self._params.width + 1)]
        g1 = self._params.g1
        self._public = MAABAuthorityKey.new(
            attribute=self.attribute,
            p=serialize_vec(group, [g1 ** self._alpha])[0],
            y=serialize_vec(group, [g1 ** value for value in self._y]),
            pp_binding=self._params.binding,
        ).to_dict()

    def public_key(self) -> dict:
        """The public key ``(g1^alpha, g1^y_2, ..., g1^y_d)`` (a new dict on each call)."""
        return copy.deepcopy(self._public)

    def issue(self, gid: str, fusion_weight) -> dict:
        """The key of this authority's attribute for the identity ``(gid, u)``.

        Deterministic: the same ``(gid, u)`` gives the same key. Call it only
        for a requester authenticated as the owner of *gid* and entitled to
        the attribute: a key for someone else's gid is a collusion.

        Args:
            gid: The global identifier of the holder (:func:`check_gid`).
            fusion_weight: The ``eta`` weights ``u`` (ints, ``|u_i| <= bound_y``, not all zero).

        Raises:
            FEValidationError: For an invalid gid or weights.
        """
        params = self._params
        gid = check_gid(gid)
        u = params.weights(fusion_weight)
        order = params.order
        h1, h2, h3 = params.h1(self.attribute), params.h2(), params.h3(gid, u)
        bases, exps = list(h1), [(self._alpha * u_k) % order for u_k in u]
        for y_j, h2_j, h3_j in zip(self._y, h2, h3):
            for u_k, h2_jk, h3_jk in zip(u, h2_j, h3_j):
                bases += [h2_jk, h3_jk]
                exps += [(y_j * u_k) % order] * 2
        key = multiexp(bases, exps, params.group)
        return MAABFunctionalKey.new(
            gid=gid,
            attribute=self.attribute,
            y=[str(value) for value in u],
            k=serialize_vec(params.group, [key])[0],
            pp_binding=params.binding,
        ).to_dict()

    def __repr__(self) -> str:
        return "SIFEMAABPairingAuthority(attribute={!r})".format(self.attribute)

    def __copy__(self):
        raise TypeError("an authority cannot be copied: its secret stays in one object")

    def __deepcopy__(self, memo):
        raise TypeError("an authority cannot be copied: its secret stays in one object")

    def __reduce__(self):
        raise TypeError("an authority cannot be pickled: its secret stays in one object")


def collect_keys(keys) -> dict:
    """The keys of one identity from several authorities, as one decryption key (:class:`~pyfe4ai.core.formats.pairing.MAABKeySet`).

    Args:
        keys: Keys of :meth:`SIFEMAABPairingAuthority.issue`, all of one
            ``gid``, one ``u`` and one setup, at most one per attribute.

    Raises:
        FEKeyError: For keys of different gids, weights or setups, or two keys of one attribute: keys of two
            identities never combine.
        FEValidationError: For a malformed key.
    """
    if isinstance(keys, dict) or isinstance(keys, (str, bytes)):
        raise FEValidationError("keys must be a list of keys of SIFEMAABPairingAuthority.issue")
    try:
        items = list(keys)
    except TypeError as exc:
        raise FEValidationError("keys must be a list of keys of SIFEMAABPairingAuthority.issue") from exc
    if not items:
        raise FEValidationError("keys is empty")
    records = []
    for item in items:
        record = read_record(MAABFunctionalKey, item, "functional key")
        require_fields(record, "functional key")
        records.append(record)
    for record in records:
        _gid_text(record.gid)
        if type(record.y) is not list or not all(type(item) is str for item in record.y):
            raise FEValidationError("the y of a functional key must be a list of decimal strings")
        for name in ("attribute", "k", "pp_binding"):
            if type(getattr(record, name)) is not str:
                raise FEValidationError("the {} of a functional key must be a str".format(name))
    first = records[0]
    k = {}
    for record in records:
        for name in ("gid", "y", "pp_binding"):
            if getattr(record, name) != getattr(first, name):
                raise FEKeyError("the keys differ in their {}: keys of two identities never combine".format(name))
        if record.attribute in k:
            raise FEKeyError("two keys of the attribute {}".format(clip(repr(record.attribute))))
        k[record.attribute] = record.k
    return MAABKeySet.new(gid=first.gid, y=list(first.y), k=dict(sorted(k.items())),
                          pp_binding=first.pp_binding).to_dict()


# ---------------------------------------------------------------------------
# encryption and decryption


def _rand(group: PairingGroup) -> int:
    return int(group.random(ZR))


class SIFEMAABPairing(IPFEAbsCrypto):
    """Encryption and decryption of the multi-authority attribute-based IPFE."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (the global parameters)
                and, to encrypt, ``authorities``: the public keys of the
                authorities that policies may name (a list of
                :meth:`SIFEMAABPairingAuthority.public_key`), each of one
                attribute. They must be authentic: the encryptor trusts each
                to belong to the authority of its attribute.

        Raises:
            FEKeyError: Without global parameters.
            FEValidationError: For global parameters that do not check, or a
                public key that is malformed, of another setup, or the second
                of one attribute.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend(DEFAULT_PAIRING_GROUP)
        self._params = _Parameters(self.keys.get("pp"))
        self.pp = self._params.pp
        self.group, self.order = self._params.group, self._params.order
        self.eta, self.bound_x, self.bound_y = self._params.eta, self._params.bound_x, self._params.bound_y
        self.width, self.max_rows = self._params.width, self._params.max_rows
        self._authorities = self._read_authorities(self.keys.get("authorities", ()))
        self._gt = pair(self._params.g1, self._params.g2)
        self._fixed = {}
        self._e2 = None

    def _read_authorities(self, items) -> dict:
        if isinstance(items, (dict, str, bytes)):
            raise FEValidationError("authorities must be a list of public keys of SIFEMAABPairingAuthority")
        try:
            items = list(items)
        except TypeError as exc:
            raise FEValidationError("authorities must be a list of public keys of SIFEMAABPairingAuthority") from exc
        out = {}
        for item in items:
            record = read_record(MAABAuthorityKey, item, "authority public key")
            require_fields(record, "authority public key")
            check_binding(self.pp, record, "authority public key")
            attribute = _check_attribute(record.attribute)
            if attribute in out:
                raise FEValidationError("two public keys of the attribute {}".format(clip(repr(attribute))))
            check_length(record.y, self.width - 1, "y of an authority public key")
            p = read_elements(self.group, [record.p], G1, "p of an authority public key")[0]
            y = read_elements(self.group, record.y, G1, "y of an authority public key")
            out[attribute] = (p, y)
        return out

    def _e2_table(self) -> list:
        """``e(g1, H2(j, k, I))``, fixed by the global parameters."""
        if self._e2 is None:
            self._e2 = [[pair(self._params.g1, point) for point in row] for row in self._params.h2()]
        return self._e2

    def _authority_tables(self, attribute: str) -> tuple[list, list]:
        """``e(g1^alpha, H1(t, k, I))`` and ``e(g1^y_j, H2(j, k, I))`` of the authority of *attribute*."""
        if attribute not in self._fixed:
            p, y = self._authorities[attribute]
            e1 = [pair(p, point) for point in self._params.h1(attribute)]
            e3 = [[pair(y_j, point) for point in row] for y_j, row in zip(y, self._params.h2())]
            self._fixed[attribute] = (e1, e3)
        return self._fixed[attribute]

    def _compile(self, formula: Formula):
        """The span program of *formula*, under the limits of the parameters, with distinct row labels."""
        msp = compile_formula(formula, self.order, max_rows=self.max_rows)
        if msp.num_cols > self.width:
            raise FEValidationError("the policy needs {} columns, more than the width max_columns = {}".format(
                msp.num_cols, self.width))
        if len(set(msp.row_labels)) != msp.num_rows:
            raise FEValidationError("the policy names an attribute twice: each authority may occur once in a "
                                    "policy (the small-universe scheme)")
        return msp

    def encrypt(self, lst_pt: list, policy=None) -> dict:
        """Encrypt a vector under a policy.

        Args:
            lst_pt: The ``eta`` integers ``v`` with ``|v_i| <= bound_x``.
            policy: A :class:`~pyfe4ai.policy.formula.Formula` or its text
                (:func:`~pyfe4ai.policy.encoding.parse`); every label must be
                the attribute of an authority in ``authorities``, and occur
                once.

        Raises:
            FEValidationError: For a plaintext out of bounds, no policy, a
                policy outside the limits of the parameters, a repeated
                label, or a label without an authority public key.
        """
        v = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        if isinstance(policy, str):
            policy = parse(policy)
        if not isinstance(policy, Formula):
            raise FEValidationError("the policy must be a Formula or its text, got {}".format(type(policy).__name__))
        msp = self._compile(policy)
        for label in msp.row_labels:
            if label not in self._authorities:
                raise FEValidationError("no authority public key for the attribute {} of the policy".format(
                    clip(repr(label))))
        group, order, n, cols = self.group, self.order, self.eta, msp.num_cols
        g1, gt = self._params.g1, self._gt
        e2 = self._e2_table()

        # B: d x n, first row z; only the policy's columns meet M (the rest of a padded row is 0)
        b = [[_rand(group) for _ in range(n)] for _ in range(cols)]
        # zero sharings, each shared by all rows: w^(j,k) for C3, f^(j) for C4 (first entry 0)
        w = [[[0] + [_rand(group) for _ in range(cols - 1)] for _ in range(n)] for _ in range(self.width - 1)]
        f = [[0] + [_rand(group) for _ in range(cols - 1)] for _ in range(self.width - 1)]

        def dot(row, vec):
            return sum(entry * value for entry, value in zip(row, vec)) % order

        c0 = multiexp_many([[gt] for _ in range(n)], [[(v_k + b[0][k]) % order] for k, v_k in enumerate(v)], group)
        gt_rows, gt_exps, g1_rows, g1_exps = [], [], [], []
        for row, label in zip(msp.matrix, msp.row_labels):
            p_unused, y = self._authorities[label]
            e1, e3 = self._authority_tables(label)
            r_i = int(random_nonzero_zr(group))
            g1_rows.append([g1])
            g1_exps.append([r_i])
            mb = [dot(row, [b[c][k] for c in range(cols)]) for k in range(n)]
            for k in range(n):
                gt_rows.append([gt, e1[k]])
                gt_exps.append([mb[k], r_i])
            for j in range(self.width - 1):
                for k in range(n):
                    gt_rows.append([e2[j][k], e3[j][k]])
                    gt_exps.append([dot(row, w[j][k]), r_i])
                g1_rows.append([g1, y[j]])
                g1_exps.append([dot(row, f[j]), r_i])
        gt_out = multiexp_many(gt_rows, gt_exps, group)
        g1_out = multiexp_many(g1_rows, g1_exps, group)

        c1, c2, c3, c4 = [], [], [], []
        per_row_gt, per_row_g1 = n * self.width, self.width
        for i in range(msp.num_rows):
            row_gt = gt_out[i * per_row_gt:(i + 1) * per_row_gt]
            row_g1 = g1_out[i * per_row_g1:(i + 1) * per_row_g1]
            c1.append(serialize_vec(group, row_gt[:n]))
            c3.append([serialize_vec(group, row_gt[n * (j + 1):n * (j + 2)]) for j in range(self.width - 1)])
            c2.append(serialize_vec(group, row_g1[:1])[0])
            c4.append(serialize_vec(group, row_g1[1:]))
        return MAABCiphertext.new(
            policy=canonical_encoding(policy),
            policy_digest=policy_digest(policy),
            policy_compiler=POLICY_COMPILER,
            c0=serialize_vec(group, c0),
            c1=c1,
            c2=c2,
            c3=c3,
            c4=c4,
            pp_binding=self._params.binding,
        ).to_dict()

    def _read_key(self, dk):
        """A key set, or a list of keys of one identity, as ``(gid, u, {attribute: G2})``."""
        if isinstance(dk, (list, tuple)):
            dk = collect_keys(dk)
        key = read_record(MAABKeySet, dk, "decryption key")
        require_fields(key, "decryption key")
        check_binding(self.pp, key, "decryption key")
        gid = _gid_text(key.gid)
        u = self._params.decimal_weights(key.y, "y of the decryption key")
        if type(key.k) is not dict or not key.k:
            raise FEValidationError("k of the decryption key must be a non-empty dict from attribute to G2")
        for attribute, element in key.k.items():
            validate_label(attribute)
            if type(element) is not str:
                raise FEValidationError("k of the decryption key holds a value that is not one G2 element")
        return gid, u, key.k

    def decrypt(self, dct_ct: dict, dk, fusion_weight: list | None = None):
        """Decrypt a ciphertext and recover the inner product.

        The bindings are checked before the policy is read, and the policy
        before any group element is. Every element of the ciphertext is
        decoded, also those of rows the key does not use, so a malformed
        ciphertext is refused whichever key opens it.

        Args:
            dct_ct: Ciphertext.
            dk: Decryption key: :func:`collect_keys` of the keys of one
                identity, or the list of those keys.
            fusion_weight: Optional; if given it must be the ``u`` of the key.

        Raises:
            FEKeyError: If the attributes of the key do not satisfy the
                policy, or the keys are of different identities.
            FEValidationError: For an object made under other global
                parameters, or one that is malformed.
            ValueError: If the discrete log is not found: the key and the
                ciphertext do not fit, whatever their fields say.
        """
        ct = read_record(MAABCiphertext, dct_ct, "ciphertext")
        check_binding(self.pp, ct, "ciphertext")
        require_fields(ct, "ciphertext")
        check_marker(ct.policy_compiler, POLICY_COMPILER, "the policy_compiler of the ciphertext")
        gid, u, keys = self._read_key(dk)
        if fusion_weight is not None and int_vector(fusion_weight, "fusion weight", length=self.eta) != u:
            raise FEValidationError("the fusion weight is not the u of the decryption key")

        limit = self.max_rows * (2 * MAX_LABEL_CHARS + 400)
        if type(ct.policy) is not str or len(ct.policy) > limit:
            raise FEValidationError("the policy of a ciphertext must be a str of at most {} characters (max_rows * "
                                    "(2 * MAX_LABEL_CHARS + 400))".format(limit))
        formula = from_canonical(ct.policy)
        if type(ct.policy_digest) is not str or policy_digest(formula) != ct.policy_digest:
            raise FEValidationError("the policy_digest of the ciphertext is not the digest of its policy")
        msp = self._compile(formula)
        rows, n, d = msp.num_rows, self.eta, self.width
        check_length(ct.c0, n, "c0")
        for name, value, inner in (("c1", ct.c1, n), ("c2", ct.c2, None), ("c3", ct.c3, d - 1), ("c4", ct.c4, d - 1)):
            check_length(value, rows, name)
            if inner is not None:
                for entry in value:
                    check_length(entry, inner, name)
        for entry in ct.c3:
            for part in entry:
                check_length(part, n, "c3")

        weights = msp.reconstruction(keys)
        if weights is None:
            raise FEKeyError("the attributes {} of the decryption key do not satisfy the policy".format(
                clip(repr(sorted(keys)), 120)))

        group, order = self.group, self.order
        c0 = read_elements(group, ct.c0, GT, "c0")
        c1 = [read_elements(group, entry, GT, "c1") for entry in ct.c1]
        c2 = read_elements(group, ct.c2, G1, "c2")
        c3 = [[read_elements(group, part, GT, "c3") for part in entry] for entry in ct.c3]
        c4 = [read_elements(group, entry, G1, "c4") for entry in ct.c4]
        k = {i: read_elements(group, [keys[msp.row_labels[i]]], G2, "k")[0] for i in weights}

        h3 = self._params.h3(gid, u)
        u_mod = [value % order for value in u]
        h3_hat = [multiexp(points, u_mod, group) for points in h3]
        gt_bases, gt_exps = [], []
        for i, omega in weights.items():
            scaled = [(u_k * omega) % order for u_k in u_mod]
            gt_bases += c1[i]
            gt_exps += scaled
            for part in c3[i]:
                gt_bases += part
                gt_exps += scaled
        folded = multiexp(gt_bases, gt_exps, group)
        lhs = [multiexp([c4[i][j] for i in weights], list(weights.values()), group) for j in range(d - 1)]
        lhs += [multiexp([c2[i]], [(-omega) % order], group) for i, omega in weights.items()]
        rhs = h3_hat + [k[i] for i in weights]
        target = multiexp(c0, u_mod, group) / (folded * multi_pair(lhs, rhs))
        return bounded_discrete_log_gt(group, self._gt, target, self.eta * self.bound_x * self.bound_y)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-authority attribute-based IPFE")

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-authority attribute-based IPFE")

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented for this scheme; raises :class:`NotImplementedError`."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-authority attribute-based IPFE")
