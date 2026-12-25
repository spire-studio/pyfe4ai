"""
Ciphertext-Policy Attribute-Based Inner-Product Functional Encryption over Pairings, adaptively secure
| "Inner-Product Functional Encryption with Fine-Grained Access Control"
| By Michel Abdalla, Dario Catalano, Romain Gay and Bogdan Ursu, ASIACRYPT 2020
| (ePrint 2020/577) -- Sec. 3.2 Fig. 7 with a function encoding for read-once
| monotone span programs (App. C.4; see below).

* type:     public-key encryption of a vector under a monotone policy over
  attribute labels (:mod:`pyfe4ai.policy`); a functional key for a vector ``y``
  and a set of labels opens ``<x, y>`` when the labels satisfy the policy
* setting:  asymmetric pairing group (default BLS12-381), SXDH
* status:   experimental (registry): checked within the project, not
  externally reviewed

The function encoding has the variables ``w0``, ``v`` (``eta`` entries),
``U`` (``eta x (max_columns - 1)``) and one ``w_slot`` (``eta`` entries) for
each slot of the universe (a label and a copy,
:meth:`~pyfe4ai.policy.attributes.Universe.index`); each variable ``i`` gets a
``W_i in Z_p^{2 x 3}``. ``a = (1, a2)`` and ``b in Z_p^3``. The public
parameters hold ``[a]_1`` and ``[W_i^T a]_1``; the master key holds the scalars
``b`` and ``W_i b`` and a generator of G2 (Fig. 7 keeps ``[b]_2`` and
``[W_i b]_2``, the same keys), and the ``W_i`` are dropped at the end of setup.

* Enc(P, x):  for the span program ``M`` of ``P``, with row ``j`` on slot
  ``idx_j``, and a random ``s``: ``c1 = [a s]_1``; for each row ``j`` and each
  ``k``: ``c_rows[j][k] = [s (M_j1 W_(v_k) + sum_(t>1) M_jt W_(U_(k,t-1)) +
  W_(idx_j,k))^T a]_1`` (three elements), the columns of
  ``(v|U) M_j^T + w_idx_j``; and ``c_x[k] = [s (W_(v_k) + x_k W_0)^T a]_1``, the
  columns of ``v + w0 x``.
* KeyGen(S, y):  for a random ``r``: ``k1 = [b r]_2``, ``k3 = [W_0 b r]_2``
  and ``k_attr[l#c] = [r sum_k y_k W_(slot(l,c),k) b]_2`` for every copy ``c``
  of every label ``l`` in ``S``.
* Dec:  for ``sum_j w_j M_j = e_1`` over the rows of ``S``, put
  ``F = prod_k c_x[k]^y_k / prod_(j,k) c_rows[j][k]^(w_j y_k)`` (three
  elements) and ``K = prod_j k_attr[row j]^w_j`` (two). Then
  ``e(F, k1) e(c1, K) = e(c1, k3)^<x, y>``, and a bounded discrete log in the
  base ``e(c1, k3)`` gives the result.

The project checked that this function encoding is correct and meets Def. 3.5,
also in the form with ``w0`` revealed that the proof uses, since every key
holds ``k3 = [W_0 k1]_2``. A key holds two elements of G2 per slot.

ACGU20 Thm. 3.6 proves Fig. 7 adaptively indistinguishable (AD-IND) from DDH
in G1 and G2 for any secure function encoding (Def. 3.5):
``Adv <= Adv_DDH(G1) + 4 Q Adv_DDH(G2)`` for ``Q`` keys. The game has one
challenge ciphertext, keys asked before and after it, and a challenge
``(P, x0), (P, x1)`` with one policy and ``<x0, y> = <x1, y>`` for every key
whose labels satisfy ``P``. The scheme is public-key, so several challenge
ciphertexts follow by a hybrid argument, with a loss of their number. It is
an indistinguishability notion: no simulation security is claimed, adaptive or
selective.

A defect of the published construction (Sec. 3.2 with App. C.4) is known;
the details will be published once the authors have been notified.

Ciphertexts are not authenticated, and the proof is against eavesdroppers
only (CPA): it says nothing about modified ciphertexts. The additive tampering
of ``sife/cp_ab_pairing`` (multiplying ``c3`` by ``g1``) has no counterpart
here, as ``x`` is multiplied by the randomness ``s``; but raising every element
of a ciphertext to one power gives another ciphertext of the same plaintext
under the same policy (a re-randomisation), so a ciphertext cannot be
recognised by its bytes. Authenticate ciphertexts where tampering or replay
matters. Neither path is constant-time.

Sizes (BLS12-381, 48 bytes per element of G1, 96 per element of G2, before
the text encoding of the records): a ciphertext holds ``2 + 3 eta (rows + 1)``
elements of G1, ``rows`` the rows of the policy's span program; a key
``5 + 2 copies`` elements of G2, ``copies`` the copies of its labels
(``max_copies`` each); the public parameters ``2 + 3 (1 + eta max_columns +
eta size)`` elements of G1, ``size`` the slots of the universe. Every size
but the key's grows with ``eta``: keep ``eta`` small (tens, not thousands), and
``max_columns`` and ``max_copies`` no larger than the policies need.

Decryption ends with a discrete log in the base ``e(c1, k3)``, which is new
for every ciphertext and key: no table is kept from one decryption to the
next. Its cost grows with the square root of ``eta bound_x bound_y``, which
is therefore limited to ``2^36`` here (about 2.5 s on one core of an Apple M2
Max at the limit).

The policy of a ciphertext and the attribute list of a key are public. Keys
are trusted input to ``decrypt``: the ``pp_binding`` of a key tells the
objects of two setups apart and is not a signature. Threshold key issuance
(the ``distributed_keygen`` capability of ``sife/cp_ab_pairing``) is not
available for this scheme. No offline / online split. The ``standard``
profile accepts it on BLS12-381 with the warning of every pairing scheme
(about 120 to 126-bit security); the sizes above do not depend on the profile.

Deviations:

* Rows of attributes outside the policy are omitted from the ciphertext. Such
  a row has ``M_j = 0``, no decryption reads it, and the omitted columns are a
  function of the rest's randomness that the security game gives away
  anyway (the reduction drops them).
* A label on several rows of a policy takes one copy per row, up to
  ``max_copies``, as in ``sife/cp_ab_pairing``: the span programs of App. C.4
  are read-once in the slots. A key holds every copy of each of its labels.
* ``x_i`` and ``y_i`` may be negative within their bounds; the discrete log
  covers ``|<x, y>| <= eta bound_x bound_y``.
* The master key is kept as the scalars ``b``, ``W_i b`` and a generator of
  G2, from which KeyGen computes the same keys as Fig. 7 does from ``[b]_2``
  and ``[W_i b]_2``.
* ``s``, ``r`` and ``a2`` are drawn nonzero, within a statistical distance of
  ``(Q + 2) / p`` for ``Q`` keys; ``b`` and the ``W_i`` are uniform.
"""

from __future__ import annotations

import copy
import json
import logging

import gmpy2 as gp

from pyfe4ai._validation import int_vector
from pyfe4ai.core.base import IPFEAbsCrypto
from pyfe4ai.core.base import IPFEAbsKeyGenerator
from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FEValidationError
from pyfe4ai.core.formats.pairing import CPABAdaptiveCiphertext
from pyfe4ai.core.formats.pairing import CPABAdaptiveFunctionalKey
from pyfe4ai.core.formats.pairing import CPABAdaptiveParameters
from pyfe4ai.core.formats.pairing import CPABAdaptiveRecord
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy import (
    DEFAULT_MAX_ROWS,
    POLICY_COMPILER,
    Formula,
    Universe,
    canonical_encoding,
    compile_formula,
    from_canonical,
    parse,
    policy_digest,
    read_once_rows,
)
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, PairingGroup
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, check_asymmetric
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import random_nonzero_zr
from pyfe4ai.schemes.common import acgu20_fig7 as fig7
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_length, check_marker, decimal, positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements, read_record, require_fields

logger = logging.getLogger(__name__)

_PP_DOMAIN = b"pyfe4ai/sife/cp-ab-adaptive/pp-binding/v1|"
#: Version marker of the function encoding (one G2 pair per slot of a key).
FUNCTION_ENCODING = "acgu20-c4-y/v1"
_DEFAULT_MAX_COPIES = 4
_DEFAULT_MAX_COLUMNS = 16
#: The limit of ``eta * bound_x * bound_y``: the discrete log of a decryption has a base of its own, so its
#: baby-step table (about ``sqrt(2 bound)`` steps) is built for each decryption.
MAX_ADAPTIVE_DLOG_BOUND = 2 ** 36


def check_adaptive_dlog_limit(eta: int, bound_x: int, bound_y: int) -> None:
    """Refuse ``eta * bound_x * bound_y`` above :data:`MAX_ADAPTIVE_DLOG_BOUND`."""
    if eta * bound_x * bound_y > MAX_ADAPTIVE_DLOG_BOUND:
        raise FEValidationError(
            "eta * bound_x * bound_y must be at most 2**36: the discrete log of each decryption has a base of "
            "its own, and its cost grows with the square root of that bound"
        )


class Layout:
    """The variables of the function encoding, by index (see the module docstring)."""

    def __init__(self, eta: int, max_columns: int, size: int) -> None:
        self.eta, self.max_columns, self.size = eta, max_columns, size
        self.count = 1 + eta * max_columns + size * eta

    w0 = 0

    def v(self, k: int) -> int:
        return 1 + k

    def u(self, k: int, t: int) -> int:
        """``U_{k,t}`` for column ``t`` in ``1 .. max_columns - 1`` of a span program."""
        return 1 + self.eta + k * (self.max_columns - 1) + t - 1

    def w(self, slot: int, k: int) -> int:
        return 1 + self.eta * self.max_columns + slot * self.eta + k


_triples = fig7.triples


class SIFECPABPairingAdaptiveKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the adaptively secure ciphertext-policy attribute-based IPFE over pairings."""

    _scheme_type = CryptoCONST.TYPE_SIFE_CP_AB_ADAPTIVE
    _config_only_record = True  # the record holds the configuration only (see ParameterCacheMixin)

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``universe`` (the
                attribute labels, required), ``eta``, ``bound_x``, ``bound_y``,
                ``max_copies`` (copies of each label, default 4), ``max_columns``
                and ``max_rows`` (limits of a policy's span program, default 16
                and 64) and ``pairing_group_param`` (asymmetric group, default
                ``"BLS12-381"``).

        Raises:
            FEConfigError: Without a ``universe``.
            FEValidationError: For a limit that is not a positive int, or
                ``eta * bound_x * bound_y`` above ``2^36``.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        if config.get("universe") is None:
            raise FEConfigError("the attribute-based IPFE needs the config option universe")
        self.eta = positive_int(config.get("eta", CryptoCONST.SIFE_DEFAULT_ETA), "eta")
        self.bound_x = positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = positive_int(config.get("bound_y", 16), "bound_y")
        self.max_copies = positive_int(config.get("max_copies", _DEFAULT_MAX_COPIES), "max_copies")
        self.max_columns = positive_int(config.get("max_columns", _DEFAULT_MAX_COLUMNS), "max_columns")
        self.max_rows = positive_int(config.get("max_rows", DEFAULT_MAX_ROWS), "max_rows")
        check_adaptive_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.universe = Universe(config["universe"], self.max_copies)
        self.layout = Layout(self.eta, self.max_columns, self.universe.size)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        check_asymmetric(self.pairing_group_param)
        self.pp = None
        self.msk = None
        self._load_parameters()

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = gp.mpz(int(self.group.order()))

    def _record_fields(self) -> dict:
        return {
            "sec_param": self.sec_param, "eta": self.eta, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "universe": self.universe.encoding(),
            "max_columns": self.max_columns, "max_rows": self.max_rows,
            "pairing_group_param": self.pairing_group_param, "policy_compiler": POLICY_COMPILER,
            "function_encoding": FUNCTION_ENCODING,
        }

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, self._record_fields())

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(CPABAdaptiveRecord.new(**self._record_fields()).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        """Draw ``a``, ``b`` and the ``W_i``; publish ``[a]_1`` and ``[W_i^T a]_1`` and keep ``b``, ``W_i b``."""
        group = self.group
        g1, g2, a, b, w_a, w_b = fig7.draw_master(group, self.layout.count)
        a_elements, w_a_elements = fig7.public_parameters(group, g1, a, w_a)
        body = CPABAdaptiveParameters.new(
            eta=self.eta,
            bound_x=str(self.bound_x),
            bound_y=str(self.bound_y),
            universe=self.universe.encoding(),
            max_columns=self.max_columns,
            max_rows=self.max_rows,
            pairing_group_param=self.pairing_group_param,
            policy_compiler=POLICY_COMPILER,
            function_encoding=FUNCTION_ENCODING,
            universe_digest=self.universe.digest(),
            a=a_elements,
            w_a=w_a_elements,
        ).to_dict()
        self.pp = CPABAdaptiveParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        self.msk = fig7.master_key(group, g2, b, w_b)
        logger.info("SIFE adaptive attribute-based IPFE setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str = "nid_default", **kwargs) -> dict | None:
        """Public-key scheme: encryptors need the public parameters only."""
        return None

    def _held_labels(self, attributes) -> list[str]:
        """The sorted distinct labels of *attributes*, all of the universe."""
        if isinstance(attributes, (str, bytes, bytearray)):
            raise FEValidationError("attributes must be a collection of labels, not a bare {}".format(
                type(attributes).__name__))
        try:
            items = list(attributes)
        except TypeError as exc:
            raise FEValidationError("attributes must be a collection of labels") from exc
        for label in items:
            if label not in self.universe:
                raise FEValidationError("attribute label {} is not in the universe".format(clip(repr(label))))
        return sorted(set(items))

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive a functional decryption key for the given weights and labels.

        Args:
            sid: Session identifier.
            **kwargs: Must include ``credentials`` with ``fusion_weight`` (list
                of int) and ``attributes`` (the labels the key holds).

        Raises:
            FEKeyError: Before :meth:`setup`, or without credentials.
            FEValidationError: For weights out of bounds or labels outside the
                universe.
        """
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before deriving a functional key")
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials for attribute-based IPFE decryption key generation")
        y = int_vector(credentials.get("fusion_weight"), "fusion weight", length=self.eta, bound=self.bound_y)
        attributes = self._held_labels(credentials.get("attributes"))

        group, order, layout = self.group, int(self.order), self.layout
        r = int(random_nonzero_zr(group))
        names, entries = [], []
        for label in attributes:
            for copy_ in range(1, self.universe.max_copies + 1):
                slot = self.universe.index(label, copy_)
                names.append("{}#{}".format(label, copy_))
                entries.append([(layout.w(slot, k), y_k) for k, y_k in enumerate(y)])
        elements = fig7.key_elements(group, self.msk, fig7.key_exponents(self.msk, r, order, entries))
        return CPABAdaptiveFunctionalKey.new(
            attributes=attributes,
            y=[str(value) for value in y],
            k1=elements[0:3],
            k3=elements[3:5],
            k_attr={name: elements[5 + 2 * i:7 + 2 * i] for i, name in enumerate(names)},
            pp_binding=self.pp["pp_binding"],
        ).to_dict()


class SIFECPABPairingAdaptive(IPFEAbsCrypto):
    """Crypto operations of the adaptively secure ciphertext-policy attribute-based IPFE over pairings."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp`` (public parameters);
                encryption is public-key. The object keeps a copy of ``pp``, so
                later changes to that dict do not reach it.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters that do not agree with
                their ``pp_binding``, or whose fields do not agree with each
                other.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        pp = self.keys.get("pp") if isinstance(self.keys, dict) else None
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        try:
            pp = copy.deepcopy(pp)      # what is checked below stays what is used, whatever the caller's dict does
        except Exception as exc:        # deepcopy raises what the __reduce_ex__ of any object raises
            raise FEValidationError("public parameters must be JSON data: {}".format(exc)) from exc
        self._read_parameters(pp)
        self.pp = pp
        self._decoded = {}
        try:
            self.group = PairingGroup(pp["pairing_group_param"])
        except ImportError:     # no backend for a group that may exist: the installation, not the parameters
            raise
        except Exception as exc:    # charm raises AssertionError or its own Error for a name it does not know
            raise FEValidationError("pairing_group_param {} is not a pairing group".format(
                clip(repr(pp["pairing_group_param"])))) from exc
        check_asymmetric(self.group)
        self.order = gp.mpz(int(self.group.order()))

    def _read_parameters(self, pp: dict) -> None:
        """Check *pp*, which comes from outside, and keep what its fields say."""
        parameters = read_record(CPABAdaptiveParameters, pp, "public parameters")
        require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        check_marker(parameters.policy_compiler, POLICY_COMPILER, "the policy_compiler of the public parameters")
        check_marker(parameters.function_encoding, FUNCTION_ENCODING,
                     "the function_encoding of the public parameters")
        if type(parameters.pairing_group_param) is not str:
            raise FEValidationError("pairing_group_param must be a str, got {}".format(
                type(parameters.pairing_group_param).__name__))
        universe = Universe.from_encoding(parameters.universe)
        if type(parameters.universe_digest) is not str or parameters.universe_digest != universe.digest():
            raise FEValidationError("the universe_digest of the public parameters is not the digest of their universe")

        self.eta = positive_int(parameters.eta, "eta")
        self.bound_x = positive_int(decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = positive_int(decimal(parameters.bound_y, "bound_y"), "bound_y")
        self.max_columns = positive_int(parameters.max_columns, "max_columns")
        self.max_rows = positive_int(parameters.max_rows, "max_rows")
        check_adaptive_dlog_limit(self.eta, self.bound_x, self.bound_y)
        self.layout = Layout(self.eta, self.max_columns, universe.size)
        check_length(parameters.a, 2, "a")
        check_length(parameters.w_a, self.layout.count, "w_a")
        for entry in parameters.w_a:
            check_length(entry, 3, "w_a")
        self.universe = universe
        self.max_policy_length = self.max_rows * (max(len(label) for label in universe.labels) + 400)

    def _pp_elements(self, name: str, index: int | None = None) -> list:
        """The G1 elements of the field *name* of the public parameters (entry *index* of ``w_a``).

        Decoded and checked at their first use, as an entry no policy reads
        need not be valid, and kept: encryption reads the same ones each time.
        """
        key = (name, index)
        if key not in self._decoded:
            items = self.pp[name] if index is None else self.pp[name][index]
            self._decoded[key] = read_elements(self.group, items, G1, name)
        return self._decoded[key]

    def _check_policy_length(self, policy: str) -> None:
        """Refuse a policy text of more than ``max_policy_length`` characters (as ``sife/cp_ab_pairing``)."""
        if len(policy) > self.max_policy_length:
            raise FEValidationError(
                "the policy has {} characters, more than the limit of {} "
                "(max_rows * (longest label of the universe + 400))".format(len(policy), self.max_policy_length)
            )

    def _compile(self, formula: Formula):
        """The span program of *formula* and the (label, copy) of its rows, under the limits of the parameters."""
        msp = compile_formula(formula, int(self.order), max_rows=self.max_rows)
        if msp.num_cols > self.max_columns:
            raise FEValidationError("the policy needs {} columns, more than the limit max_columns = {}".format(
                msp.num_cols, self.max_columns))
        for label in msp.row_labels:
            if label not in self.universe:
                raise FEValidationError("attribute label {} of the policy is not in the universe".format(
                    clip(repr(label))))
        return msp, read_once_rows(msp, self.universe.max_copies)

    def encrypt(self, lst_pt: list, policy=None) -> dict:
        """Encrypt a vector under a policy.

        Args:
            lst_pt: The ``eta`` integers ``x`` with ``|x_i| <= bound_x``.
            policy: A :class:`~pyfe4ai.policy.formula.Formula` or its text
                (:func:`~pyfe4ai.policy.encoding.parse`).

        Raises:
            FEValidationError: For a plaintext out of bounds, no policy, or a
                policy outside the limits of the public parameters.
        """
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        if isinstance(policy, str):
            policy = parse(policy)
        if not isinstance(policy, Formula):
            raise FEValidationError("the policy must be a Formula or its text, got {}".format(type(policy).__name__))
        # compile first: it bounds the leaves of a formula built from shared sub-formulas
        msp, rows = self._compile(policy)
        encoding = canonical_encoding(policy)
        self._check_policy_length(encoding)     # no decryption would read it

        group, order, layout = self.group, int(self.order), self.layout
        s = int(random_nonzero_zr(group))
        plan = []
        for (label, copy_), row in zip(rows, msp.matrix):
            slot = self.universe.index(label, copy_)
            for k in range(self.eta):
                entries = [(layout.v(k), row[0])] if row[0] else []
                entries += [(layout.u(k, t), row[t]) for t in range(1, msp.num_cols) if row[t]]
                plan.append(entries + [(layout.w(slot, k), 1)])
        for k, x_k in enumerate(x):
            plan.append([(layout.v(k), 1), (layout.w0, x_k % order)])
        columns, c1 = fig7.encrypt_columns(group, s, plan, lambda i: self._pp_elements("w_a", i),
                                           self._pp_elements("a"))
        return CPABAdaptiveCiphertext.new(
            policy=encoding,
            policy_digest=policy_digest(policy),
            policy_compiler=POLICY_COMPILER,
            c1=c1,
            c_rows=[columns[j * self.eta:(j + 1) * self.eta] for j in range(msp.num_rows)],
            c_x=columns[msp.num_rows * self.eta:],
            pp_binding=self.pp["pp_binding"],
        ).to_dict()

    def _check_key(self, key: CPABAdaptiveFunctionalKey) -> list[int]:
        """Check the shape of *key*, and return its weights ``y`` as ints."""
        check_length(key.k1, 3, "k1")
        check_length(key.k3, 2, "k3")
        if type(key.k_attr) is not dict:
            raise FEValidationError("k_attr must be a dict from label#copy to two group elements")
        for entry in key.k_attr.values():
            check_length(entry, 2, "k_attr")
        if type(key.attributes) is not list or not all(type(label) is str for label in key.attributes):
            raise FEValidationError("attributes must be a list of labels")
        check_length(key.y, self.eta, "y")
        y = [decimal(value, "y") for value in key.y]
        if any(abs(value) > self.bound_y for value in y):
            raise FEValidationError("y has an entry above the limit bound_y = {}".format(self.bound_y))
        return y

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: list | None = None):
        """Decrypt a ciphertext and recover the inner product.

        The bindings are checked before the policy is read, and the policy
        before any group element is. Every element of the ciphertext is
        decoded, also those of rows the key does not use.

        Args:
            dct_ct: Ciphertext.
            dk: Functional decryption key.
            fusion_weight: Optional; if given it must be the ``y`` of the key.

        Raises:
            FEKeyError: If the attributes of the key do not satisfy the policy.
            FEValidationError: For an object made under other public
                parameters, one that is malformed, or a ciphertext and key whose
                base ``e(c1, k3)`` is the identity.
            ValueError: If the discrete log is not found: the key and the
                ciphertext do not fit, whatever their fields say.
        """
        ct = read_record(CPABAdaptiveCiphertext, dct_ct, "ciphertext")
        key = read_record(CPABAdaptiveFunctionalKey, dk, "functional key")

        check_binding(self.pp, ct, "ciphertext")
        check_binding(self.pp, key, "functional key")
        require_fields(ct, "ciphertext")
        require_fields(key, "functional key")
        check_marker(ct.policy_compiler, POLICY_COMPILER, "the policy_compiler of the ciphertext")

        if type(ct.policy) is not str:
            raise FEValidationError("the policy of a ciphertext must be a str")
        self._check_policy_length(ct.policy)
        formula = from_canonical(ct.policy)
        if type(ct.policy_digest) is not str or policy_digest(formula) != ct.policy_digest:
            raise FEValidationError("the policy_digest of the ciphertext is not the digest of its policy")
        msp, rows = self._compile(formula)
        check_length(ct.c1, 2, "c1")
        check_length(ct.c_rows, msp.num_rows, "c_rows")
        for row in ct.c_rows:
            check_length(row, self.eta, "c_rows")
            for entry in row:
                check_length(entry, 3, "c_rows")
        check_length(ct.c_x, self.eta, "c_x")
        for entry in ct.c_x:
            check_length(entry, 3, "c_x")
        y = self._check_key(key)
        if fusion_weight is not None:
            if int_vector(fusion_weight, "fusion weight", length=self.eta) != y:
                raise FEValidationError("the fusion weight is not the y of the functional key")

        weights = msp.reconstruction(key.attributes)
        if weights is None:
            raise FEKeyError("the attributes {} of the functional key do not satisfy the policy".format(
                clip(repr(key.attributes), 120)))
        names = ["{}#{}".format(*rows[j]) for j in weights]
        for name in names:
            if name not in key.k_attr:
                raise FEValidationError(
                    "k_attr has no entry {}: the attributes and the k_attr of the key disagree".format(
                        clip(repr(name)))
                )

        group, order = self.group, int(self.order)
        c1 = read_elements(group, ct.c1, G1, "c1")
        c_rows = [_triples(read_elements(group, [item for entry in row for item in entry], G1, "c_rows"))
                  for row in ct.c_rows]
        c_x = _triples(read_elements(group, [item for entry in ct.c_x for item in entry], G1, "c_x"))
        k1 = read_elements(group, key.k1, G2, "k1")
        k3 = read_elements(group, key.k3, G2, "k3")
        k_attr = [read_elements(group, key.k_attr[name], G2, "k_attr") for name in names]

        # F = prod_k c_x[k]^y_k / prod_(j,k) c_rows[j][k]^(w_j y_k), K = prod_j k_attr[j]^w_j
        exps = [y_k % order for y_k in y]
        exps += [(-w_j * y_k) % order for w_j in weights.values() for y_k in y]
        columns = c_x + [c_rows[j][k] for j in weights for k in range(self.eta)]
        return fig7.decrypt(group, c1, columns, exps, k1, k3, k_attr, list(weights.values()),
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
