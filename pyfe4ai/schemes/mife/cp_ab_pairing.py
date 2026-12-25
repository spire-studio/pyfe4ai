"""
Multi-Input Inner-Product Functional Encryption with a Ciphertext Policy per Slot, over Pairings
| "Inner-Product Functional Encryption with Fine-Grained Access Control"
| By Michel Abdalla, Dario Catalano, Romain Gay and Bogdan Ursu, ASIACRYPT 2020
| (ePrint 2020/577) -- Sec. 6 Fig. 13 (the generic transformation of
| ACF+18 / AGRW17) over the scheme of Sec. 3.1 Fig. 1 with App. B.2
| (:mod:`pyfe4ai.schemes.sife.cp_ab_pairing`).

* type:     multi-input FE for ``sum_(j in S) <x_j, y_j>``: slot ``j`` encrypts
  its vector under the policy ``P_j`` fixed for it at setup, with its own
  secret encryption key; a functional key for the slots ``S``, a weight vector
  ``y_j`` and a set of labels ``att_j`` for each, opens the sum of the
  ciphertexts of those slots
* setting:  asymmetric pairing group (default BLS12-381), SXDH
* status:   experimental (registry)

* Setup: one instance of ``sife/cp_ab_pairing`` per slot, all with the same
  ``g1`` and ``g2`` (Fig. 13 has one pairing group and one ``[1]_T`` for all
  slots), and a pad ``u_j`` of ``eta`` random elements of ``Z_p`` per slot.
  The encryption key of slot ``j`` is ``u_j``.
* Enc(u_j, x_j): the ``sife/cp_ab_pairing`` ciphertext of ``x_j + u_j mod p``
  under ``P_j`` (Fig. 13; the plaintext is any vector of ``Z_p``, property 2 of
  Sec. 6.2).
* KeyGen(S, (att_j, y_j)): refused if the labels ``att_j`` of some slot
  ``j in S`` do not satisfy ``P_j`` (Fig. 13 returns ``⊥``); otherwise a
  ``sife/cp_ab_pairing`` key for ``(att_j, y_j)`` per slot and
  ``z = sum_(j in S) <y_j, u_j> mod p``.
* Dec: ``prod_j [<x_j + u_j, y_j>]_T / [z]_T = [sum_j <x_j, y_j>]_T``, the
  targets of the slots before their discrete log, and one bounded discrete log
  in the fixed base ``e(g1, g2)``.

ACGU20 Thm. 6.3: the transformation is AD-IND (resp. SEL-IND) if the
single-input scheme is, with ``Adv <= n Adv(FE') + negl``; the paper writes out
the adaptive proof and says the selective one is similar. Sec. 3.1 is
SEL-SIM, hence SEL-IND (Thm. 3.2) for one ciphertext, so the guarantee here is
**SEL-IND**: the challenge queries are fixed before setup, and the loss is
``n`` times the number of ciphertexts per slot (a hybrid over them). Def. 6.2
lets the adversary corrupt slots (learn ``u_j``) and requires ``x0 = x1`` on
corrupted slots, and ``f(x0) = f(x1)`` for every key over every combination of
the challenge ciphertexts of the slots.

**Every honest slot of a key must have a ciphertext.** The guarantee holds
only when every honest slot of each key's ``S`` has a ciphertext that the
adversary sees; issue keys only for slots that all contribute. The scheme of
Sec. 3.2 (``sife/cp_ab_pairing_adaptive``) cannot replace Sec. 3.1 here: its decryption
gives ``<x, y>`` in a base ``e(c1, k3)`` of its own for each ciphertext and
key, so the targets of several slots do not add up (property 2), and ``x`` is
multiplied by the encryption randomness, so no public ``Add`` turns an
encryption of ``x`` into one of ``x + x'`` (property 3, which the proof of
Lemma 6.5 uses).

**No labels.** A functional key opens every combination of the ciphertexts
of its slots: those of different rounds, or of different elements of one
array, mix. The holder of one key thus learns ``<x_j - x_j', y_j>`` for two
ciphertexts of one slot, the difference of a client's updates, which is
inside the model of Def. 6.2 (the functionality allows every combination) but
not what federated aggregation needs; the ML adapter refuses multi-input FE
for gradient aggregation for this reason. NPP22 (Table 1) counts this
transformation over Sec. 3.1 at ``n^2 + 2nd + 2n = n (n + 2d + 2)`` group
elements of ciphertext, for ``n`` slots whose vectors have ``n`` entries and
policies of ``d`` attributes (it lists the result as adaptive; over Sec. 3.1 it
is selective). Here the ``n`` ciphertexts of slots of dimension ``eta`` total
``n (eta + 2 rows + 2)`` elements of G1 (``rows`` those of the slot's policy),
the same count at ``eta = n``.

The ciphertexts of ``sife/cp_ab_pairing`` are malleable and not
authenticated, and so are those here. Encryption needs the slot's key ``u_j``
(private-key per slot); the master key holds every ``u_j``. Keys are trusted
input to ``decrypt``. The ``standard`` profile accepts it on BLS12-381 with the
warning of every pairing scheme (about 120 to 126-bit security).

Deviations:

* The slots share ``g1`` and ``g2``; each slot's instance has its own ``a``,
  ``b``, ``U`` and ``W_i`` as in Fig. 13.
* KeyGen refuses with :class:`~pyfe4ai.core.exceptions.FEKeyError` where Fig.
  13 returns ``⊥``.
* ``x_j`` and ``y_j`` may be negative within their bounds; the discrete log
  covers ``|sum_j <x_j, y_j>| <= |S| eta bound_x bound_y``, and ``n eta
  bound_x bound_y`` is limited to ``2^48``.
* The deviations of ``sife/cp_ab_pairing`` hold in every slot.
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
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FEValidationError, warn_at_caller
from pyfe4ai.core.formats.pairing import CPABParameters
from pyfe4ai.core.formats.pairing import MIFECPABCiphertext
from pyfe4ai.core.formats.pairing import MIFECPABEncryptionKey
from pyfe4ai.core.formats.pairing import MIFECPABFunctionalKey
from pyfe4ai.core.formats.pairing import MIFECPABParameters
from pyfe4ai.core.formats.pairing import MIFECPABRecord
from pyfe4ai.core.ids import as_id, is_id
from pyfe4ai.core.versions import record_matches
from pyfe4ai.policy import (
    DEFAULT_MAX_ROWS,
    POLICY_COMPILER,
    Formula,
    Universe,
    canonical_encoding,
    compile_formula,
    evaluate,
    from_canonical,
    parse,
    read_once_rows,
)
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, ZR, PairingGroup, multiexp_many
from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, check_asymmetric
from pyfe4ai.primitives.pairing.pairing_backend import require_pairing_backend
from pyfe4ai.primitives.pairing.pairing_utils import bounded_discrete_log_gt
from pyfe4ai.schemes.common.ac_binding import check_binding, pp_digest
from pyfe4ai.schemes.common.ac_codec import check_dlog_limit, check_length, check_marker, decimal, positive_int
from pyfe4ai.schemes.common.ac_codec import read_elements, read_record, require_fields, scalar
from pyfe4ai.schemes.sife.cp_ab_pairing import SIFECPABPairing, SIFECPABPairingKeyGenerator

logger = logging.getLogger(__name__)

_PP_DOMAIN = b"pyfe4ai/mife/cp-ab/pp-binding/v1|"
#: Version marker of the construction; ACGU20 Fig. 13 over ``sife/cp_ab_pairing``, slots sharing ``g1``, ``g2``.
CONSTRUCTION = "acgu20-fig13-over-fig1/v1"
#: The options of the key generator that each slot's ``sife/cp_ab_pairing`` key generator gets.
_SLOT_OPTIONS = ("security_profile", "sec_param", "cache_dir", "pairing_group_param", "eta", "bound_x", "bound_y",
                 "universe", "max_copies", "max_columns", "max_rows")


def _policy_formula(policy, what: str) -> Formula:
    if isinstance(policy, str):
        policy = parse(policy)
    if not isinstance(policy, Formula):
        raise FEValidationError("{} must be a Formula or its text, got {}".format(what, type(policy).__name__))
    return policy


class MIFECPABPairingKeyGenerator(IPFEAbsKeyGenerator, ParameterCacheMixin):
    """Key generator of the multi-input IPFE with a ciphertext policy per slot."""

    _scheme_type = CryptoCONST.TYPE_MIFE_CP_AB
    _config_only_record = True  # the record holds the configuration only (see ParameterCacheMixin)

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: Scheme configuration. Recognised keys: ``n`` (slots,
                required) and ``lst_nid``; ``policies`` (required: one policy
                for every slot, or a dict from each id of ``lst_nid`` to its
                policy, as a :class:`~pyfe4ai.policy.formula.Formula` or its
                text); and the options of ``sife/cp_ab_pairing``:
                ``universe`` (required), ``eta``, ``bound_x``, ``bound_y``,
                ``max_copies``, ``max_columns``, ``max_rows``,
                ``pairing_group_param``.

        Raises:
            FEConfigError: Without ``n``, ``universe`` or ``policies``.
            FEValidationError: For a policy outside the limits, policies that
                do not cover the slots, or ``n * eta * bound_x * bound_y``
                above ``2^48``.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        if self.n is None:
            raise FEConfigError("the multi-input attribute-based IPFE needs the config option n")
        if config.get("universe") is None:
            raise FEConfigError("the attribute-based IPFE needs the config option universe")
        if config.get("policies") is None:
            raise FEConfigError("the multi-input attribute-based IPFE needs the config option policies")
        self.n = positive_int(self.n, "n")
        self.eta = positive_int(config.get("eta", CryptoCONST.SIFE_DEFAULT_ETA), "eta")
        self.bound_x = positive_int(config.get("bound_x", 16), "bound_x")
        self.bound_y = positive_int(config.get("bound_y", 16), "bound_y")
        self.max_copies = positive_int(config.get("max_copies", 4), "max_copies")
        self.max_columns = positive_int(config.get("max_columns", 16), "max_columns")
        self.max_rows = positive_int(config.get("max_rows", DEFAULT_MAX_ROWS), "max_rows")
        check_dlog_limit(self.n * self.eta, self.bound_x, self.bound_y, first="n * eta")
        self.universe = Universe(config["universe"], self.max_copies)
        self.pairing_group_param = config.get("pairing_group_param", DEFAULT_PAIRING_GROUP)
        check_asymmetric(self.pairing_group_param)
        self._slot_config = {name: config[name] for name in _SLOT_OPTIONS if name in config}
        self.formulas = self._read_policies(config["policies"])
        self.pp = None
        self.msk = None
        self._slots = None
        self._load_parameters()

    def _read_policies(self, policies) -> dict:
        """The formula of every slot, checked against the limits of the setup."""
        if isinstance(policies, dict):
            given = {as_id(nid): policy for nid, policy in policies.items()}
            if len(given) != len(policies) or set(map(repr, given)) != set(map(repr, self.lst_nid)):
                raise FEValidationError("policies must have one entry for every id of lst_nid")
            formulas = {nid: _policy_formula(given[nid], "the policy of a slot") for nid in self.lst_nid}
        else:
            formula = _policy_formula(policies, "policies")
            formulas = {nid: formula for nid in self.lst_nid}
        order = int(PairingGroup(self.pairing_group_param).order())
        for nid, formula in formulas.items():
            msp = compile_formula(formula, order, max_rows=self.max_rows)
            if msp.num_cols > self.max_columns:
                raise FEValidationError("the policy of slot {} needs {} columns, more than max_columns = {}".format(
                    clip(repr(nid)), msp.num_cols, self.max_columns))
            for label in msp.row_labels:
                if label not in self.universe:
                    raise FEValidationError("attribute label {} of the policy of slot {} is not in the universe"
                                            .format(clip(repr(label)), clip(repr(nid))))
            read_once_rows(msp, self.max_copies)     # the copies the policy needs, as each encryption checks them
        return formulas

    def _apply_parameters(self, param: dict) -> None:
        self.group = PairingGroup(self.pairing_group_param)
        self.order = gp.mpz(int(self.group.order()))

    def _record_fields(self) -> dict:
        return {
            "sec_param": self.sec_param, "n": self.n, "eta": self.eta, "bound_x": str(self.bound_x),
            "bound_y": str(self.bound_y), "universe": self.universe.encoding(), "max_columns": self.max_columns,
            "max_rows": self.max_rows, "pairing_group_param": self.pairing_group_param,
            "policy_compiler": POLICY_COMPILER, "construction": CONSTRUCTION,
        }

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, self._record_fields())

    def _generate_and_save(self, param_file: str) -> None:
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(MIFECPABRecord.new(**self._record_fields()).to_dict(), f)
        self._apply_parameters({})

    def setup(self) -> None:
        """One ``sife/cp_ab_pairing`` setup per slot with shared ``g1``, ``g2``, and a pad ``u_j`` per slot."""
        group = self.group
        g1, g2 = group.random(G1), group.random(G2)
        slots = {}
        for nid in self.lst_nid:
            kg = SIFECPABPairingKeyGenerator(dict(self._slot_config))
            kg._setup_with(g1, g2)
            slots[nid] = kg
        u = {nid: [gp.mpz(int(group.random(ZR))) for _ in range(self.eta)] for nid in self.lst_nid}
        body = MIFECPABParameters.new(
            construction=CONSTRUCTION,
            n=self.n,
            lst_nid=list(self.lst_nid),
            eta=self.eta,
            bound_x=str(self.bound_x),
            bound_y=str(self.bound_y),
            policies=[canonical_encoding(self.formulas[nid]) for nid in self.lst_nid],
            slots=[slots[nid].get_public_parameters() for nid in self.lst_nid],
        ).to_dict()
        self.pp = MIFECPABParameters.extend(body, pp_binding=pp_digest(body, _PP_DOMAIN)).to_dict()
        self._slots = slots
        self.msk = {"u": {nid: [gp.digits(value) for value in u[nid]] for nid in self.lst_nid}}
        logger.info("MIFE attribute-based IPFE setup successfully")

    def get_public_parameters(self) -> dict:
        return self.pp

    def get_private_keys(self, nid: str, **kwargs) -> dict | None:
        """The encryption key ``u_j`` of slot *nid* (secret), or ``None`` with a warning for an id that is no slot."""
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before issuing encryption keys")
        nid = as_id(nid)
        if not is_id(nid) or nid not in self.lst_nid:
            logger.error("no id or invalid id provided.")
            warn_at_caller("no id or invalid id provided.")
            return None
        return MIFECPABEncryptionKey.new(nid=nid, u=list(self.msk["u"][nid]), pp_binding=self.pp["pp_binding"]).to_dict()

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Derive a functional key for the slots of ``fusion_weight``.

        Args:
            sid: Session identifier.
            **kwargs: Must include ``credentials`` with ``fusion_weight`` (a
                dict from the id of each slot of the key to its ``eta``
                weights) and ``attributes`` (a dict from the same ids to the
                labels of each slot's key).

        Raises:
            FEKeyError: Before :meth:`setup`, without credentials, or if the
                labels of a slot do not satisfy its policy (Fig. 13).
            FEValidationError: For weights out of bounds, ids that are no
                slots, or the two dicts with other ids.
        """
        if self.msk is None:
            raise FEKeyError("no master key: run setup() before deriving a functional key")
        credentials = kwargs.get("credentials", None)
        if not credentials:
            raise FEKeyError("need credentials for the multi-input attribute-based IPFE")
        weights, attributes = credentials.get("fusion_weight"), credentials.get("attributes")
        if not isinstance(weights, dict) or not weights:
            raise FEValidationError("fusion_weight must be a dict from the id of each slot of the key to its weights")
        if not isinstance(attributes, dict):
            raise FEValidationError("attributes must be a dict from the id of each slot of the key to its labels")
        weights = {as_id(nid): value for nid, value in weights.items()}
        attributes = {as_id(nid): value for nid, value in attributes.items()}
        if set(map(repr, weights)) != set(map(repr, attributes)):
            raise FEValidationError("fusion_weight and attributes must name the same slots")
        unknown = [nid for nid in weights if not is_id(nid) or nid not in self.lst_nid]
        if unknown:
            raise FEValidationError("no slot {}".format(clip(repr(unknown[0]))))
        nids = [nid for nid in self.lst_nid if nid in weights]
        keys, z = [], 0
        for nid in nids:
            y = int_vector(weights[nid], "fusion weight", length=self.eta, bound=self.bound_y)
            held = self._slots[nid]._held_labels(attributes[nid])
            if not evaluate(self.formulas[nid], held):
                raise FEKeyError("the attributes {} do not satisfy the policy of slot {}: no key (Fig. 13)".format(
                    clip(repr(held), 120), clip(repr(nid))))
            keys.append(self._slots[nid].get_decryption_keys(
                sid, credentials={"fusion_weight": y, "attributes": held}))
            z += sum(y_k * int(u_k) for y_k, u_k in zip(y, self.msk["u"][nid]))
        return MIFECPABFunctionalKey.new(
            nids=nids, keys=keys, z=str(z % int(self.order)), pp_binding=self.pp["pp_binding"],
        ).to_dict()


class _SlotCrypto(SIFECPABPairing):
    """The ``sife/cp_ab_pairing`` crypto object of one slot, which also encrypts a vector of ``Z_p``."""

    def encrypt_mod_p(self, values: list[int], policy: Formula) -> dict:
        """The ciphertext of the ``eta`` values in ``[0, p)`` under *policy* (Fig. 13: ``x + u mod p``)."""
        s, parts = self._random_part(policy)
        g1 = read_elements(self.group, [self.pp["g1"]], G1, "g1")[0]
        ua = self._pp_elements(G1, "ua")
        return self._ciphertext(parts, multiexp_many([[g1, ua_i] for ua_i in ua],
                                                     [[value, s] for value in values], self.group))


class MIFECPABPairing(IPFEAbsCrypto):
    """Crypto operations of the multi-input IPFE with a ciphertext policy per slot."""

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the crypto object.

        Args:
            config: Must contain ``keys`` with ``pp``, and ``sk`` (a slot's
                encryption key) for a client that encrypts.

        Raises:
            FEKeyError: Without public parameters.
            FEValidationError: For public parameters or an encryption key that
                are malformed or do not agree with each other.
        """
        super().__init__(config, **kwargs)
        require_pairing_backend()
        keys = self.keys if isinstance(self.keys, dict) else {}
        pp = keys.get("pp")
        if pp is None:
            raise FEKeyError("no public parameters: keys needs the entry pp")
        try:
            pp = copy.deepcopy(pp)
        except Exception as exc:
            raise FEValidationError("public parameters must be JSON data: {}".format(exc)) from exc
        self.pp = pp
        self._read_parameters(pp)
        self.sk = None
        if keys.get("sk") is not None:
            self.sk = self._read_encryption_key(keys["sk"])

    def _read_parameters(self, pp: dict) -> None:
        parameters = read_record(MIFECPABParameters, pp, "public parameters")
        require_fields(parameters, "public parameters")
        if type(parameters.pp_binding) is not str or pp_digest(pp, _PP_DOMAIN) != parameters.pp_binding:
            raise FEValidationError("the public parameters do not agree with their pp_binding")
        check_marker(parameters.construction, CONSTRUCTION, "the construction of the public parameters")
        self.n = positive_int(parameters.n, "n")
        self.eta = positive_int(parameters.eta, "eta")
        self.bound_x = positive_int(decimal(parameters.bound_x, "bound_x"), "bound_x")
        self.bound_y = positive_int(decimal(parameters.bound_y, "bound_y"), "bound_y")
        check_dlog_limit(self.n * self.eta, self.bound_x, self.bound_y, first="n * eta")
        check_length(parameters.lst_nid, self.n, "lst_nid")
        if not all(is_id(nid) for nid in parameters.lst_nid) or len(set(map(repr, parameters.lst_nid))) != self.n:
            raise FEValidationError("lst_nid must hold n distinct ids")
        check_length(parameters.policies, self.n, "policies")
        check_length(parameters.slots, self.n, "slots")
        self.lst_nid = list(parameters.lst_nid)
        self._slots, self.formulas, self.policies = {}, {}, {}
        generators = None
        for nid, policy, slot_pp in zip(self.lst_nid, parameters.policies, parameters.slots):
            crypto = _SlotCrypto({"keys": {"pp": slot_pp}})
            if (crypto.eta, crypto.bound_x, crypto.bound_y) != (self.eta, self.bound_x, self.bound_y):
                raise FEValidationError("the instance of slot {} has other eta or bounds".format(clip(repr(nid))))
            slot = CPABParameters(crypto.pp)
            if generators is None:
                generators = (slot.g1, slot.g2, slot.pairing_group_param)
            elif (slot.g1, slot.g2, slot.pairing_group_param) != generators:
                raise FEValidationError("the slots do not share g1, g2 and the pairing group")
            if type(policy) is not str:
                raise FEValidationError("the policy of a slot must be a str")
            crypto._check_policy_length(policy)
            formula = from_canonical(policy)
            crypto._compile(formula)
            self._slots[nid] = crypto
            self.formulas[nid] = formula
            self.policies[nid] = policy
        self.group = self._slots[self.lst_nid[0]].group
        self.order = self._slots[self.lst_nid[0]].order

    def _read_encryption_key(self, sk) -> tuple:
        key = read_record(MIFECPABEncryptionKey, sk, "encryption key")
        require_fields(key, "encryption key")
        check_binding(self.pp, key, "encryption key")
        nid = key.nid
        if not is_id(nid) or nid not in self.lst_nid:
            raise FEValidationError("the encryption key is for no slot of the public parameters")
        check_length(key.u, self.eta, "u")
        return nid, [scalar(value, "u", int(self.order)) for value in key.u]

    def encrypt(self, lst_pt: list) -> dict:
        """Encrypt the ``eta`` integers of this client's slot under the slot's policy.

        Raises:
            FEKeyError: Without the slot's encryption key.
            FEValidationError: For a plaintext out of bounds.
        """
        if self.sk is None:
            raise FEKeyError("no encryption key: keys needs the entry sk of this client's slot")
        nid, u = self.sk
        x = int_vector(lst_pt, "plaintext", length=self.eta, bound=self.bound_x)
        order = int(self.order)
        ct = self._slots[nid].encrypt_mod_p([(x_k + u_k) % order for x_k, u_k in zip(x, u)], self.formulas[nid])
        return MIFECPABCiphertext.new(nid=nid, ct=ct, pp_binding=self.pp["pp_binding"]).to_dict()

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: dict | None = None):
        """Decrypt the ciphertexts of the slots of a key and recover ``sum_j <x_j, y_j>``.

        Args:
            dct_ct: A dict from the id of each slot of the key to a ciphertext
                of that slot (exactly the slots of the key).
            dk: Functional key.
            fusion_weight: Optional; if given, a dict from the slots of the key
                to their weights, which must be those of the key.

        Raises:
            FEKeyError: If the attributes of a slot's key do not satisfy the
                policy of its ciphertext.
            FEValidationError: For objects made under other public parameters,
                malformed ones, a ciphertext of another slot or policy, or
                ciphertexts of other slots than the key's.
            ValueError: If the discrete log is not found.
        """
        key = read_record(MIFECPABFunctionalKey, dk, "functional key")
        check_binding(self.pp, key, "functional key")
        require_fields(key, "functional key")
        if type(key.nids) is not list or not key.nids or not all(is_id(nid) and nid in self.lst_nid
                                                                 for nid in key.nids):
            raise FEValidationError("the nids of the functional key must be slots of the public parameters")
        if [nid for nid in self.lst_nid if nid in key.nids] != key.nids:
            raise FEValidationError("the nids of the functional key must be distinct and in the order of lst_nid")
        check_length(key.keys, len(key.nids), "keys")
        z = scalar(key.z, "z", int(self.order))
        if not isinstance(dct_ct, dict):
            raise FEValidationError("the ciphertexts must be a dict from slot ids to ciphertexts")
        given = {as_id(nid): ct for nid, ct in dct_ct.items()}
        if set(map(repr, given)) != set(map(repr, key.nids)):
            raise FEValidationError("give one ciphertext for each slot of the key, {}".format(
                clip(repr(key.nids), 120)))
        if fusion_weight is not None:
            if not isinstance(fusion_weight, dict) or set(map(repr, (as_id(n) for n in fusion_weight))) != set(
                    map(repr, key.nids)):
                raise FEValidationError("the fusion weight must be a dict over the slots of the key")
            weights = {as_id(nid): value for nid, value in fusion_weight.items()}
        targets, base = [], None
        for nid, slot_key in zip(key.nids, key.keys):
            ct = read_record(MIFECPABCiphertext, given[nid], "ciphertext")
            check_binding(self.pp, ct, "ciphertext")
            require_fields(ct, "ciphertext")
            if ct.nid != nid:
                raise FEValidationError("the ciphertext given for slot {} is of slot {}".format(
                    clip(repr(nid)), clip(repr(ct.nid))))
            if not isinstance(ct.ct, dict) or ct.ct.get("policy") != self.policies[nid]:
                raise FEValidationError("the ciphertext of slot {} is not under the slot's policy".format(
                    clip(repr(nid))))
            y = None if fusion_weight is None else weights[nid]
            target, base = self._slots[nid]._decrypt_target(ct.ct, slot_key, y)
            targets.append(target)
        total = base ** ((-z) % int(self.order))
        for target in targets:
            total = total * target
        bound = len(key.nids) * self.eta * self.bound_x * self.bound_y
        return bounded_discrete_log_gt(self.group, base, total, bound)

    def encrypt_lst_ndarray(self, lst_ndarray: list, **kwargs) -> list | None:
        """Not implemented: multi-input FE has no labels (see the module docstring)."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-input attribute-based IPFE")

    def compute_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented: multi-input FE has no labels (see the module docstring)."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-input attribute-based IPFE")

    def decrypt_lst_ndarray_ct(self, dict_ndarray_ct: dict, **kwargs) -> list | None:
        """Not implemented: multi-input FE has no labels (see the module docstring)."""
        raise NotImplementedError("ndarray helper is not implemented for the multi-input attribute-based IPFE")
