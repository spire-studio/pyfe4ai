"""
Weak Multi-Input Attribute-Based Unbounded Inner-Product Functional Encryption over Pairings
| "Multi-Client Attribute-Based Unbounded Inner Product Functional Encryption, and More"
| By Subhranil Dutta, Aikaterini Mitrokotsa, Tapas Pal and Jenit Tomy
| (ePrint 2025/423, version 2025-03-05) -- App. A.1.1 (weak MI-AB-UIPFE), over the AB-sUIPFE of Sec. 5.1 and the
| slotted IPFE of Lin and Luo (EUROCRYPT 2020, App. A Construction 52); ``k = 1``, ``mbar = 1``.

* type:     multi-input encryption of a vector of any length per slot for a set of attribute labels, with no label;
  a functional key for a policy and a weight vector per slot opens ``sum_k <x_k, y_k>`` for **any** ciphertext of
  each slot whose attributes satisfy the policy and whose length covers the weights
* setting:  asymmetric pairing group (default BLS12-381), SXDH, standard model

The scheme is :mod:`pyfe4ai.schemes.mcfe.ab_uipfe_pairing` without labels: each slot ``k`` has its own AB-sUIPFE and
its encryption key ``EK_k = aMSK_k``; a key puts ``(r_k, 0)`` in the private slot of client ``k``'s component, with
``r_1 + ... + r_n = 0`` fresh for each key, and a ciphertext puts ``(1, 0)`` there (Sec. A.1.1: ``s_k = 1``). The
product of the slots' decryptions cancels the ``r_k``.

* status:   **experimental**. DMPT25 Thm. 10 states selective function-hiding security against *legitimate* keys
  (Def. 23), with a proof sketch that refers to the proof of Thm. 8. The published security argument does not cover
  this construction as printed; the details will be published once the authors have been notified
  (``docs/security.rst``). Legitimacy cannot be checked when a key is issued: issue a key only for slots that will all
  have ciphertexts it can decrypt. App. A.2 (security against any keys, with a ciphertext-policy ABE) is not
  implemented.

**Not for federated learning.** There are no labels: the holder of a key decrypts any combination of one ciphertext
per slot, so with the ciphertexts of two rounds it reads, for every client, ``<x_t - x_t', y_k>``, the change of the
client's input from round to round. The multi-input notion releases that by design. Use ``mcfe/ab_uipfe_pairing``
(labels, one per round) for aggregation; the ML adapter refuses multi-input schemes.

Rules and limits: as for :mod:`pyfe4ai.schemes.mcfe.ab_uipfe_pairing`, except that a slot may encrypt any number of
ciphertexts (there is no label to reserve). A key opens its own combinations only: the ``r_k`` of two keys differ.
The ndarray helpers are not provided (no FL use).
"""

from __future__ import annotations

import numpy as np

from pyfe4ai._validation import int_vector
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.core.formats.ab_uipfe import MCABUIPFEFunctionalKey, MIABUIPFECiphertext, MIABUIPFEClientKey
from pyfe4ai.core.formats.ab_uipfe import MIABUIPFEParameters, MIABUIPFERecord
from pyfe4ai.core.ids import as_id, is_id
from pyfe4ai.policy import attribute_set_digest
from pyfe4ai.policy.attributes import clip
from pyfe4ai.schemes.common.kp_ab import held_attributes, read_attributes
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import MCFEABUIPFEPairing, MCFEABUIPFEPairingKeyGenerator
from pyfe4ai.schemes.mcfe.ab_uipfe_pairing import _check_clients

_PP_DOMAIN = b"pyfe4ai/mife/ab-uipfe/pp-binding/v1|"
#: The version marker of the ciphertext layout -- ``(1, 0)`` in the private slot, no label.
UNIT_MASK = "PYFE4AI-V10-MIFE-ABUIPFE-UNIT-MASK"
_NOT_FOR_FL = ("mife/ab_uipfe_pairing has no labels, so a key holder combines any ciphertexts of a slot and reads "
               "the change of a client's input between rounds: it is not for federated aggregation (use "
               "mcfe/ab_uipfe_pairing)")


class MIFEABUIPFEPairingKeyGenerator(MCFEABUIPFEPairingKeyGenerator):
    """Key generator of the weak multi-input attribute-based unbounded IPFE (DMPT25 App. A.1; experimental, see the
    module documentation). Configuration as for ``mcfe/ab_uipfe_pairing``."""

    _scheme_type = CryptoCONST.TYPE_MIFE_AB_UIPFE
    _pp_domain = _PP_DOMAIN
    _Record = MIABUIPFERecord
    _Parameters = MIABUIPFEParameters
    _ClientKey = MIABUIPFEClientKey
    _FunctionalKey = MCABUIPFEFunctionalKey
    _MARKERS = {"unit_mask": UNIT_MASK}

    def _client_extras(self, position: int, seeds: dict) -> dict:
        """No seeds: there are no labels to mask."""
        return {}

    def _key_masks(self, draw) -> dict:
        """``(r_k, 0)`` for each slot with ``r_1 + ... + r_n = 0``, fresh for the key (App. A.1.1 KeyGen)."""
        values = [value % self.order for value in draw(self.n - 1)]
        values.append(-sum(values) % self.order)
        return {nid: [r, 0] for nid, r in zip(self.lst_nid, values)}


class MIFEABUIPFEPairing(MCFEABUIPFEPairing):
    """Crypto operations of the weak multi-input attribute-based unbounded IPFE (DMPT25 App. A.1; experimental, see the
    module documentation). No labels; no ndarray helpers."""

    _pp_domain = _PP_DOMAIN
    _Parameters = MIABUIPFEParameters
    _ClientKey = MIABUIPFEClientKey
    _FunctionalKey = MCABUIPFEFunctionalKey
    _Ciphertext = MIABUIPFECiphertext
    _MARKERS = {"unit_mask": UNIT_MASK}

    def _read_extras(self, ek, nid):
        return None

    def _mask(self, encoded_label) -> int:
        return 1

    def _ciphertext_fields(self, encoded_label) -> dict:
        return {}

    def encrypt(self, lst_pt: list, attributes=None) -> dict:
        """Encrypt a vector of the slot for a set of attributes.

        Args:
            lst_pt: The vector: 1 to ``max_dim`` ints with ``|x_i| <= bound_x``.
            attributes: The labels the ciphertext is for (a collection of valid labels); listed sorted and each once.

        Raises:
            FEKeyError: Without the encryption key ``sk``.
            FEValidationError: For a vector that is empty, too long or out of bounds, or attributes that are missing
                or not a collection of valid labels within the limits.
        """
        if self._instances is None:
            raise FEKeyError("no encryption key: keys needs the entry sk to encrypt")
        if not isinstance(lst_pt, (list, tuple, np.ndarray)) or not 1 <= len(lst_pt) <= self.max_dim:
            raise FEValidationError("the plaintext must be a list of 1 to max_dim = {} ints".format(self.max_dim))
        x = int_vector(list(lst_pt), "plaintext", bound=self.bound_x)
        if attributes is None:
            raise FEValidationError("need the attributes the ciphertext is for")
        labels = held_attributes(attributes, self.max_attributes)
        return self._encrypt_many([(x, None)], labels)[0]

    def _check_ciphertexts(self, cts: dict, label) -> dict:
        """One ciphertext of every slot and no other, each in its place; their attributes, ``{nid: list}``."""
        if label is not None:
            raise FEValidationError("mife/ab_uipfe_pairing has no labels")
        _check_clients(cts, self.lst_nid, "the ciphertexts")
        sets = {}
        for nid, ct in cts.items():
            named = as_id(ct.nid)
            if not is_id(named):
                raise FEValidationError("the ciphertext given for {} names the slot {}, which is no slot id".format(
                    clip(repr(nid)), clip(repr(ct.nid))))
            if named != nid:
                raise FEValidationError("the ciphertext given for {} is the one of {}".format(
                    clip(repr(nid)), clip(repr(named))))
            sets[nid] = read_attributes(ct.attributes, self.max_attributes)
            if ct.attributes_digest != attribute_set_digest(sets[nid]):
                raise FEValidationError(
                    "the attributes_digest of the ciphertext of {} is not the digest of its attributes".format(nid))
        return sets

    def decrypt(self, dct_ct: dict, dk: dict, fusion_weight: dict | None = None):
        """Decrypt one ciphertext of every slot and recover ``sum_k <x_k, y_k>`` (any combination of ciphertexts: there
        are no labels). Checks and errors as for
        :meth:`~pyfe4ai.schemes.mcfe.ab_uipfe_pairing.MCFEABUIPFEPairing.decrypt`."""
        return super().decrypt(dct_ct, dk, fusion_weight=fusion_weight, label=None)

    def encrypt_lst_ndarray(self, *args, **kwargs):
        raise NotImplementedError(_NOT_FOR_FL)

    def decrypt_lst_ndarray_ct(self, *args, **kwargs):
        raise NotImplementedError(_NOT_FOR_FL)

    def compute_lst_ndarray_ct(self, *args, **kwargs):
        raise NotImplementedError(_NOT_FOR_FL)

    def check_ndarray_ct(self, *args, **kwargs):
        raise NotImplementedError(_NOT_FOR_FL)
