"""
Decentralised multi-client inner-product FE over DDH.

| Abdalla, Bourse, Marival, Pointcheval, Soleimanian, Waldner:
| "Multi-Client Inner-Product Functional Encryption in the Random-Oracle Model"
| SCN 2020, https://inria.hal.science/hal-02948657 -- Appendix D.1, Fig. 14
| (DMCFE from MCFE), instantiated with
| MCFE1 = CDGPP18 (ASIACRYPT 2018, :mod:`pyfe4ai.schemes.mcfe.ddh`) and
| MCFE2 = the DCR MCFE of ABMPSW20 Fig. 3 (:mod:`pyfe4ai.schemes.mcfe.decentralize`).
| (Figure, theorem and appendix numbers: the HAL version, hal-02948657; ePrint
| 2020/788 numbers them differently.)

* type:     decentralised multi-client encryption (DMCFE, DDH + DCR, random oracle)
* setting:  Integer based (order-q subgroup of Z_p^*; Z_{N2^2}^* for key shares)

Encryption and decryption are those of CDGPP18 (``c = g^x [H(l)]^s``,
``g^{<x,y>} = prod c^y / [H(l)]^d``). There is no authority for functional
keys: for weights ``y`` every client ``i`` publishes an MCFE2 encryption of
its contribution ``c_i = (sum_j y_{i,j} s_{i,j} mod q) + q rho_i`` (a pair)
under the label ``H(y)``; the zero-sum MCFE2 keys make the product of all
clients' shares decrypt to ``sum_i c_i``, whose residue mod ``q`` is the
CDGPP18 functional key ``d``. Every client must publish a share (with zero
weights if absent from ``y``).

The carry mask ``rho_i`` is our own adaptation. ABMPSW20 states Fig. 14 for
MCFEs that need no discrete logarithm when decrypting (DCR, LWE): with
CDGPP18 the secrets are uniform mod ``q``, so ``sum_i y_i s_i`` is not small.
Reducing each contribution mod ``q`` (as versions before this one did) makes
the integer sum ``d + q carry`` with ``carry`` in ``0..n-1``, which anyone
holding the published shares reads off: a comparison oracle on the clients'
reduced contributions, from which a series of keys reveals their secrets.
Here ``rho_i`` is uniform below ``2^(stat_param + bits(n))`` and derived
from a per-client key and ``H(y)`` (repeating a derivation repeats the share,
so masks cannot be averaged out), and ``carry + sum_i rho_i`` is within
statistical distance ``2^-stat_param`` of a carry-independent distribution.
The argument is ours, hence the scheme's *experimental* status. Theorem 38
is a statement about the whole compiler, but its step from G0 to G1 (new
``sk_{1,i}`` with the same ``sum_i y_i sk_{1,i}``) takes that sum over the
integers, while CDGPP18 keys are reduced mod ``q``: the carry mask covers
that step. Static corruption only, as in Theorem 38.
"""

from __future__ import annotations

import logging
import secrets

import gmpy2 as gp

from pyfe4ai.schemes.mcfe.ddh import MCFEDDH
from pyfe4ai.schemes.mcfe.ddh import MCFEDDHKeyGenerator
from pyfe4ai.schemes.mcfe.decentralize import carry_mask
from pyfe4ai.schemes.mcfe.decentralize import client_weights
from pyfe4ai.schemes.mcfe.decentralize import combine_contributions
from pyfe4ai.schemes.mcfe.decentralize import encrypt_contribution
from pyfe4ai.schemes.mcfe.decentralize import generate_mcfe2_modulus
from pyfe4ai.schemes.mcfe.decentralize import key_label
from pyfe4ai.schemes.mcfe.decentralize import mcfe2_key_sigma
from pyfe4ai.schemes.mcfe.decentralize import mcfe2_prime_bits
from pyfe4ai.schemes.mcfe.decentralize import zero_sum_keys
from pyfe4ai.schemes.threshold.binding import fusion_weight_id
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.formats.dl import DDHRecord
from pyfe4ai.core.formats.dl import MCFE2KeyShare
from pyfe4ai.core.formats.dl import MCFEDDHEncryptionKey
from pyfe4ai.core.formats.dl import MCFEDDHFunctionalKey
from pyfe4ai.core.formats.dl import MCFEDDHParameters
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.versions import DMCFE_DDH_RECORD
from pyfe4ai.primitives.groups.integer_groups import is_dcr_modulus

logger = logging.getLogger(__name__)

_KEY_DIM = 2  # a CDGPP18 functional key is a pair in Z_q^2


#: Domain of the carry masks (:func:`~pyfe4ai.schemes.mcfe.decentralize.carry_mask`).
CARRY_MASK_DOMAIN = "pyfe4ai/dmcfe-ddh/carry-mask"


class DecentralizedMCFEDDHKeyGenerator(MCFEDDHKeyGenerator):
    """Sets up CDGPP18 client keys and zero-sum MCFE2 keys (ABMPSW20 Fig. 14)."""

    _holds_dcr_modulus = True  # never cached under standard (see ParameterCacheMixin)

    _scheme_type = CryptoCONST.TYPE_DMCFE
    _verify_keys = ("sec_param", "eta", "n", "construction", "n2_prime_bits")

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: As for :class:`~pyfe4ai.schemes.mcfe.ddh.MCFEDDHKeyGenerator`
                (``sec_param``, ``eta``, ``n``, ``lst_nid``), plus ``stat_param``
                for MCFE2.
        """
        self.construction = DMCFE_DDH_RECORD
        self.stat_param = int(config.get("stat_param", 64))
        sec_param = config.get("sec_param", CryptoCONST.SEC_PARAM)
        n = config.get("n") or len(config.get("lst_nid", []))
        # contributions (s . y mod q) + q rho with q < 2^sec_param, rho < 2^mask_bits
        self.mask_bits = self.stat_param + max(1, int(n).bit_length())
        self.contribution_bound = gp.mpz(1) << (sec_param + self.mask_bits + 1)
        self.n2_prime_bits = mcfe2_prime_bits(n * _KEY_DIM, self.contribution_bound)
        super().__init__(config, **kwargs)
        if isinstance(self.eta, dict):
            raise FEValidationError("decentralised MCFE needs an integer eta")

    def _extra_param_fields(self) -> dict:
        return dict(
            super()._extra_param_fields(),
            construction=self.construction,
            n2_prime_bits=self.n2_prime_bits,
            n2_mod=gp.digits(self.n2_mod),
        )

    def _apply_parameters(self, param: dict) -> None:
        super()._apply_parameters(param)
        self.n2_mod = gp.mpz(DDHRecord(param).n2_mod)

    def _loaded_parameters_valid(self) -> bool:
        return super()._loaded_parameters_valid() and is_dcr_modulus(self.n2_mod, self.n2_prime_bits)

    def _generate_and_save(self, param_file: str) -> None:
        self.n2_mod = generate_mcfe2_modulus(self.n2_prime_bits)
        super()._generate_and_save(param_file)

    def setup(self) -> None:
        """Sample the CDGPP18 client secrets and the zero-sum MCFE2 keys."""
        super().setup()
        sigma2 = mcfe2_key_sigma(
            self.n2_mod, len(self.lst_nid) * _KEY_DIM, self.contribution_bound, self.stat_param
        )
        self.msk["s2"] = zero_sum_keys(self.lst_nid, _KEY_DIM, sigma2)
        self.msk["mask_key"] = {nid: secrets.token_hex(32) for nid in self.lst_nid}

    def get_public_parameters(self) -> dict:
        """CDGPP18 public parameters plus ``n2_mod``, ``lst_nid`` and the contribution bound."""
        pp = MCFEDDHParameters(super().get_public_parameters())
        pp.update(
            n2_mod=gp.digits(self.n2_mod),
            lst_nid=list(self.lst_nid),
            contribution_bound=gp.digits(self.contribution_bound),
            mask_bits=self.mask_bits,
        )
        return pp.to_dict()

    def get_private_keys(self, nid: str) -> dict | None:
        """Return client *nid*'s keys: CDGPP18 ``s``, MCFE2 ``s2`` and the carry-mask key."""
        sk = super().get_private_keys(nid)
        if sk is None:
            return None
        MCFEDDHEncryptionKey(sk).update(
            s2=[gp.digits(v) for v in self.msk["s2"][nid]], mask_key=self.msk["mask_key"][nid]
        )
        return sk

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Not available: functional keys are derived by the clients."""
        raise NotImplementedError(
            "decentralised MCFE has no central functional key; combine the "
            "clients' derive_function_decryption_key_share() outputs instead"
        )


class DecentralizedMCFEDDH(MCFEDDH):
    """CDGPP18 encryption / decryption with decentralised key derivation."""

    def derive_function_decryption_key_share(self, fusion_weight: dict) -> dict:
        """Publish this client's encrypted key contribution for weights ``y``.

        Args:
            fusion_weight: Mapping of client IDs to integer weight lists (the
                whole ``y``; clients that are absent contribute zero);
                its keys must be ids of ``lst_nid``, of their type
                (``FEValidationError`` otherwise: ``H(y)`` hashes the keys
                as JSON strings).

        Returns:
            Dict with ``c`` (MCFE2 ciphertexts), ``nid`` and ``weights_id``.
        """
        if not self._has_private_keys() or "s2" not in MCFEDDHEncryptionKey(self.sk):
            raise FEKeyError("need the client's keys to derive a key share")
        if self.id not in self.pp["lst_nid"]:
            raise FESchemeError("unknown client id {}".format(self.id))
        fusion_weight = client_weights(fusion_weight, self.pp["lst_nid"])  # read once, keyed by the ids
        weights = fusion_weight.get(self.id, [])
        sk = MCFEDDHEncryptionKey(self.sk)
        if len(weights) > len(sk.s):
            raise FEValidationError("fusion weight of {} is longer than eta".format(self.id))
        q = (gp.mpz(self.pp["p"]) - 1) // 2
        contribution = [gp.mpz(0)] * _KEY_DIM
        for y_j, s_j in zip(weights, sk.s):
            contribution = [acc + gp.mpz(int(y_j)) * gp.mpz(s) for acc, s in zip(contribution, s_j)]
        label = key_label(fusion_weight)
        contribution = [
            v % q + q * carry_mask(sk.mask_key, label, j, int(self.pp["mask_bits"]), CARRY_MASK_DOMAIN)
            for j, v in enumerate(contribution)
        ]
        return MCFE2KeyShare.new(
            c=encrypt_contribution(
                self.pp["n2_mod"], sk.s2, contribution,
                label, gp.mpz(self.pp["contribution_bound"]),
            ),
            nid=self.id,
            weights_id=fusion_weight_id(fusion_weight),
        ).to_dict()

    def combine_function_decryption_key_share(self, dct_dk_shares: dict) -> dict:
        """Combine every client's share into the CDGPP18 key ``{d}``.

        Raises:
            FESchemeError: If a client's share is missing or the shares were
                derived for different weights.
        """
        if len({MCFE2KeyShare(share).weights_id for share in dct_dk_shares.values()}) != 1:
            raise FESchemeError("key shares were derived for different weights")
        sums = combine_contributions(
            self.pp["n2_mod"],
            {nid: MCFE2KeyShare(share).c for nid, share in dct_dk_shares.items()},
            self.pp["lst_nid"],
        )
        q = (gp.mpz(self.pp["p"]) - 1) // 2
        return MCFEDDHFunctionalKey.new(d=[gp.digits(v % q) for v in sums]).to_dict()
