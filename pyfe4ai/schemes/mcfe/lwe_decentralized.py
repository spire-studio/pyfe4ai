"""
Decentralised multi-client inner-product FE over LWE.

| Abdalla, Bourse, Marival, Pointcheval, Soleimanian, Waldner:
| "Multi-Client Inner-Product Functional Encryption in the Random-Oracle Model"
| SCN 2020, https://inria.hal.science/hal-02948657 -- Appendix D.1, Fig. 14
| (DMCFE from MCFE), instantiated with MCFE1 = their LWE MCFE (Fig. 4,
| :mod:`pyfe4ai.schemes.mcfe.lwe`) and MCFE2 = their DCR MCFE (Fig. 3,
| :mod:`pyfe4ai.schemes.mcfe.decentralize`).
| (Figure, theorem and appendix numbers: the HAL version, hal-02948657; ePrint
| 2020/788 numbers them differently.)

* type:     decentralised multi-client encryption (DMCFE, LWE + DCR, random oracle)
* setting:  Integer based (Z_q with a rounding map to Z_q0; Z_{N2^2}^* for key shares)

Encryption and decryption are those of the LWE MCFE. For weights ``y`` every
client ``i`` publishes an MCFE2 encryption of its contribution (a vector of
length ``n0 + m0``) under the label ``H(y)``: on the ``n0`` coordinates of
the uniform part ``s``, ``(sum_j y_{i,j} s_{i,j} mod q) + q rho_i``; on the
``m0`` coordinates of the short part ``t``, ``sum_j y_{i,j} t_{i,j}`` over
the integers. The zero-sum MCFE2 keys make the product of all clients'
shares decrypt to the integer sum of the contributions, which is
``sk_y = sum_{i,j} y_{i,j} Z_{i,j}`` mod ``q``, the functional key of
Fig. 4. Every client must publish a share.

The carry mask ``rho_i`` is our own adaptation, as in
:mod:`pyfe4ai.schemes.mcfe.ddh_decentralized`. The functional key that
:mod:`pyfe4ai.schemes.mcfe.lwe` issues is ``sk_y`` mod ``q``, and our
argument simulates the shares from that key; an integer sum of the
contributions tells more. Sent over the integers (versions 0.3.0 to 0.5.0),
the contributions made the decrypted sum reveal ``floor(sum y s / q)`` in
every ``s`` coordinate; reduced mod ``q`` without a mask (a development
version of 0.3.0), they revealed a carry in ``0..n-1`` there, and in every
``t`` coordinate how many ``y_i t_i`` were negative. Here ``rho_i`` is uniform below ``2^(stat_param + bits(n))`` and
derived from a per-client key and ``H(y)`` (SHAKE-256 as a PRF; repeating a
derivation repeats the share, so masks cannot be averaged out), so that
``carry + sum_i rho_i`` is within statistical distance ``2^-stat_param`` per
coordinate and key of a carry-independent distribution; the ``t`` part stays
over the integers, where its sum tells no more than the key mod ``q``
(``|sum y t|`` is far below ``q / 2``). The argument -- the honest mask
keys as a PRF, then the statistical step, then the simulation of the shares
from ``sk_y`` mod ``q`` -- is ours, hence the scheme's *experimental* status. Static corruption only, as in Theorem 38,
with the selective parameters of :mod:`pyfe4ai.schemes.mcfe.lwe` for MCFE1.
Keys and public parameters without the mask (versions before 1.0) are
refused when deriving a share. Versions <= 0.2.0 used an ad-hoc label scalar
with per-client key components instead. A key share costs ``n0 + m0`` DCR
encryptions of one label hash (computed with a fixed-base method).

``N2`` only has to hold the shares (``2 n2 X2^2 < N2``, a few hundred bits
for ``X2 = q 2^mask_bits``); under the ``standard`` security profile each of its primes
has at least ``STANDARD_DCR_PRIME_BITS`` = 1536 bits. Key derivation thus
also rests on DCR, which is not post-quantum, whatever the LWE parameters.
"""

from __future__ import annotations

import json
import logging
import secrets

import gmpy2 as gp

from pyfe4ai.core.base import ParameterCacheMixin
from pyfe4ai.schemes.mcfe.decentralize import carry_mask
from pyfe4ai.schemes.mcfe.decentralize import client_weights
from pyfe4ai.schemes.mcfe.decentralize import combine_contributions
from pyfe4ai.schemes.mcfe.decentralize import encrypt_contribution
from pyfe4ai.schemes.mcfe.decentralize import generate_mcfe2_modulus
from pyfe4ai.schemes.mcfe.decentralize import key_label
from pyfe4ai.schemes.mcfe.decentralize import mcfe2_key_sigma
from pyfe4ai.schemes.mcfe.decentralize import MIN_PRIME_BITS
from pyfe4ai.schemes.mcfe.decentralize import mcfe2_prime_bits
from pyfe4ai.schemes.mcfe.decentralize import zero_sum_keys
from pyfe4ai.schemes.mcfe.lwe import MCFELWE
from pyfe4ai.schemes.mcfe.lwe import MCFELWEKeyGenerator
from pyfe4ai.core.profiles import STANDARD
from pyfe4ai.core.profiles import STANDARD_DCR_PRIME_BITS
from pyfe4ai.schemes.threshold.binding import fusion_weight_id
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.dl import MCFE2KeyShare
from pyfe4ai.core.formats.lwe import DecentralizedLWEParameters
from pyfe4ai.core.formats.lwe import DecentralizedLWERecord
from pyfe4ai.core.formats.lwe import MCFELWEEncryptionKey
from pyfe4ai.core.formats.lwe import MCFELWEFunctionalKey
from pyfe4ai.core.versions import record_matches
from pyfe4ai.core.versions import DMCFE_LWE_RECORD
from pyfe4ai.primitives.groups.integer_groups import is_dcr_modulus
from pyfe4ai._validation import strict_int

logger = logging.getLogger(__name__)

#: Domain of the carry masks (:func:`~pyfe4ai.schemes.mcfe.decentralize.carry_mask`).
CARRY_MASK_DOMAIN = "pyfe4ai/dmcfe-lwe/carry-mask"


def _mask_bits(stat_param, n_clients: int) -> int:
    """Size of the carry masks: ``stat_param + bits(n)``, so that the carry (``0..n-1``) is hidden within
    ``2^-stat_param``."""
    return int(stat_param) + max(1, int(n_clients).bit_length())


def _is_mask_key(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class DecentralizedMCFELWEKeyGenerator(MCFELWEKeyGenerator, ParameterCacheMixin):
    """Sets up LWE MCFE client keys and zero-sum MCFE2 keys (ABMPSW20 Fig. 14)."""

    _holds_dcr_modulus = True  # never cached under standard (see ParameterCacheMixin)

    _scheme_type = CryptoCONST.TYPE_DMCFE_LWE

    def __init__(self, config: dict, **kwargs) -> None:
        """Initialise the key generator.

        Args:
            config: As for :class:`~pyfe4ai.schemes.mcfe.lwe.MCFELWEKeyGenerator`
                (``n``, ``lst_nid``, ``eta``, ``lwe_n``, ``bound_x``, ``bound_y``,
                ``stat_param``).
        """
        super().__init__(config, **kwargs)
        # s part: (sum_j y_j s_{i,j} mod q) + q rho with rho < 2^mask_bits; t part: |sum_j y_j t_{i,j}| <= eta Y q
        self.mask_bits = _mask_bits(self.stat_param, len(self.lst_nid))
        self.contribution_bound = self.q * max(gp.mpz(1) << self.mask_bits, gp.mpz(self.eta) * self.bound_y)
        # N2 only has to hold the key shares (a few hundred bits); the profile
        # sets the factoring-hardness floor
        floor = STANDARD_DCR_PRIME_BITS if self.security_profile == STANDARD else MIN_PRIME_BITS
        self.n2_prime_bits = mcfe2_prime_bits(
            len(self.lst_nid) * self.dim, self.contribution_bound, min_bits=floor
        )
        self._load_parameters()  # caches only N2; the LWE parameters are derived

    def _param_verification(self, param: dict) -> bool:
        return record_matches(param, {"construction": DMCFE_LWE_RECORD, "n2_prime_bits": self.n2_prime_bits})

    def _apply_parameters(self, param: dict) -> None:
        self.n2_mod = gp.mpz(DecentralizedLWERecord(param).n2_mod)

    def _loaded_parameters_valid(self) -> bool:
        return is_dcr_modulus(self.n2_mod, self.n2_prime_bits)

    def _generate_and_save(self, param_file: str) -> None:
        self.n2_mod = generate_mcfe2_modulus(self.n2_prime_bits)
        with open(param_file, "w", encoding="utf-8") as f:
            json.dump(
                DecentralizedLWERecord.new(
                    construction=DMCFE_LWE_RECORD,
                    n2_prime_bits=self.n2_prime_bits,
                    n2_mod=gp.digits(self.n2_mod),
                ).to_dict(),
                f,
            )

    def setup(self) -> None:
        """Sample the LWE MCFE client keys, the zero-sum MCFE2 keys and the carry-mask keys."""
        super().setup()
        sigma2 = mcfe2_key_sigma(
            self.n2_mod, len(self.lst_nid) * self.dim, self.contribution_bound, self.stat_param
        )
        self.msk["s2"] = zero_sum_keys(self.lst_nid, self.dim, sigma2)
        self.msk["mask_key"] = {nid: secrets.token_hex(32) for nid in self.lst_nid}

    def get_public_parameters(self) -> dict:
        """LWE MCFE public parameters plus ``n2_mod``, ``lst_nid``, the contribution bound and ``mask_bits``."""
        pp = DecentralizedLWEParameters(super().get_public_parameters())
        pp.update(
            n2_mod=gp.digits(self.n2_mod),
            lst_nid=list(self.lst_nid),
            contribution_bound=gp.digits(self.contribution_bound),
            mask_bits=self.mask_bits,
        )
        return pp.to_dict()

    def get_private_keys(self, nid: str, **kwargs) -> dict | None:
        """Return client *nid*'s keys: LWE MCFE ``z``, MCFE2 ``s2`` and the carry-mask key."""
        sk = super().get_private_keys(nid)
        if sk is None:
            return None
        MCFELWEEncryptionKey(sk).update(
            s2=[gp.digits(v) for v in self.msk["s2"][nid]], mask_key=self.msk["mask_key"][nid]
        )
        return sk

    def get_decryption_keys(self, sid: str, **kwargs) -> dict | None:
        """Not available: functional keys are derived by the clients."""
        raise NotImplementedError(
            "decentralised MCFE has no central functional key; combine the "
            "clients' derive_function_decryption_key_share() outputs instead"
        )


class DecentralizedMCFELWE(MCFELWE):
    """LWE MCFE encryption / decryption with decentralised key derivation."""

    def derive_function_decryption_key_share(self, fusion_weight: dict) -> dict:
        """Publish this client's encrypted contribution: ``sum_j y_{i,j} s_{i,j}`` reduced mod ``q`` and masked
        by ``q rho_i``, and ``sum_j y_{i,j} t_{i,j}`` over Z.

        Args:
            fusion_weight: The whole weight mapping ``y`` (absent clients
                contribute zero);
                its keys must be ids of ``lst_nid``, of their type
                (``FEValidationError`` otherwise: ``H(y)`` hashes the keys
                as JSON strings).

        Returns:
            Dict with ``c`` (MCFE2 ciphertexts), ``nid`` and ``weights_id``.

        Raises:
            FEKeyError: Without the client's keys, or with keys that have no carry-mask key (versions before 1.0).
            FESchemeError: For an unknown client, or public parameters without ``mask_bits`` (versions before 1.0).
        """
        if not self._has_private_keys() or "s2" not in MCFELWEEncryptionKey(self.sk):
            raise FEKeyError("need the client's keys to derive a key share")
        if "mask_key" not in MCFELWEEncryptionKey(self.sk):
            raise FEKeyError("this key predates the carry mask of the key shares (1.0); run the setup again")
        if not _is_mask_key(MCFELWEEncryptionKey(self.sk).mask_key):
            raise FEKeyError("the carry-mask key must be 64 hex digits")
        if "mask_bits" not in DecentralizedLWEParameters(self.pp):
            raise FESchemeError(
                "these public parameters predate the carry mask of the key shares (1.0); run the setup again"
            )
        mask_bits = DecentralizedLWEParameters(self.pp).mask_bits
        if type(mask_bits) is not int or mask_bits != _mask_bits(self.pp["stat_param"], len(self.pp["lst_nid"])):
            raise FESchemeError("mask_bits of the public parameters is not stat_param + bits(n)")
        if self.id not in self.pp["lst_nid"]:
            raise FESchemeError("unknown client id {}".format(self.id))
        fusion_weight = client_weights(fusion_weight, self.pp["lst_nid"])  # read once, keyed by the ids
        weights = fusion_weight.get(self.id, [])
        sk = MCFELWEEncryptionKey(self.sk)
        if len(weights) > len(sk.z):
            raise FEValidationError("fusion weight of {} is longer than eta".format(self.id))
        if any(abs(strict_int(v, "fusion weight")) > self.pp["bound_y"] for v in weights):
            raise FEValidationError("fusion weight exceeds configured bound_y")
        contribution = [gp.mpz(0)] * self.dim
        for y_j, z_j in zip(weights, sk.z):
            y_j = gp.mpz(int(y_j))
            contribution = [acc + y_j * gp.mpz(z) for acc, z in zip(contribution, z_j)]
        # the uniform s part reduced mod q and masked by q rho (over Z it would reveal floor(sum y s / q)); the
        # short t part over Z (reduced mod q it would reveal how many y_i t_i are negative)
        label = key_label(fusion_weight)
        n0 = int(self.pp["n0"])
        contribution = [
            v % self.q + self.q * carry_mask(sk.mask_key, label, k, mask_bits, CARRY_MASK_DOMAIN) if k < n0 else v
            for k, v in enumerate(contribution)
        ]
        return MCFE2KeyShare.new(
            c=encrypt_contribution(
                self.pp["n2_mod"], sk.s2, contribution, label,
                gp.mpz(self.pp["contribution_bound"]),
            ),
            nid=self.id,
            weights_id=fusion_weight_id(fusion_weight),
        ).to_dict()

    def combine_function_decryption_key_share(self, dct_dk_shares: dict) -> dict:
        """Combine every client's share into the LWE MCFE key ``{sk_y}`` (the integer sum of the contributions
        mod ``q``: the masks ``q rho_i`` vanish there).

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
        return MCFELWEFunctionalKey.new(sk_y=[gp.digits(v % self.q) for v in sums]).to_dict()
