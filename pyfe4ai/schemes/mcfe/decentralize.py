"""
Decentralised key derivation for MCFE schemes with a linear functional key.

| Abdalla, Bourse, Marival, Pointcheval, Soleimanian, Waldner:
| "Multi-Client Inner-Product Functional Encryption in the Random-Oracle Model"
| SCN 2020, https://inria.hal.science/hal-02948657 -- Appendix D.1, Fig. 14
| ("DMCFE from MCFE"), secure against static corruptions (Theorem 38) if
| MCFE1 is and MCFE2 is sel1-sta-pos+-IND secure.
| (Figure, theorem and appendix numbers: the HAL version, hal-02948657; ePrint
| 2020/788 numbers them differently.)

Fig. 14 turns an MCFE (MCFE1) whose functional key is
``sk_y = sum_i y_i sk_{1,i}`` into a decentralised one:

* KeyGen:        each client has ``sk_{1,i}`` (MCFE1) and an MCFE2 key
  ``sk_{2,i}`` with ``sum_i sk_{2,i} = 0``.
* KeyDerShare:   client ``i`` publishes
  ``Enc2(sk_{2,i}, y_i sk_{1,i}, H(y))`` -- an MCFE2 encryption
  of its key contribution under the label ``H(y)``.
* KeyDerComb:    ``Dec2`` with the all-ones function, whose MCFE2 key is
  ``sum_i sk_{2,i} = 0``, returns ``sum_i y_i sk_{1,i} = sk_y``.

This module provides MCFE2: the DCR MCFE of ABMPSW20 Fig. 3 (see
:mod:`pyfe4ai.schemes.mcfe.paillier`), one MCFE2 slot per coordinate of a
key contribution, so the all-ones key of each coordinate is the sum of the
clients' MCFE2 keys for that coordinate. Its modulus ``N2`` is sized for the
contributions (Fig. 3 requires ``2 n2 X2^2 < N2`` for ``n2`` slots of bound
``X2``). Implementation choices: ``H(y)`` is a domain-separated hash of the
canonical fusion weights; the zero-sum MCFE2 keys come from pairwise
Gaussian masks ``r_{i,j}`` (client ``i`` adds ``r_{i,j}`` for ``j > i`` and
subtracts it for ``j < i``) -- the "interactively produce" step of Fig. 14
-- which this prototype samples in-process, as it does all other key
material; a deployment would agree on each ``r_{i,j}`` pairwise.
"""

from __future__ import annotations

import hashlib

import gmpy2 as gp

from pyfe4ai.schemes.mcfe.paillier import _hash_label as _dcr_hash_label
from pyfe4ai.schemes.mcfe.paillier import dcr_sigma
from pyfe4ai.schemes.threshold.binding import fusion_weight_id
from pyfe4ai.primitives.groups.integer_groups import generate_group_primes
from pyfe4ai.core.exceptions import FESchemeError, FEValidationError
from pyfe4ai._validation import int_vector
from pyfe4ai.core.ids import id_list, is_id
from pyfe4ai.policy.attributes import clip
from pyfe4ai.primitives.groups.modular_utils import pow_signed_many
from pyfe4ai.primitives.sampling import discrete_gaussian_bigint

#: Smallest prime size of N2, whatever the contribution bound.
MIN_PRIME_BITS = 128


def key_label(fusion_weight: dict) -> str:
    """Return the MCFE2 label ``H(y)`` binding key shares to the weights ``y``."""
    return "pyfe4ai/dmcfe/H(y)|" + fusion_weight_id(fusion_weight)


def client_weights(fusion_weight, lst_nid) -> dict:
    """The weights *fusion_weight* read once: a plain dict from client ids of *lst_nid* (the objects of
    *lst_nid* themselves) to lists of ints, from which a client reads its weight and computes ``H(y)``.

    ``H(y)`` hashes the weights as JSON, whose keys are strings, while a client reads its weight under its own
    id: for the id ``1``, ``{1: y}`` and ``{"1": y}`` (or ``{True: y}`` and ``{"true": y}``) hash alike, and the
    client reads ``y`` only from the first -- two shares of one client under one label, whose quotient opens the
    client's contribution. So every key must be a client id of its type, and the client and the label read the
    same snapshot (a dict subclass, an id-like key or a weight list that reads differently on a second look
    cannot split them). Clients that are absent contribute zero, as before; the shares of valid weights are
    unchanged.

    Raises:
        FEValidationError: For weights that are not a dict, a key that is not a client id, a client named twice
            or a weight list that is not integers.
    """
    if not isinstance(fusion_weight, dict):
        raise FEValidationError("invalid fusion weights provided, need a dict")
    str_ids = all(isinstance(i, str) for i in lst_nid)
    ids = {i: i for i in lst_nid}
    weights = {}
    for nid, values in dict.items(fusion_weight):
        if not is_id(nid) or isinstance(nid, str) != str_ids or nid not in ids:
            raise FEValidationError(
                "fusion weights name {}, which is not a client id (the keys must be ids of lst_nid, of their "
                "type)".format(clip(repr(nid)))
            )
        nid = ids[nid]
        if nid in weights:
            raise FEValidationError("fusion weights name the client {} twice".format(clip(repr(nid))))
        weights[nid] = int_vector(values, "fusion weight of {}".format(nid))
    return weights


def carry_mask(key_hex: str, label: str, index: int, bits: int, domain: str) -> gp.mpz:
    """``rho < 2^bits`` for coordinate *index* of a key contribution: SHAKE-256 keyed with the client's mask key
    (a PRF of the label ``H(y)``), separated by the scheme's *domain*.

    A contribution reduced mod ``q`` plus ``q rho`` hides the carry of the integer sum that MCFE2 reveals
    (:mod:`~pyfe4ai.schemes.mcfe.ddh_decentralized`, :mod:`~pyfe4ai.schemes.mcfe.lwe_decentralized`); the mask is
    a function of the label, so repeating a derivation repeats the share and masks cannot be averaged out.
    """
    n_bytes = (bits + 7) // 8
    material = "|".join([domain, str(index), label]).encode("utf-8")
    digest = hashlib.shake_256(bytes.fromhex(key_hex) + material).digest(n_bytes)
    return gp.mpz(int.from_bytes(digest, "big") >> (8 * n_bytes - bits))


def mcfe2_prime_bits(n_slots: int, bound: int, min_bits: int = MIN_PRIME_BITS) -> int:
    """Prime size for ``N2 = p q`` such that ``2 n2 X2^2 < N2`` (ABMPSW20 Fig. 3).

        Args:
            n_slots: Number of MCFE2 slots ``n2`` (clients x contribution size).
            bound: Bound ``X2`` on the absolute value of a contribution entry.
            min_bits: Lower limit on the prime size.
    """
    need = (2 * n_slots * gp.mpz(bound) ** 2).bit_length() + 2
    return max(min_bits, (need + 1) // 2 + 1)


def generate_mcfe2_modulus(prime_bits: int) -> gp.mpz:
    """Return ``N2 = p q`` for fresh safe primes; the primes are discarded."""
    p, _ = generate_group_primes(prime_bits)
    while True:
        q, _ = generate_group_primes(prime_bits)
        if q != p:
            break
    return p * q


def zero_sum_keys(lst_nid: list, dim: int, sigma) -> dict:
    """Return MCFE2 keys ``{nid: [s_{i,0..dim-1}]}`` with ``sum_i s_i = 0``.

    Built from pairwise masks ``r_{i,j} <- D_{Z^dim, sigma}``, so each key is a
    sum of ``n - 1`` Gaussians (width at least ``sigma``) and the keys of all
    clients cancel coordinate-wise.
    """
    if len(lst_nid) < 2:
        raise FEValidationError("decentralised key derivation needs at least two clients")
    keys = {nid: [gp.mpz(0)] * dim for nid in lst_nid}
    for a in range(len(lst_nid)):
        for b in range(a + 1, len(lst_nid)):
            mask = discrete_gaussian_bigint(sigma, dim)
            keys[lst_nid[a]] = [k + r for k, r in zip(keys[lst_nid[a]], mask)]
            keys[lst_nid[b]] = [k - r for k, r in zip(keys[lst_nid[b]], mask)]
    return keys


def mcfe2_key_sigma(n2_mod, n_slots: int, bound: int, stat_param: int):
    """Width of the pairwise masks: the ABMPSW20 Fig. 3 bound for MCFE2."""
    return dcr_sigma(n2_mod, n_slots, bound, stat_param)


def encrypt_contribution(n2_mod, mcfe2_key: list, contribution: list, label: str, bound) -> list:
    """MCFE2 encryption of a key contribution, one Fig. 3 slot per coordinate.

    Returns ``[(1 + N2)^{m_j} H(label)^{s_j} mod N2^2]_j`` as digit strings.
    """
    n2_mod = gp.mpz(n2_mod)
    n2_square = n2_mod * n2_mod
    if len(mcfe2_key) != len(contribution):
        raise FEValidationError("key contribution and MCFE2 key differ in length")
    if any(abs(gp.mpz(m)) > bound for m in contribution):
        raise FEValidationError("key contribution exceeds the MCFE2 bound")
    h = _dcr_hash_label(label, n2_mod)
    masks = pow_signed_many(h, mcfe2_key, n2_square)  # one base: fixed-base method
    return [
        gp.digits((1 + gp.mpz(m) * n2_mod) % n2_square * mask % n2_square)
        for m, mask in zip(contribution, masks)
    ]


def combine_contributions(n2_mod, shares: dict, lst_nid: list) -> list:
    """MCFE2 decryption with the all-ones function (key 0) of every coordinate.

    Args:
        n2_mod: MCFE2 modulus ``N2``.
        shares: Mapping of every client ID to its encrypted contribution.
        lst_nid: All clients; the zero-sum keys only cancel if every client
            contributed.

    Returns:
        ``[sum_i m_{i,j}]_j`` as signed integers (centred mod ``N2``).

    Raises:
        FESchemeError: If a client is missing or a coordinate fails to decode.
    """
    if set(shares) != set(lst_nid):
        raise FESchemeError(
            "key shares of all clients are required, got {}".format(id_list(shares))
        )
    n2_mod = gp.mpz(n2_mod)
    n2_square = n2_mod * n2_mod
    dims = {len(c) for c in shares.values()}
    if len(dims) != 1:
        raise FESchemeError("key shares of different sizes")
    sums = []
    for j in range(dims.pop()):
        acc = gp.mpz(1)
        for nid in lst_nid:
            acc = acc * gp.mpz(shares[nid][j]) % n2_square
        if (acc - 1) % n2_mod != 0:
            raise FESchemeError("key shares were not derived for the same weights")
        value = ((acc - 1) % n2_square) // n2_mod
        if value > n2_mod // 2:
            value -= n2_mod
        sums.append(value)
    return sums
