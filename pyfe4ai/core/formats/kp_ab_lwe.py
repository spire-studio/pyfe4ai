"""
The serialized objects of the lattice key-policy attribute-based IPFE
``sife/kp_ab_lwe`` (:mod:`pyfe4ai.schemes.sife.kp_ab_lwe`, PD21 Sec. 4). An
experimental scheme: these records may change in any release
(:mod:`pyfe4ai.core.stability`).

Values are decimal strings unless a field says otherwise; widths are exact
rationals written ``"num/den"``.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field
from pyfe4ai.core.formats.record import Record


class KPABLWERecord(Record):
    """Parameter record of SIFE KP-AB-LWE: the configuration, the derived
    parameters and the public seed."""

    construction = Field("record id (:data:`~pyfe4ai.core.versions.SIFE_KP_AB_LWE_RECORD`)")
    sec_param = Field("int")
    stat_param = Field("int")
    lwe_n = Field("int")
    universe = Field("the attribute labels, sorted (list of str); label ``i`` is attribute bit ``i``")
    max_depth = Field("int, the largest multiplicative depth of a policy's circuit")
    eta = Field("int, the vector length")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    lwe_sigma = Field("int")
    q = Field("decimal string, a prime")
    m = Field("int")
    rho = Field("``num/den``")
    tau = Field("decimal string")
    pub_seed = Field("32-byte hex seed of every uniform public matrix")


class KPABLWEParameters(Record):
    """Public parameters of SIFE KP-AB-LWE: everything an encryptor needs."""

    scheme = Field("``sife/kp_ab_lwe``")
    construction = Field("record id")
    security_profile = Field("``toy``")
    sec_param = Field("int")
    stat_param = Field("int (the flooding and leftover-hash slack ``kappa``)")
    lwe_n = Field("int")
    universe = Field("the attribute labels, sorted (list of str)")
    max_depth = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    lwe_sigma = Field("int, the width ``chi`` of ``e1`` and ``e2``")
    q = Field("decimal string")
    m = Field("int")
    rho = Field("``num/den``, the width of ``R_f``")
    tau = Field("decimal string, the width of ``e3``")
    pub_seed = Field("hex seed of ``Ahat``, the padding columns of ``A``, the ``B_i`` and ``D``")
    A_block = Field("hex: ``G - Abar R`` (``lwe_n x lwe_n k``), row-major, ``ceil(k / 8)`` big-endian bytes "
                    "per entry")
    pp_digest = Field("hex SHA-256 of every other field (:func:`~pyfe4ai.schemes.sife.kp_ab_lwe.pp_digest`)")


class KPABLWEEncryptionKey(Record):
    """Encryption key of SIFE KP-AB-LWE: nothing secret, the digest of the
    public parameters."""

    pp_digest = Field("hex digest of the public parameters")


class KPABLWEFunctionalKey(Record):
    """Functional key of SIFE KP-AB-LWE for a policy and weights ``y``."""

    policy = Field("the policy's canonical encoding (:func:`~pyfe4ai.policy.encoding.canonical_encoding`)")
    y = Field("the weights (ints)")
    sk = Field("``R_f y``: ``2 m`` decimal strings")
    pp_digest = Field("hex digest of the public parameters")


class KPABLWECiphertext(Record):
    """Ciphertext of SIFE KP-AB-LWE for a set of attributes and ``x``."""

    attributes = Field("the labels of the ciphertext, sorted (list of str)")
    c0 = Field("``A^T s + e1``: ``m`` values")
    c = Field("one list of ``m`` values per label of the universe: ``(a_i G + B_i)^T s + S_i^T e1``")
    ct2 = Field("``D^T s + e2 + e3 + floor(q / K) x``: ``eta`` values")
    pp_digest = Field("hex digest of the public parameters")
