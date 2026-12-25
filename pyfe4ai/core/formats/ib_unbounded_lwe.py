"""
The serialized objects of the lattice identity-based unbounded IPFE
``sife/ib_unbounded_lwe`` (:mod:`pyfe4ai.schemes.sife.ib_unbounded_lwe`, CT26
Sec. 5). An experimental scheme: these records may change in any release
(:mod:`pyfe4ai.core.stability`).

Values are decimal strings unless a field says otherwise; widths are exact
rationals written ``"num/den"``.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field
from pyfe4ai.core.formats.record import Record


class IBULWERecord(Record):
    """Parameter record of SIFE IB-unbounded-LWE: the configuration, the
    derived parameters and the public seed."""

    construction = Field("record id (:data:`~pyfe4ai.core.versions.SIFE_IB_UNBOUNDED_LWE_RECORD`)")
    sec_param = Field("int")
    stat_param = Field("int")
    lwe_n = Field("int")
    max_length = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    lwe_sigma = Field("int")
    q = Field("decimal string, a prime")
    m = Field("int")
    tau1 = Field("``num/den``")
    tau2 = Field("``num/den``")
    chi1 = Field("decimal string")
    chi2 = Field("decimal string")
    pub_seed = Field("32-byte hex seed of every uniform public matrix")


class IBULWEParameters(Record):
    """Public parameters of SIFE IB-unbounded-LWE: everything an encryptor needs."""

    scheme = Field("``sife/ib_unbounded_lwe``")
    construction = Field("record id")
    security_profile = Field("``toy``")
    sec_param = Field("int")
    stat_param = Field("int (the flooding and leftover-hash slack ``kappa``)")
    lwe_n = Field("int")
    max_length = Field("int, the longest vector")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    lwe_sigma = Field("int, the LWE width ``chi``")
    q = Field("decimal string")
    m = Field("int")
    tau1 = Field("``num/den``, the width of ``k_{j,l}``")
    tau2 = Field("``num/den``, the width of ``T_{l,id}``")
    chi1 = Field("decimal string, ``chi'``")
    chi2 = Field("decimal string, ``chi''``")
    pub_seed = Field("hex seed of ``Ahat_A``, ``Ahat_B``, the padding columns, ``W``, ``Y``, ``v`` and ``A_i``")
    A_block = Field("hex: ``G - Abar R_A`` (``lwe_n x lwe_n k``), row-major, ``ceil(k / 8)`` big-endian bytes "
                    "per entry")
    B_block = Field("hex: ``G - Bbar R_B``, the same layout")
    pp_digest = Field("hex SHA-256 of every other field (:func:`~pyfe4ai.schemes.sife.ib_unbounded_lwe.pp_digest`)")


class IBULWEEncryptionKey(Record):
    """Encryption key of SIFE IB-unbounded-LWE: nothing secret, the digest of
    the public parameters."""

    pp_digest = Field("hex digest of the public parameters")


class IBULWEFunctionalKey(Record):
    """Functional key of SIFE IB-unbounded-LWE for an identity and weights ``y``
    of any length ``l <= max_length``."""

    identity = Field("str")
    y = Field("the weights (ints)")
    k = Field("``l`` lists of ``3 m`` decimal strings: ``k_{j,l} = (z, r, p)``, the same in every key of length ``l``")
    t_y = Field("``T_{l,id} y``: ``2 m`` decimal strings")
    pp_digest = Field("hex digest of the public parameters")


class IBULWECiphertext(Record):
    """Ciphertext of SIFE IB-unbounded-LWE for an identity and ``x`` of length ``l``."""

    identity = Field("str")
    c0 = Field("``s [A | A_id] + e_0``: ``2 m`` values")
    c1 = Field("``l`` values ``s_j v + floor(q / K) x_j + e_{1,j}``")
    c2 = Field("``l`` lists of ``m`` values ``s_j B + e_{2,j}``")
    c3 = Field("``l`` lists of ``m`` values ``s_j (W + j G) - s G + e_{3,j}``")
    c4 = Field("``l`` lists of ``m`` values ``s_j (Y + l G) + e_{4,j}``")
    pp_digest = Field("hex digest of the public parameters")
