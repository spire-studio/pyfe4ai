"""
The serialized objects of the lattice identity-based IPFE ``sife/ib_lwe``
(:mod:`pyfe4ai.schemes.sife.ib_lwe`, ACGU20 Sec. 4). An experimental scheme:
these records may change in any release (:mod:`pyfe4ai.core.stability`).

Values are decimal strings unless a field says otherwise.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field
from pyfe4ai.core.formats.record import Record


class IBLWERecord(Record):
    """Parameter record of SIFE IB-LWE: the configuration, the derived
    parameters and the seed of ``Ahat``."""

    construction = Field("record id (:data:`~pyfe4ai.core.versions.SIFE_IB_LWE_RECORD`)")
    sec_param = Field("int")
    eta = Field("int")
    lwe_n = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    lwe_sigma = Field("int")
    q = Field("decimal string, a prime")
    m = Field("int")
    sigma_p = Field("int, the width of the perturbation's ``p2``")
    sigma_ct = Field("int, the ciphertext noise width")
    A_seed = Field("32-byte hex seed of ``Ahat``")


class IBLWEParameters(Record):
    """Public parameters of SIFE IB-LWE: everything an encryptor needs."""

    scheme = Field("``sife/ib_lwe``")
    construction = Field("record id")
    security_profile = Field("``toy``")
    eta = Field("int")
    lwe_n = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    q = Field("decimal string")
    m = Field("int, ``2 lwe_n + lwe_n k``")
    sec_param = Field("int (the min-entropy condition's lambda)")
    lwe_sigma = Field("int, the LWE width of the reduction (an encryptor derives ``q``, ``m`` and ``sigma_ct`` from it "
                      "and the bounds and refuses parameters that differ)")
    sigma_ct = Field("int")
    A_seed = Field("hex seed of ``Ahat``")
    B = Field("hex: the ``lwe_n x lwe_n k`` block ``G - Abar R``, row-major, ``ceil(k / 8)`` big-endian bytes "
              "per entry")
    digest = Field("hex SHA-256 of the public matrix (:meth:`~pyfe4ai.primitives.lattice.trapdoor."
                   "MP12Trapdoor.digest`); the random oracle ``H`` is bound to it")
    pp_digest = Field("hex SHA-256 of every other field (:func:`~pyfe4ai.schemes.sife.ib_lwe.pp_digest`)")


class IBLWEEncryptionKey(Record):
    """Encryption key of SIFE IB-LWE: nothing secret (identity-based
    encryption needs only the public parameters), the digest of all of them."""

    pp_digest = Field("hex digest of the public parameters (all fields)")


class IBLWEFunctionalKey(Record):
    """Functional key of SIFE IB-LWE for an identity and weights ``y``."""

    identity = Field("str")
    y = Field("the weights (ints)")
    sk_y = Field("``Z_id y``: ``m`` decimal strings (short integers)")
    pp_digest = Field("hex digest of the public parameters")


class IBLWECiphertext(Record):
    """Ciphertext of SIFE IB-LWE."""

    ct0 = Field("``A^T s + e1``: ``m`` values")
    ct1 = Field("``U_id^T s + e2 + floor(q / K) x``: ``eta`` values")
    identity = Field("str", absent=None)
    pp_digest = Field("hex digest of the public parameters")
