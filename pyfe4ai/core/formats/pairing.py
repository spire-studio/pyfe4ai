"""
The serialized objects of the pairing schemes: function-hiding IPFE
(:mod:`pyfe4ai.schemes.sife.fh_ipe_pairing`), partially function-hiding IPFE
(:mod:`pyfe4ai.schemes.sife.part_fh_ipe_pairing`), ciphertext-policy
attribute-based IPFE (:mod:`pyfe4ai.schemes.sife.cp_ab_pairing`), key-policy
attribute-based IPFE (:mod:`pyfe4ai.schemes.sife.kp_ab_pairing` and its multi-client versions
:mod:`pyfe4ai.schemes.mcfe.kp_ab_pairing` and :mod:`pyfe4ai.schemes.mcfe.kp_ab_pairing_per_client`), the function-hiding
MIFE
(:mod:`pyfe4ai.schemes.mife.fh_ipe_pairing`,
:mod:`pyfe4ai.schemes.mife.fh_multi_ipe_pairing`), the function-hiding MCFE
(:mod:`pyfe4ai.schemes.mcfe.fh_multi_ipe_pairing` and its threshold and
decentralised variants; the threshold key shares and partial decryptions are
in :mod:`pyfe4ai.core.formats.threshold`) and the quadratic schemes
(:mod:`pyfe4ai.schemes.quadratic`).

Group elements are serialised strings (``group.serialize(e).decode("utf-8")``);
scalars are decimal strings unless a field says otherwise.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field
from pyfe4ai.core.formats.record import Record

# ---------------------------------------------------------------------------
# SIFE function-hiding IPFE (KKLW-style, dual bases)


class SIFEFHIPERecord(Record):
    """Parameter record of SIFE FH-IPE (the configuration only; no group elements)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")


class SIFEFHIPEParameters(Record):
    """Public parameters of SIFE FH-IPE."""

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")


class SIFEFHIPEEncryptionKey(Record):
    """Encryption key of SIFE FH-IPE (equivalent to the master secret key)."""

    g2 = Field("G2")
    b_star = Field("``(eta + 2) x (eta + 2)`` matrix of decimal strings")


class SIFEFHIPEFunctionalKey(Record):
    """Functional key of SIFE FH-IPE (no weights: function hiding)."""

    k1 = Field("G1")
    k2 = Field("``eta + 2`` G1 elements")


class SIFEFHIPECiphertext(Record):
    """Ciphertext of SIFE FH-IPE."""

    c1 = Field("G2")
    c2 = Field("``eta + 2`` G2 elements")


# ---------------------------------------------------------------------------
# SIFE partially function-hiding IPFE (Gay20)


class PartFHIPERecord(Record):
    """Parameter record of SIFE partially FH-IPE (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound = Field("decimal string")
    subspace_dim = Field("int, ``k``")
    coeff_bound = Field("decimal string")
    pairing_group_param = Field("the pairing group")


class PartFHIPEParameters(Record):
    """Public parameters of SIFE partially FH-IPE (the public key included)."""

    eta = Field("int")
    bound = Field("decimal string")
    subspace_dim = Field("int, ``k``")
    coeff_bound = Field("decimal string")
    pairing_group_param = Field("the pairing group")
    g1 = Field("G1")
    g2 = Field("G2")
    a = Field("two G1 elements")
    ua = Field("``eta + 2`` G1 elements")
    vt_m = Field("``2 x k`` matrix of decimal strings")
    m = Field("``eta x k`` matrix of decimal strings")


class PartFHIPEFunctionalKey(Record):
    """Functional key of SIFE partially FH-IPE."""

    k = Field("``eta + 4`` G2 elements")


class PartFHIPECiphertext(Record):
    """Ciphertext of SIFE partially FH-IPE (``Enc`` and ``Enc'``)."""

    ct = Field("``eta + 4`` G1 elements")


# ---------------------------------------------------------------------------
# SIFE ciphertext-policy attribute-based IPFE (ACGU20)


class CPABRecord(Record):
    """Parameter record of the attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    universe = Field("the attribute universe, :meth:`~pyfe4ai.policy.attributes.Universe.encoding`")
    max_columns = Field("int, the columns a policy's span program may have")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")


class CPABParameters(Record):
    """Public parameters of the attribute-based IPFE (the public key included).

    ``w_a`` and ``w_b`` have ``size + max_columns`` entries, ``size`` the slots
    of the universe: index ``i < size`` is the slot
    :meth:`~pyfe4ai.policy.attributes.Universe.index`, index ``size + k`` is
    column ``k`` of a policy's span program.
    """

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    universe = Field("the attribute universe, :meth:`~pyfe4ai.policy.attributes.Universe.encoding`")
    max_columns = Field("int, the columns a policy's span program may have")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    universe_digest = Field(":meth:`~pyfe4ai.policy.attributes.Universe.digest` of ``universe``")
    g1 = Field("G1")
    g2 = Field("G2")
    a = Field("two G1 elements, ``[a]_1``")
    b = Field("two G2 elements, ``[b]_2``")
    ua = Field("``eta`` G1 elements, ``[U^T a]_1``")
    w_a = Field("pairs of G1 elements, ``[W_i^T a]_1``")
    w_b = Field("pairs of G2 elements, ``[W_i b]_2``")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class CPABFunctionalKey(Record):
    """Functional key of the attribute-based IPFE."""

    attributes = Field("the sorted attribute labels of the key")
    y = Field("``eta`` decimal strings, the weights")
    k1 = Field("two G2 elements")
    k0 = Field("two G2 elements")
    k_attr = Field("``{\"label#copy\": two G2 elements}``, every copy of every label of the key")
    pp_binding = Field("``pp_binding`` of the public parameters")


class CPABCiphertext(Record):
    """Ciphertext of the attribute-based IPFE."""

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    c1 = Field("two G1 elements")
    c2 = Field("one pair of G1 elements per row of the policy's span program")
    c3 = Field("``eta`` G1 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# SIFE multi-authority attribute-based IPFE (DP23 Sec. 5 as repaired in Wan26 App. A.3)


class MAABParameters(Record):
    """Global parameters of the multi-authority attribute-based IPFE: the configuration only.

    No secret is drawn: the generators are those of the group description, and the hash functions are fixed by
    ``ma_ab_hash`` and ``pp_binding``, which every hash input carries.
    """

    eta = Field("int, the length ``n`` of every vector; the index list is ``I = (1, ..., n)``")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_columns = Field("int, the width ``d`` (DP23's ``s_max``) of every ciphertext and key")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group (BLS12-381)")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    ma_ab_hash = Field("version marker, :data:`~pyfe4ai.core.versions.MA_AB_HASH`")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class MAABAuthorityKey(Record):
    """Public key of one authority, which controls one attribute: ``(g1^alpha, g1^y_2, ..., g1^y_d)``."""

    attribute = Field("the attribute label the authority controls")
    p = Field("G1, ``g1^alpha``")
    y = Field("``d - 1`` G1 elements, ``g1^y_j`` for ``j = 2..d``")
    pp_binding = Field("``pp_binding`` of the global parameters")


class MAABFunctionalKey(Record):
    """Key of one authority for one identity ``(gid, y)``: one G2 element (DP23 Eq. (19) as in Wan26)."""

    gid = Field("the global identifier of the holder (a str in NFC)")
    attribute = Field("the attribute label of the authority that issued the key")
    y = Field("``eta`` decimal strings, the weights ``u``")
    k = Field("G2")
    pp_binding = Field("``pp_binding`` of the global parameters")


class MAABKeySet(Record):
    """The keys of one identity ``(gid, y)`` from several authorities, as one decryption key."""

    gid = Field("the global identifier of the holder")
    y = Field("``eta`` decimal strings, the weights ``u``")
    k = Field("``{attribute: G2}``, one key per authority")
    pp_binding = Field("``pp_binding`` of the global parameters")


class MAABCiphertext(Record):
    """Ciphertext of the multi-authority attribute-based IPFE (Wan26 Eqs. (20) and (24)), ``l`` rows, width ``d``."""

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    c0 = Field("``eta`` GT elements")
    c1 = Field("``l`` lists of ``eta`` GT elements")
    c2 = Field("``l`` G1 elements")
    c3 = Field("``l`` lists of ``d - 1`` lists of ``eta`` GT elements")
    c4 = Field("``l`` lists of ``d - 1`` G1 elements")
    pp_binding = Field("``pp_binding`` of the global parameters")


# ---------------------------------------------------------------------------
# SIFE key-policy attribute-based IPFE (NPP22 Sec. 4 Fig. 1)


class KPABRecord(Record):
    """Parameter record of the key-policy attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")


class KPABParameters(Record):
    """Public parameters of the key-policy attribute-based IPFE (the public key included).

    ``h_mask`` is the combination ``h1 + mu h2`` of two vectors of the basis ``H`` of ``G1^4`` and ``h3`` the third;
    ``f`` holds the first three vectors of the basis ``F`` of ``G1^8``. The dual bases ``F*``, ``H*`` stay in the
    master key.
    """

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    g1 = Field("G1")
    g2 = Field("G2")
    h_mask = Field("four G1 elements, ``h1 + mu h2``")
    h3 = Field("four G1 elements, ``h3``")
    f = Field("three vectors of eight G1 elements, ``f1, f2, f3``")
    t = Field("``eta`` G1 elements, ``[s_i + mu u_i]_1``")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class KPABFunctionalKey(Record):
    """Functional key of the key-policy attribute-based IPFE: for a policy and a weight vector."""

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    y = Field("``eta`` decimal strings, the weights")
    k_rows = Field("one vector of eight G2 elements per row of the policy's span program")
    k_ipfe = Field("four G2 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


class KPABCiphertext(Record):
    """Ciphertext of the key-policy attribute-based IPFE: for a set of attributes."""

    attributes = Field("the attribute labels, sorted, each once")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    c_attr = Field("one vector of eight G1 elements per attribute")
    t = Field("``eta`` G1 elements")
    c_ipfe = Field("four G1 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# MCFE key-policy attribute-based IPFE (NPP22 Sec. 5.2 Fig. 3)


class MCKPABRecord(Record):
    """Parameter record of the multi-client key-policy attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    n = Field("int, the number of clients")
    lst_nid = Field("the client ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    tag_hash = Field("version marker, :data:`~pyfe4ai.schemes.common.kp_ab.TAG_HASH`")


class MCKPABParameters(Record):
    """Public parameters of the multi-client key-policy attribute-based IPFE: the configuration and the generators.

    The scheme is a private-key one: the bases ``F``, ``H_i`` are in the encryption keys of the clients and their
    dual bases in the master key.
    """

    n = Field("int, the number of clients")
    lst_nid = Field("the client ids, in the order of the shares ``p_i`` and of the vectors ``S``, ``U``")
    eta = Field("int, fixed to 1: each client encrypts one scalar under a tag")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    tag_hash = Field("version marker, :data:`~pyfe4ai.schemes.common.kp_ab.TAG_HASH`")
    g1 = Field("G1")
    g2 = Field("G2")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class MCKPABClientKey(Record):
    """Encryption key ``ek_i`` of a client of the multi-client key-policy attribute-based IPFE: secret, and nothing
    of another client in it.

    ``p_h1`` and ``p_h2`` are the first two rows of the basis ``H_i`` times the client's share ``p_i`` of 1: vectors
    of ``Z_q``, not of group elements.
    """

    nid = Field("the client")
    s = Field("decimal string, ``s_i``")
    u = Field("decimal string, ``u_i``")
    p_h1 = Field("four decimal strings, ``p_i H_i^(1)``")
    p_h2 = Field("four decimal strings, ``p_i H_i^(2)``")
    h3 = Field("four G1 elements, ``h_i,3``")
    f = Field("three vectors of eight G1 elements, ``f1, f2, f3``")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MCKPABFunctionalKey(Record):
    """Functional key of the multi-client key-policy attribute-based IPFE: for a policy and a weight vector.

    The dicts are keyed by the client ids as they are (a ``str`` or an ``int``), like the key of the function-hiding
    MCFE: JSON turns an integer key into a string, so an application that moves a key through JSON uses string ids.
    """

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    y = Field("``{client: decimal string}``, the weight of each client")
    k_rows = Field("``{client: one vector of eight G2 elements per row of the policy's span program}``")
    k_ipfe = Field("``{client: four G2 elements}``")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MCKPABCiphertext(Record):
    """Ciphertext of a client of the multi-client key-policy attribute-based IPFE: for a tag and a set of
    attributes."""

    nid = Field("the client")
    label = Field("the tag, :func:`~pyfe4ai.schemes.mcfe.labels.encode_label` of the label")
    attributes = Field("the attribute labels, sorted, each once")
    attributes_digest = Field(":func:`~pyfe4ai.policy.attributes.attribute_set_digest` of ``attributes``")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    tag_hash = Field("version marker, :data:`~pyfe4ai.schemes.common.kp_ab.TAG_HASH`")
    c_attr = Field("one vector of eight G1 elements per attribute")
    t = Field("G1")
    c_ipfe = Field("four G1 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# MCFE key-policy attribute-based IPFE with an attribute set for each client (NPP22 Sec. 5.4)
#
# The configuration record (MCKPABRecord) and the public parameters (MCKPABParameters) are those of the scheme of Sec.
# 5.2, with another ``pp_binding`` domain. The bases H_i have a fifth dimension, which the three records below show.


class PCKPABClientKey(MCKPABClientKey):
    """Encryption key ``ek_i`` of a client of the multi-client key-policy attribute-based IPFE with an attribute set
    for each client: secret, and nothing of another client in it.

    As :class:`MCKPABClientKey`, with the bases ``H_i`` of dimension five, and ``theta_h5``, the fifth basis vector
    ``h_i,5`` times the client's secret ``theta_i`` (the paper's ``theta_i h_i,5``). ``theta_i`` itself is in the
    master key only.
    """

    ORDER = ("nid", "s", "u", "p_h1", "p_h2", "h3", "theta_h5", "f", "pp_binding")

    p_h1 = Field("five decimal strings, ``p_i H_i^(1)``")
    p_h2 = Field("five decimal strings, ``p_i H_i^(2)``")
    h3 = Field("five G1 elements, ``h_i,3``")
    theta_h5 = Field("five G1 elements, ``theta_i h_i,5``")


class PCKPABFunctionalKey(MCKPABFunctionalKey):
    """Functional key of the multi-client key-policy attribute-based IPFE with an attribute set for each client.

    As :class:`MCKPABFunctionalKey`, with five elements in ``k_ipfe``: the fifth coordinate holds a ``d_i`` of its
    own, and the ``d_i`` of a key satisfy ``sum_i theta_i d_i = 0``. The rows of a client are all of the policy; the
    ones a decryption reads are those of the attributes of that client.
    """

    k_ipfe = Field("``{client: five G2 elements}``")


class PCKPABCiphertext(Record):
    """Ciphertext of a client of the multi-client key-policy attribute-based IPFE with an attribute set for each
    client: for a tag and the client's own set of attributes.

    As :class:`MCKPABCiphertext` without ``attributes_digest``: the set of a client is not hashed with the tag and
    the other clients do not check it against theirs. ``c_ipfe`` has five elements.
    """

    nid = Field("the client")
    label = Field("the tag, :func:`~pyfe4ai.schemes.mcfe.labels.encode_label` of the label")
    attributes = Field("the attribute labels of this client, sorted, each once")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    tag_hash = Field("version marker, :data:`~pyfe4ai.schemes.common.kp_ab.TAG_HASH`")
    c_attr = Field("one vector of eight G1 elements per attribute")
    t = Field("G1")
    c_ipfe = Field("five G1 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# function-hiding MIFE (ACFGU18 Fig. 12) and MCFE (AGT21b, NPS24, threshold)


class FHParameters(Record):
    """Public parameters of the function-hiding MIFE (ACFGU18) and MCFE (AGT21b)."""

    pairing_group_param = Field("the pairing group")
    g1 = Field("G1")
    g2 = Field("G2")
    eta = Field("int")
    n = Field("int")
    lst_nid = Field("the client ids")
    bound_x = Field("int")
    bound_y = Field("int")
    sec_param = Field("int")


class TMCFEFHParameters(FHParameters):
    """Public parameters of the threshold FH-MCFE."""

    s = Field("int")
    t = Field("int")
    lst_sid = Field("the server ids")


class FHMasterKey(Record):
    """A slot's FH-IPFE master key as a client holds it (``imsk``; integers as
    decimal strings). Clients of the MIFE and MCFE get it without ``a_out``,
    which only key generation needs."""

    a_in = Field("two decimal strings")
    u = Field("rows of two decimal strings")
    w = Field("rows of two decimal strings")
    z = Field("decimal string")
    a_out = Field("two decimal strings (decentralised MCFE only)")


class FHClientKey(Record):
    """Encryption key of a client of the function-hiding MIFE / MCFE."""

    imsk = Field(":class:`FHMasterKey`")
    mac_keys = Field("tMCFE: ``{server: hex key}`` of the ciphertext tags")
    t_tilde = Field("dMCFE: the client's share of zero (decimal string)")
    seed = Field("dMCFE: 64-char hex seed of the key derivation")


class MIFEFHIPEFunctionalKey(Record):
    """Functional key of the function-hiding MIFE (ACFGU18 Fig. 12)."""

    dk = Field("``{slot: FH-IPFE key (G2 elements)}``")
    z = Field("GT, ``[r sum z_i]_T``")
    key_id = Field("32-char hex, random")


class FHKeyEntry(Record):
    """A client's part of a functional key of the FH-MCFE (also a client's
    key share of the decentralised FH-MCFE, which adds ``nid`` and ``tag_f``)."""

    k = Field("G2 elements")
    z = Field("GT")
    nid = Field("dMCFE: the client")
    tag_f = Field("dMCFE: the function tag")


class MCFEFHFunctionalKey(Record):
    """Functional key of the FH-MCFE (the decentralised MCFE's combined key has
    ``tag_f`` and no ``key_id``)."""

    dk = Field("``{client: FHKeyEntry}``")
    key_id = Field("32-char hex, random")
    tag_f = Field("dMCFE: the function tag")


class FHCiphertext(Record):
    """Ciphertext of the function-hiding MIFE / MCFE schemes (the threshold
    FH-MCFE adds the encoded label and the server tags)."""

    ct = Field("G1 elements")
    label = Field("tMCFE: the encoded label")
    tags = Field("tMCFE: ``{server: hex HMAC}``")


class MIFEFHMultiIPERecord(Record):
    """Parameter record of the full-hiding MIFE (DOT18; the configuration only)."""

    sec_param = Field("int")
    sec_level = Field("int")
    eta = Field("int")
    n = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")


class MIFEFHMultiIPEParameters(Record):
    """Public parameters of the full-hiding MIFE (DOT18)."""

    sec_level = Field("int")
    eta = Field("int")
    n = Field("int")
    lst_nid = Field("the client ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")
    g1 = Field("G1")
    g2 = Field("G2")
    pub = Field("GT")


class MIFEFHMultiIPEEncryptionKey(Record):
    """Encryption key of a slot of the full-hiding MIFE."""

    bhat = Field("``(eta + k + 1) x dim`` matrix of decimal strings")


class MIFEFHMultiIPEFunctionalKey(Record):
    """Functional key of the full-hiding MIFE."""

    dk = Field("``{slot: G2 elements}``")


# ---------------------------------------------------------------------------
# quadratic FE


class QuadIPFEPublicKey(Record):
    """The public key of the IPFE inside Quad (Gay20 Fig. 4)."""

    a = Field("two G1 elements")
    ua = Field("G1 elements")
    vt_m = Field("rows of G1 elements")
    m = Field("rows of G1 elements")


class QuadParameters(Record):
    """Public parameters (the public key) of Quad."""

    pairing_group_param = Field("the pairing group")
    n = Field("int")
    m = Field("int")
    bound = Field("int")
    sec_param = Field("int")
    g1 = Field("G1")
    g2 = Field("G2")
    ua = Field("``n`` G1 elements")
    vb = Field("``m x 2`` G2 elements")
    ipfe = Field(":class:`QuadIPFEPublicKey`")


class QuadFunctionalKey(Record):
    """Functional key of Quad."""

    f = Field("``n x m`` matrix of decimal strings")
    k = Field("``2 m + 3 n + 4`` G2 elements")


class QuadCiphertext(Record):
    """Ciphertext of Quad."""

    ct_x = Field("``n`` G1 elements")
    ct_y = Field("``m`` G2 elements")
    ct = Field("``2 m + 3 n + 4`` G1 elements")


class SGPRecord(Record):
    """Parameter record of SGP (DSGPP18; the configuration only)."""

    sec_param = Field("int")
    n = Field("int")
    bound = Field("decimal string")
    pairing_group_param = Field("the pairing group")


class SGPParameters(Record):
    """Public parameters (the public key) of SGP."""

    n = Field("int")
    bound = Field("decimal string")
    pairing_group_param = Field("the pairing group")
    g1 = Field("G1")
    g2 = Field("G2")
    g1_s = Field("``n`` G1 elements")
    g2_t = Field("``n`` G2 elements")


class SGPFunctionalKey(Record):
    """Functional key of SGP."""

    key = Field("G2")
    f = Field("``n x n`` matrix of decimal strings")


class SGPCiphertext(Record):
    """Ciphertext of SGP."""

    c0 = Field("G1")
    a = Field("``n x 2`` G1 elements")
    b = Field("``n x 2`` G2 elements")


class MIQFEParameters(Record):
    """Public parameters of the multi-input quadratic FE (AGT22)."""

    pairing_group_param = Field("the pairing group")
    g1 = Field("G1")
    g2 = Field("G2")
    n = Field("int, the number of users")
    m = Field("int, each user's input length")
    mddh_k = Field("int")
    lst_nid = Field("the user ids")
    bound_x = Field("int")
    bound_c = Field("int")
    sec_param = Field("int")


class MIQFECiphertext(Record):
    """A master ciphertext ``MstEnc`` of the multi-input quadratic FE, and a
    user's ciphertext (their combination, the same layout)."""

    ct = Field("``m`` rows of G1 elements")
    sk = Field("``m`` rows of G2 elements")
    ct2 = Field("G1 elements")
    sk2 = Field("G2 elements")
    mg_ct = Field("G1 elements")
    mg_sk = Field("G2 elements")


class MIQFEEncryptionKey(Record):
    """Encryption key ``EK_i`` of a user: master ciphertexts only."""

    mct1 = Field("``m`` :class:`MIQFECiphertext`")
    mct0 = Field("``4 m + 2 k + 17`` :class:`MIQFECiphertext`")


class MIQFEFunctionalKey(Record):
    """Functional key of the multi-input quadratic FE."""

    c = Field("``nm x nm`` matrix of decimal strings")
    mg_sk = Field("``n`` rows of G2 elements")
    mg_ct = Field("``n`` rows of G1 elements")
    sigma = Field("``n x n`` matrix of decimal strings")


# ---------------------------------------------------------------------------
# SIFE ciphertext-policy attribute-based IPFE, adaptive (ACGU20 Sec. 3.2 Fig. 7 with App. C.4; experimental)


class CPABAdaptiveRecord(Record):
    """Parameter record of the adaptive attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    universe = Field("the attribute universe, :meth:`~pyfe4ai.policy.attributes.Universe.encoding`")
    max_columns = Field("int, the columns a policy's span program may have")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    function_encoding = Field("version marker of the function encoding")


class CPABAdaptiveParameters(Record):
    """Public parameters of the adaptive attribute-based IPFE (the public key; no generator of G2).

    ``w_a`` has one entry per variable of the function encoding: index 0 is ``w0``, ``1 + k`` is ``v_k``,
    ``1 + eta + k (max_columns - 1) + t - 1`` is ``U_{k,t}`` and ``1 + eta max_columns + slot eta + k`` is the
    coordinate ``k`` of ``w_slot``, ``slot`` the index of a label and a copy
    (:meth:`~pyfe4ai.policy.attributes.Universe.index`).
    """

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    universe = Field("the attribute universe, :meth:`~pyfe4ai.policy.attributes.Universe.encoding`")
    max_columns = Field("int, the columns a policy's span program may have")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    function_encoding = Field("version marker of the function encoding")
    universe_digest = Field(":meth:`~pyfe4ai.policy.attributes.Universe.digest` of ``universe``")
    a = Field("two G1 elements, ``[a]_1``")
    w_a = Field("triples of G1 elements, ``[W_i^T a]_1``, one per variable")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class CPABAdaptiveFunctionalKey(Record):
    """Functional key of the adaptive attribute-based IPFE."""

    attributes = Field("the sorted attribute labels of the key")
    y = Field("``eta`` decimal strings, the weights")
    k1 = Field("three G2 elements, ``[b r]_2``")
    k3 = Field("two G2 elements, ``[W_0 b r]_2``")
    k_attr = Field("``{\"label#copy\": two G2 elements}``, ``[sum_k y_k W_(slot,k) b r]_2`` for every copy of every "
                   "label of the key")
    pp_binding = Field("``pp_binding`` of the public parameters")


class CPABAdaptiveCiphertext(Record):
    """Ciphertext of the adaptive attribute-based IPFE."""

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    c1 = Field("two G1 elements, ``[a s]_1``")
    c_rows = Field("per row of the policy's span program, ``eta`` triples of G1 elements")
    c_x = Field("``eta`` triples of G1 elements, the columns of ``v + w0 x``")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# MIFE with a ciphertext policy per slot (ACGU20 Sec. 6 Fig. 13 over Sec. 3.1 Fig. 1; experimental)


class MIFECPABRecord(Record):
    """Parameter record of the multi-input attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    n = Field("int, the slots")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    universe = Field("the attribute universe, :meth:`~pyfe4ai.policy.attributes.Universe.encoding`")
    max_columns = Field("int, the columns a policy's span program may have")
    max_rows = Field("int, the rows a policy's span program may have")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    construction = Field("version marker of the construction")


class MIFECPABParameters(Record):
    """Public parameters of the multi-input attribute-based IPFE: one
    :class:`CPABParameters` per slot, all with the same ``g1`` and ``g2``."""

    construction = Field("version marker of the construction")
    n = Field("int, the slots")
    lst_nid = Field("the ids of the slots, in order")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    policies = Field("per slot, its policy (canonical encoding), fixed at setup")
    slots = Field("per slot, the :class:`CPABParameters` of its instance")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class MIFECPABEncryptionKey(Record):
    """Encryption key of one slot: the pad ``u_i``. Secret."""

    nid = Field("the id of the slot")
    u = Field("``eta`` decimal strings below the group order")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MIFECPABFunctionalKey(Record):
    """Functional key of the multi-input attribute-based IPFE for the slots ``nids``."""

    nids = Field("the ids of the slots of the key, in the order of ``lst_nid``")
    keys = Field("per slot of ``nids``, a :class:`CPABFunctionalKey` of its instance")
    z = Field("decimal string, ``sum_j <y_j, u_j>`` modulo the group order")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MIFECPABCiphertext(Record):
    """Ciphertext of one slot."""

    nid = Field("the id of the slot")
    ct = Field("a :class:`CPABCiphertext` of the slot's instance, of ``x + u`` modulo the group order")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# SIFE key-policy attribute-based IPFE, adaptive (NPP22 Sec. 4 Fig. 1 with the boxed components; experimental)


class KPABAdaptiveRecord(Record):
    """Parameter record of the adaptive key-policy attribute-based IPFE (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    construction = Field("version marker of the construction (Fig. 1 with the boxed components)")
    max_copies = Field("int, the copies of a label that a policy may use (each copy is an attribute of its own)")


class KPABAdaptiveParameters(Record):
    """Public parameters of the adaptive key-policy attribute-based IPFE (the public key included).

    As :class:`KPABParameters`, with the bases of the boxed components of NPP22 Fig. 1: ``H`` of ``G1^(eta + 3)``
    and ``F`` of ``G1^(eta + 7)``.
    """

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    construction = Field("version marker of the construction (Fig. 1 with the boxed components)")
    max_copies = Field("int, the copies of a label that a policy may use (each copy is an attribute of its own)")
    g1 = Field("G1")
    g2 = Field("G2")
    h_mask = Field("``eta + 3`` G1 elements, ``h1 + mu h2``")
    h3 = Field("``eta + 3`` G1 elements, ``h3``")
    f = Field("three vectors of ``eta + 7`` G1 elements, ``f1, f2, f3``")
    t = Field("``eta`` G1 elements, ``[s_i + mu u_i]_1``")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class KPABAdaptiveFunctionalKey(Record):
    """Functional key of the adaptive key-policy attribute-based IPFE: for a policy and a weight vector."""

    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    y = Field("``eta`` decimal strings, the weights")
    k_rows = Field("one vector of ``eta + 7`` G2 elements per row of the policy's span program")
    k_ipfe = Field("``eta + 3`` G2 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


class KPABAdaptiveCiphertext(Record):
    """Ciphertext of the adaptive key-policy attribute-based IPFE: for a set of attributes."""

    attributes = Field("the attribute labels, sorted, each once")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    c_attr = Field("``max_copies`` vectors of ``eta + 7`` G1 elements per label, label by label in the order of "
                   "``attributes``, copy 1 first")
    t = Field("``eta`` G1 elements")
    c_ipfe = Field("``eta + 3`` G1 elements")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# SIFE identity-based IPFE: ET25 Sec. 5 in a type-3 group (random oracle; experimental)


class IBPairingROMRecord(Record):
    """Parameter record of the identity-based IPFE of ET25 Sec. 5 (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group (BLS12-381)")
    construction = Field("version marker, :data:`~pyfe4ai.core.versions.IB_PAIRING_ROM_CONSTRUCTION`")


class IBPairingROMParameters(Record):
    """Public parameters of the identity-based IPFE of ET25 Sec. 5 (the master public key)."""

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group (BLS12-381)")
    construction = Field("version marker, :data:`~pyfe4ai.core.versions.IB_PAIRING_ROM_CONSTRUCTION`")
    g1 = Field("a G1 element, the generator ``g_1``")
    g2 = Field("a G2 element, the generator ``g_2``")
    h1 = Field("a G2 element, ``g_2^a``")
    h2 = Field("a G1 element, ``g_1^b``")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class IBPairingROMFunctionalKey(Record):
    """Functional key of the identity-based IPFE of ET25 Sec. 5: for an identity and a weight vector."""

    identity = Field("the identity, a str")
    y = Field("``eta`` decimal strings, the weights")
    sigma = Field("a G1 element, ``prod_l (H(id)_l h2^(-r_l))^(a y_l)``")
    kappa = Field("a decimal string, ``<r_id, y> mod p``")
    pp_binding = Field("``pp_binding`` of the public parameters")


class IBPairingROMCiphertext(Record):
    """Ciphertext of the identity-based IPFE of ET25 Sec. 5: for an identity."""

    identity = Field("the identity, a str")
    c = Field("a G2 element, ``g_2^s``")
    d = Field("a GT element, ``e(h2, h1)^s``")
    e = Field("``eta`` GT elements, ``e(g1, g2)^(x_l) e(H(id)_l, h1)^s``")
    pp_binding = Field("``pp_binding`` of the public parameters")

# ---------------------------------------------------------------------------
# SIFE identity-based IPFE: ET25 Sec. 3 over ACGU20 Sec. 3.2 Fig. 7 with the encoding of App. C.1 (experimental)


class IBPairingRecord(Record):
    """Parameter record of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7 (the configuration only)."""

    sec_param = Field("int")
    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")
    construction = Field("version marker, :data:`~pyfe4ai.core.versions.IB_PAIRING_CONSTRUCTION`")


class IBPairingParameters(Record):
    """Public parameters of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7 (the public key).

    ``w_a`` has one entry per variable of the function encoding of App. C.1 in dimension ``eta + 1``: index 0 is
    ``w0``, ``1 + k`` is the coordinate ``k`` of ``w1`` and ``2 + eta + k`` that of ``w2``, for ``k`` in
    ``0 .. eta``.
    """

    eta = Field("int")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    pairing_group_param = Field("the pairing group")
    construction = Field("version marker, :data:`~pyfe4ai.core.versions.IB_PAIRING_CONSTRUCTION`")
    a = Field("two G1 elements, ``[a]_1``")
    w_a = Field("triples of G1 elements, ``[W_i^T a]_1``, one per variable")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class IBPairingFunctionalKey(Record):
    """Functional key of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7: for an identity and ``y``."""

    identity = Field("the identity, a str")
    y = Field("``eta`` decimal strings, the weights")
    t = Field("a decimal string, the last coordinate of ``y^ = (y, t)``: ``t = <r_id, y> mod p``")
    k1 = Field("three G2 elements, ``[b r]_2``")
    k3 = Field("two G2 elements, ``[W_0 b r]_2``")
    k_id = Field("two G2 elements, ``[r sum_k y^_k (W_(w1,k) + id W_(w2,k)) b]_2``")
    pp_binding = Field("``pp_binding`` of the public parameters")


class IBPairingCiphertext(Record):
    """Ciphertext of the identity-based IPFE of ET25 Sec. 3 over ACGU20 Fig. 7: for an identity."""

    identity = Field("the identity, a str")
    c1 = Field("two G1 elements, ``[a s]_1``")
    c_x = Field("``eta + 1`` triples of G1 elements, the columns of ``w0 x^ + w1 + id w2`` for ``x^ = (x, 0)``")
    pp_binding = Field("``pp_binding`` of the public parameters")
