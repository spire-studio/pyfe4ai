"""Record layouts of the multi-client attribute-based unbounded IPFE (DMPT25 Sec. 6.1,
:mod:`pyfe4ai.schemes.mcfe.ab_uipfe_pairing`).

Group elements are serialised strings of the pairing group; exponents are decimal strings; vectors of the slotted
IPFE (:mod:`pyfe4ai.schemes.common.ab_uipfe`) have :data:`~pyfe4ai.schemes.common.ab_uipfe.ATT_LEN` entries for an
attribute or a row and :data:`~pyfe4ai.schemes.common.ab_uipfe.FE_LEN` for a coordinate or an index.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field, Record


class MCABUIPFERecord(Record):
    """Parameter record of the multi-client attribute-based unbounded IPFE (the configuration only)."""

    sec_param = Field("int")
    n = Field("int, the number of clients")
    lst_nid = Field("the client ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a client encrypts and the highest index a key weights")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    mask_prf = Field("version marker, :data:`~pyfe4ai.schemes.mcfe.ab_uipfe_pairing.MASK_PRF`")


class MCABUIPFEParameters(Record):
    """Public parameters of the multi-client attribute-based unbounded IPFE: the configuration and the generators.

    The scheme is a private-key one: the master key of each client's slotted IPFEs is in its encryption key and in the
    master key; nothing of them is public.
    """

    n = Field("int, the number of clients")
    lst_nid = Field("the client ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a client encrypts and the highest index a key weights")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    mask_prf = Field("version marker, :data:`~pyfe4ai.schemes.mcfe.ab_uipfe_pairing.MASK_PRF`")
    g1 = Field("G1")
    g2 = Field("G2")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class MCABUIPFEClientKey(Record):
    """Encryption key ``EK_k = (aMSK_k, seeds)`` of a client (DMPT25 Sec. 6.1): the master keys of its two slotted
    IPFEs and the PRF seeds it shares with the other clients. Secret; it holds no other client's master key."""

    nid = Field("the client")
    att = Field("master key of the attribute sIPFE: ``{a, w, a_in, w_in}`` as decimal strings")
    fe = Field("master key of the esUIPFE's sIPFE: ``{a, w, a_in, w_in}`` as decimal strings")
    seeds = Field("``{other client: 64 hex digits}``, the seed shared with that client")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MCABUIPFEFunctionalKey(Record):
    """Functional key for a policy and the weights of every client, ``{index: weight}`` (DMPT25 Sec. 6.1 KeyGen)."""

    policy = Field("canonical encoding of the policy")
    policy_digest = Field("digest of the policy")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    y = Field("``{client: {index: weight}}``, indices and weights as decimal strings")
    k_rows = Field("``{client: one vector of ATT_LEN G2 elements per row of the span program}``")
    k_fe = Field("``{client: one vector of FE_LEN G2 elements per index of its weights, in increasing order}``")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MCABUIPFECiphertext(Record):
    """Ciphertext of one client for a vector, a label and a set of attributes (DMPT25 Sec. 6.1 Enc)."""

    nid = Field("the client")
    label = Field("the encoded label")
    attributes = Field("the labels, sorted and each once")
    attributes_digest = Field("digest of the attributes")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    mask_prf = Field("version marker, :data:`~pyfe4ai.schemes.mcfe.ab_uipfe_pairing.MASK_PRF`")
    c_attr = Field("one vector of ATT_LEN G1 elements per attribute")
    c_fe = Field("one vector of FE_LEN G1 elements per coordinate of the vector")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# the weak multi-input version (DMPT25 App. A.1, :mod:`pyfe4ai.schemes.mife.ab_uipfe_pairing`)


class MIABUIPFERecord(Record):
    """Parameter record of the weak multi-input attribute-based unbounded IPFE (the configuration only)."""

    sec_param = Field("int")
    n = Field("int, the number of slots")
    lst_nid = Field("the slot (client) ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a client encrypts and the highest index a key weights")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    unit_mask = Field("version marker, :data:`~pyfe4ai.schemes.mife.ab_uipfe_pairing.UNIT_MASK`")


class MIABUIPFEParameters(Record):
    """Public parameters of the weak multi-input attribute-based unbounded IPFE: the configuration and the generators.
    Encryption needs the slot's encryption key (the master key of its slotted IPFEs)."""

    n = Field("int, the number of slots")
    lst_nid = Field("the slot (client) ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a client encrypts and the highest index a key weights")
    max_rows = Field("int, the rows a policy's span program may have")
    max_attributes = Field("int, the attributes a ciphertext may carry")
    pairing_group_param = Field("the pairing group")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    unit_mask = Field("version marker, :data:`~pyfe4ai.schemes.mife.ab_uipfe_pairing.UNIT_MASK`")
    g1 = Field("G1")
    g2 = Field("G2")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class MIABUIPFEClientKey(Record):
    """Encryption key ``EK_k = aMSK_k`` of a slot (DMPT25 App. A.1): the master keys of its two slotted IPFEs.
    Secret."""

    nid = Field("the slot (client)")
    att = Field("master key of the attribute sIPFE: ``{a, w, a_in, w_in}`` as decimal strings")
    fe = Field("master key of the esUIPFE's sIPFE: ``{a, w, a_in, w_in}`` as decimal strings")
    pp_binding = Field("``pp_binding`` of the public parameters")


class MIABUIPFECiphertext(Record):
    """Ciphertext of one slot for a vector and a set of attributes (DMPT25 App. A.1 Enc): no label."""

    nid = Field("the slot (client)")
    attributes = Field("the labels, sorted and each once")
    attributes_digest = Field("digest of the attributes")
    policy_compiler = Field("version marker, :data:`~pyfe4ai.policy.encoding.POLICY_COMPILER`")
    attr_hash = Field("version marker, :data:`~pyfe4ai.policy.attributes.ATTR_HASH`")
    unit_mask = Field("version marker, :data:`~pyfe4ai.schemes.mife.ab_uipfe_pairing.UNIT_MASK`")
    c_attr = Field("one vector of ATT_LEN G1 elements per attribute")
    c_fe = Field("one vector of FE_LEN G1 elements per coordinate of the vector")
    pp_binding = Field("``pp_binding`` of the public parameters")


# ---------------------------------------------------------------------------
# the dynamic decentralized version (DMPT25 Sec. 7.1, :mod:`pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized`)


class DDUIPFERecord(Record):
    """Parameter record of the dynamic decentralized unbounded IPFE (the configuration only)."""

    sec_param = Field("int")
    n = Field("int, the number of registered parties")
    lst_nid = Field("the party ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a party encrypts and the highest index a key weights")
    pairing_group_param = Field("the pairing group")
    dd_hashes = Field("version marker, :data:`~pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized.DD_HASHES`")


class DDUIPFEParameters(Record):
    """Public parameters: the configuration, the generators and every party's public key ``PK_k = (nPK_k, aoPK_k)``."""

    n = Field("int, the number of registered parties")
    lst_nid = Field("the party ids")
    bound_x = Field("decimal string")
    bound_y = Field("decimal string")
    max_dim = Field("int, the longest vector a party encrypts and the highest index a key weights")
    pairing_group_param = Field("the pairing group")
    dd_hashes = Field("version marker, :data:`~pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized.DD_HASHES`")
    g1 = Field("G1")
    g2 = Field("G2")
    publics = Field("``{party: {nike: G1, aone: G2}}``")
    pp_binding = Field(":func:`~pyfe4ai.schemes.common.ac_binding.pp_digest` of the other fields")


class DDUIPFEPartyKey(Record):
    """Master secret key ``MSK_k = (nSK_k, aoSK_k, seed_k,2)`` of a party. Secret."""

    nid = Field("the party")
    nike_sk = Field("decimal string, the NIKE secret")
    aone_sk = Field("decimal string, the AoNE secret ``t_k``")
    seed = Field("64 hex digits, the PRF2 seed of the party's esUIPFE instances")
    pp_binding = Field("``pp_binding`` of the public parameters")


class DDUIPFEKeyShare(Record):
    """A party's share of a functional key: its esUIPFE key, AoNE-encapsulated under the user set and the function."""

    nid = Field("the party")
    users = Field("the user set U_key, in the order of lst_nid")
    y = Field("``{party: {index: weight}}`` for every party of U_key, decimal strings")
    aone = Field("``{c: hex, r: G2, s: G1}``, the AoNE encapsulation")
    dd_hashes = Field("version marker")
    pp_binding = Field("``pp_binding`` of the public parameters")


class DDUIPFEFunctionalKey(Record):
    """A functional key opened from the shares of every party of its user set."""

    users = Field("the user set U_key")
    y = Field("``{party: {index: weight}}``, decimal strings")
    k_fe = Field("``{party: one vector of DD_LEN G2 elements per index, in increasing order}``")
    dd_hashes = Field("version marker")
    pp_binding = Field("``pp_binding`` of the public parameters")


class DDUIPFECiphertext(Record):
    """A party's ciphertext for a user set and a label, AoNE-encapsulated under both."""

    nid = Field("the party")
    users = Field("the user set U_msg, in the order of lst_nid")
    label = Field("the encoded label")
    length = Field("int, the length of the encrypted vector")
    aone = Field("``{c: hex, r: G2, s: G1}``, the AoNE encapsulation")
    dd_hashes = Field("version marker")
    pp_binding = Field("``pp_binding`` of the public parameters")
