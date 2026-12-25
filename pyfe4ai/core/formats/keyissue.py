"""
The serialized objects of the threshold key issuance of ``sife/cp_ab_pairing``
(:mod:`pyfe4ai.schemes.sife.cp_ab_pairing_keyissue`) and of
``sife/kp_ab_pairing_adaptive``
(:mod:`pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue`): for each, the
public record of the key servers, a server's secret share, a key request and
a partial key.

The combined key is the scheme's own
(:class:`~pyfe4ai.core.formats.pairing.CPABFunctionalKey`,
:class:`~pyfe4ai.core.formats.pairing.KPABAdaptiveFunctionalKey`), unchanged.
Group elements are serialised as in :mod:`pyfe4ai.core.formats.pairing`;
digests and keys are lowercase hex.
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field
from pyfe4ai.core.formats.record import Record


class CPABKeyServers(Record):
    """The public record of the key servers of one sharing."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.CP_AB_KEYSERVERS_VERSION`)")
    protocol = Field("protocol id (:data:`~pyfe4ai.core.versions.CP_AB_KEYISSUE_PROTOCOL`)")
    pp_binding = Field("the ``pp_binding`` of the public parameters")
    servers = Field("list of the server ids, in the order of their share points")
    points = Field("list of the Shamir share points (ints), one per server")
    threshold = Field("int ``t``: servers per request")
    sharing = Field("``shamir``")
    sharing_id = Field("hex, 16 random bytes drawn at the sharing")


class CPABKeyServerShare(Record):
    """A key server's secret share (as secret as the master key, to its holder)."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.CP_AB_KEYSERVER_SHARE_VERSION`)")
    server = Field("the server id")
    keyservers = Field("hex digest of the :class:`CPABKeyServers` record")
    sharing_id = Field("hex, the ``sharing_id`` of that record")
    u = Field("the share ``U_i``: 2 rows of ``eta`` decimal strings mod ``p``")
    r_key = Field("hex, the 32-byte PRF key of the server's randomness")
    mask_keys = Field("dict from every other server id to the hex 32-byte PRF key the two share")


class CPABKeyRequest(Record):
    """A key request (public: every server of the request reads it)."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.CP_AB_KEYREQUEST_VERSION`)")
    id = Field("hex, 16 random bytes drawn by the requester")
    sid = Field("str, the requester's identity; servers require it to be the authenticated one")
    y = Field("the ``eta`` weights, decimal strings")
    attributes = Field("the labels, sorted, without copies")
    servers = Field("the ``t`` distinct server ids, sorted")
    pp_binding = Field("the ``pp_binding`` of the public parameters")
    keyservers = Field("hex digest of the :class:`CPABKeyServers` record")
    digest = Field("hex, 64 bytes: SHAKE-256 of the canonical encoding of the fields above")


class CPABPartialKey(Record):
    """One server's masked partial key for one request: **secret**. Any ``t``
    partial keys of one request are the requester's functional key; send
    them to the authenticated requester only, over a confidential channel,
    and never log or store them."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.CP_AB_PARTIAL_KEY_VERSION`)")
    server = Field("the server id")
    request = Field("hex, the request's digest")
    k1 = Field("2 elements of G2")
    k0 = Field("2 elements of G2")
    k_attr = Field("dict from ``label#copy`` (every copy of every label of the request) to 2 elements of G2")


class KPABKeyServers(Record):
    """The public record of the key servers of one sharing of ``sife/kp_ab_pairing_adaptive``."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.KP_AB_KEYSERVERS_VERSION`)")
    protocol = Field("protocol id (:data:`~pyfe4ai.core.versions.KP_AB_KEYISSUE_PROTOCOL`)")
    pp_binding = Field("the ``pp_binding`` of the public parameters")
    servers = Field("list of the server ids, in the order of their share points")
    points = Field("list of the Shamir share points (ints), one per server")
    tau = Field("int ``tau``: corrupted servers tolerated (the degree of the sharing)")
    quorum = Field("int ``2 tau + 1``: servers per request")
    sharing = Field("``shamir+prss``")
    sharing_id = Field("hex, 16 random bytes drawn at the sharing")


class KPABKeyServerShare(Record):
    """A key server's secret share of ``sife/kp_ab_pairing_adaptive`` (``tau + 1`` of them issue every key)."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.KP_AB_KEYSERVER_SHARE_VERSION`)")
    server = Field("the server id")
    keyservers = Field("hex digest of the :class:`KPABKeyServers` record")
    sharing_id = Field("hex, the ``sharing_id`` of that record")
    b1 = Field("the share of ``f1*``: ``eta + 7`` decimal strings mod ``p``")
    b2 = Field("the share of ``f2*``: ``eta + 7`` decimal strings mod ``p``")
    z3 = Field("the share of ``z f3*``: ``eta + 7`` decimal strings mod ``p``")
    w = Field("the shares of ``s_k h1* + u_k h2*``: ``eta`` rows of ``eta + 3`` decimal strings mod ``p``")
    zh3 = Field("the share of ``z h3*``: ``eta + 3`` decimal strings mod ``p``")
    prss_keys = Field("dict from every ``tau``-set of share points without this server's (sorted, comma-separated) "
                      "to the hex 32-byte PRSS key of the set")
    mask_keys = Field("dict from every other server id to the hex 32-byte PRF key the two share")


class KPABKeyRequest(Record):
    """A key request of ``sife/kp_ab_pairing_adaptive`` (public: every server of the request reads it)."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.KP_AB_KEYREQUEST_VERSION`)")
    id = Field("hex, 16 random bytes drawn by the requester")
    sid = Field("str, the requester's identity; servers require it to be the authenticated one")
    y = Field("the ``eta`` weights, decimal strings")
    policy = Field("the policy, :func:`~pyfe4ai.policy.encoding.canonical_encoding`")
    policy_digest = Field(":func:`~pyfe4ai.policy.encoding.policy_digest` of the policy")
    servers = Field("the ``2 tau + 1`` distinct server ids, sorted")
    pp_binding = Field("the ``pp_binding`` of the public parameters")
    keyservers = Field("hex digest of the :class:`KPABKeyServers` record")
    digest = Field("hex, 64 bytes: SHAKE-256 of the canonical encoding of the fields above")


class KPABPartialKey(Record):
    """One server's masked partial key for one request of ``sife/kp_ab_pairing_adaptive``: **secret**. The
    ``2 tau + 1`` partial keys of one request are the requester's functional key; send them to the authenticated
    requester only, over a confidential channel, and never log or store them."""

    version = Field("format id (:data:`~pyfe4ai.core.versions.KP_AB_PARTIAL_KEY_VERSION`)")
    server = Field("the server id")
    request = Field("hex, the request's digest")
    k_rows = Field("one vector of ``eta + 7`` G2 elements per row of the policy's span program")
    k_ipfe = Field("``eta + 3`` G2 elements")
