"""The serialized objects of the stateless bounded-collusion schemes ``bcfe/gvw12_ristretto255`` and
``bcfe/gvw12_ristretto255_adaptive`` (:mod:`pyfe4ai.schemes.bcfe.gvw12_ristretto255`,
:mod:`pyfe4ai.schemes.bcfe.gvw12_ristretto255_adaptive`): public parameters, functional keys and ciphertexts.

The records are JSON-able dicts. Digests, nonces and the ephemeral keys ``R`` are lowercase hex strings of their
bytes; the larger binary fields (the circuit encoding, the public keys, scalars, packed bits, label ciphertexts,
garbled tables) are base64 strings (RFC 4648, standard alphabet, with padding), read back only in that canonical
form (:func:`pyfe4ai.core.formats.garbled.from_b64`, :func:`~pyfe4ai.core.formats.garbled.from_hex`). Packed bits
are least significant bit first. The pp digest (:func:`pyfe4ai.schemes.bcfe._gvw12.pp_digest`) covers every field
of the public parameters; keys and ciphertexts carry it, and every hash of a ciphertext takes it as an input.

The markers (``bcfe_version``, ``kem``, ``gc``, ``gc_hash``, ``sharing``) have no earlier version: a missing or
unknown one is refused (:func:`pyfe4ai.core.versions.check_gvw12_markers`).
"""

from __future__ import annotations

from pyfe4ai.core.formats.record import Field, Record


class GVW12PublicParameters(Record):
    """The public parameters of a ``bcfe/gvw12_*`` setup: the master public key of ``N`` single-key instances."""

    scheme = Field("the scheme id")
    bcfe_version = Field("int, the format version (:data:`~pyfe4ai.core.versions.GVW12_BCFE_VERSION`)")
    kem = Field("the encryption of the instances: ``\"ristretto255-hashed-elgamal-v1\"`` (key-wire labels, "
                "``gvw12_ristretto255``) or ``\"ristretto255-hashed-elgamal-nc-bit-v1\"`` (bits, non-committing, "
                "``gvw12_ristretto255_adaptive``)")
    gc = Field("the garbling scheme, ``\"half-gates-v1\"``")
    gc_hash = Field("the gate hash, ``\"shake128\"``")
    sharing = Field("the sharing of GVW12 Sec. 5, ``\"gvw12-bgw-gf2k-v1\"``")
    label_bits = Field("int, the label length in bits (128)")
    data_wires = Field("``\"hardwired\"`` (shares known to the garbler) or ``\"labels\"`` (as input labels)")
    circuit = Field("the circuit description (:meth:`~pyfe4ai.circuits.library.ParamCircuit.describe`)")
    circuit_encoding = Field("base64, the ``CIRC v1`` encoding of ``C``")
    circuit_digest = Field("hex, :meth:`~pyfe4ai.circuits.circuit.Circuit.digest` of ``C``")
    q = Field("int, the collusion bound")
    stat_param = Field("int, sigma: the combinatorial events fail with probability at most ``2^-sigma``")
    degree = Field("int, ``D``, the data degree of ``C``")
    field_bits = Field("int, ``k``: the shares are in ``GF(2^k)``")
    n_instances = Field("int, ``N``")
    threshold = Field("int, ``t``, the degree of the data shares")
    gamma_size = Field("int, ``D t + 1``, the instances of a key")
    zero_shares = Field("int, ``S``, the zero-sharings per output")
    delta_size = Field("int, ``v``, the zero-sharings of a key")
    table_points = Field("int, the public keys of one instance")
    pks = Field("base64, ``32 * table_points * N`` bytes: the tables of the instances in order")
    setup_nonce = Field("hex, 32 random bytes drawn by ``setup()``")
    pp_digest = Field("hex, the digest of all the fields above")


class GVW12Key(Record):
    """A functional key: the sets of GVW12 Sec. 5 and one single-key key per instance of ``Gamma``. Its holder
    knows ``w``."""

    scheme = Field("the scheme id")
    bcfe_version = Field("int, the format version")
    pp_digest = Field("hex, the setup the key belongs to")
    circuit_digest = Field("hex")
    w = Field("base64, the ``m`` key bits packed; secret")
    gamma = Field("list of ints, ``Gamma``: the instances of the key, increasing")
    delta = Field("list of ints, ``Delta``: its zero-sharings, increasing")
    r_bits = Field("base64: the random bits of Sec. 4.1 of every instance of ``Gamma`` (``gvw12_ristretto255_"
                   "adaptive``), each instance's padded to a byte; empty for ``gvw12_ristretto255``")
    scalars = Field("base64, the revealed secret keys of every instance of ``Gamma``, 32 bytes each, canonical "
                    "little-endian; secret")


class GVW12ComponentNA(Record):
    """The part of a ``bcfe/gvw12_ristretto255`` ciphertext for one instance (as a slot of
    ``bcfe/gc_ristretto255``)."""

    instance = Field("int")
    R = Field("hex, the ephemeral key ``r B``")
    label_cts = Field("base64, ``16 (2m' + 1)`` bytes")
    tables = Field("base64, 16 bytes per table entry")
    decode = Field("base64, the decoding bits packed")
    data_active = Field("base64, the data labels (``data_wires = \"labels\"``), else empty")


class GVW12ComponentAD(Record):
    """The part of a ``bcfe/gvw12_ristretto255_adaptive`` ciphertext for one instance."""

    instance = Field("int")
    R = Field("hex, the ephemeral key ``r B``")
    u0 = Field("base64, the bits of ``U_0`` encrypted under both sides, packed (position ``2p + side``)")
    labels = Field("base64, both labels of every key bit, every bit encrypted under both sides, packed")


class GVW12Ciphertext(Record):
    """A ciphertext: one component per instance, in order."""

    scheme = Field("the scheme id")
    bcfe_version = Field("int, the format version")
    pp_digest = Field("hex, the public parameters it was made with")
    circuit_digest = Field("hex")
    ct_nonce = Field("hex, 16 random bytes drawn for this ciphertext")
    components = Field("list of component dicts, instance ``0 .. N - 1`` in order")
