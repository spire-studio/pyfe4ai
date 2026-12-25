"""The key generator and crypto classes shared by ``bcfe/gvw12_ristretto255`` and
``bcfe/gvw12_ristretto255_adaptive`` (the construction: :mod:`pyfe4ai.schemes.bcfe._gvw12`; the claims: the
scheme modules).

**State.** The authority is stateless in the sense of GVW12: after :meth:`GVW12KeyGeneratorBase.setup` it holds a
32-byte master seed (every secret key of every instance is derived from it,
:func:`~pyfe4ai.schemes.bcfe._gvw12.instance_scalar`) and a 32-byte PRF key, and issuing a key writes nothing. Both live in ``<cache_dir>/authority/
bcfe-gvw12/<pp digest, hex>/msk.json`` (mode ``0o600``) beside ``pp.json``, written and read with the slot store's
file checks (:func:`~pyfe4ai.schemes.common.slots.write_json_file`,
:func:`~pyfe4ai.schemes.common.slots.read_json_file`); :meth:`GVW12KeyGeneratorBase.open` resumes a setup from its directory.

**Sizes are checked before anything is drawn.** The constructor computes the data degree of the circuit, the
parameters and the exact sizes (:meth:`~pyfe4ai.schemes.bcfe._gvw12.Geometry.sizes`) and refuses, with
:class:`~pyfe4ai.core.exceptions.FEValidationError` naming the numbers, a degree above 16, or a public key,
ciphertext or key above ``max_bytes``, or a setup, encryption or decryption above ``max_group_ops``
variable-base scalar multiplications (:meth:`GVW12KeyGeneratorBase.estimate` gives the same numbers).

**Test randomness.** As ``bcfe/gc_ristretto255``: :meth:`GVW12KeyGeneratorBase.setup` and
:meth:`GVW12CryptoBase.encrypt` refuse while ``pyfe4ai.backend._random_override`` is set; the tests of fixed randomness call
:func:`encrypt_with`.
"""

from __future__ import annotations

import hmac
import os

from pyfe4ai import backend
from pyfe4ai.circuits import Circuit, DataLayout, KeyLayout, OutputLayout, ParamCircuit
from pyfe4ai.core import profiles, versions
from pyfe4ai.core.circuit_base import CircuitFEAbsCrypto, CircuitFEAbsKeyGenerator
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats.garbled import b64, from_b64, from_hex
from pyfe4ai.core.formats.gvw12 import (GVW12Ciphertext, GVW12ComponentAD, GVW12ComponentNA, GVW12Key,
                                        GVW12PublicParameters)
from pyfe4ai.primitives import garbling
from pyfe4ai.primitives.groups import ec_group as eg
from pyfe4ai.primitives.groups import ristretto255 as r255
from pyfe4ai.schemes.bcfe import _gvw12 as core
from pyfe4ai.schemes.common.slots import read_json_file, sync_directory, write_json_file

DATA_WIRES = (garbling.MODE_HARDWIRED, garbling.MODE_LABELS)
DEFAULT_Q = 2
DEFAULT_SIGMA_TOY = 40
DEFAULT_SIGMA_STANDARD = 128
DEFAULT_MAX_BYTES = 256 * 2 ** 20
DEFAULT_MAX_GROUP_OPS = 2 ** 24
MSK_FILE = "msk.json"
PP_FILE = "pp.json"
AUTHORITY_FORMAT = "pyfe4ai-bcfe-gvw12-authority"
AUTHORITY_FIELDS = ("format", "format_version", "scheme", "pp_digest", "msk_seed", "prf_key", "security_profile",
                    "sec_param", "max_bytes", "max_group_ops")
_PP_MARKERS = ("bcfe_version", "kem", "gc", "gc_hash", "sharing")
_KEY_CHECKS_KEPT = 64


def _int_option(value, lo: int, hi: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise FEValidationError("{} must be an int in [{}, {}], got {!r}".format(what, lo, hi, value))
    return value


class ParsedPublicParameters:
    """Checked public parameters (:func:`parse_pp`): the record, the circuit with its layouts, the parameters, the geometry, the
    public keys and the digest."""

    __slots__ = ("record", "circuit", "params", "geo", "pks", "digest", "circuit_digest", "scheme")

    def table(self, instance: int) -> bytes:
        size = core.POINT * self.geo.table_points
        return self.pks[size * instance:size * (instance + 1)]


def parse_pp(record, scheme: str, kind: str, error=FEValidationError, what: str = "the public parameters") -> ParsedPublicParameters:
    """Check public parameters fail closed: exactly the fields of
    :class:`~pyfe4ai.core.formats.gvw12.GVW12PublicParameters`, the markers, the scheme, the circuit (its encoding, digest and description), its data
    degree, the parameters (:func:`~pyfe4ai.schemes.bcfe._gvw12.check_parameters`: both bounds exactly), the
    table size and the pp digest.

    Raises:
        FEValidationError: For anything else (the class given as *error*).
    """
    if not isinstance(record, dict) or set(record) != set(GVW12PublicParameters.FIELDS):
        raise error("{} must be a dict with exactly the fields {}".format(what, ", ".join(GVW12PublicParameters.FIELDS)))
    versions.check_gvw12_markers(record, _PP_MARKERS, scheme, error, what)
    if record["scheme"] != scheme:
        raise error("{} are not of {}".format(what, scheme))
    try:
        if record["label_bits"] != core.LABEL_BITS or type(record["label_bits"]) is not int:
            raise ValueError("label_bits must be 128")
        if record["data_wires"] not in DATA_WIRES:
            raise ValueError("unknown data_wires")
        circuit = Circuit.decode(from_b64(record["circuit_encoding"], "circuit_encoding"))
        circuit_digest = circuit.digest()
        if from_hex(record["circuit_digest"], "circuit_digest", core.DIGEST_BYTES) != circuit_digest:
            raise ValueError("circuit_digest is not the digest of circuit_encoding")
        desc = record["circuit"]
        if not isinstance(desc, dict) or set(desc) != {"name", "params", "circuit", "key_layout", "data_layout",
                                                       "output_layout"}:
            raise ValueError("circuit is not a circuit description")
        pc = ParamCircuit(desc["name"], desc["params"], circuit, KeyLayout.from_dict(desc["key_layout"]),
                          DataLayout.from_dict(desc["data_layout"]), OutputLayout.from_dict(desc["output_layout"]))
        if pc.describe() != desc:
            raise ValueError("the circuit description does not match the circuit")
        ints = {}
        for name in ("q", "stat_param", "degree", "field_bits", "n_instances", "threshold", "gamma_size",
                     "zero_shares", "delta_size", "table_points"):
            value = record[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("{} must be an int".format(name))
            ints[name] = value
        degree = core.data_degree(circuit)
        if degree > core.MAX_DEGREE or degree != ints["degree"]:
            raise ValueError("degree is not the data degree of the circuit (at most {})".format(core.MAX_DEGREE))
        params = core.Parameters(ints["q"], ints["stat_param"], ints["degree"], ints["threshold"],
                                 ints["n_instances"], ints["gamma_size"], ints["zero_shares"], ints["delta_size"],
                                 ints["field_bits"])
        core.check_parameters(params)
        geo = core.Geometry(circuit, params, record["data_wires"], kind)
        if ints["table_points"] != geo.table_points:
            raise ValueError("table_points does not match the circuit and the parameters")
        pks = from_b64(record["pks"], "pks", core.POINT * geo.table_points * params.n_instances)
        nonce = from_hex(record["setup_nonce"], "setup_nonce", core.DIGEST_BYTES)
        fields = dict(record)
        fields["circuit_encoding"] = circuit.encode()
        fields["setup_nonce"] = nonce
        digest = core.pp_digest(fields, pks)
        if not hmac.compare_digest(from_hex(record["pp_digest"], "pp_digest", core.DIGEST_BYTES), digest):
            raise ValueError("pp_digest does not match the public parameters")
    except (ValueError, TypeError, KeyError, FEValidationError) as exc:
        raise error("{}: {}".format(what, exc)) from None
    out = ParsedPublicParameters()
    out.record, out.circuit, out.params, out.geo, out.pks = record, pc, params, geo, pks
    out.digest, out.circuit_digest, out.scheme = digest, circuit_digest, scheme
    return out


def _w_packed(pp: ParsedPublicParameters, w) -> tuple:
    bits = pp.circuit.key_layout.encode(w)  # FEValidationError: names the field, never the value
    return bits, garbling.pack_bits(bits, pp.geo.m)


def _point_ok(pp: ParsedPublicParameters, instance: int, position: int, scalar: int) -> bool:
    table = pp.table(instance)
    want = table[core.POINT * position:core.POINT * (position + 1)]
    return hmac.compare_digest(eg._b(backend.ops().r255_mul_base(scalar)), want)


def encrypt_with(pp: ParsedPublicParameters, x_bits: list, rand) -> dict:
    """A ciphertext of the data bits *x_bits*: the 16-byte ``ct_nonce`` and the share coefficients
    (:func:`~pyfe4ai.schemes.bcfe._gvw12.make_shares`) from ``rand(n)``, in that order; every instance through its
    backend operation (``bcfe_encrypt_slot`` or ``bcfe_nc_encrypt_instance``), which draws the instance's seed
    itself (the operating system, or the tests' hook). :meth:`GVW12CryptoBase.encrypt` passes the operating
    system's CSPRNG; the known-answer tests a fixed stream, with the hook set."""
    geo = pp.geo
    ct_nonce = rand(core.NONCE_BYTES)
    shares = core.make_shares(x_bits, geo, rand)
    ops = backend.ops()
    comps = []
    for i, x_packed in enumerate(shares):
        if geo.kind == core.KIND_SS10:
            c = ops.bcfe_encrypt_slot(geo.garbled_encoding, geo.data_wires, pp.digest, ct_nonce, i, x_packed,
                                      pp.table(i))
            comps.append(GVW12ComponentNA.new(
                instance=i, R=bytes(c["R"]).hex(), label_cts=b64(c["label_cts"]), tables=b64(c["tables"]),
                decode=b64(c["decode"]), data_active=b64(c["data_active"])).to_dict())
        else:
            c = ops.bcfe_nc_encrypt_instance(geo.garbled_encoding, geo.data_wires, pp.digest, ct_nonce, i, x_packed,
                                             pp.table(i))
            comps.append(GVW12ComponentAD.new(instance=i, R=bytes(c["R"]).hex(), u0=b64(c["u0"]),
                                              labels=b64(c["labels"])).to_dict())
    return GVW12Ciphertext.new(
        scheme=pp.scheme, bcfe_version=versions.GVW12_BCFE_VERSION, pp_digest=pp.digest.hex(),
        circuit_digest=pp.circuit_digest.hex(), ct_nonce=ct_nonce.hex(), components=comps).to_dict()


class GVW12KeyGeneratorBase(CircuitFEAbsKeyGenerator):
    """The authority of a ``bcfe/gvw12_*`` scheme (see the scheme module)."""

    SCHEME_ID = ""
    KIND = ""
    KEM = ""

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config)
        circuit = config.get("circuit")
        if circuit is None:
            raise FEConfigError("{} needs a circuit: config['circuit'] = a pyfe4ai.circuits.ParamCircuit".format(
                self.SCHEME_ID))
        if not isinstance(circuit, ParamCircuit):
            raise FEValidationError("circuit must be a pyfe4ai.circuits.ParamCircuit")
        self.circuit = circuit
        self.q = _int_option(config.get("q", DEFAULT_Q), 1, core.MAX_Q, "q")
        standard = self.security_profile == profiles.STANDARD
        sigma = config.get("stat_param")
        if sigma is None:
            sigma = DEFAULT_SIGMA_STANDARD if standard else DEFAULT_SIGMA_TOY
        self.stat_param = _int_option(sigma, DEFAULT_SIGMA_STANDARD if standard else 1, core.MAX_SIGMA,
                                      "stat_param" + (" under the 'standard' profile" if standard else ""))
        data_wires = config.get("data_wires", garbling.MODE_HARDWIRED)
        if data_wires not in DATA_WIRES or not isinstance(data_wires, str):
            raise FEValidationError("data_wires must be one of {}, got {!r}".format(DATA_WIRES, data_wires))
        self.data_wires = data_wires
        self.max_bytes = _int_option(config.get("max_bytes", DEFAULT_MAX_BYTES), 1, 1 << 40, "max_bytes")
        self.max_group_ops = _int_option(config.get("max_group_ops", DEFAULT_MAX_GROUP_OPS), 1, 1 << 40,
                                         "max_group_ops")
        degree = core.data_degree(circuit.circuit)
        if degree > core.MAX_DEGREE:
            raise FEValidationError(
                "{}: the circuit has a data degree above {} (GVW12 Sec. 5 covers circuits of bounded degree in the "
                "data; general circuits need its Sec. 6, which this prototype does not implement)".format(
                    self.SCHEME_ID, core.MAX_DEGREE))
        self.params = core.choose_parameters(self.q, degree, self.stat_param)
        self.geometry = core.Geometry(circuit.circuit, self.params, self.data_wires, self.KIND)
        sizes = self.geometry.sizes()
        for name in ("public_key_bytes", "ciphertext_bytes", "key_bytes"):
            if sizes[name] > self.max_bytes:
                raise FEValidationError(
                    "{}: {} = {} for q = {}, stat_param = {}, data degree {} ({} instances) exceeds max_bytes = {}; "
                    "use a smaller circuit, q or stat_param, or raise max_bytes".format(
                        self.SCHEME_ID, name, sizes[name], self.q, self.stat_param, degree,
                        self.params.n_instances, self.max_bytes))
        for name in ("setup_group_ops", "encrypt_group_ops", "decrypt_group_ops"):
            if sizes[name] > self.max_group_ops:
                raise FEValidationError(
                    "{}: {} = {} scalar multiplications for q = {}, stat_param = {}, data degree {} ({} instances) "
                    "exceeds max_group_ops = {}; use a smaller circuit, q or stat_param, or raise max_group_ops".format(
                        self.SCHEME_ID, name, sizes[name], self.q, self.stat_param, degree,
                        self.params.n_instances, self.max_group_ops))
        self._pp = None
        self._msk = None
        self._dir = None

    def __repr__(self) -> str:
        return "{}(q={}, stat_param={}, n_instances={}, set up={})".format(
            type(self).__name__, self.q, self.stat_param, self.params.n_instances, self._pp is not None)

    def estimate(self) -> dict:
        """The parameters and the exact sizes of this setting (bytes, variable-base scalar multiplications), before
        or after :meth:`setup`."""
        out = self.params.as_dict()
        out.update(self.geometry.sizes())
        return out

    @property
    def directory(self):
        """The directory of the setup (``None`` before :meth:`setup`)."""
        return self._dir

    def setup(self) -> None:
        """Draw the master seed, the PRF key and the setup nonce, derive the ``N`` instance tables, write ``pp.json``
        and ``msk.json``.

        Raises:
            FESchemeError: While ``pyfe4ai.backend._random_override`` is set.
        """
        core.refuse_test_randomness()
        self._setup_with(os.urandom(32), os.urandom(32), os.urandom(32))

    def _setup_with(self, msk_seed: bytes, prf_key: bytes, nonce: bytes) -> None:
        """:meth:`setup` with the given master seed, PRF key and setup nonce (the known-answer tests)."""
        record = self._public_record(msk_seed, nonce)
        pp = parse_pp(record, self.SCHEME_ID, self.KIND, FEConfigError, "the new public parameters")
        parent = os.path.join(self.config_folder, "bcfe-gvw12")
        os.makedirs(parent, exist_ok=True)
        directory = os.path.join(parent, pp.digest.hex())
        os.mkdir(directory, 0o700)
        sync_directory(parent)
        write_json_file(directory, PP_FILE, record, 0o644)
        write_json_file(directory, MSK_FILE, {
            "format": AUTHORITY_FORMAT, "format_version": 1, "scheme": self.SCHEME_ID, "pp_digest": pp.digest.hex(),
            "msk_seed": msk_seed.hex(), "prf_key": prf_key.hex(), "security_profile": self.security_profile,
            "sec_param": self.sec_param, "max_bytes": self.max_bytes, "max_group_ops": self.max_group_ops,
        }, 0o600)
        self._pp, self._msk, self._dir = pp, (msk_seed, prf_key), directory

    def _public_record(self, msk_seed: bytes, nonce: bytes) -> dict:
        geo, p = self.geometry, self.params
        pks = b"".join(core.table_of(msk_seed, i, geo.table_points) for i in range(p.n_instances))
        circuit = self.circuit.circuit
        fields = dict(
            scheme=self.SCHEME_ID, bcfe_version=versions.GVW12_BCFE_VERSION, kem=self.KEM, gc=versions.BCFE_GC,
            gc_hash=versions.BCFE_GC_HASH, sharing=versions.GVW12_SHARING, label_bits=core.LABEL_BITS,
            data_wires=self.data_wires, circuit=self.circuit.describe(), circuit_encoding=circuit.encode(),
            circuit_digest=circuit.digest().hex(), q=p.q, stat_param=p.sigma, degree=p.degree,
            field_bits=p.field_bits, n_instances=p.n_instances, threshold=p.t, gamma_size=p.gamma_size,
            zero_shares=p.zero_shares, delta_size=p.delta_size, table_points=geo.table_points, setup_nonce=nonce,
        )
        digest = core.pp_digest(fields, pks)
        fields.update(circuit_encoding=b64(fields["circuit_encoding"]), setup_nonce=nonce.hex(), pks=b64(pks),
                      pp_digest=digest.hex())
        return GVW12PublicParameters.new(**fields).to_dict()

    @classmethod
    def open(cls, directory) -> "GVW12KeyGeneratorBase":
        """Resume the setup in *directory* (a :attr:`directory` of an earlier :meth:`setup`).

        Raises:
            FEConfigError: If the directory holds no setup of this scheme, or its files are unreadable or do not
                match each other.
        """
        directory = os.path.abspath(os.fspath(directory))
        record = read_json_file(os.path.join(directory, PP_FILE), private=False)
        data = read_json_file(os.path.join(directory, MSK_FILE), private=True)
        if record is None or data is None:
            raise FEConfigError("{} holds no {} setup".format(directory, cls.SCHEME_ID))
        pp = parse_pp(record, cls.SCHEME_ID, cls.KIND, FEConfigError, "{} of {}".format(PP_FILE, directory))
        what = "{} of {}".format(MSK_FILE, directory)
        if set(data) != set(AUTHORITY_FIELDS) or data["format"] != AUTHORITY_FORMAT or data["format_version"] != 1 \
                or data["scheme"] != cls.SCHEME_ID:
            raise FEConfigError("{} is not the master key of a {} setup".format(what, cls.SCHEME_ID))
        try:
            if from_hex(data["pp_digest"], "pp_digest", 32) != pp.digest:
                raise ValueError("it belongs to other public parameters")
            msk_seed = from_hex(data["msk_seed"], "msk_seed", 32)
            prf_key = from_hex(data["prf_key"], "prf_key", 32)
        except ValueError as exc:
            raise FEConfigError("{}: {}".format(what, exc)) from None
        if core.table_of(msk_seed, 0, pp.geo.table_points) != pp.table(0):
            raise FEConfigError("{}: its master seed does not derive the public keys".format(what))
        config = {
            "circuit": pp.circuit, "q": pp.params.q, "stat_param": pp.params.sigma,
            "data_wires": pp.geo.data_wires, "security_profile": data["security_profile"],
            "sec_param": data["sec_param"], "max_bytes": data["max_bytes"], "max_group_ops": data["max_group_ops"],
            "cache_dir": os.path.dirname(os.path.dirname(os.path.dirname(directory))),
        }
        try:
            kg = cls(config)
        except (FEValidationError, FEConfigError) as exc:
            raise FEConfigError("{} does not hold the options of a {} authority: {}".format(
                what, cls.SCHEME_ID, exc)) from None
        if kg.params != pp.params:
            raise FEConfigError("{}: the parameters do not follow from the recorded options".format(what))
        kg._pp, kg._msk, kg._dir = pp, (msk_seed, prf_key), directory
        return kg

    def _require_setup(self) -> ParsedPublicParameters:
        if self._pp is None:
            raise FESchemeError("call setup() (or open a setup) first")
        return self._pp

    def get_public_parameters(self) -> dict:
        """The public parameters (they never change after :meth:`setup`)."""
        return self._require_setup().record

    def issue_key(self, w) -> dict:
        """The key for the key values *w* (a dict by field name of the key layout): ``Gamma``, ``Delta`` and the
        instance keys, all derived from ``w`` with the PRF key, so the same ``w`` always gets the same key, byte for
        byte. Nothing is written.

        Raises:
            FEValidationError: For values that the key layout refuses.
            FESchemeError: Before :meth:`setup`.
        """
        pp = self._require_setup()
        msk_seed, prf_key = self._msk
        geo, p = pp.geo, pp.params
        bits, w_packed = _w_packed(pp, w)
        gamma, delta = core.key_sets(prf_key, pp.digest, w_packed, p)
        kappa = core.key_bits_of(bits, delta, p.zero_shares)
        scalars = []
        r_blob = b""
        for i in gamma:
            if self.KIND == core.KIND_SS10:
                positions = [2 * j + kappa[j] for j in range(geo.m_key)] + [2 * geo.m_key]
            else:
                count = geo.u0_bits + core.LABEL_BITS * geo.m_key
                r_bits = core.gvw12_r_bits(prf_key, pp.digest, w_packed, i, count)
                r_blob += garbling.pack_bits(r_bits + [0] * (-count % 8), count + (-count % 8))
                positions = core.gvw12_key_positions(geo, kappa, r_bits)
            scalars.extend(core.instance_scalar(msk_seed, i, pos) for pos in positions)
        return GVW12Key.new(
            scheme=self.SCHEME_ID, bcfe_version=versions.GVW12_BCFE_VERSION, pp_digest=pp.digest.hex(),
            circuit_digest=pp.circuit_digest.hex(), w=b64(w_packed), gamma=gamma, delta=delta, r_bits=b64(r_blob),
            scalars=b64(b"".join(s.to_bytes(core.SCALAR, "little") for s in scalars))).to_dict()


class GVW12CryptoBase(CircuitFEAbsCrypto):
    """The encryptor and decryptor of a ``bcfe/gvw12_*`` scheme, built from ``{"keys": {"pp": public
    parameters}}``."""

    SCHEME_ID = ""
    KIND = ""

    def __init__(self, config: dict, **kwargs) -> None:
        super().__init__(config)
        self._parsed = None
        self._key_checks = {}

    def _pp(self) -> ParsedPublicParameters:
        if self._parsed is None:
            self._parsed = parse_pp(self.keys["pp"], self.SCHEME_ID, self.KIND)
        return self._parsed

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_parsed"], state["_key_checks"] = None, {}
        return state

    def encrypt(self, x, **kwargs) -> dict:
        """A ciphertext of the data values *x* (a dict by field name of the data layout) to every instance.

        Raises:
            FEValidationError: For values that the data layout refuses, or public parameters that do not check.
            FESchemeError: While ``pyfe4ai.backend._random_override`` is set.
        """
        if kwargs:
            raise FEValidationError("encrypt takes no options: {}".format(", ".join(sorted(kwargs))))
        core.refuse_test_randomness()
        pp = self._pp()
        bits = pp.circuit.data_layout.encode(x)
        return encrypt_with(pp, bits, os.urandom)

    def _parse_key(self, pp: ParsedPublicParameters, key) -> tuple:
        what = "the key"
        if not isinstance(key, dict) or set(key) != set(GVW12Key.FIELDS):
            raise FEKeyError("the key must be a dict with exactly the fields {}".format(", ".join(GVW12Key.FIELDS)))
        versions.check_gvw12_markers(key, ("bcfe_version",), self.SCHEME_ID, FEKeyError, what)
        if key["scheme"] != self.SCHEME_ID:
            raise FEKeyError("the key is not of {}".format(self.SCHEME_ID))
        geo, p = pp.geo, pp.params
        try:
            if from_hex(key["pp_digest"], "pp_digest", 32) != pp.digest:
                raise ValueError("the key belongs to other public parameters")
            if from_hex(key["circuit_digest"], "circuit_digest", 32) != pp.circuit_digest:
                raise ValueError("circuit_digest does not match")
            w_packed = from_b64(key["w"], "w", (geo.m + 7) // 8)
            w_bits = garbling.unpack_bits(w_packed, geo.m)
            gamma, delta = key["gamma"], key["delta"]
            for name, value, bound, size in (("gamma", gamma, p.n_instances, p.gamma_size),
                                             ("delta", delta, p.zero_shares, p.delta_size)):
                if (not isinstance(value, list) or len(value) != size
                        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
                        or value != sorted(set(value)) or value[0] < 0 or value[-1] >= bound):
                    raise ValueError("{} must be {} increasing ints in [0, {})".format(name, size, bound))
            if self.KIND == core.KIND_SS10:
                per = geo.m_key + 1
                r_blob = from_b64(key["r_bits"], "r_bits", 0)
                r_per = 0
            else:
                per = geo.u0_bits + core.LABEL_BITS * geo.m_key
                r_per = (per + 7) // 8
                r_blob = from_b64(key["r_bits"], "r_bits", r_per * p.gamma_size)
            raw = from_b64(key["scalars"], "scalars", core.SCALAR * per * p.gamma_size)
            scalars = [int.from_bytes(raw[core.SCALAR * k:core.SCALAR * (k + 1)], "little") for k in
                       range(per * p.gamma_size)]
            if any(s >= r255.L for s in scalars):
                raise ValueError("a scalar is not canonical")
        except ValueError as exc:
            raise FEKeyError("the key: {}".format(exc)) from None
        kappa = core.key_bits_of(w_bits, delta, p.zero_shares)
        inst = []
        for idx, i in enumerate(gamma):
            s = scalars[idx * per:(idx + 1) * per]
            r_bits = garbling.unpack_bits(r_blob[idx * r_per:(idx + 1) * r_per], 8 * r_per)[:per] if r_per else []
            inst.append((i, s, r_bits))
        self._check_key(pp, key, kappa, inst)
        return gamma, kappa, inst

    def _check_key(self, pp: ParsedPublicParameters, key: dict, kappa: list, inst: list) -> None:
        """Every revealed scalar ``s`` must be the secret key of its table position (``s B`` equal to the point):
        a damaged key would otherwise decrypt to a wrong value without an error. The verdict is kept per key."""
        tag = hmac.new(pp.digest, repr(sorted(key.items())).encode("utf-8"), "sha256").digest()
        verdict = self._key_checks.get(tag)
        if verdict is None:
            geo = pp.geo
            ok = True
            for i, s, r_bits in inst:
                if self.KIND == core.KIND_SS10:
                    positions = [2 * j + kappa[j] for j in range(geo.m_key)] + [2 * geo.m_key]
                else:
                    positions = core.gvw12_key_positions(geo, kappa, r_bits)
                for pos, scalar in zip(positions, s):
                    ok &= _point_ok(pp, i, pos, scalar)
            verdict = ok
            if len(self._key_checks) >= _KEY_CHECKS_KEPT:
                self._key_checks.clear()
            self._key_checks[tag] = verdict
        if not verdict:
            raise FESchemeError(core.DECRYPTION_FAILED)

    def _parse_ct(self, pp: ParsedPublicParameters, ct) -> tuple:
        what = "the ciphertext"
        if not isinstance(ct, dict) or set(ct) != set(GVW12Ciphertext.FIELDS):
            raise FEValidationError("the ciphertext must be a dict with exactly the fields {}".format(
                ", ".join(GVW12Ciphertext.FIELDS)))
        versions.check_gvw12_markers(ct, ("bcfe_version",), self.SCHEME_ID, FEValidationError, what)
        if ct["scheme"] != self.SCHEME_ID:
            raise FEValidationError("the ciphertext is not of {}".format(self.SCHEME_ID))
        try:
            if from_hex(ct["pp_digest"], "pp_digest", 32) != pp.digest:
                raise ValueError("it was made with other public parameters")
            if from_hex(ct["circuit_digest"], "circuit_digest", 32) != pp.circuit_digest:
                raise ValueError("circuit_digest does not match")
            nonce = from_hex(ct["ct_nonce"], "ct_nonce", core.NONCE_BYTES)
            comps = ct["components"]
            if not isinstance(comps, list) or len(comps) != pp.params.n_instances:
                raise ValueError("components must be a list of {} components".format(pp.params.n_instances))
            klass = GVW12ComponentNA if self.KIND == core.KIND_SS10 else GVW12ComponentAD
            for i, comp in enumerate(comps):
                if not isinstance(comp, dict) or set(comp) != set(klass.FIELDS) or comp["instance"] != i \
                        or type(comp["instance"]) is not int:
                    raise ValueError("component {} is not the component of instance {}".format(i, i))
        except ValueError as exc:
            raise FEValidationError("{}: {}".format(what, exc)) from None
        return nonce, comps

    def _decrypt_component(self, pp: ParsedPublicParameters, nonce: bytes, comp: dict, kappa: list, i: int, s: list,
                           r_bits: list) -> bytes:
        geo = pp.geo
        R = from_hex(comp["R"], "R", core.POINT)
        if self.KIND == core.KIND_SS10:
            scalars = b"".join(v.to_bytes(core.SCALAR, "little") for v in s)
            kappa_packed = garbling.pack_bits(kappa, geo.m_key)
            return backend.ops().bcfe_decrypt_slot(
                geo.garbled_encoding, geo.data_wires, pp.digest, nonce, i, R, from_b64(comp["label_cts"], "label_cts"),
                from_b64(comp["tables"], "tables"), from_b64(comp["decode"], "decode"),
                from_b64(comp["data_active"], "data_active"), scalars, kappa_packed)
        n_u0, n_lab = 2 * geo.u0_bits, 4 * core.LABEL_BITS * geo.m_key
        return backend.ops().bcfe_nc_decrypt_instance(
            geo.garbled_encoding, geo.data_wires, pp.digest, nonce, i, R, from_b64(comp["u0"], "u0", (n_u0 + 7) // 8),
            from_b64(comp["labels"], "labels", (n_lab + 7) // 8), kappa, r_bits, s)

    def decrypt(self, ct: dict, key: dict, **kwargs) -> dict:
        """``C(w, x)`` (decoded by the output layout) from a ciphertext of ``x`` and a key for ``w``: the instances
        of the key's ``Gamma``, then interpolation at 0.

        Raises:
            FEValidationError: For a malformed ciphertext or one of other public parameters.
            FEKeyError: For a malformed key or one of other public parameters.
            FESchemeError: :data:`~pyfe4ai.schemes.bcfe._gvw12.DECRYPTION_FAILED` for every failure inside a
                component, a key that does not match the public keys, or an interpolated value that is not a bit.
        """
        if kwargs:
            raise FEValidationError("decrypt takes no options: {}".format(", ".join(sorted(kwargs))))
        pp = self._pp()
        nonce, comps = self._parse_ct(pp, ct)
        gamma, kappa, inst = self._parse_key(pp, key)
        outs = []
        for i, s, r_bits in inst:
            try:
                outs.append(self._decrypt_component(pp, nonce, comps[i], kappa, i, s, r_bits))
            except (ValueError, TypeError):
                raise FESchemeError(core.DECRYPTION_FAILED) from None
        bits = core.interpolate_outputs(pp.geo, gamma, outs)
        if bits is None:
            raise FESchemeError(core.DECRYPTION_FAILED)
        return pp.circuit.output_layout.decode(bits)
