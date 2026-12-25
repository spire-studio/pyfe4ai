"""``bcfe/gc_mlkem``: ``bcfe/gc_ristretto255`` with the hybrid label KEM (ristretto255 hashed ElGamal and
ML-KEM-768, :mod:`pyfe4ai.primitives.bcfe_hybrid_kem`).

* ML-KEM-768: the Python reference (:mod:`pyfe4ai.primitives.mlkem`) and the native one (the ``ml-kem`` crate)
  agree with vectors made by OpenSSL 4.0.3 (key from seed, decapsulation of OpenSSL's ciphertext) and with each
  other on random inputs, the implicit rejection included; the modulus check of FIPS 203; the uniform keys of the
  unselected positions pass it and are deterministic.
* The hybrid slot operations give the same bytes in both backends for the same randomness.
* The scheme end to end (h1, h2, both data-wire modes, both backends), the sizes of entries, secrets and label
  ciphertexts; both halves of a secret are needed to open a label (the combiner); the holder's entries are
  checked (identity point, ML-KEM key failing the modulus check, duplicates); CheckAuth recomputes both halves of
  the unselected entries; records of ``bcfe/gc_ristretto255`` and of ``bcfe/gc_mlkem`` are not mixed; the signed
  slot list and the pinned key work as in ``bcfe/gc_ristretto255``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os

import pytest

import pyfe4ai
from pyfe4ai import backend as native_backend
from pyfe4ai import circuits
from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.formats import garbled
from pyfe4ai.primitives import bcfe_hybrid_kem as hk
from pyfe4ai.primitives import bcfe_kem, garbling, mlkem
from pyfe4ai.schemes.bcfe import BCFEGCMLKEM, BCFEGCMLKEMKeyGenerator
from pyfe4ai.schemes.bcfe import gc_mlkem, gc_ristretto255

SCHEME = "bcfe/gc_mlkem"
SMALL = circuits.linear_threshold(n=2, bw=2, bx=2)
W = {"weights": [1, -1], "bias": 1}
KAT = os.path.join(os.path.dirname(__file__), "kat", "mlkem768_openssl.json")


@pytest.fixture(params=["python", "native"])
def backend_name(request):
    try:
        with native_backend.backend(request.param):
            yield request.param
    except ImportError:
        pytest.skip("the native extension is not built")


def _both():
    try:
        with native_backend.backend("native"):
            native = native_backend.ops()
    except ImportError:
        pytest.skip("the native extension is not built")
    with native_backend.backend("python"):
        python = native_backend.ops()
    return python, native


def make(tmp_path, **options):
    kg, crypto = pyfe4ai.create(SCHEME, circuit=SMALL, cache_dir=str(tmp_path), **options)
    kg.setup()
    return kg, crypto


# ---------------------------------------------------------------------------
# ML-KEM-768


def test_the_openssl_vectors(backend_name):
    ops = native_backend.ops()
    with open(KAT) as f:
        vectors = json.load(f)["vectors"]
    for v in vectors:
        seed = bytes.fromhex(v["seed"])
        assert ops.mlkem768_keygen(seed).hex() == v["ek"]
        assert ops.mlkem768_decaps(seed, bytes.fromhex(v["ct"])).hex() == v["ss"]
        ek, dk = mlkem.keygen_internal(seed)
        assert ek.hex() == v["ek"] and len(dk) == mlkem.DK_BYTES


def test_python_and_native_ml_kem_agree():
    python, native = _both()
    for i in range(12):
        seed, m = hashlib.shake_256(b"seed %d" % i).digest(64), hashlib.sha256(b"m %d" % i).digest()
        ek = python.mlkem768_keygen(seed)
        assert native.mlkem768_keygen(seed) == ek
        shared, ct = python.mlkem768_encaps(ek, m)
        assert native.mlkem768_encaps(ek, m) == (shared, ct)
        assert python.mlkem768_decaps(seed, ct) == native.mlkem768_decaps(seed, ct) == shared
        bad = bytearray(ct)
        bad[i * 7] ^= 1
        rejected = python.mlkem768_decaps(seed, bytes(bad))
        assert rejected == native.mlkem768_decaps(seed, bytes(bad)) != shared       # implicit rejection


def test_the_modulus_check(backend_name):
    ek = mlkem.keygen_internal(bytes(64))[0]
    over = bytearray(ek)
    over[0], over[1] = 0xFF, over[1] | 0x0F                                # coefficient 0 = 4095 >= q
    with pytest.raises(ValueError, match="modulus"):
        mlkem.check_encapsulation_key(bytes(over))
    with pytest.raises(ValueError):
        native_backend.ops().mlkem768_encaps(bytes(over), bytes(32))
    for i in range(5):
        uniform = mlkem.uniform_encapsulation_key(b"x%d" % i)
        assert mlkem.check_encapsulation_key(uniform) == uniform == mlkem.uniform_encapsulation_key(b"x%d" % i)
        native_backend.ops().mlkem768_encaps(uniform, bytes(32))


# ---------------------------------------------------------------------------
# the hybrid slot operations: the same bytes in both backends


def test_the_hybrid_slot_operations_are_byte_identical(monkeypatch):
    python, native = _both()
    c = SMALL.circuit
    m, g = c.m, c.guard().encode()
    w = garbling.pack_bits([1, 0, 1, 1, 0, 0, 1, 0][:m], m)
    sd, sid = hashlib.sha256(b"setup").digest(), 7
    stream = hashlib.shake_256(b"randomness").digest(128 * (m + 1) + 16 + 32 + 16)
    outs = []
    for ops in (python, native):
        pos = [0]

        def take(n, pos=pos):
            out = stream[pos[0]:pos[0] + n]
            pos[0] += n
            return out

        monkeypatch.setattr(native_backend, "_random_override", take)
        slot = ops.bcfe_hybrid_new_slot(sd, sid, w, m=m)
        placed = ops.bcfe_hybrid_place_slot(sd, sid, w, ops.bcfe_hybrid_entries(slot["secrets"]), m=m)
        comp = ops.bcfe_hybrid_encrypt_slot(g, "labels", bytes(32), bytes(16), sid, b"\x05", slot["pks"])
        monkeypatch.setattr(native_backend, "_random_override", None)
        out = ops.bcfe_hybrid_decrypt_slot(g, "labels", bytes(32), bytes(16), sid, comp["R"], comp["label_cts"],
                                          comp["tables"], comp["decode"], comp["data_active"], slot["secrets"], w)
        assert ops.bcfe_hybrid_unselected_ok(sd, sid, w, slot["k"], slot["pks"], m=m)
        outs.append((slot, placed, comp, out))
    assert outs[0] == outs[1]
    slot, _, comp, _ = outs[0]
    assert len(slot["pks"]) == hk.ENTRY_BYTES * (2 * m + 1) and len(slot["secrets"]) == hk.SECRET_BYTES * (m + 1)
    assert len(comp["label_cts"]) == hk.LABEL_CT_BYTES * (2 * m + 1)
    assert (hk.ENTRY_BYTES, hk.SECRET_BYTES, hk.LABEL_CT_BYTES) == (1216, 96, 1104)


def test_both_halves_of_a_secret_are_needed(backend_name):
    """The mask hashes both shared secrets: a key with the right scalars and a wrong ML-KEM seed, or the right seeds
    and a wrong scalar, opens nothing (the outputs are unrelated bits)."""
    ops = native_backend.ops()
    c = SMALL.circuit
    m, g = c.m, c.guard().encode()
    w = garbling.pack_bits([0] * m, m)
    sd = hashlib.sha256(b"s").digest()
    slot = ops.bcfe_hybrid_new_slot(sd, 1, w, m=m)
    secrets = slot["secrets"]
    wrong_seed = b"".join(part[:32] + bytes(64) for part in bcfe_kem._chunks(secrets, 96))
    wrong_scalar = b"".join(bcfe_kem.encode_scalar(5) + part[32:] for part in bcfe_kem._chunks(secrets, 96))
    seen = {"right": set(), "seed": set(), "scalar": set()}
    for trial in range(24):
        x = garbling.pack_bits([trial & 1, (trial >> 1) & 1, (trial >> 2) & 1, 0], c.n)
        comp = ops.bcfe_hybrid_encrypt_slot(g, "hardwired", bytes(32), trial.to_bytes(16, "little"), 1, x,
                                            slot["pks"])
        args = (g, "hardwired", bytes(32), trial.to_bytes(16, "little"), 1, comp["R"], comp["label_cts"],
                comp["tables"], comp["decode"], comp["data_active"])
        expected = c.evaluate_plain([0] * m, garbling.unpack_bits(x, c.n))
        assert garbling.unpack_bits(ops.bcfe_hybrid_decrypt_slot(*args, secrets, w), c.n_out) == expected
        for name, bad in (("seed", wrong_seed), ("scalar", wrong_scalar)):
            try:
                seen[name].add(garbling.unpack_bits(ops.bcfe_hybrid_decrypt_slot(*args, bad, w), c.n_out)[0])
            except ValueError:
                seen[name].add("refused")
    assert seen["seed"] != {expected[0]} or len(seen["seed"]) > 1
    assert seen["scalar"] != {expected[0]} or len(seen["scalar"]) > 1


# ---------------------------------------------------------------------------
# the scheme


@pytest.mark.parametrize("key_mode", ["h1", "h2"])
@pytest.mark.parametrize("data_wires", ["hardwired", "labels"])
def test_end_to_end(tmp_path, backend_name, key_mode, data_wires):
    kg, BCFE = make(tmp_path, key_mode=key_mode, data_wires=data_wires)
    assert isinstance(kg, BCFEGCMLKEMKeyGenerator) and BCFE is BCFEGCMLKEM
    if key_mode == "h1":
        key = kg.issue_key(W, requester="a")
    else:
        holder = BCFE.key_holder(kg.get_public_parameters())
        assert type(holder).__name__ == "BCFEGCMLKEMKeyHolder"
        key = holder.finish(kg.authorize(holder.request(W), requester="a"))
    pp = kg.get_public_parameters()
    assert pp["scheme"] == SCHEME and pp["kem"] == "ristretto255-mlkem768-hybrid-v1" and pp["bcfe_version"] == 2
    assert len(garbled.from_b64(pp["slots"][0]["pks"], "pks")) == 1216 * (2 * SMALL.circuit.m + 1)
    assert len(garbled.from_b64(key["scalars"], "scalars")) == 96 * (SMALL.circuit.m + 1)
    enc = BCFE({"keys": {"pp": pp}, "authority_vk": kg.verification_key, "security_profile": "standard"})
    for x in ([1, 0], [-2, 1], [0, -1]):
        expected = SMALL.evaluate({"weights": W["weights"], "bias": W["bias"]}, {"x": x})
        assert BCFE({"keys": {"pp": pp}}).decrypt(enc.encrypt({"x": x}), key) == expected
    assert BCFEGCMLKEMKeyGenerator.open(kg.directory).get_public_parameters() == pp


def test_a_damaged_key_gives_the_one_error(tmp_path):
    kg, BCFE = make(tmp_path)
    key = kg.issue_key(W, requester="a")
    pp = kg.get_public_parameters()
    ct = BCFE({"keys": {"pp": pp}, "authority_vk": kg.verification_key}).encrypt({"x": [1, 0]})
    secrets = bytearray(garbled.from_b64(key["scalars"], "scalars"))
    secrets[40] ^= 1                                                     # in the ML-KEM seed of position 0
    with pytest.raises(FESchemeError) as info:
        BCFE({"keys": {"pp": pp}}).decrypt(ct, dict(key, scalars=garbled.b64(bytes(secrets))))
    assert str(info.value) == gc_ristretto255.DECRYPTION_FAILED


def test_the_holders_entries_are_checked(tmp_path):
    kg, BCFE = make(tmp_path, key_mode="h2")
    holder = BCFE.key_holder(kg.get_public_parameters())
    request = holder.request(W)
    entries = bcfe_kem._chunks(garbled.from_b64(request["pks"], "pks"), 1216)
    identity = bytes(32) + entries[0][32:]
    over = bytearray(entries[1])
    over[32], over[33] = 0xFF, over[33] | 0x0F
    for bad, error, match in ((identity, FEValidationError, "identity"), (bytes(over), FEValidationError, "modulus"),
                              (entries[1], FEKeyError, "distinct")):
        forged = list(entries)
        forged[0] = bad
        with pytest.raises(error, match=match):
            kg.authorize(dict(request, pks=garbled.b64(b"".join(forged))), requester="a")
    assert kg.get_public_parameters()["slot_list_version"] == 0               # nothing reserved
    grant = kg.authorize(request, requester="a")
    assert holder.finish(grant)["scheme"] == SCHEME


def test_checkauth_recomputes_both_halves(tmp_path):
    kg, BCFE = make(tmp_path, key_mode="h2")
    holder = BCFE.key_holder(kg.get_public_parameters())
    request = holder.request(W)
    grant = kg.authorize(request, requester="a")
    with pytest.raises(FEKeyError, match="not derived"):
        holder.finish(dict(grant, k=os.urandom(16).hex()))
    # an unselected entry whose ML-KEM half was replaced by a key the authority knows: refused
    m = SMALL.circuit.m
    w_packed, _ = holder._pending[next(iter(holder._pending))]
    bits = garbling.unpack_bits(w_packed, m)
    table = bcfe_kem._chunks(garbled.from_b64(grant["slot"]["pks"], "pks"), 1216)
    j = 0
    unselected = 2 * j + (1 - bits[j])
    table[unselected] = table[unselected][:32] + mlkem.keygen_internal(bytes(64))[0]
    setup = gc_ristretto255._parse_setup(kg.get_public_parameters(), kem=gc_mlkem.MLKEM768_HYBRID_KEM)
    slot = dict(grant["slot"], pks=garbled.b64(b"".join(table)))
    slot["slot_digest"] = garbled.slot_digest(setup.setup_digest, slot["slot_id"], slot["label"], None,
                                              b"".join(table), 1216).hex()
    with pytest.raises(FEKeyError, match="not derived"):
        holder.finish(dict(grant, slot=slot))
    assert holder.finish(grant)["slot_id"] == grant["slot"]["slot_id"]


def test_records_of_the_two_schemes_are_not_mixed(tmp_path):
    kg, BCFE = make(tmp_path / "pq")
    key = kg.issue_key(W, requester="a")
    pp = kg.get_public_parameters()
    kg0, BCFE0 = pyfe4ai.create("bcfe/gc_ristretto255", circuit=SMALL, cache_dir=str(tmp_path / "classic"))
    kg0.setup()
    key0 = kg0.issue_key(W, requester="a")
    pp0 = kg0.get_public_parameters()
    with pytest.raises(FEValidationError):
        BCFE({"keys": {"pp": pp0}})
    with pytest.raises(FEValidationError):
        BCFE0({"keys": {"pp": pp}})
    forged = dict(copy.deepcopy(pp), kem="ristretto255-hashed-elgamal-v1")
    with pytest.raises(FEValidationError):
        BCFE({"keys": {"pp": forged}})
    ct = BCFE({"keys": {"pp": pp}, "authority_vk": kg.verification_key}).encrypt({"x": [1, 0]})
    with pytest.raises(FEKeyError):
        BCFE({"keys": {"pp": pp}}).decrypt(ct, key0)
    with pytest.raises(FEValidationError):
        BCFE0({"keys": {"pp": pp0}}).decrypt(ct, key0)
    with pytest.raises(FEConfigError):
        BCFEGCMLKEMKeyGenerator.open(kg0.directory)
    assert BCFE({"keys": {"pp": pp}}).decrypt(ct, key) == {"decision": 1}


def test_the_slot_list_is_signed_and_pinned(tmp_path):
    kg, BCFE = make(tmp_path)
    kg.issue_key(W, requester="a")
    pp = kg.get_public_parameters()
    bad = copy.deepcopy(pp)
    bad["slot_list_signature"] = pp["slot_list_signature"][:-2] + ("00" if pp["slot_list_signature"][-2:] != "00"
                                                                    else "11")
    with pytest.raises(FEValidationError, match="signature"):
        BCFE({"keys": {"pp": bad}})
    other, _ = make(tmp_path / "other")
    with pytest.raises(FEValidationError, match="another key"):
        BCFE({"keys": {"pp": pp}, "authority_vk": other.verification_key})


def test_the_registry_entry(tmp_path):
    from pyfe4ai.core import registry

    entry = registry.get_scheme(SCHEME)
    assert entry.has(registry.BOUNDED_KEYS) and entry.key_generator is BCFEGCMLKEMKeyGenerator
    assert entry.crypto is BCFEGCMLKEM and entry.status.status == "experimental"


# ---------------------------------------------------------------------------
# distinct halves in h2, the hash check of FIPS 203 Sec. 7.3


@pytest.mark.parametrize("repeated", ["ml_kem_key", "point"])
def test_a_holder_cannot_repeat_one_half_of_its_entries(tmp_path, repeated):
    kg, BCFE = make(tmp_path, key_mode="h2")
    holder = BCFE.key_holder(kg.get_public_parameters())
    request = holder.request(W)
    m = SMALL.circuit.m
    seed, scalar = os.urandom(64), bcfe_kem.encode_scalar(12345)
    secrets = b"".join((bcfe_kem.encode_scalar(1000 + i) + seed) if repeated == "ml_kem_key"
                       else (scalar + os.urandom(64)) for i in range(m + 1))
    forged = dict(request, pks=garbled.b64(hk.entries_of(secrets)))
    with pytest.raises(FEKeyError, match="distinct"):
        kg.authorize(forged, requester="a")
    assert kg.get_public_parameters()["slot_list_version"] == 0


def test_decapsulation_checks_the_hash_of_ek():
    ek, dk = mlkem.keygen_internal(bytes(64))
    shared, ct = mlkem.encaps_internal(ek, bytes(32))
    assert mlkem.decaps_internal(dk, ct) == shared
    bad = bytearray(dk)
    bad[768 * 3 + 40] ^= 1                                               # inside H(ek)
    with pytest.raises(ValueError, match="hash check"):
        mlkem.decaps_internal(bytes(bad), ct)
