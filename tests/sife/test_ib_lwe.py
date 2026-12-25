"""sife/ib_lwe: the lattice identity-based IPFE (ACGU20 Sec. 4), toy only.

Correctness over signed inputs, identity separation (recorded and anonymous ciphertexts), the derived Z_id (the same
for every key of an identity, so no two preimages of one target are ever issued), the linearity of keys, the checks of
digests, identities and weights, the standard refusal, the parameter record, the known answers, and checks of the
derived width and of the single Z_id per identity."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import pytest

import pyfe4ai
from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.core.registry import get_scheme
from pyfe4ai.primitives.lattice import ib_lwe_params as ibp
from pyfe4ai.schemes.sife.ib_lwe import SIFEIBLWE, SIFEIBLWEKeyGenerator, hash_identity

KAT = Path(__file__).parent / "kat" / "ib_lwe_v1.json"
CONFIG = {"lwe_n": 8, "eta": 3, "bound_x": 6, "bound_y": 6}


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture(scope="module")
def kg():
    import tempfile
    import os

    old = os.environ.get("PYFE4AI_CACHE_DIR")
    os.environ["PYFE4AI_CACHE_DIR"] = tempfile.mkdtemp()
    try:
        k = SIFEIBLWEKeyGenerator(CONFIG)
        k.setup()
    finally:
        if old is None:
            os.environ.pop("PYFE4AI_CACHE_DIR")
        else:
            os.environ["PYFE4AI_CACHE_DIR"] = old
    return k


@pytest.fixture(scope="module")
def pp(kg):
    return kg.get_public_parameters()


def _key(kg, identity, y):
    return kg.get_decryption_keys("sid", credentials={"identity": identity, "fusion_weight": y})


def test_create_and_round_trip(kg, pp):
    created = pyfe4ai.create("sife/ib_lwe", **CONFIG)
    assert created.crypto is SIFEIBLWE and isinstance(created.key_generator, SIFEIBLWEKeyGenerator)
    fe = SIFEIBLWE({"keys": {"pp": pp, "sk": kg.get_private_keys()}})
    rnd = random.Random(1)
    for identity in ("alice", "bob", "Zoë", "x" * 256):
        for _ in range(4):
            x = [rnd.randint(-6, 6) for _ in range(3)]
            y = [rnd.randint(-6, 6) for _ in range(3)]
            ct = fe.encrypt(x, identity=identity)
            assert fe.decrypt(ct, _key(kg, identity, y), y) == sum(a * b for a, b in zip(x, y))


def test_extreme_inputs(kg, pp):
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    for x, y in (([6, 6, 6], [6, 6, 6]), ([-6, -6, -6], [6, 6, 6]), ([0, 0, 0], [-6, 5, -4])):
        ct = fe.encrypt(x, identity="edge")
        assert fe.decrypt(ct, _key(kg, "edge", y), y) == sum(a * b for a, b in zip(x, y))


def test_another_identity_is_refused(kg, pp):
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 2, 3], identity="alice")
    assert ct["identity"] == "alice"
    with pytest.raises(FESchemeError, match="another identity"):
        fe.decrypt(ct, _key(kg, "bob", [1, 1, 1]), [1, 1, 1])


def test_anonymous_ciphertexts(kg, pp):
    fe = SIFEIBLWE({"keys": {"pp": pp}, "anonymous": True})
    ct = fe.encrypt([1, 2, 3], identity="alice")
    assert "identity" not in ct
    assert fe.decrypt(ct, _key(kg, "alice", [1, 1, 1]), [1, 1, 1]) == 6
    # another identity's key gives a meaningless value (or None), not 6, for nearly every ciphertext
    wrong = sum(fe.decrypt(fe.encrypt([1, 2, 3], identity="alice"), _key(kg, "bob", [1, 1, 1]), [1, 1, 1]) == 6
                for _ in range(20))
    assert wrong <= 2


def test_z_id_is_derived_from_the_identity(kg):
    """Every key of an identity comes from one Z_id: the same after the cache is emptied, and keys are linear in y."""
    z1 = kg.z_id("carol")
    kg._z_cache.clear()
    assert kg.z_id("carol") == z1
    k1, k2 = _key(kg, "carol", [1, 0, 2]), _key(kg, "carol", [0, 3, -1])
    k3 = _key(kg, "carol", [1, 3, 1])
    assert [int(a) + int(b) for a, b in zip(k1["sk_y"], k2["sk_y"])] == [int(v) for v in k3["sk_y"]]
    assert _key(kg, "carol", [1, 0, 2]) == k1
    assert kg.z_id("dave") != z1


def test_z_id_solves_the_identity_targets(kg, pp):
    q, n = int(pp["q"]), int(pp["lwe_n"])
    u = hash_identity("erin", q, n, 3, bytes.fromhex(pp["digest"]))
    for col, target in zip(kg.z_id("erin"), u):
        assert kg.trapdoor.a_times(col) == target


def test_the_width_meets_the_derived_bound(kg, pp):
    assert kg.params.s * math.sqrt(2 * math.pi) >= 20 * 6 * math.sqrt(3)


def test_digest_and_parameter_checks(kg, pp):
    tampered = dict(pp)
    block = bytearray(bytes.fromhex(pp["B"]))
    block[5] ^= 1
    tampered["B"] = block.hex()
    with pytest.raises(FEValidationError, match="digest"):
        SIFEIBLWE({"keys": {"pp": tampered}})
    with pytest.raises(FEKeyError):
        SIFEIBLWE({"keys": {"pp": dict(pp, scheme="sife/lwe")}})
    with pytest.raises(FEKeyError, match="other public parameters"):
        SIFEIBLWE({"keys": {"pp": pp, "sk": {"pp_digest": "00" * 32}}})
    other = SIFEIBLWEKeyGenerator(CONFIG)
    other.setup()
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1, 1], identity="alice")
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(ct, other.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1, 1]}),
                   [1, 1, 1])
    with pytest.raises(FESchemeError, match="other public parameters"):
        fe.decrypt(dict(ct, pp_digest="11" * 32), _key(kg, "alice", [1, 1, 1]), [1, 1, 1])


def test_weights_and_plaintexts_are_checked(kg, pp):
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    ct = fe.encrypt([1, 1, 1], identity="alice")
    with pytest.raises(FESchemeError, match="weights differ"):
        fe.decrypt(ct, _key(kg, "alice", [1, 1, 1]), [1, 1, 2])
    with pytest.raises(FEValidationError):
        fe.encrypt([7, 0, 0], identity="alice")
    with pytest.raises(FEValidationError):
        fe.encrypt([1, 1], identity="alice")
    with pytest.raises(FEValidationError):
        _key(kg, "alice", [7, 0, 0])
    with pytest.raises(FEKeyError):
        fe.decrypt(ct, {}, [1, 1, 1])
    with pytest.raises(FEValidationError):
        fe.decrypt(dict(ct, ct0=ct["ct0"][:-1]), _key(kg, "alice", [1, 1, 1]), [1, 1, 1])


@pytest.mark.parametrize("identity", ["", "a\u0000b", "é", "​", None, 7, "x" * 257, "\ud800"])
def test_bad_identities_are_refused_by_the_key_centre(kg, identity):
    with pytest.raises(FEValidationError):
        _key(kg, identity, [1, 1, 1])


@pytest.mark.parametrize("identity", ["", None, 7, "x" * 257, "\ud800"])
def test_bad_identities_are_refused_by_the_encryptor(pp, identity):
    with pytest.raises(FEValidationError):
        SIFEIBLWE({"keys": {"pp": pp}}).encrypt([1, 1, 1], identity=identity)


def test_keys_need_credentials_and_setup():
    k = SIFEIBLWEKeyGenerator(CONFIG)
    with pytest.raises(FEKeyError):
        k.get_public_parameters()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid", credentials={"identity": "a", "fusion_weight": [1, 1, 1]})
    k.setup()
    with pytest.raises(FEKeyError):
        k.get_decryption_keys("sid")


def test_standard_profile_refuses():
    with pytest.raises(FEValidationError, match="toy only"):
        pyfe4ai.create("sife/ib_lwe", security_profile="standard")


def test_not_for_federated_learning(pp):
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    for method in (fe.encrypt_lst_ndarray, fe.compute_lst_ndarray_ct, fe.decrypt_lst_ndarray_ct):
        with pytest.raises(NotImplementedError, match="not for federated learning|identity directory"):
            method([])


def test_the_parameter_record_is_reused_for_the_same_configuration():
    a = SIFEIBLWEKeyGenerator(CONFIG)
    b = SIFEIBLWEKeyGenerator(CONFIG)
    assert a.a_seed == b.a_seed and a.params == b.params
    with pytest.warns(Warning):
        c = SIFEIBLWEKeyGenerator(dict(CONFIG, bound_x=5))
    assert c.a_seed != a.a_seed


def test_known_answers():
    kat = json.loads(KAT.read_text(encoding="utf-8"))
    k = SIFEIBLWEKeyGenerator(kat["config"])
    k.a_seed = kat["A_seed"]
    k._setup_from(kat["r_seed"].encode(), kat["prf_key"].encode())
    pp = k.get_public_parameters()
    assert (pp["q"], pp["m"], pp["digest"], pp["pp_digest"]) == (kat["q"], kat["m"], kat["digest"], kat["pp_digest"])
    dk = k.get_decryption_keys("s", credentials={"identity": kat["identity"], "fusion_weight": kat["y"]})
    assert hashlib.sha256(",".join(dk["sk_y"]).encode()).hexdigest() == kat["sk_y_sha256"]
    fe = SIFEIBLWE({"keys": {"pp": pp}})
    assert fe.decrypt(kat["ciphertext"], dk, kat["y"]) == kat["inner_product"]


def test_the_refusal_quotes_the_standard_points():
    """The registry's refusal of sife/ib_lwe states the 128-bit sizes of ib_lwe_standard_point for eta = 10..1000
    and X = Y = 16..255: n 2176..3328, block 4.2..18 GB, ciphertext 3.8..11 MB, key 1..3.3 MB."""
    points = [ibp.ib_lwe_standard_point(eta, b, b) for eta in (10, 100, 1000) for b in (16, 255)]
    ns = [p["lwe_n"] for p in points]
    gb = [p["pk_block_bytes"] / 1e9 for p in points]
    ct = [p["ciphertext_bytes"] / 1e6 for p in points]
    key = [p["key_bytes"] / 1e6 for p in points]
    assert (min(ns), max(ns)) == (2176, 3328)
    assert round(min(gb), 1) == 4.2 and round(max(gb)) == 18
    assert round(min(ct), 1) == 3.8 and round(max(ct)) == 11
    assert round(min(key)) == 1 and round(max(key), 1) == 3.3
    refused = get_scheme("sife/ib_lwe").refused
    for phrase in ("lwe_n = 2176 to 3328", "4.2 to 18 GB", "3.8 to 11 MB", "1 to 3.3 MB"):
        assert phrase in refused


@pytest.mark.parametrize("first", ["pyfe4ai.ac", "pyfe4ai.schemes.sife.ib_lwe", "pyfe4ai.schemes.sife", "pyfe4ai"])
def test_imports_in_any_order(first):
    """pyfe4ai.ac imports the sife package, which imports this scheme: it must not import pyfe4ai.ac at load time."""
    import subprocess
    import sys

    code = "import {0}; import pyfe4ai.ac, pyfe4ai.schemes.sife.ib_lwe".format(first)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[2]))
    assert res.returncode == 0, res.stderr


def test_the_identity_limit_is_the_directory_s():
    from pyfe4ai.ac import identity_directory
    from pyfe4ai.schemes.sife import ib_lwe

    assert ib_lwe.MAX_IDENTITY_LENGTH == identity_directory.MAX_IDENTITY_LENGTH


def test_the_ml_adapter_refuses_with_the_reason():
    from pyfe4ai.ml import FESchemeWrapper

    with pytest.raises(NotImplementedError, match="toy parameters only.*identity directory"):
        FESchemeWrapper("sife", "ib_lwe", {"lwe_n": 8, "eta": 1})
