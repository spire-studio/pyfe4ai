"""Hardening tests of sife/ib_unbounded_lwe (CT26 Sec. 5): input checks and the identity hash.

* An identity whose hashed bits are all zero is refused.
* The identity hash has 256 bits (collisions at 2^128 work; 128 bits gave 2^64).
* Malformed public parameters, ciphertexts and keys raise FEValidationError; a string ``c1`` is refused instead of
  being read as its digits.
"""

from __future__ import annotations

import pytest

from pyfe4ai.core.exceptions import FEKeyError, FESchemeError, FEValidationError
from pyfe4ai.schemes.sife import ib_unbounded_lwe as mod
from pyfe4ai.schemes.sife.ib_unbounded_lwe import SIFEIBUnboundedLWE, SIFEIBUnboundedLWEKeyGenerator

CONFIG = {"lwe_n": 4, "max_length": 3, "bound_x": 3, "bound_y": 3}
FE_ERRORS = (FEKeyError, FESchemeError, FEValidationError)


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


@pytest.fixture(scope="module")
def kg(tmp_path_factory):
    import os

    old = os.environ.get("PYFE4AI_CACHE_DIR")
    os.environ["PYFE4AI_CACHE_DIR"] = str(tmp_path_factory.mktemp("kg"))
    try:
        k = SIFEIBUnboundedLWEKeyGenerator(CONFIG)
        k.setup()
    finally:
        if old is None:
            os.environ.pop("PYFE4AI_CACHE_DIR")
        else:
            os.environ["PYFE4AI_CACHE_DIR"] = old
    return k


def _resealed(pp, **changes):
    out = dict(pp, **changes)
    for name, value in changes.items():
        if value is None:
            out.pop(name)
    out["pp_digest"] = mod.pp_digest(out)
    return out


def _zero_identity(monkeypatch):
    real = mod.identity_bits
    monkeypatch.setattr(mod, "identity_bits",
                        lambda identity, seed: [0] * mod.ID_BITS if identity == "zero" else real(identity, seed))


def test_an_identity_whose_bits_are_all_zero_is_refused(kg, monkeypatch):
    _zero_identity(monkeypatch)
    fe = SIFEIBUnboundedLWE({"keys": {"pp": kg.get_public_parameters()}})
    with pytest.raises(FEValidationError, match="all zero"):
        fe.encrypt([1, 2, 3], identity="zero")
    with pytest.raises(FEValidationError, match="all zero"):
        kg.get_decryption_keys("s", credentials={"identity": "zero", "fusion_weight": [1, 1, 1]})


def test_the_identity_hash_has_256_bits(kg):
    assert mod.ID_BITS == 256 and len(kg.pub.A_i) == 256
    assert len(mod.identity_bits("alice", kg.pub_seed)) == 256


@pytest.mark.parametrize("changes", [{"pub_seed": "zz"}, {"lwe_n": "abc"}, {"A_block": None}, {"pub_seed": "ab"},
                                     {"stat_param": 7}, {"lwe_n": 3}])
def test_malformed_public_parameters_raise_fe_validation_error(kg, changes):
    bad = _resealed(kg.get_public_parameters(), **changes)
    with pytest.raises(FEValidationError):
        SIFEIBUnboundedLWE({"keys": {"pp": bad}})


def test_public_parameters_that_are_not_a_dict(kg):
    with pytest.raises(FE_ERRORS):
        SIFEIBUnboundedLWE({"keys": {"pp": [kg.get_public_parameters()]}})


@pytest.mark.parametrize("field", ["identity", "c0", "c1", "c3", "pp_digest"])
def test_missing_ciphertext_fields_raise_fe_errors(kg, field):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": kg.get_public_parameters()}})
    ct = fe.encrypt([1, 2], identity="alice")
    dk = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1]})
    with pytest.raises(FE_ERRORS):
        fe.decrypt({k: v for k, v in ct.items() if k != field}, dk, [1, 1])


@pytest.mark.parametrize("field", ["k", "t_y", "y", "identity"])
def test_missing_key_fields_raise_fe_errors(kg, field):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": kg.get_public_parameters()}})
    ct = fe.encrypt([1, 2], identity="alice")
    dk = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1]})
    with pytest.raises(FE_ERRORS):
        fe.decrypt(ct, {k: v for k, v in dk.items() if k != field}, [1, 1])


def test_a_string_c1_is_refused_not_decrypted(kg):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": kg.get_public_parameters()}})
    ct = fe.encrypt([1, 2], identity="alice")
    dk = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1]})
    with pytest.raises(FEValidationError):
        fe.decrypt(dict(ct, c1="12"), dk, [1, 1])


@pytest.mark.parametrize("mutate", [
    lambda ct: dict(ct, c2=ct["c2"] + [ct["c2"][0]]),
    lambda ct: dict(ct, c4=ct["c4"][:1]),
    lambda ct: dict(ct, c0=ct["c0"] + ["0"]),
    lambda ct: dict(ct, c1=[ct["c1"][0], True]),
    lambda ct: dict(ct, c3=[ct["c3"][0], "not a row"]),
    lambda ct: dict(ct, c1=[ct["c1"][0], "-1"]),
])
def test_malformed_ciphertexts_are_refused(kg, mutate):
    fe = SIFEIBUnboundedLWE({"keys": {"pp": kg.get_public_parameters()}})
    ct = fe.encrypt([1, 2], identity="alice")
    dk = kg.get_decryption_keys("s", credentials={"identity": "alice", "fusion_weight": [1, 1]})
    with pytest.raises(FEValidationError):
        fe.decrypt(mutate(ct), dk, [1, 1])
