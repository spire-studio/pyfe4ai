"""sife/kp_ab_lwe (PD21 Sec. 4): regression tests of its first version (each failed on it).

* the docs said "no attack known" for keys of several policies that accept a ciphertext's labels;
* S_i^T e1 was computed in int64: silent wraparound (or OverflowError) for a large lwe_sigma;
* the parameter derivation raised a bare OverflowError for an accepted configuration;
* the docs said "q grows by about 2 log2(n k m) bits per level" (the code and the numbers give log2(4 n k m));
* the config text said "stat_param 128 puts the 128-bit dimension beyond the estimator table" (not at depth 0);
* ciphertext integers in non-canonical spellings ("+v", " v ", "0v", "1_2", non-ASCII digits) were accepted;
* a canonical decimal string beyond the interpreter's int-digit limit raised a bare ValueError;
* the refusal said "about 6000 at depth 0" although the toy default bounds are beyond the table.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

import pyfe4ai
from pyfe4ai.core.exceptions import FEValidationError
from pyfe4ai.core.registry import get_scheme
from pyfe4ai.primitives.lattice import kp_ab_lwe_params as kpp
from pyfe4ai.schemes.sife import kp_ab_lwe as mod
from pyfe4ai.schemes.sife.kp_ab_lwe import SIFEKPABLWE, SIFEKPABLWEKeyGenerator

ROOT = Path(pyfe4ai.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", tempfile.mkdtemp())


def _flat(path: Path) -> str:
    """The text of *path* with RST literals and Python string-literal joins removed, whitespace collapsed."""
    text = path.read_text(encoding="utf-8").replace("``", "")
    text = re.sub(r'"\s*\n\s*"', "", text)
    return " ".join(text.split())


def _section(text: str, start: str, stop: str) -> str:
    i = text.index(start)
    j = text.find(stop, i + len(start))
    return text[i:j if j >= 0 else len(text)]


# -- several accepting policies ----------------------------------------------------------------------------------

def test_docs_do_not_say_no_attack_on_several_accepting_policies():
    security = _section((ROOT / "docs" / "security.rst").read_text(encoding="utf-8"), ".. _kp-ab-lwe:",
                        "\nOffline / online encryption")
    threat = _section((ROOT / "docs" / "threat_model.rst").read_text(encoding="utf-8"),
                      "Key-policy attribute-based inner-product FE (lattice", "\nFunction-hiding")
    readme = [line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
              if "kp_ab_lwe" in line and "One policy per ciphertext" in line]
    texts = {"security.rst": security, "threat_model.rst": threat, "module docstring": mod.__doc__,
             "README": "\n".join(readme)}
    for where, text in texts.items():
        flat = " ".join(text.split())
        assert not re.search(r"no attack (on them )?(is )?known", flat), where


# -- the noise of a large lwe_sigma ------------------------------------------------------------------------------

def test_ciphertext_noise_is_exactly_s_transpose_e1_for_a_large_lwe_sigma(monkeypatch):
    """With s = 0, S_i = all ones and e1 = (2^61, ..., 2^61) (one standard deviation at lwe_sigma = 2^61),
    c_1 must be S_1^T e1 = m 2^61 mod q in every entry. The int64 product wraps. A fix may instead refuse
    such an lwe_sigma (FEValidationError at the key generator)."""
    sigma = 2 ** 61
    config = {"universe": ["r:a"], "lwe_n": 4, "max_depth": 0, "eta": 2, "bound_x": 3, "bound_y": 3,
              "lwe_sigma": sigma}
    try:
        kg = SIFEKPABLWEKeyGenerator(config)
    except FEValidationError:
        return
    kg.setup()
    fe = SIFEKPABLWE({"keys": {"pp": kg.get_public_parameters()}})
    m, q = kg.params.m, kg.params.q
    real = mod.discrete_gaussian_facct

    def fake_gauss(width, count, rng=None):
        if width == sigma and count == m:
            return [sigma] * m
        return real(width, count, rng) if rng is not None else real(width, count)

    monkeypatch.setattr(mod, "discrete_gaussian_facct", fake_gauss)
    monkeypatch.setattr(mod, "rand_uniform_vector", lambda n, q_: [0] * n)
    monkeypatch.setattr(mod.secrets, "token_bytes", lambda count: b"\xff" * count)
    ct = fe.encrypt([1, 1], attributes=["r:a"])
    assert [int(v) for v in ct["c0"]] == [sigma % q] * m
    assert [int(v) for v in ct["c"][0]] == [(m * sigma) % q] * m


# -- the parameter derivation ------------------------------------------------------------------------------------

def test_accepted_configuration_does_not_raise_overflow_error():
    """lwe_n = 16, max_depth = 8, stat_param = 256 are each within the documented ranges; the derivation must
    either produce parameters or refuse with FEValidationError, not raise OverflowError (float of tau^2)."""
    try:
        SIFEKPABLWEKeyGenerator({"universe": ["r:a"], "lwe_n": 16, "max_depth": 8, "stat_param": 256})
    except FEValidationError:
        pass


@pytest.mark.parametrize("depth", [7, 8])
def test_standard_point_at_every_allowed_depth(depth):
    try:
        point = kpp.kp_ab_lwe_standard_point(1, depth, 1, 1, 1)
    except FEValidationError:
        return
    assert point["log2_q"] > 0


# -- the growth of q per level -----------------------------------------------------------------------------------

def test_docs_give_the_growth_of_q_per_level():
    """Measured growth per level at n = 8 is 22-27 bits, about log2(4 n k m); '2 log2(n k m)' would be 40-46."""
    for path in (ROOT / "docs" / "security.rst", ROOT / "pyfe4ai" / "core" / "config.py",
                 ROOT / "docs" / "configuration.rst"):
        flat = _flat(path)
        assert not re.search(r"about 2 log2\(n k m\)", flat), path.name
    low = kpp.derive_kp_ab_lwe_parameters(8, 4, 1, 4, 8, 8)
    high = kpp.derive_kp_ab_lwe_parameters(8, 4, 2, 4, 8, 8)
    import math
    assert high.k - low.k < 1.5 * math.log2(4 * 8 * high.k * high.m)


# -- the stat_param text -----------------------------------------------------------------------------------------

def test_stat_param_text_matches_the_standard_point():
    """At depth 0 the stat_param = 128 point is inside the table (n about 6016), as the refusal itself says."""
    assert kpp.kp_ab_lwe_standard_point(1, 0, 1, 1, 1)["beyond_table"] is False
    for path in (ROOT / "pyfe4ai" / "core" / "config.py", ROOT / "docs" / "configuration.rst"):
        flat = _flat(path)
        assert not re.search(r"128 puts the 128-bit dimension beyond the estimator table\)", flat), path.name


# -- one spelling per integer ------------------------------------------------------------------------------------

def test_ciphertext_integers_have_one_spelling():
    kg = SIFEKPABLWEKeyGenerator({"universe": ["r:a"], "lwe_n": 4, "max_depth": 0, "eta": 2, "bound_x": 3,
                                  "bound_y": 3})
    kg.setup()
    fe = SIFEKPABLWE({"keys": {"pp": kg.get_public_parameters()}})
    dk = kg.get_decryption_keys("s", credentials={"policy": "r:a", "fusion_weight": [1, 1]})
    ct = fe.encrypt([1, 2], attributes=["r:a"])
    v = ct["c0"][0]
    arabic = "".join(chr(0x660 + int(d)) for d in v)
    for alt in ("+" + v, " " + v, "0" + v, arabic, v[0] + "_" + v[1:]):
        with pytest.raises(FEValidationError):
            fe.decrypt(dict(ct, c0=[alt] + ct["c0"][1:]), dk, [1, 1])


# -- overlong decimal strings, the depth-0 refusal ---------------------------------------------------------------

@pytest.mark.parametrize("field", ["c0", "ct2", "sk"])
def test_overlong_decimal_strings_are_validation_errors(field):
    kg = SIFEKPABLWEKeyGenerator({"universe": ["r:a"], "lwe_n": 4, "max_depth": 0, "eta": 2, "bound_x": 3,
                                  "bound_y": 3})
    kg.setup()
    fe = SIFEKPABLWE({"keys": {"pp": kg.get_public_parameters()}})
    dk = kg.get_decryption_keys("s", credentials={"policy": "r:a", "fusion_weight": [1, 1]})
    ct = fe.encrypt([1, 2], attributes=["r:a"])
    long = "1" * 5000
    if field == "sk":
        dk = dict(dk, sk=[long] + dk["sk"][1:])
    else:
        ct = dict(ct, **{field: [long] + ct[field][1:]})
    with pytest.raises(FEValidationError):
        fe.decrypt(ct, dk, [1, 1])


def test_refusal_text_qualifies_the_depth_0_dimension():
    point = kpp.kp_ab_lwe_standard_point(1, 0, 4, 8, 8)      # the toy default bounds
    assert point["beyond_table"]                              # the toy defaults are beyond the table
    refused = " ".join(get_scheme("sife/kp_ab_lwe").refused.split())
    assert not re.search(r"about 6000 for policies of depth 0 and", refused)
