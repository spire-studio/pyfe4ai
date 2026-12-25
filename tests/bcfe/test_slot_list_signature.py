"""The signed slot list of ``bcfe/gc_ristretto255`` (``bcfe_version`` 2) and its Ed25519 primitive.

The authority signs every version of its slot list with an Ed25519 key of the instance
(:mod:`pyfe4ai.primitives.ed25519`, backend operations ``ed25519_*``); an encryptor checks the signature against a
pinned ``authority_vk`` before it encrypts. These tests check:

* the primitive: the RFC 8032 Sec. 7.1 test vectors, and a known answer for the slot list message computed with an
  independent implementation (the ``cryptography`` package, when this file was written), in both backends; the
  strict verifier on non-canonical and small-order keys, keys outside the prime-order subgroup, ``S >= L`` and an
  ``R`` with a small-order part (each accepted by some Ed25519 verifiers), the same verdict in both backends;
* the scheme: a slot list changed, reordered, cut, added to or re-signed by another key is refused; a signature
  names its version and setup; a pinned encryptor refuses an older version (rolled back) and a list that does
  not extend the one it used (forked); ``security_profile = "standard"`` refuses an encryption without a pinned
  key; the signing key never leaves ``signing.json``;
* the records of ``bcfe_version`` 1 (a fixture written by the first version, before slot lists were signed) are
  still read: the key decrypts the ciphertext, the instance reopens and issues, and an encryption to its unsigned
  list warns (``toy``) or is refused (``standard``, or a pinned key).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import shutil
import warnings

import pytest

import pyfe4ai
from pyfe4ai import backend as native_backend
from pyfe4ai import circuits
from pyfe4ai.core.exceptions import FEConfigError, FESecurityWarning, FEValidationError
from pyfe4ai.core.formats import garbled
from pyfe4ai.primitives import bcfe_kem, ed25519
from pyfe4ai.primitives.groups import ec_group as eg
from pyfe4ai.primitives.groups import ristretto255 as r255
from pyfe4ai.schemes.bcfe import BCFEGCRistretto255KeyGenerator
from pyfe4ai.schemes.bcfe import gc_ristretto255 as scheme

SCHEME = "bcfe/gc_ristretto255"
SMALL = circuits.linear_threshold(n=2, bw=2, bx=2)
KAT_DIR = os.path.join(os.path.dirname(__file__), "kat")


@pytest.fixture(params=["python", "native"])
def backend_name(request):
    try:
        with native_backend.backend(request.param):
            yield request.param
    except ImportError:
        pytest.skip("the native extension is not built")


def make(tmp_path, **options):
    kg, crypto = pyfe4ai.create(SCHEME, circuit=SMALL, cache_dir=str(tmp_path), **options)
    kg.setup()
    return kg, crypto


def w_of(i: int) -> dict:
    return {"weights": [i % 3 - 1, 1 - i % 2], "bias": i % 4 - 2}


# ---------------------------------------------------------------------------
# the primitive: known answers

#: RFC 8032 Sec. 7.1, TEST 1, 2, 3 and "TEST SHA(abc)": (secret key, message, public key, signature).
RFC8032 = [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe2465"
     "5141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "72",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aee"
     "b00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7", "af82",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28d"
     "c027beceea1ec40a"),
    ("833fe62409237b9d62ec77587520911e9a759cec1d19755b7da901b96dca3d42", hashlib.sha512(b"abc").hexdigest(),
     "ec172b93ad5e563bf4932c70e1245034c35467ef2efd4d64ebf819683467e2bf",
     "dc2a4459e7369633a52b1bf277839a00201009a3efbf3ecb69bea2186c26b58909351fc9ac90b3ecfdfbc7c66431e0303dca179c138ac17a"
     "d9bef1177331a704"),
]

#: The slot list message of a fixed setup digest, version and pp digest, signed under a fixed seed: computed with
#: the ``cryptography`` package (OpenSSL's Ed25519), not with pyfe4ai.
SLOT_LIST_KAT = {
    "seed": "628c8189f337c0ef8fb6b1d4571bdba081e106f3386cc3cfd15d22fb072ea206",
    "setup_digest": "d81b781cbbab661da411fc5a102f20862e30b7e7502f47e68e7ea07aea6f1074",
    "pp_digest": "d39f4dbf24e04e4e448d42b2f82fcd65798a00eab125225749f2e87bed7ef5f4",
    "version": 3,
    "message": "505946453441492d5630362d424346452d534c4f544c4953542d534947d81b781cbbab661da411fc5a102f20862e30b7e7502f47e"
               "68e7ea07aea6f10740300000000000000d39f4dbf24e04e4e448d42b2f82fcd65798a00eab125225749f2e87bed7ef5f4",
    "vk": "4f417971f03c1021d7f7488f19d9cccd1665ee21ac0a184a479c228c9440a44a",
    "signature": "5003379df2616c3d3fefa4167677d8630ecdbac0aca3b53adb7191d55679675fd6f5a3bc36a22101afd5a27e164873f02eb3"
                 "e9049ceb1994f1bd6f7ebccadc01",
}


@pytest.mark.parametrize("vector", RFC8032, ids=["test1", "test2", "test3", "sha_abc"])
def test_rfc8032_vectors(backend_name, vector):
    sk, msg, pk, sig = (bytes.fromhex(v) for v in vector)
    ops = native_backend.ops()
    assert ops.ed25519_public_key(sk) == pk
    assert ops.ed25519_sign(sk, msg) == sig
    assert ops.ed25519_verify(pk, msg, sig)
    assert not ops.ed25519_verify(pk, msg + b"\x00", sig)


def test_the_slot_list_signature_kat(backend_name):
    k = SLOT_LIST_KAT
    message = garbled.slot_list_message(bytes.fromhex(k["setup_digest"]), k["version"], bytes.fromhex(k["pp_digest"]))
    assert message.hex() == k["message"]
    ops = native_backend.ops()
    seed = bytes.fromhex(k["seed"])
    assert ops.ed25519_public_key(seed).hex() == k["vk"]
    assert ops.ed25519_sign(seed, message).hex() == k["signature"]
    assert ops.ed25519_verify(bytes.fromhex(k["vk"]), message, bytes.fromhex(k["signature"]))


def test_python_and_native_sign_alike():
    try:
        with native_backend.backend("native"):
            native = native_backend.ops()
    except ImportError:
        pytest.skip("the native extension is not built")
    with native_backend.backend("python"):
        python = native_backend.ops()
    for i in range(40):
        seed = hashlib.sha256(b"seed %d" % i).digest()
        msg = hashlib.shake_256(b"msg %d" % i).digest(i * 7)
        assert native.ed25519_public_key(seed) == python.ed25519_public_key(seed)
        sig = native.ed25519_sign(seed, msg)
        assert sig == python.ed25519_sign(seed, msg)
        assert native.ed25519_verify(python.ed25519_public_key(seed), msg, sig)


# ---------------------------------------------------------------------------
# the strict verifier: inputs that some Ed25519 verifiers accept


def _order_8_point():
    """A point of order 8 (the torsion part ``[L] P`` of a curve point ``P``)."""
    for y in range(2, 500):
        try:
            point = ed25519.decode_point(y.to_bytes(32, "little"))
        except ValueError:
            continue
        torsion = ed25519._mul_unreduced(point, ed25519.L)
        if not ed25519._is_identity(ed25519._mul_unreduced(torsion, 4)):
            return torsion
    raise AssertionError("no point of order 8 found")


def _cases():
    """``(name, vk, msg, sig)``: each must be refused."""
    seed = hashlib.sha256(b"strict verifier").digest()
    a, prefix = ed25519._expand(seed)
    big_a = r255.mul_base(a)
    vk = ed25519.encode_point(big_a)
    msg = b"slot list"
    good = ed25519.sign(seed, msg)
    t8 = _order_8_point()
    out = []
    # S + L: the same point [S] B, a second encoding of S
    s = int.from_bytes(good[32:], "little")
    out.append(("s_plus_l", vk, msg, good[:32] + (s + ed25519.L).to_bytes(32, "little")))
    # R with a small-order part: [8][S] B = [8] R + [8][c] A holds (the cofactored check accepts it)
    r = 12345
    big_r = ed25519.encode_point(r255.add(r255.mul_base(r), t8))
    c = int.from_bytes(hashlib.sha512(big_r + vk + msg).digest(), "little") % ed25519.L
    out.append(("r_torsion", vk, msg, big_r + ((r + c * a) % ed25519.L).to_bytes(32, "little")))
    # A with a small-order part, and a c with [c mod L] T = identity, so that the cofactorless equation holds
    mixed = ed25519.encode_point(r255.add(big_a, t8))
    for r in range(1, 400):
        big_r = ed25519.encode_point(r255.mul_base(r))
        c = int.from_bytes(hashlib.sha512(big_r + mixed + msg).digest(), "little") % ed25519.L
        if c % 8 == 0:
            out.append(("vk_mixed_order", mixed, msg, big_r + ((r + c * a) % ed25519.L).to_bytes(32, "little")))
            break
    else:
        raise AssertionError("no c = 0 mod 8 found")
    # small-order keys: the identity, and points of order 2, 4, 8, with a signature that verifies for them
    for k in (1, 2, 4, 8):
        point = ed25519._mul_unreduced(t8, 8 // k)
        enc = ed25519.encode_point(point)
        # [S] B - [c] T = R with S = 0 and R = -[c] T: any message verifies under a cofactorless check alone
        for trial in range(64):
            m = msg + bytes([trial])
            for big_r_point in (ed25519._mul_unreduced(t8, j) for j in range(8)):
                big_r = ed25519.encode_point(big_r_point)
                c = int.from_bytes(hashlib.sha512(big_r + enc + m).digest(), "little") % ed25519.L
                if ed25519.encode_point(r255.sub(r255.IDENTITY, r255.mul(point, c) if c else r255.IDENTITY)) == big_r:
                    out.append(("vk_order_{}".format(k), enc, m, big_r + bytes(32)))
                    break
            else:
                continue
            break
        else:
            out.append(("vk_order_{}".format(k), enc, msg, good))
    # non-canonical encodings of the key: y + p, and x = 0 with the sign bit
    out.append(("vk_identity_sign_bit", (1 | 1 << 255).to_bytes(32, "little"), msg, good))
    out.append(("vk_minus_one_sign_bit", ((ed25519.P - 1) | 1 << 255).to_bytes(32, "little"), msg, good))
    for y in range(0, 19):
        try:
            ed25519.decode_point(y.to_bytes(32, "little"))
        except ValueError:
            continue
        out.append(("vk_y_{}_plus_p".format(y), (y + ed25519.P).to_bytes(32, "little"), msg, good))
    # not a point, wrong lengths
    out.append(("sig_63_bytes", vk, msg, good[:63]))
    out.append(("sig_65_bytes", vk, msg, good + b"\x00"))
    out.append(("vk_31_bytes", vk[:31], msg, good))
    out.append(("wrong_message", vk, msg + b"!", good))
    out.append(("flipped_r", vk, msg, bytes([good[0] ^ 1]) + good[1:]))
    return out


CASES = _cases()


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_the_strict_verifier_refuses(backend_name, case):
    _, vk, msg, sig = case
    assert native_backend.ops().ed25519_verify(vk, msg, sig) is False


def test_the_refused_cases_include_ones_a_lax_verifier_accepts():
    """The cases are not refused for a trivial reason: ``S + L``, the mixed-order key and the small-order keys pass
    the cofactorless equation without the checks of ``S`` and of the key, and the torsion ``R`` passes the cofactored
    equation."""
    def cofactorless(vk, msg, sig):
        point = ed25519.decode_point(vk)
        c = int.from_bytes(hashlib.sha512(sig[:32] + vk + msg).digest(), "little") % ed25519.L
        s = int.from_bytes(sig[32:], "little")
        return ed25519.encode_point(r255.sub(r255.mul_base(s), r255.mul(point, c) if c else r255.IDENTITY)) == sig[:32]

    def cofactored(vk, msg, sig):
        point = ed25519.decode_point(vk)
        c = int.from_bytes(hashlib.sha512(sig[:32] + vk + msg).digest(), "little") % ed25519.L
        s = int.from_bytes(sig[32:], "little")
        lhs = ed25519._mul_unreduced(r255.mul_base(s), 8)
        rhs = ed25519._mul_unreduced(r255.add(ed25519.decode_point(sig[:32]), r255.mul(point, c)), 8)
        return ed25519.encode_point(lhs) == ed25519.encode_point(rhs)

    by_name = {c[0]: c[1:] for c in CASES}
    assert cofactorless(*by_name["s_plus_l"])
    assert cofactorless(*by_name["vk_mixed_order"])
    assert cofactored(*by_name["r_torsion"])
    assert any(cofactorless(*by_name[name]) for name in by_name if name.startswith("vk_order_"))


def test_the_verifier_takes_bytes_only(backend_name):
    ops = native_backend.ops()
    vk = ops.ed25519_public_key(bytes(32))
    with pytest.raises(TypeError):
        ops.ed25519_verify(vk.hex(), b"m", bytes(64))
    with pytest.raises(TypeError):
        ops.ed25519_sign(bytes(32), "m")
    with pytest.raises(ValueError):
        ops.ed25519_sign(bytes(31), b"m")


# ---------------------------------------------------------------------------
# the scheme: what a signed slot list refuses


def _resealed(pp: dict, slots: list) -> dict:
    """*pp* with *slots* (records, digests recomputed) and a recomputed pp digest; the signature is kept."""
    setup = scheme._parse_setup(pp)
    out = copy.deepcopy(pp)
    out["slots"] = []
    for slot in slots:
        slot = dict(slot)
        pks = garbled.from_b64(slot["pks"], "pks")
        policy = None if slot["policy_digest"] is None else bytes.fromhex(slot["policy_digest"])
        slot["slot_digest"] = garbled.slot_digest(setup.setup_digest, slot["slot_id"], slot["label"], policy,
                                                  pks).hex()
        out["slots"].append(slot)
    out["slot_list_version"] = len(slots)
    out["pp_digest"] = garbled.pp_digest(setup.setup_digest, scheme.GC, setup.desc_json, out["max_keys"],
                                         [bytes.fromhex(s["slot_digest"]) for s in out["slots"]]).hex()
    return out


def _forged_slot(slot_id: int, m: int) -> dict:
    """A slot whose every secret key the forger knows."""
    pks = b"".join(bytes.fromhex(eg.to_hex(eg.mul_base(1000 + j))) for j in range(2 * m + 1))
    return {"slot_id": slot_id, "label": "forged", "policy_digest": None, "pks": garbled.b64(pks), "slot_digest": ""}


def _resigned(pp: dict, seed: bytes) -> dict:
    """*pp* made over by a forger with its own key: a new setup digest (the key is in it), every slot digest, the pp
    digest and the signature recomputed -- self-consistent public parameters of another key."""
    out = copy.deepcopy(pp)
    vk = ed25519.public_key(seed)
    out["authority_vk"] = vk.hex()
    sd = bcfe_kem.setup_digest(scheme.SCHEME_ID, 2, bytes.fromhex(out["circuit_digest"]), out["data_wires"],
                               out["gc_hash"], out["kem"], out["label_bits"], bytes.fromhex(out["setup_nonce"]),
                               out["sig"], vk)
    out["setup_digest"] = sd.hex()
    out = _resealed(out, out["slots"])
    message = garbled.slot_list_message(sd, out["slot_list_version"], bytes.fromhex(out["pp_digest"]))
    out["slot_list_signature"] = ed25519.sign(seed, message).hex()
    return out


def _signed_pps(tmp_path, n: int = 3):
    kg, BCFE = make(tmp_path)
    pps = []
    for i in range(n):
        kg.issue_key(w_of(i), requester="r{}".format(i), label="s{}".format(i))
        pps.append(kg.get_public_parameters())
    return kg, BCFE, pps


@pytest.mark.parametrize("tamper", ["pks", "label", "added", "cut", "replaced", "reordered", "signature",
                                    "other_version_signature", "stripped"])
def test_a_changed_slot_list_is_refused(tmp_path, tamper):
    kg, BCFE, pps = _signed_pps(tmp_path)
    pp = pps[-1]
    m = scheme._parse_setup(pp).m
    if tamper == "pks":
        slots = copy.deepcopy(pp["slots"])
        data = bytearray(garbled.from_b64(slots[1]["pks"], "pks"))
        data[32 * 3:32 * 4] = bytes.fromhex(eg.to_hex(eg.mul_base(7)))
        slots[1]["pks"] = garbled.b64(bytes(data))
        bad = _resealed(pp, slots)
    elif tamper == "label":
        slots = copy.deepcopy(pp["slots"])
        slots[0]["label"] = "s2"
        bad = _resealed(pp, slots)
    elif tamper == "added":
        bad = _resealed(pp, pp["slots"] + [_forged_slot(pp["slots"][-1]["slot_id"] + 1, m)])
        bad["max_keys"] = max(bad["max_keys"], len(bad["slots"]))
        bad = _resealed(bad, bad["slots"])
    elif tamper == "cut":
        bad = _resealed(pp, pp["slots"][:-1])
    elif tamper == "replaced":
        forged = _forged_slot(pp["slots"][1]["slot_id"], m)
        bad = _resealed(pp, [pp["slots"][0], forged, pp["slots"][2]])
    elif tamper == "reordered":
        bad = _resealed(pp, [pp["slots"][1], pp["slots"][0], pp["slots"][2]])
    elif tamper == "signature":
        bad = copy.deepcopy(pp)
        sig = bytearray(bytes.fromhex(bad["slot_list_signature"]))
        sig[40] ^= 1
        bad["slot_list_signature"] = sig.hex()
    elif tamper == "other_version_signature":
        bad = copy.deepcopy(pp)
        bad["slot_list_signature"] = pps[0]["slot_list_signature"]
    elif tamper == "stripped":                      # a downgrade to version 1: the setup digest no longer matches
        bad = {k: v for k, v in copy.deepcopy(pp).items() if k not in ("sig", "authority_vk", "slot_list_signature")}
        bad["bcfe_version"] = 1
    with pytest.raises(FEValidationError) as info:
        BCFE({"keys": {"pp": bad}, "authority_vk": kg.verification_key})
    if tamper in ("pks", "label", "added", "cut", "replaced", "signature", "other_version_signature"):
        assert "signature" in str(info.value)
    crypto = BCFE({"keys": {"pp": copy.deepcopy(pp)}, "authority_vk": kg.verification_key})
    crypto.keys["pp"] = bad                           # checked again at every use
    with pytest.raises(FEValidationError):
        crypto.encrypt({"x": [1, 0]})


def test_a_signature_names_its_version_and_setup(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 2)
    setup = scheme._parse_setup(pps[1])
    d = bytes.fromhex(pps[1]["pp_digest"])
    assert garbled.slot_list_message(setup.setup_digest, 1, d) != garbled.slot_list_message(setup.setup_digest, 2, d)
    sig = bytes.fromhex(pps[1]["slot_list_signature"])
    vk = setup.vk
    ops = native_backend.ops()
    assert ops.ed25519_verify(vk, garbled.slot_list_message(setup.setup_digest, 2, d), sig)
    assert not ops.ed25519_verify(vk, garbled.slot_list_message(setup.setup_digest, 1, d), sig)
    assert not ops.ed25519_verify(vk, garbled.slot_list_message(bytes(32), 2, d), sig)
    # the version of each public parameters is the one signed
    for pp in pps:
        msg = garbled.slot_list_message(setup.setup_digest, pp["slot_list_version"], bytes.fromhex(pp["pp_digest"]))
        assert ops.ed25519_verify(vk, msg, bytes.fromhex(pp["slot_list_signature"]))
    # a new max_keys: same version, another pp digest, another signature
    kg.set_max_keys(9)
    raised = kg.get_public_parameters()
    assert raised["slot_list_version"] == pps[1]["slot_list_version"]
    assert raised["slot_list_signature"] != pps[1]["slot_list_signature"]
    BCFE({"keys": {"pp": raised}, "authority_vk": kg.verification_key}).encrypt({"x": [0, 1]})


def test_another_key_is_refused_by_a_pinned_encryptor(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 2)
    m = scheme._parse_setup(pps[-1]).m
    forged = _resigned(_resealed(pps[-1], pps[-1]["slots"] + [_forged_slot(5, m)]), hashlib.sha256(b"x").digest())
    BCFE({"keys": {"pp": forged}})                    # self-consistent: it reads
    with pytest.raises(FEValidationError, match="another key"):
        BCFE({"keys": {"pp": forged}, "authority_vk": kg.verification_key})
    with pytest.raises(FEConfigError, match="pinned"):
        BCFE({"keys": {"pp": forged}, "security_profile": "standard"}).encrypt({"x": [1, 1]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BCFE({"keys": {"pp": forged}}).encrypt({"x": [1, 1]})
    assert [w for w in caught if issubclass(w.category, FESecurityWarning) and "pinned" in str(w.message)]


def test_a_pinned_encryptor_refuses_rollback_and_forks(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 3)
    vk = kg.verification_key
    crypto = BCFE({"keys": {"pp": pps[1]}, "authority_vk": vk})
    crypto.encrypt({"x": [1, 0]})
    crypto.keys["pp"] = pps[2]                        # newer: fine
    crypto.encrypt({"x": [1, 0]})
    crypto.keys["pp"] = pps[0]                        # a genuine but older list
    with pytest.raises(FEValidationError, match="rolled back"):
        crypto.encrypt({"x": [1, 0]})
    with pytest.raises(FEValidationError, match="min_slot_list_version"):
        BCFE({"keys": {"pp": pps[0]}, "authority_vk": vk, "min_slot_list_version": 2}).encrypt({"x": [1, 0]})
    BCFE({"keys": {"pp": pps[1]}, "authority_vk": vk, "min_slot_list_version": 2}).encrypt({"x": [1, 0]})
    # a fork: a copy of the instance directory issues another slot -- same setup and version, another list
    copy_root = tmp_path / "copy"
    shutil.copytree(kg.directory, copy_root / "authority" / "bcfe" / os.path.basename(kg.directory))
    twin = BCFEGCRistretto255KeyGenerator.open(copy_root / "authority" / "bcfe" / os.path.basename(kg.directory))
    kg.issue_key(w_of(5), requester="r5")
    twin.issue_key(w_of(6), requester="r6")
    a, b = kg.get_public_parameters(), twin.get_public_parameters()
    assert a["slot_list_version"] == b["slot_list_version"] and a["pp_digest"] != b["pp_digest"]
    crypto = BCFE({"keys": {"pp": a}, "authority_vk": vk})
    crypto.encrypt({"x": [0, 0]})
    crypto.keys["pp"] = b
    with pytest.raises(FEValidationError, match="forked"):
        crypto.encrypt({"x": [0, 0]})


def test_standard_needs_a_pinned_key_and_toy_warns(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 1)
    with pytest.raises(FEConfigError):
        BCFE({"keys": {"pp": pps[0]}, "security_profile": "standard"}).encrypt({"x": [1, 1]})
    ct = BCFE({"keys": {"pp": pps[0]}, "security_profile": "standard", "authority_vk": kg.verification_key}).encrypt(
        {"x": [1, 1]})
    assert ct["bcfe_version"] == 2
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        BCFE({"keys": {"pp": pps[0]}}).encrypt({"x": [1, 1]})
        BCFE({"keys": {"pp": pps[0]}, "authority_vk": bytes.fromhex(kg.verification_key)}).encrypt({"x": [1, 1]})
    assert [str(w.message) for w in caught if issubclass(w.category, FESecurityWarning)] == [scheme.UNPINNED_WARNING]
    for bad in ("00" * 32, "zz" * 32, kg.verification_key.upper(), 5, bytes(31)):
        with pytest.raises(FEValidationError):
            BCFE({"keys": {"pp": pps[0]}, "authority_vk": bad})
    for bad in (-1, True, "1", 1 << 63):
        with pytest.raises(FEValidationError):
            BCFE({"keys": {"pp": pps[0]}, "min_slot_list_version": bad})
    with pytest.raises(FEValidationError):
        BCFE({"keys": {"pp": pps[0]}, "security_profile": "strong"})


def test_the_signature_is_the_same_in_both_backends(tmp_path):
    kg, _, pps = _signed_pps(tmp_path, 2)
    try:
        with native_backend.backend("native"):
            native = kg.get_public_parameters()
    except ImportError:
        pytest.skip("the native extension is not built")
    with native_backend.backend("python"):
        python = kg.get_public_parameters()
    assert native == python == pps[-1]


def test_the_signing_key_stays_in_its_file(tmp_path, caplog):
    caplog.set_level("DEBUG")
    kg, BCFE, pps = _signed_pps(tmp_path, 2)
    signing = json.load(open(os.path.join(kg.directory, scheme.SIGNING_FILE)))
    assert sorted(signing) == sorted(scheme.SIGNING_FIELDS)
    assert os.stat(os.path.join(kg.directory, scheme.SIGNING_FILE)).st_mode & 0o077 == 0
    seed = bytes.fromhex(signing["seed"])
    key = kg.issue_key(w_of(0), requester="r0")
    ct = BCFE({"keys": {"pp": pps[-1]}, "authority_vk": kg.verification_key}).encrypt({"x": [1, 1]})
    public = [json.dumps(r) for r in (pps[-1], key, ct)]
    public += [open(os.path.join(kg.directory, name)).read() for name in ("setup.json", "slots.json")]
    public.append(caplog.text)
    public.append(repr(kg))
    for form in (seed.hex(), garbled.b64(seed), seed.hex().upper()):
        assert not any(form in text for text in public)


@pytest.mark.parametrize("damage", ["missing", "other_seed", "other_setup", "readable_by_others", "extra_field"])
def test_open_checks_the_signing_key(tmp_path, damage):
    kg, _, _ = _signed_pps(tmp_path, 1)
    path = os.path.join(kg.directory, scheme.SIGNING_FILE)
    data = json.load(open(path))
    if damage == "missing":
        os.remove(path)
    elif damage == "other_seed":
        data["seed"] = hashlib.sha256(b"other").hexdigest()
    elif damage == "other_setup":
        data["setup_digest"] = "00" * 32
    elif damage == "extra_field":
        data["note"] = "x"
    if damage in ("other_seed", "other_setup", "extra_field"):
        with open(path, "w") as f:
            json.dump(data, f)
    if damage == "readable_by_others":
        os.chmod(path, 0o644)
    with pytest.raises(FEConfigError):
        BCFEGCRistretto255KeyGenerator.open(kg.directory)


# ---------------------------------------------------------------------------
# records of bcfe_version 1 (unsigned slot lists), written by the first version


def _v1():
    with open(os.path.join(KAT_DIR, "v1_records.json")) as f:
        return json.load(f)


def test_v1_records_still_read_and_decrypt(backend_name):
    fx = _v1()
    _, BCFE = pyfe4ai.create(SCHEME, circuit=SMALL)
    crypto = BCFE({"keys": {"pp": fx["pp"]}})
    assert crypto.decrypt(fx["ct"], fx["key"]) == fx["output"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ct = crypto.encrypt(fx["x"])
    assert [str(w.message) for w in caught if issubclass(w.category, FESecurityWarning)] == [scheme.UNSIGNED_WARNING]
    assert ct["bcfe_version"] == 1
    assert crypto.decrypt(ct, fx["key"]) == fx["output"]
    with pytest.raises(FEConfigError):
        BCFE({"keys": {"pp": fx["pp"]}, "security_profile": "standard"}).encrypt(fx["x"])
    vk = ed25519.public_key(bytes(32)).hex()
    with pytest.raises(FEValidationError, match="unsigned"):
        BCFE({"keys": {"pp": fx["pp"]}, "authority_vk": vk})


def test_v1_records_are_not_mixed_with_v2(tmp_path):
    fx = _v1()
    _, BCFE = pyfe4ai.create(SCHEME, circuit=SMALL)
    bad = dict(fx["pp"], slot_list_signature="00" * 64)
    with pytest.raises(FEValidationError, match="exactly the fields"):
        BCFE({"keys": {"pp": bad}})
    crypto = BCFE({"keys": {"pp": fx["pp"]}})
    for record, error in ((dict(fx["key"], bcfe_version=2), pyfe4ai.FEKeyError),
                          (dict(fx["ct"], bcfe_version=2), FEValidationError)):
        with pytest.raises(error, match="bcfe_version"):
            if "components" in record:
                crypto.decrypt(record, fx["key"])
            else:
                crypto.decrypt(fx["ct"], record)


def test_a_v1_instance_reopens_and_issues(tmp_path):
    fx = _v1()
    setup_digest = fx["pp"]["setup_digest"]
    directory = tmp_path / "authority" / "bcfe" / setup_digest
    directory.mkdir(parents=True, mode=0o700)
    for name, content in fx["instance_files"].items():
        path = directory / name
        path.write_text(json.dumps(content))
        os.chmod(path, 0o644 if name in ("setup.json", "slots.json") else 0o600)
    kg = BCFEGCRistretto255KeyGenerator.open(directory)
    assert kg.verification_key is None
    assert kg.get_public_parameters() == fx["pp"]
    again = kg.issue_key(fx["w"], requester=fx["requester"])
    assert again == fx["key"]
    key = kg.issue_key({"weights": [-1, 1], "bias": 0}, requester="holder-b")
    pp = kg.get_public_parameters()
    assert key["bcfe_version"] == pp["bcfe_version"] == 1 and "slot_list_signature" not in pp
    _, BCFE = pyfe4ai.create(SCHEME, circuit=SMALL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FESecurityWarning)
        ct = BCFE({"keys": {"pp": pp}}).encrypt({"x": [1, 1]})
    assert BCFE({"keys": {"pp": pp}}).decrypt(ct, key) == {"decision": 1}


# ---------------------------------------------------------------------------
# the signed slot list: options, records and checks


def test_an_unknown_crypto_option_is_refused(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 1)
    for name in ("authority_key", "securityprofile", "min_version"):
        with pytest.raises(FEConfigError, match="no option"):
            BCFE({"keys": {"pp": pps[0]}, name: kg.verification_key})
    BCFE({"keys": {"pp": pps[0]}, "id": "enc-1", "cache_dir": str(tmp_path), "authority_vk": kg.verification_key})


def test_the_history_advances_only_on_a_successful_encryption(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 3)
    crypto = BCFE({"keys": {"pp": pps[0]}, "authority_vk": kg.verification_key})
    crypto.encrypt({"x": [1, 0]})
    crypto.keys["pp"] = pps[2]
    with pytest.raises(FEValidationError):
        crypto.encrypt({"x": [99, 99]})                              # outside the layout: nothing encrypted
    crypto.keys["pp"] = pps[1]                                        # still extends the last list encrypted to
    crypto.encrypt({"x": [1, 0]})
    crypto.keys["pp"] = pps[0]
    with pytest.raises(FEValidationError, match="rolled back"):
        crypto.encrypt({"x": [1, 0]})


def test_copies_and_pickles_own_their_history(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 2)
    crypto = BCFE({"keys": {"pp": pps[1]}, "authority_vk": kg.verification_key})
    crypto.encrypt({"x": [1, 0]})
    for twin in (copy.copy(crypto), copy.deepcopy(crypto), pickle.loads(pickle.dumps(crypto))):
        assert twin._latest == crypto._latest and twin._latest is not crypto._latest
        twin.keys = {"pp": pps[0]}
        with pytest.raises(FEValidationError, match="rolled back"):
            twin.encrypt({"x": [1, 0]})


def test_a_pickle_of_the_first_version_loads_unpinned(tmp_path):
    kg, BCFE, pps = _signed_pps(tmp_path, 1)
    crypto = BCFE({"keys": {"pp": pps[0]}})
    state = crypto.__getstate__()
    for name in ("security_profile", "authority_vk", "min_slot_list_version", "_latest"):
        state.pop(name)
    old = BCFE.__new__(BCFE)
    old.__setstate__(state)
    assert (old.security_profile, old.authority_vk, old.min_slot_list_version, old._latest) == ("toy", None, 0, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FESecurityWarning)
        old.encrypt({"x": [1, 1]})


@pytest.mark.parametrize("key_mode", ["h1", "h2"])
def test_an_instance_without_its_signing_key_issues_nothing(tmp_path, key_mode):
    kg, BCFE = make(tmp_path, key_mode=key_mode)
    pp = kg.get_public_parameters()
    os.remove(os.path.join(kg.directory, scheme.SIGNING_FILE))
    before = open(os.path.join(kg.directory, "slots.json")).read() if os.path.exists(
        os.path.join(kg.directory, "slots.json")) else None
    with pytest.raises(FEConfigError):
        if key_mode == "h1":
            kg.issue_key(w_of(0), requester="r")
        else:
            kg.authorize(BCFE.key_holder(pp).request(w_of(0)), requester="r")
    after = open(os.path.join(kg.directory, "slots.json")).read() if os.path.exists(
        os.path.join(kg.directory, "slots.json")) else None
    assert before == after
