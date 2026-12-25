"""Decentralised key derivation must reveal the functional key and nothing more.

The MCFE2 layer reveals the *integer* sum of the clients' contributions.
CDGPP18 contributions reduced mod q would expose the carry of that sum (a
comparison oracle on the clients' secrets); LWE contributions reduced mod q
would expose, per coordinate, how many y_i t_i are negative, and LWE
contributions sent over Z expose floor(sum y_i s_i / q) of the uniform s
part. Both schemes therefore reduce the uniform part mod q and mask it with
q rho_i; the small t part of the LWE keys stays over Z."""

import os
import random

import gmpy2 as gp
import pytest

from pyfe4ai.schemes.mcfe.ddh_decentralized import DecentralizedMCFEDDH, DecentralizedMCFEDDHKeyGenerator
from pyfe4ai.schemes.mcfe.decentralize import combine_contributions
from pyfe4ai.schemes.mcfe.lwe_decentralized import DecentralizedMCFELWE, DecentralizedMCFELWEKeyGenerator

NIDS = ["nid_0", "nid_1", "nid_2"]


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", os.path.join(tmp_path, "config"))


def _shares(kg, crypto_cls, weights):
    pp = kg.get_public_parameters()
    clients = {nid: crypto_cls({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}}) for nid in NIDS}
    return pp, {nid: clients[nid].derive_function_decryption_key_share(weights) for nid in NIDS}


def test_ddh_shares_hide_the_carry_of_the_reduced_contributions():
    kg = DecentralizedMCFEDDHKeyGenerator({"sec_param": 64, "n": 3, "lst_nid": NIDS, "eta": 2})
    kg.setup()
    rng = random.Random(4)
    quotients = []
    for _ in range(4):
        weights = {nid: [rng.randint(-9, 9) for _ in range(2)] for nid in NIDS}
        pp, shares = _shares(kg, DecentralizedMCFEDDH, weights)
        q = (gp.mpz(pp["p"]) - 1) // 2
        sums = combine_contributions(pp["n2_mod"], {n: s["c"] for n, s in shares.items()}, NIDS)
        quotients += [int(v // q) for v in sums]
        # repeated derivation for the same weights gives the same share (no averaging)
        assert _shares(kg, DecentralizedMCFEDDH, weights)[1] == shares
    # the bare carry lies in 0..n-1; with masking the quotient is spread over 2^stat_param n
    assert min(quotients) > len(NIDS)


def test_lwe_shares_hide_the_carry_of_the_s_part():
    kg = DecentralizedMCFELWEKeyGenerator({"n": 3, "lst_nid": NIDS, "eta": 2, "lwe_n": 16})
    kg.setup()
    n0, q = kg.params["n0"], kg.q
    rng = random.Random(5)
    quotients = []
    for _ in range(3):
        weights = {nid: [rng.randint(-9, 9) for _ in range(2)] for nid in NIDS}
        pp, shares = _shares(kg, DecentralizedMCFELWE, weights)
        sums = combine_contributions(pp["n2_mod"], {n: s["c"] for n, s in shares.items()}, NIDS)
        exact = [
            sum(y * int(z_j[c]) for nid in NIDS for y, z_j in zip(weights[nid], kg.msk["z"][nid]))
            for c in range(kg.dim)
        ]
        assert [v % q for v in sums] == [v % q for v in exact]  # the key of Fig. 4 mod q
        assert sums[n0:] == exact[n0:]  # t over Z: nothing about the signs of the y_i t_i
        quotients += [int(v // q) for v in sums[:n0]]
        # repeated derivation for the same weights gives the same share (no averaging)
        assert _shares(kg, DecentralizedMCFELWE, weights)[1] == shares
    # over Z the quotient is floor(sum y s / q), reduced it is a carry in 0..n-1; masked it spreads over
    # 2^stat_param n
    assert min(quotients) > len(NIDS)


# -- the label H(y) hashes the weights as JSON, whose keys are strings, while a client reads its weight under its
# own id. For the integer id 1, {1: y} and {"1": y} hash alike (so do {True: y} and {"true": y}, {1.0: y} and
# {"1.0": y}) while the client reads y only from the first; for the string id "1", {"1": y} and {1: y}. Two shares
# of one client under one label with different contributions would open that contribution (the MCFE2 masks cancel
# in their quotient), so a client reads the weights once, keyed by the client ids themselves, and refuses keys that
# are not client ids of their type.

import collections  # noqa: E402
import enum  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from pyfe4ai.core.exceptions import FEValidationError  # noqa: E402
from pyfe4ai.schemes.mcfe.paillier_decentralized import (  # noqa: E402
    DecentralizedMCFEPaillier,
    DecentralizedMCFEPaillierKeyGenerator,
)

SCHEMES = {
    "ddh": (DecentralizedMCFEDDHKeyGenerator, DecentralizedMCFEDDH, {"sec_param": 64, "eta": 2}),
    "paillier": (DecentralizedMCFEPaillierKeyGenerator, DecentralizedMCFEPaillier, {"sec_param": 64, "eta": 2}),
    "lwe": (DecentralizedMCFELWEKeyGenerator, DecentralizedMCFELWE, {"eta": 2, "lwe_n": 16}),
}


def _client(scheme, nids, nid):
    kg_cls, crypto_cls, config = SCHEMES[scheme]
    kg = kg_cls(dict(config, n=len(nids), lst_nid=nids))
    kg.setup()
    return crypto_cls({"id": nid, "keys": {"pp": kg.get_public_parameters(), "sk": kg.get_private_keys(nid)}})


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
@pytest.mark.parametrize(
    "nids, other_spelling",
    [
        ([0, 1, 2], "1"),  # json writes the key 1 as "1"
        ([0, 1, 2], True),  # True == 1, so client 1 reads it, but json writes "true"
        ([0, 1, 2], 1.0),  # likewise, json writes "1.0"
        ([0, 1, 2], np.int64(1)),
        ([0, 1, 2], 7),  # not a client at all
        (["0", "1", "2"], 1),
        (["false", "true", "x"], True),
        (["null", "1.0", "x"], None),
        (["null", "1.0", "x"], 1.0),
        (["NaN", "Infinity", "x"], float("inf")),
    ],
)
def test_weights_must_name_clients_by_their_ids(scheme, nids, other_spelling):
    client = _client(scheme, nids, nids[1])
    assert client.derive_function_decryption_key_share({nids[1]: [1]})["c"]  # the id itself is fine
    with pytest.raises(FEValidationError, match="not a client id"):
        client.derive_function_decryption_key_share({other_spelling: [1]})
    with pytest.raises(FEValidationError, match="not a client id"):
        client.derive_function_decryption_key_share({nids[0]: [2], other_spelling: [1]})


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
@pytest.mark.parametrize("read, unread", [({1: [1]}, {"1": [1]}), ({True: [1]}, {"true": [1]}), ({1.0: [1]}, {"1.0": [1]})])
def test_one_label_never_carries_two_contributions_of_a_client(scheme, read, unread):
    """The attack itself: client 1 reads [1] from *read* and nothing from *unread*, whose JSON (the label) is the
    same; at most the canonical {1: [1]} is answered."""
    assert json.dumps(read, sort_keys=True) == json.dumps(unread, sort_keys=True)
    assert read.get(1) == [1] and unread.get(1) is None
    client = _client(scheme, [0, 1, 2], 1)
    for weights in (read, unread):
        if weights == {1: [1]} and type(next(iter(weights))) is int:
            assert client.derive_function_decryption_key_share(weights)["c"]
        else:
            with pytest.raises(FEValidationError, match="not a client id"):
                client.derive_function_decryption_key_share(weights)


class _LyingInt(int):
    """Hashes and compares like the client id 1, while json writes its own value."""

    def __hash__(self):
        return hash(1)

    def __eq__(self, other):
        return other == 1 or int.__eq__(self, other)


class _GetLiar(dict):
    def get(self, key, default=None):
        return [1, 0] if key == 1 else dict.get(self, key, default)


class _TwoFaced(list):
    """Iterates as [0, 0] for int_vector (the label) and as [1, 0] for everyone else."""

    def __iter__(self):
        return iter([0, 0] if sys._getframe(1).f_code.co_name == "int_vector" else [1, 0])


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
@pytest.mark.parametrize("case", ["lying-int-key", "dict-subclass-get", "two-faced-value"])
def test_the_weights_are_read_once(scheme, case):
    """Objects that read one way for the label and another for the client: the client reads the weights once, so
    a label never carries two contributions (the second share equals the first, or the labels differ)."""
    client = _client(scheme, [0, 1, 2], 1)
    if case == "lying-int-key":
        odd, plain = {_LyingInt(2): [1, 0]}, {2: [1, 0]}
    elif case == "dict-subclass-get":
        odd, plain = _GetLiar({2: [1, 0]}), {2: [1, 0]}
    else:
        odd, plain = {1: _TwoFaced([1, 0])}, {1: [0, 0]}
    a = client.derive_function_decryption_key_share(odd)
    b = client.derive_function_decryption_key_share(plain)
    assert a["weights_id"] != b["weights_id"] or a["c"] == b["c"]


class _Id(enum.IntEnum):
    ONE = 1


@pytest.mark.parametrize("scheme", sorted(SCHEMES))
def test_valid_weights_give_the_same_share_in_any_form(scheme):
    client = _client(scheme, [0, 1, 2], 1)
    share = client.derive_function_decryption_key_share({0: [2, 1], 1: [3, -1]})
    for weights in (
        collections.OrderedDict([(1, [3, -1]), (0, [2, 1])]),
        {_Id.ONE: (3, -1), 0: np.array([2, 1])},
        {0: [2.0, 1], 1: [np.int64(3), -1]},
    ):
        assert client.derive_function_decryption_key_share(weights) == share
