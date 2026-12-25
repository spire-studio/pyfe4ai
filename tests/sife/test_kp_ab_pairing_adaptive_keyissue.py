"""Threshold key issuance of sife/kp_ab_pairing_adaptive (experimental): the conditions of its security argument.

The protocol: Shamir shares (degree tau) of f1*, f2*, z f3*, W_k, z h3*; PRSS coins named by the request digest and
the row; local degree-2 tau products; 2 tau + 1 servers; zero-sum masks; the combiner's check (V_KP).
"""

import copy
import hashlib
import itertools
import json
import os
import sys

import pytest

import pyfe4ai
from tests.pairing_group import GROUP, skip_unless_available  # noqa: E402

skip_unless_available()

from pyfe4ai.core.exceptions import FEConfigError, FEKeyError, FESchemeError, FEValidationError  # noqa: E402
from pyfe4ai.core.formats.pairing import KPABAdaptiveFunctionalKey  # noqa: E402
from pyfe4ai.policy import canonical_encoding, compile_formula, parse, policy_digest  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_backend import G2, multiexp, pow_many  # noqa: E402
from pyfe4ai.primitives.pairing.pairing_utils import serialize_matrix_g  # noqa: E402
from pyfe4ai.schemes.common.ac_codec import read_elements, serialize_vec  # noqa: E402
from pyfe4ai.schemes.sife import kp_ab_pairing_adaptive_keyissue as ki  # noqa: E402
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import SIFEKPABPairingAdaptive, copy_to_zq  # noqa: E402
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive_keyissue import (  # noqa: E402
    SIFEKPABPairingAdaptiveDealer,
    SIFEKPABPairingAdaptiveKeyCombiner,
    SIFEKPABPairingAdaptiveKeyServer,
)
from pyfe4ai.schemes.threshold.sharing import lagrange_coefficient_at_zero  # noqa: E402

ETA = 3
X = [3, -1, 7]
Y = [1, -2, 4]
SERVERS = ["ks1", "ks2", "ks3", "ks4", "ks5"]
CONFIG = {"eta": ETA, "bound_x": 10, "bound_y": 10, "max_copies": 2, "pairing_group_param": GROUP}


@pytest.fixture(autouse=True)
def own_parameter_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def _allow(request, requester, history):
    return True


def _system(tau=1, servers=SERVERS[:3], approve=_allow, capture=None, **config):
    """(dealer, pp, key-server record, servers, combiner, crypto); with *capture* (a dict) the master key is copied
    into it before the dealer drops it, and the share records too (white-box tests only)."""
    dealer = SIFEKPABPairingAdaptiveDealer(dict(CONFIG, **config), list(servers), tau)
    if capture is not None:
        kg = dealer._kg
        setup = kg.setup

        def spy():
            setup()
            capture.update(dict(kg.msk))  # the dealer drops the dict, it does not change it
            capture["order"] = int(kg.order)
            capture["group"] = kg.group
        kg.setup = spy
    dealer.setup()
    pp, ks = dealer.get_public_parameters(), dealer.key_servers()
    shares = {s: dealer.server_share(s) for s in servers}
    if capture is not None:
        capture["shares"] = copy.deepcopy(shares)
    key_servers = {s: SIFEKPABPairingAdaptiveKeyServer(pp, ks, shares[s], approve) for s in servers}
    return (dealer, pp, ks, key_servers, SIFEKPABPairingAdaptiveKeyCombiner(pp, ks),
            SIFEKPABPairingAdaptive({"keys": {"pp": pp}}))


@pytest.fixture
def system():
    return _system()


def _issue(key_servers, request, requester=None):
    return [key_servers[s].issue(request, requester or request["sid"]) for s in request["servers"]]


def _resign(request):
    request = copy.deepcopy(request)
    request["digest"] = ki.request_digest(request)
    return request


def _ip(x, y):
    return sum(a * b for a, b in zip(x, y))


# -- G2 helpers for white-box deviations ---------------------------------------------------


def _key_elements(group, key):
    rows = [read_elements(group, row, G2, "k_rows") for row in key["k_rows"]]
    return rows, read_elements(group, key["k_ipfe"], G2, "k_ipfe")


def _times(group, record, rows, ipfe):
    """*record* (a partial key or a key) with every component multiplied by the matching element of rows / ipfe."""
    out = copy.deepcopy(record)
    k_rows, k_ipfe = _key_elements(group, record)
    out["k_rows"] = serialize_matrix_g(group, [[multiexp([a, b], [1, 1], group) for a, b in zip(r, d)]
                                               for r, d in zip(k_rows, rows)])
    out["k_ipfe"] = serialize_vec(group, [multiexp([a, b], [1, 1], group) for a, b in zip(k_ipfe, ipfe)])
    return out


def _g2_vectors(group, g2, rows_exps, ipfe_exps, order):
    return ([pow_many(g2, [e % order for e in exps], group) for exps in rows_exps],
            pow_many(g2, [e % order for e in ipfe_exps], group))


def _zero(p, nrows):
    return [[0] * p.f_dim for _ in range(nrows)], [0] * p.h_dim


# -- correctness ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau, servers, chosen", [
    (1, SERVERS[:3], SERVERS[:3]),
    (1, SERVERS[:4], ["ks1", "ks2", "ks4"]),
    (1, SERVERS[:4], ["ks2", "ks3", "ks4"]),
    (2, SERVERS, SERVERS),
])
def test_a_quorum_of_partial_keys_gives_a_key_of_the_scheme(tau, servers, chosen):
    _, pp, ks, key_servers, comb, crypto = _system(tau, servers)
    request = comb.new_request("alice", Y, "and(org:A, role:auditor)", chosen)
    dk = comb.combine(request, _issue(key_servers, request))
    assert list(dk) == list(KPABAdaptiveFunctionalKey.FIELDS)
    assert crypto.decrypt(crypto.encrypt(X, attributes=["org:A", "role:auditor"]), dk) == _ip(X, Y)
    with pytest.raises(FEKeyError):
        crypto.decrypt(crypto.encrypt(X, attributes=["org:A"]), dk)


@pytest.mark.parametrize("policy, held", [
    ("or(and(org:A, org:B), and(org:A, org:C))", ["org:A", "org:C"]),   # copies of org:A
    ("2of(org:A, or(org:A, org:B), org:C)", ["org:A"]),
    ("2of(org:A, org:B, role:auditor)", ["org:B", "role:auditor"]),
    ("org:C", ["org:C"]),
])
def test_policies_with_copies(system, policy, held):
    _, _, _, key_servers, comb, crypto = system
    request = comb.new_request("bob", [2, 0, -3], policy, ["ks1", "ks2", "ks3"])
    dk = comb.combine(request, _issue(key_servers, request))
    assert crypto.decrypt(crypto.encrypt(X, attributes=held), dk) == 2 * 3 - 3 * 7


def test_the_combined_key_is_keygen_with_the_prss_coins():
    """tau + 1 servers' PRSS shares interpolate to the coins, which are the sums of the PRF values of all the
    sharing's PRSS keys (computed independently here, so a public coin or one key for every set fails), and the
    product of the partial keys is the key generator's key for those coins, element by element."""
    msk = {}
    _, pp, ks, key_servers, comb, _ = _system(2, SERVERS, capture=msk)
    order, group = msk["order"], msk["group"]
    policy = "or(and(org:A, org:B), and(org:A, org:C))"
    request = comb.new_request("alice", Y, policy, SERVERS)
    dk = comb.combine(request, _issue(key_servers, request))
    digest = bytes.fromhex(request["digest"])
    msp = compile_formula(parse(policy), order)
    p = key_servers["ks1"]._p

    def coin(kind, index, chosen):
        xs = [p.points[s] for s in chosen]
        values = [key_servers[s]._coin(digest, kind, index) for s in chosen]
        return sum(int(lagrange_coefficient_at_zero(x, xs, order)) * v for x, v in zip(xs, values)) % order

    # every PRSS key of the sharing, one per tau-set, all different: the coins are secret
    prss_keys = {}
    for share in msk["shares"].values():
        prss_keys.update(share["prss_keys"])
    assert len(prss_keys) == len(list(itertools.combinations(SERVERS, 2))) == len(set(prss_keys.values()))

    def secret(kind, index):
        """The coin as the protocol defines it, sum over the tau-sets A of F(k_A, d, name), computed here from
        the dealer's keys (the name: kind and index, 1 + 4 bytes)."""
        name = bytes([kind]) + index.to_bytes(4, "big")
        return sum(ki._prf(bytes.fromhex(k), ki.DST_COIN, digest, name, order) for k in prss_keys.values()) % order

    for chosen in (SERVERS[:3], SERVERS[2:]):      # any tau + 1 servers give the same coin (degree tau)
        assert coin(ki._PI, 0, chosen) == coin(ki._PI, 0, SERVERS[:3]) == secret(ki._PI, 0)
    pis = [secret(ki._PI, r) for r in range(msp.num_rows)]
    a0 = secret(ki._A0, 0)
    v = [secret(ki._V, c) for c in range(1, msp.num_cols)]
    assert [coin(ki._PI, r, SERVERS[2:]) for r in range(msp.num_rows)] == pis
    shares = msp.shares(a0, v)
    f_star = [[int(x) for x in row] for row in msk["f_star"]]
    h_star = [[int(x) for x in row] for row in msk["h_star"]]
    z = int(msk["z"])
    copies = {}
    rows = []
    for label, pi, a in zip(msp.row_labels, pis, shares):
        copies[label] = copies.get(label, 0) + 1
        x = copy_to_zq(label, copies[label], order)
        rows.append([pi * x * f1 + pi * f2 + a * z * f3 for f1, f2, f3 in zip(*f_star)])
    sy = sum(int(s) * w for s, w in zip(msk["s"], Y))
    uy = sum(int(u) * w for u, w in zip(msk["u"], Y))
    ipfe = [sy * h1 + uy * h2 + a0 * z * h3 for h1, h2, h3 in zip(*h_star)]
    expected_rows, expected_ipfe = _g2_vectors(group, msk["g2"], rows, ipfe, order)
    got_rows, got_ipfe = _key_elements(group, dk)
    assert got_rows == expected_rows and got_ipfe == expected_ipfe
    assert len(set(pis)) == len(pis)              # the two copies of org:A have different coins


def test_json_round_trips(system):
    _, pp, ks, key_servers, comb, crypto = system
    j = lambda o: json.loads(json.dumps(o))  # noqa: E731
    request = j(comb.new_request("alice", [1, 1, 1], "org:A", ["ks1", "ks2", "ks3"]))
    partials = [j(p) for p in _issue(key_servers, request)]
    dk = j(SIFEKPABPairingAdaptiveKeyCombiner(j(pp), j(ks)).combine(request, partials))
    assert crypto.decrypt(crypto.encrypt(X, attributes=["org:A"]), dk) == sum(X)


# -- determinism, digests, PRF, names ----------------------------------------------------------


def test_a_repeated_request_gets_the_same_partial_key(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    assert _issue(key_servers, request) == _issue(key_servers, request)
    other = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])  # a new id
    assert other["digest"] != request["digest"]
    assert _issue(key_servers, other)[0]["k_ipfe"] != _issue(key_servers, request)[0]["k_ipfe"]


def test_the_digest_covers_every_field(system):
    _, _, _, _, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    assert len(request["digest"]) == 2 * ki.DIGEST_BYTES
    changes = {"id": "00" * 16, "sid": "mallory", "y": ["1", "2", "4"], "policy": '["leaf","org:B"]',
               "policy_digest": "00" * 32, "servers": ["ks1", "ks2"], "pp_binding": "x", "keyservers": "y",
               "version": "z"}
    for field, value in changes.items():
        assert ki.request_digest(dict(request, **{field: value})) != request["digest"], field


def test_another_quorum_gives_other_coins_and_masks():
    """The digest covers Q, so the same content to another quorum gets other coins and masks
    (without it, two quorums with a common honest part would unmask the honest shares)."""
    _, _, _, key_servers, comb, _ = _system(1, SERVERS[:4])
    r1 = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    r2 = _resign(dict(r1, servers=["ks1", "ks2", "ks4"]))
    assert r1["digest"] != r2["digest"]
    server = key_servers["ks1"]
    d1, d2 = bytes.fromhex(r1["digest"]), bytes.fromhex(r2["digest"])
    assert server._coin(d1, ki._PI, 0) != server._coin(d2, ki._PI, 0)
    assert server._coin(d1, ki._A0, 0) != server._coin(d2, ki._A0, 0)
    key = server._mask_keys["ks2"]
    index = ki._mask_index(ki._ROW, 0, 0)
    order = server._p.order
    assert ki._prf(key, ki.DST_MASK, d1, index, order) != ki._prf(key, ki.DST_MASK, d2, index, order)


def test_prf_and_digest_derivation():
    key, digest = bytes(range(32)), bytes(range(64))
    index = ki._mask_index(ki._ROW, 7, 300)
    assert index == bytes([1]) + (7).to_bytes(4, "big") + (300).to_bytes(4, "big")
    assert ki._coin_index(ki._PI, 5) == bytes([1]) + (5).to_bytes(4, "big")
    expected = hashlib.shake_256(len(ki.DST_MASK).to_bytes(2, "big") + ki.DST_MASK + key + digest + index)
    order = 2 ** 255 - 19
    assert ki._prf(key, ki.DST_MASK, digest, index, order) == int.from_bytes(expected.digest(64), "big") % order
    request = {"version": "kp_ab_keyrequest/v1", "id": "00" * 16, "sid": "alice", "y": ["1", "-2"],
               "policy": '["leaf","org:A"]', "policy_digest": "ab", "servers": ["a", "b", "c"], "pp_binding": "p",
               "keyservers": "k", "digest": ""}
    payload = json.dumps(["kp_ab_keyrequest/v1", "00" * 16, "alice", ["1", "-2"], '["leaf","org:A"]', "ab",
                          ["a", "b", "c"], "p", "k"], sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False).encode()
    dst = ki.DST_REQUEST
    assert ki.request_digest(request) == hashlib.shake_256(len(dst).to_bytes(2, "big") + dst + payload).hexdigest(64)


def test_coin_and_mask_names_are_injective_and_by_row(system):
    _, _, _, key_servers, _, _ = system
    p = key_servers["ks1"]._p
    rows = p.max_rows
    coins = [ki._coin_index(ki._PI, r) for r in range(rows)] + [ki._coin_index(ki._A0, 0)]
    coins += [ki._coin_index(ki._V, c) for c in range(1, rows + 1)]
    assert len(set(coins)) == len(coins)
    masks = [ki._mask_index(ki._ROW, r, m) for r in range(rows) for m in range(p.f_dim)]
    masks += [ki._mask_index(ki._IPFE, 0, m) for m in range(p.h_dim)]
    assert len(set(masks)) == len(masks)


def _forged_row(group, order, k_rows, x1, x2, x_target):
    """alpha k_1 + beta k_2 with alpha + beta = 1 and alpha x1 + beta x2 = x_target: a row for x_target if the two
    rows share pi."""
    alpha = (x_target - x2) * pow(x1 - x2, -1, order) % order
    beta = (1 - alpha) % order
    return [multiexp([a, b], [alpha, beta], group) for a, b in zip(k_rows[0], k_rows[1])]


def test_coins_named_by_label_would_let_a_requester_forge_rows(system, monkeypatch):
    """Two copies of one label must not share pi. With the coins of a row
    named by its label (simulated here), the requester alone turns a key for "or(org:A, org:A)" into a key for
    "org:Z"; with the coins named by the row, the same forgery decrypts nothing."""
    _, pp, _, key_servers, comb, crypto = system
    group, order = key_servers["ks1"]._p.group, key_servers["ks1"]._p.order
    x1, x2, xz = (copy_to_zq("org:A", 1, order), copy_to_zq("org:A", 2, order), copy_to_zq("org:Z", 1, order))
    target = crypto.encrypt(X, attributes=["org:Z"])

    def forge():
        request = comb.new_request("mallory", Y, "or(org:A, org:A)", ["ks1", "ks2", "ks3"])
        dk = comb.combine(request, _issue(key_servers, request))
        rows, _ = _key_elements(group, dk)
        forged = dict(dk, policy=canonical_encoding(parse("org:Z")), policy_digest=policy_digest(parse("org:Z")),
                      k_rows=serialize_matrix_g(group, [_forged_row(group, order, rows, x1, x2, xz)]))
        try:
            return crypto.decrypt(target, forged)
        except ValueError:          # no discrete log in range: the forged row is not a row
            return None

    assert forge() != _ip(X, Y)
    real = ki.SIFEKPABPairingAdaptiveKeyServer._coin
    monkeypatch.setattr(ki.SIFEKPABPairingAdaptiveKeyServer, "_coin",
                        lambda self, digest, kind, index: real(self, digest, kind, 0 if kind == ki._PI else index))
    assert forge() == _ip(X, Y)


# -- the combiner's checks -------------------------------------------------------------------


def test_any_changed_component_fails_the_check(system):
    _, pp, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "or(org:A, org:B)", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    places = [("k_rows", r, m) for r in range(2) for m in range(ETA + 7)]
    places += [("k_ipfe", None, m) for m in range(ETA + 3)]
    for i in range(len(partials)):
        for field, r, m in places:
            bad = copy.deepcopy(partials)
            if field == "k_rows":
                bad[i]["k_rows"][r][m] = pp["g2"]
            else:
                bad[i]["k_ipfe"][m] = pp["g2"]
            with pytest.raises(FEKeyError, match="fails its check"):
                comb.combine(request, bad)


def test_partial_key_sets_are_checked(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    other = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    for bad in (partials[:2], partials + partials[:1], [partials[0], partials[0], partials[1]],
                [partials[0], partials[1], _issue(key_servers, other)[2]]):
        with pytest.raises(FEKeyError):
            comb.combine(request, bad)
    short = copy.deepcopy(partials)
    short[0]["k_rows"][0] = short[0]["k_rows"][0][:-1]
    with pytest.raises(FEValidationError):
        comb.combine(request, short)


def test_a_partial_key_for_another_digest_is_refused_before_the_check(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    with pytest.raises(FEKeyError, match="answers another request"):
        comb.combine(request, [dict(partials[0], request="00" * ki.DIGEST_BYTES)] + partials[1:])


def test_each_partial_key_is_the_documented_masked_value():
    """A server's partial key, recomputed outside the code from its state with the documented masks: per component,
    lambda_i (local product) + sum_j sign(i, j) F(k_ij, "mask" index), the index (kind, row, coordinate) as 1 + 4 + 4
    bytes. Catches masks indexed by label, a missing or shared mask, or a coordinate left out of the index."""
    _, pp, _, key_servers, comb, _ = _system(1, SERVERS[:3])
    policy = "or(and(org:A, org:B), and(org:A, org:C))"       # org:A on rows 0 and 2
    request = comb.new_request("alice", Y, policy, ["ks1", "ks2", "ks3"])
    partials = dict(zip(request["servers"], _issue(key_servers, request)))
    digest = bytes.fromhex(request["digest"])
    for name in request["servers"]:
        server = key_servers[name]
        p = server._p
        order, group = p.order, p.group
        mine = p.points[name]
        xs = [p.points[s] for s in request["servers"]]
        lam = int(lagrange_coefficient_at_zero(mine, xs, order))
        others = [(1 if mine < p.points[s] else -1, server._mask_keys[s]) for s in request["servers"] if s != name]

        def mask(kind, row, m):
            index = bytes([kind]) + row.to_bytes(4, "big") + m.to_bytes(4, "big")
            return sum(sign * ki._prf(key, ki.DST_MASK, digest, index, order) for sign, key in others) % order

        msp = compile_formula(parse(policy), order)
        pis = [server._coin(digest, ki._PI, r) for r in range(msp.num_rows)]
        a0 = server._coin(digest, ki._A0, 0)
        shares = msp.shares(a0, [server._coin(digest, ki._V, c) for c in range(1, msp.num_cols)])
        copies, masks = {}, {}
        g2 = read_elements(group, [pp["g2"]], G2, "g2")[0]
        got_rows, got_ipfe = _key_elements(group, partials[name])
        for r, (label, pi, a) in enumerate(zip(msp.row_labels, pis, shares)):
            copies[label] = copies.get(label, 0) + 1
            x = copy_to_zq(label, copies[label], order)
            masks[r] = [mask(1, r, m) for m in range(ETA + 7)]
            exps = [(lam * (pi * (x * b1 + b2) + a * z3) + mk) % order
                    for b1, b2, z3, mk in zip(server._b1, server._b2, server._z3, masks[r])]
            assert got_rows[r] == pow_many(g2, exps, group), (name, r)
        ipfe_masks = [mask(2, 0, m) for m in range(ETA + 3)]
        exps = [(lam * (sum((w % order) * row[m] for w, row in zip(Y, server._w)) + a0 * server._zh3[m]) +
                 ipfe_masks[m]) % order for m in range(ETA + 3)]
        assert got_ipfe == pow_many(g2, exps, group), name
        assert masks[0] != masks[2] and masks[0][:ETA + 3] != ipfe_masks and len(set(masks[0])) == ETA + 7
        assert all(masks[r]) and all(ipfe_masks)


def test_a_partial_key_relabelled_for_another_request_fails_the_check(system):
    _, _, _, key_servers, comb, _ = system
    r1 = comb.new_request("alice", [1, 0, 0], "org:A", ["ks1", "ks2", "ks3"])
    r2 = comb.new_request("alice", [0, 1, 0], "org:A", ["ks1", "ks2", "ks3"])
    p1, p2 = _issue(key_servers, r1), _issue(key_servers, r2)
    with pytest.raises(FEKeyError, match="fails its check"):
        comb.combine(r2, [dict(p1[0], request=r2["digest"]), p2[1], p2[2]])


def test_deviations_that_keep_decryption_pass():
    """A deviation along x_r f1* + f2* (another pi_r), or (K1 / K2)^kappa for two keys
    of the same policy and y, passes the check and the key decrypts correctly; the second needs no secret."""
    msk = {}
    _, _, _, key_servers, comb, crypto = _system(capture=msk)
    order, group, g2 = msk["order"], msk["group"], msk["g2"]
    policy = "or(and(org:A, org:B), and(org:A, org:C))"
    f_star = [[int(x) for x in row] for row in msk["f_star"]]
    request = comb.new_request("alice", Y, policy, ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    labels = [("org:A", 1), ("org:B", 1), ("org:A", 2), ("org:C", 1)]
    ct = crypto.encrypt(X, attributes=["org:A", "org:C"])
    # another pi_r per row (needs f1*, f2*: only a test can build it)
    rows = [[7 * (r + 1) * (copy_to_zq(lab, c, order) * a + b) for a, b in zip(f_star[0], f_star[1])]
            for r, (lab, c) in enumerate(labels)]
    d_rows, d_ipfe = _g2_vectors(group, g2, rows, [0] * (ETA + 3), order)
    key = comb.combine(request, [_times(group, partials[0], d_rows, d_ipfe)] + partials[1:])
    assert crypto.decrypt(ct, key) == _ip(X, Y)
    # (K1 / K2)^kappa from two keys the adversary holds: no secret needed
    k1, k2 = (comb.combine(r, _issue(key_servers, r))
              for r in (comb.new_request("mallory", [5, 5, 5], policy, ["ks1", "ks2", "ks3"]) for _ in range(2)))
    (r1, i1), (r2, i2) = _key_elements(group, k1), _key_elements(group, k2)
    kappa = 12345
    d_rows = [[multiexp([a, b], [kappa, order - kappa], group) for a, b in zip(u, w)] for u, w in zip(r1, r2)]
    d_ipfe = [multiexp([a, b], [kappa, order - kappa], group) for a, b in zip(i1, i2)]
    shifted = comb.combine(request, [_times(group, partials[0], d_rows, d_ipfe)] + partials[1:])
    assert shifted["k_rows"] != comb.combine(request, partials)["k_rows"]
    assert crypto.decrypt(ct, shifted) == _ip(X, Y)


def test_each_equation_of_the_check_is_needed():
    """A deviation along f1* on any row is refused by equation 1 alone (row on its attribute), one along h1* of
    k_ipfe by equation 3 alone (k_ipfe against prod T_k^y_k); either key, used anyway, decrypts wrongly."""
    msk = {}
    _, _, _, key_servers, comb, crypto = _system(capture=msk)
    order, group, g2 = msk["order"], msk["group"], msk["g2"]
    f1 = [int(x) for x in msk["f_star"][0]]
    h1 = [int(x) for x in msk["h_star"][0]]
    request = comb.new_request("alice", Y, "and(org:A, org:B)", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    honest = comb.combine(request, partials)
    ct = crypto.encrypt(X, attributes=["org:A", "org:B"])
    zero = [0] * (ETA + 7)
    for rows, ipfe, where in (([[5 * v for v in f1], zero], [0] * (ETA + 3), "row 0"),
                              ([zero, [5 * v for v in f1]], [0] * (ETA + 3), "row 1"),
                              ([zero, zero], [5 * v for v in h1], "k_ipfe")):
        d_rows, d_ipfe = _g2_vectors(group, g2, rows, ipfe, order)
        with pytest.raises(FEKeyError, match=r"fails its check \({}\)".format(where)):
            comb.combine(request, [_times(group, partials[0], d_rows, d_ipfe)] + partials[1:])
        try:
            value = crypto.decrypt(ct, _times(group, honest, d_rows, d_ipfe))
        except ValueError:
            value = None
        assert value != _ip(X, Y)


def test_the_check_is_not_one_reconstruction_vector_nor_the_whole_left_kernel():
    """An f3* deviation on a row outside one reconstruction vector's support, and an h3* deviation of
    k_ipfe, are refused; either key, used anyway, decrypts some satisfying ciphertext wrongly."""
    msk = {}
    _, _, _, key_servers, comb, crypto = _system(capture=msk)
    order, group, g2 = msk["order"], msk["group"], msk["g2"]
    f3 = [int(x) for x in msk["f_star"][2]]
    h3 = [int(x) for x in msk["h_star"][2]]
    request = comb.new_request("alice", Y, "or(org:A, org:B)", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    honest = comb.combine(request, partials)
    cases = [  # (rows, ipfe, a label set that the bad key decrypts wrongly)
        ([[0] * (ETA + 7), [9 * v for v in f3]], [0] * (ETA + 3), ["org:B"]),   # row B: outside w* = row A
        ([[0] * (ETA + 7), [0] * (ETA + 7)], [9 * v for v in h3], ["org:A"]),   # k_ipfe along h3*
    ]
    for rows, ipfe, held in cases:
        d_rows, d_ipfe = _g2_vectors(group, g2, rows, ipfe, order)
        with pytest.raises(FEKeyError, match="fails its check"):
            comb.combine(request, [_times(group, partials[0], d_rows, d_ipfe)] + partials[1:])
        bad = _times(group, honest, d_rows, d_ipfe)
        try:
            value = crypto.decrypt(crypto.encrypt(X, attributes=held), bad)
        except ValueError:
            value = None
        assert value != _ip(X, Y)


def test_the_success_bit_is_the_homogeneous_check(system):
    """An honest user's combine passes with a corrupted server's answer times a Delta that solves (V0) --
    here (K1 / K2)^kappa -- and fails with one that does not (one row times g2)."""
    _, pp, _, key_servers, comb, crypto = system
    group, order = key_servers["ks1"]._p.group, key_servers["ks1"]._p.order
    request = comb.new_request("alice", Y, "and(org:A, role:auditor)", ["ks1", "ks2", "ks3"])
    partials = _issue(key_servers, request)
    k1, k2 = (comb.combine(r, _issue(key_servers, r)) for r in
              (comb.new_request("mallory", [0, 0, 1], "and(org:A, role:auditor)", ["ks1", "ks2", "ks3"])
               for _ in range(2)))
    (r1, i1), (r2, i2) = _key_elements(group, k1), _key_elements(group, k2)
    d_rows = [[multiexp([a, b], [3, order - 3], group) for a, b in zip(u, w)] for u, w in zip(r1, r2)]
    d_ipfe = [multiexp([a, b], [3, order - 3], group) for a, b in zip(i1, i2)]
    key = comb.combine(request, [_times(group, partials[0], d_rows, d_ipfe)] + partials[1:])
    assert crypto.decrypt(crypto.encrypt(X, attributes=["org:A", "role:auditor"]), key) == _ip(X, Y)
    g2 = read_elements(group, [pp["g2"]], G2, "g2")[0]
    one = multiexp([g2], [0], group)
    bad_rows = [[g2] + [one] * (ETA + 6), [one] * (ETA + 7)]
    with pytest.raises(FEKeyError, match="fails its check"):
        comb.combine(request, [_times(group, partials[0], bad_rows, [one] * (ETA + 3))] + partials[1:])


# -- the servers' checks ---------------------------------------------------------------------


def test_sid_must_be_the_authenticated_requester(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEKeyError, match="authenticated"):
        key_servers["ks1"].issue(request, authenticated_requester="mallory")


def test_the_approval_rule_sees_the_policy_y_requester_and_history():
    seen = []

    def approve(request, requester, history):
        seen.append((request["policy"], request["y"], requester, len(history)))
        return request["policy"] == '["leaf","org:A"]' and request["y"][1] == "0"

    _, _, _, key_servers, comb, _ = _system(approve=approve)
    ok = comb.new_request("alice", [1, 0, 3], "org:A", ["ks1", "ks2", "ks3"])
    comb.combine(ok, _issue(key_servers, ok))
    for request in (comb.new_request("alice", [0, 1, 0], "org:A", ["ks1", "ks2", "ks3"]),
                    comb.new_request("alice", [1, 0, 3], "or(org:A, org:B)", ["ks1", "ks2", "ks3"])):
        with pytest.raises(FEKeyError, match="approval rule"):
            key_servers["ks1"].issue(request, "alice")
    assert seen[0] == ('["leaf","org:A"]', ["1", "0", "3"], "alice", 0)
    assert key_servers["ks1"]._history[-1][0] == "alice"


@pytest.mark.parametrize("verdict", [1, "yes", [True], None, False])
def test_only_true_approves(verdict):
    _, _, _, key_servers, comb, _ = _system(approve=lambda request, requester, history: verdict)
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEKeyError, match="refuses"):
        key_servers["ks1"].issue(request, "alice")
    assert not key_servers["ks1"]._contents


def test_a_server_needs_an_approval_rule(system):
    _, pp, ks, _, _, _ = system
    with pytest.raises(FEConfigError):
        SIFEKPABPairingAdaptiveKeyServer(pp, ks, {}, None)


@pytest.mark.parametrize("change", ["duplicate", "short", "long", "unknown", "unsorted", "not_mine"])
def test_server_sets(change):
    _, _, _, key_servers, comb, _ = _system(1, SERVERS)
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    request["servers"] = {"duplicate": ["ks1", "ks1", "ks2"], "short": ["ks1", "ks2"],
                          "long": ["ks1", "ks2", "ks3", "ks4"], "unknown": ["ks1", "ks2", "ks9"],
                          "unsorted": ["ks2", "ks1", "ks3"], "not_mine": ["ks2", "ks3", "ks4"]}[change]
    with pytest.raises(FEValidationError):
        key_servers["ks1"].issue(_resign(request), "alice")


@pytest.mark.parametrize("field, value", [
    ("y", ["1", "2"]), ("y", ["1", "2", "11"]), ("y", ["1", "2", "x"]), ("y", ["1", "2", "03"]),
    ("policy", '["leaf", "org:A"]'), ("policy", "org:A"), ("policy", ["leaf", "org:A"]),
    ("policy", '["or",["leaf","org:A"],["or",["leaf","org:A"],["leaf","org:A"]]]'),   # three rows, max_copies 2
    ("policy_digest", "00" * 32), ("sid", ""), ("id", "00"), ("id", "AB" * 16),
    ("pp_binding", "00"), ("keyservers", "00"), ("version", "kp_ab_keyrequest/v0"),
])
def test_request_inputs(system, field, value):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    request[field] = value
    if field == "policy" and type(value) is str and value.startswith('["or"'):
        request["policy_digest"] = policy_digest(parse("or(org:A, or(org:A, org:A))"))
    with pytest.raises((FEValidationError, FEKeyError)):
        key_servers["ks1"].issue(_resign(request), request["sid"] or "x")


def test_unencodable_strings_are_validation_errors(system):
    """A lone surrogate in the sid reaches the server's own check (the digest is not recomputed, which would fail
    first); in a label or a server id the request cannot even be built."""
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEValidationError, match="UTF-8"):
        key_servers["ks1"].issue(dict(request, sid="a\ud800"), "a\ud800")
    for policy, servers in (("org:\ud800", ["ks1", "ks2", "ks3"]), ("org:A", ["ks1", "ks2", "k\ud800"])):
        with pytest.raises(FEValidationError):
            comb.new_request("alice", Y, policy, servers)


def test_requests_have_exactly_the_bound_fields(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    for bad in (dict(request, purpose="audit"), {k: v for k, v in request.items() if k != "policy_digest"}):
        with pytest.raises(FEValidationError, match="exactly the fields"):
            key_servers["ks1"].issue(bad, "alice")


def test_a_request_must_match_its_digest(system):
    _, _, _, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEValidationError, match="digest"):
        key_servers["ks1"].issue(dict(request, y=["3", "2", "1"]), "alice")


def test_a_digest_used_for_other_content_is_refused(system, monkeypatch):
    _, _, _, key_servers, comb, _ = system
    monkeypatch.setattr(ki, "request_digest", lambda request: "ab" * ki.DIGEST_BYTES)
    r1 = comb.new_request("alice", [1, 0, 0], "org:A", ["ks1", "ks2", "ks3"])
    r2 = comb.new_request("alice", [0, 1, 0], "org:A", ["ks1", "ks2", "ks3"])
    assert r1["digest"] == r2["digest"]
    key_servers["ks1"].issue(r1, "alice")
    with pytest.raises(FEKeyError, match="other content"):
        key_servers["ks1"].issue(r2, "alice")


def test_an_id_used_for_other_content_is_refused(system):
    _, _, _, key_servers, comb, _ = system
    r1 = comb.new_request("alice", [1, 0, 0], "org:A", ["ks1", "ks2", "ks3"])
    key_servers["ks1"].issue(r1, "alice")
    with pytest.raises(FEKeyError, match="id"):
        key_servers["ks1"].issue(_resign(dict(r1, y=["0", "1", "0"])), "alice")


def test_a_repeat_is_answered_without_a_new_approval():
    calls = []

    def one_key_per_sid_and_y(request, requester, history):
        calls.append(request["id"])
        return all(not (r["sid"] == request["sid"] and r["y"] == request["y"]) for _, r in history)

    _, _, _, key_servers, comb, _ = _system(approve=one_key_per_sid_and_y)
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    first = key_servers["ks1"].issue(request, "alice")
    again = key_servers["ks1"].issue(copy.deepcopy(request), "alice")
    assert first == again and calls == [request["id"]] and len(key_servers["ks1"]._history) == 1
    with pytest.raises(FEKeyError, match="approval rule"):
        key_servers["ks1"].issue(comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"]), "alice")


def test_ids_are_kept_per_sid():
    _, _, _, key_servers, comb, _ = _system()
    honest = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    squat = _resign(dict(comb.new_request("mallory", [0, 0, 1], "org:B", ["ks1", "ks2", "ks3"]), id=honest["id"]))
    key_servers["ks1"].issue(squat, "mallory")
    key_servers["ks1"].issue(honest, "alice")


def test_a_refused_request_leaves_no_record():
    _, _, _, key_servers, comb, _ = _system(approve=lambda request, requester, history: request["y"][0] == "1")
    refused = comb.new_request("alice", [2, 0, 0], "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEKeyError):
        key_servers["ks1"].issue(refused, "alice")
    server = key_servers["ks1"]
    assert not server._contents and not server._ids and not server._history
    server.issue(_resign(dict(refused, y=["1", "0", "0"])), "alice")


def test_another_requester_is_refused_before_the_rule_runs():
    calls = []
    _, _, _, key_servers, comb, _ = _system(approve=lambda request, requester, history: calls.append(1) or True)
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    with pytest.raises(FEKeyError, match="authenticated"):
        key_servers["ks1"].issue(request, "mallory")
    assert calls == [] and not key_servers["ks1"]._contents


@pytest.mark.parametrize("error", [ValueError, KeyError, RuntimeError])
def test_an_exception_of_the_rule_refuses_and_leaves_no_record(error):
    def approve(request, requester, history):
        if request["sid"] == "mallory":
            raise error("refused by the test rule")
        return True

    _, _, _, key_servers, comb, _ = _system(approve=approve)
    with pytest.raises(FEKeyError, match="raised"):
        key_servers["ks1"].issue(comb.new_request("mallory", Y, "org:A", ["ks1", "ks2", "ks3"]), "mallory")
    server = key_servers["ks1"]
    assert not server._contents and not server._ids and not server._history


def test_the_rule_gets_read_only_views():
    seen = {}

    def approve(request, requester, history):
        for attempt in (lambda: request.__setitem__("y", []), lambda: request["y"].append("1"),
                        lambda: request.update(policy="x"), lambda: request["servers"].__setitem__(0, "x")):
            try:
                attempt()
                seen["mutated"] = True
            except TypeError:
                pass
        return True

    _, _, _, key_servers, comb, _ = _system(approve=approve)
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    key_servers["ks1"].issue(request, "alice")
    assert "mutated" not in seen and key_servers["ks1"]._history[0][1] == request


def test_concurrent_requests_of_one_digest_accept_one_content(system, monkeypatch):
    import threading

    _, _, _, key_servers, comb, _ = system
    monkeypatch.setattr(ki, "request_digest", lambda request: "cd" * ki.DIGEST_BYTES)
    requests = [comb.new_request("alice", [i, 0, 0], "org:A", ["ks1", "ks2", "ks3"]) for i in range(1, 7)]
    barrier = threading.Barrier(len(requests), timeout=5)
    outcomes = []

    def send(request):
        barrier.wait()
        try:
            key_servers["ks1"].issue(request, "alice")
            outcomes.append("ok")
        except FEKeyError:
            outcomes.append("refused")

    threads = [threading.Thread(target=send, args=(r,)) for r in requests]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert outcomes.count("ok") == 1 and len(outcomes) == len(requests)
    assert len(key_servers["ks1"]._contents) == 1 and len(key_servers["ks1"]._history) == 1


# -- the dealer and the records ---------------------------------------------------------------


def test_the_dealer_hands_out_each_share_once_and_issues_no_keys(system):
    dealer = system[0]
    assert dealer._pending == {}
    with pytest.raises(FEKeyError):
        dealer.server_share("ks1")
    with pytest.raises(FEKeyError):
        dealer.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "org:A"})
    assert dealer._kg.msk is None
    with pytest.raises(FEKeyError):
        dealer._kg.get_decryption_keys("s", credentials={"fusion_weight": Y, "policy": "org:A"})


def test_each_sharing_has_fresh_keys_and_the_prss_keys_of_its_sets():
    d1 = SIFEKPABPairingAdaptiveDealer(CONFIG, SERVERS, 2)
    d1.setup()
    d2 = SIFEKPABPairingAdaptiveDealer(CONFIG, SERVERS, 2)
    d2.setup()
    assert d1.key_servers()["sharing_id"] != d2.key_servers()["sharing_id"]
    s1, s2 = d1.server_share("ks3"), d2.server_share("ks3")
    assert s1["keyservers"] == ki.keyservers_digest(d1.key_servers())
    # C(s - 1, tau) PRSS keys: the tau-sets of the other servers' points
    expected = {",".join(map(str, a)) for a in itertools.combinations([1, 2, 4, 5], 2)}
    assert set(s1["prss_keys"]) == expected and len(expected) == 6
    assert not set(s1["prss_keys"].values()) & set(s2["prss_keys"].values())
    # within one sharing: one key per tau-set and per pair, all different
    shares = [s1] + [d1.server_share(name) for name in ("ks1", "ks2", "ks4", "ks5")]
    prss = {}
    for sh in shares:
        for name, key in sh["prss_keys"].items():
            assert prss.setdefault(name, key) == key          # the holders of a set share its key
    assert len(prss) == 10 and len(set(prss.values())) == 10
    pairs = {frozenset((sh["server"], other)): key for sh in shares for other, key in sh["mask_keys"].items()}
    assert len(pairs) == 10 and len(set(pairs.values())) == 10
    assert set(s1["mask_keys"]) == {"ks1", "ks2", "ks4", "ks5"}
    assert not {"z", "s", "u", "f_star", "h_star"} & set(s1)


def test_shares_and_records_must_fit():
    _, pp, ks, _, _, _ = _system(1, SERVERS[:3])
    d2 = SIFEKPABPairingAdaptiveDealer(CONFIG, SERVERS[:3], 1)
    d2.setup()
    with pytest.raises(FEValidationError):
        SIFEKPABPairingAdaptiveKeyServer(pp, ks, d2.server_share("ks1"), _allow)    # another sharing
    for change in ({"points": [1, 2, 4]}, {"points": [True, 2, 3]}, {"points": [1.0, 2, 3]},
                   {"tau": 2}, {"tau": 0}, {"quorum": 2}, {"pp_binding": "00"},
                   {"sharing": "shamir"}, {"servers": ["ks1", "ks1", "ks3"]}, {"version": "kp_ab_keyservers/v0"},
                   {"protocol": "x"}, {"sharing_id": "00"}):
        with pytest.raises(FEValidationError):
            SIFEKPABPairingAdaptiveKeyCombiner(pp, dict(ks, **change))


def test_a_share_with_wrong_prss_keys_is_refused():
    dealer = SIFEKPABPairingAdaptiveDealer(CONFIG, SERVERS[:3], 1)
    dealer.setup()
    pp, ks = dealer.get_public_parameters(), dealer.key_servers()
    share = dealer.server_share("ks1")
    for bad in (dict(share, prss_keys={}), dict(share, prss_keys=dict(share["prss_keys"], **{"1": "00" * 32})),
                dict(share, b1=share["b1"][:-1]), dict(share, w=share["w"][:-1])):
        with pytest.raises(FEValidationError):
            SIFEKPABPairingAdaptiveKeyServer(pp, ks, bad, _allow)


@pytest.mark.parametrize("servers, tau", [
    (["a", "b"], 1), (["a", "b", "c", "d"], 2), (["a", "b", "c"], 0), (["a", "b", "c"], True),
    (["k{}".format(i) for i in range(11)], 1),
])
def test_dealer_arguments(servers, tau):
    with pytest.raises(FEConfigError):
        SIFEKPABPairingAdaptiveDealer(CONFIG, servers, tau)


@pytest.mark.parametrize("servers", [[], ["a", "a", "b"], ["a", "", "b"]])
def test_dealer_server_ids(servers):
    with pytest.raises(FEValidationError):
        SIFEKPABPairingAdaptiveDealer(CONFIG, servers, 1)


def test_the_capability_is_registered():
    entry = pyfe4ai.get_scheme("sife/kp_ab_pairing_adaptive")
    assert entry.has("distributed_keygen") and entry.status.status == "experimental"
    assert "2 tau + 1" in pyfe4ai.CAPABILITIES["distributed_keygen"]
    assert not pyfe4ai.get_scheme("sife/kp_ab_pairing").has("distributed_keygen")


@pytest.mark.parametrize("name", ["KPABKeyServers", "KPABKeyServerShare", "KPABKeyRequest", "KPABPartialKey"])
def test_records_document_their_fields(name):
    from pyfe4ai.core.formats import keyissue

    cls = getattr(keyissue, name)
    assert cls.FIELDS and "Fields, in wire order" in cls.__doc__
    assert all(cls._fields[f].doc for f in cls.FIELDS)


def test_objects_are_their_records(system):
    from pyfe4ai.core.formats import keyissue

    _, _, ks, key_servers, comb, _ = system
    request = comb.new_request("alice", Y, "org:A", ["ks1", "ks2", "ks3"])
    assert list(ks) == list(keyissue.KPABKeyServers.FIELDS)
    assert list(request) == list(keyissue.KPABKeyRequest.FIELDS)
    assert list(_issue(key_servers, request)[0]) == list(keyissue.KPABPartialKey.FIELDS)


# -- processes and copies -------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "win32", reason="needs fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_key_server_copied_into_a_forked_child_refuses():
    import signal

    _, _, _, key_servers, comb, _ = _system()
    server = key_servers["ks1"]
    request = comb.new_request("bob", Y, "org:A", ["ks1", "ks2", "ks3"])
    pid = os.fork()
    if pid == 0:
        signal.alarm(5)
        try:
            server.issue(request, "bob")
            os._exit(4)
        except FESchemeError:
            os._exit(0)
        except BaseException:
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
    comb.combine(request, _issue(key_servers, request))     # the parent's servers are unaffected


def test_a_dealer_and_a_key_server_cannot_be_copied_or_pickled(system):
    import pickle

    dealer = SIFEKPABPairingAdaptiveDealer(CONFIG, SERVERS[:3], 1)
    dealer.setup()
    for attempt in (lambda: copy.copy(dealer), lambda: copy.deepcopy(dealer), lambda: pickle.dumps(dealer)):
        with pytest.raises(TypeError, match="keep one dealer object"):
            attempt()
    server = system[3]["ks1"]
    for attempt in (lambda: copy.copy(server), lambda: copy.deepcopy(server), lambda: pickle.dumps(server)):
        with pytest.raises(TypeError, match="records apart"):
            attempt()
