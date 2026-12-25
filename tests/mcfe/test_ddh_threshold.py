import os
import copy
import random
import pytest
import logging

import numpy as np
import gmpy2 as gp

from pyfe4ai.schemes.mcfe.ddh_threshold import ThresholdMCFEDDH
from pyfe4ai.schemes.mcfe.ddh_threshold import ThresholdMCFEDDHKeyGenerator
from pyfe4ai.schemes.mcfe.labels import encode_label
from pyfe4ai.core.constants import CryptoCONST
from pyfe4ai.core.exceptions import FESchemeError, FEValidationError
from pyfe4ai.core.base import cache_dir
from tests.log_config import init_logging_config

init_logging_config()
logger = logging.getLogger(__name__)


@pytest.fixture
def kg_config():
    sec_param = 128
    n = 3
    s = 2
    config = {
        "sec_param": sec_param,
        "lst_nid": ["nid_{}".format(i) for i in range(n)],
        "lst_sid": ["sid_{}".format(i) for i in range(s)],
        "eta": 1,
        "n": n,
        "s": s,
        "t": 2,
    }
    return config


def test_key_generator(kg_config):
    kg = ThresholdMCFEDDHKeyGenerator(kg_config)

    assert kg.sec_param == kg_config["sec_param"]
    assert kg.eta == kg_config["eta"]
    assert kg.n == kg_config["n"]
    assert kg.t == kg_config["t"]
    assert kg.s == kg_config["s"]

    config_folder = os.path.join(cache_dir(), "authority", CryptoCONST.TYPE_TMCFE)
    assert os.path.exists(config_folder)
    param_file = os.path.join(config_folder, "param.json")
    assert os.path.exists(param_file)

    lst_nid_expected = ["nid_{}".format(i) for i in range(kg_config["n"])]
    lst_sid_expected = ["sid_{}".format(i) for i in range(kg_config["s"])]
    assert kg.lst_nid == lst_nid_expected
    assert kg.lst_sid == lst_sid_expected
    assert kg.dict_dk == {}

    # test setup method
    kg.setup()
    pp = kg.get_public_parameters()
    assert gp.digits(kg.p) == pp["p"]
    assert gp.digits(kg.g) == pp["g"]

    # test sk generation: one Z_q^2 secret per slot
    for nid in lst_nid_expected:
        sk_nid = kg.get_private_keys(nid)
        assert list(sk_nid) == ["s"]
        assert len(sk_nid["s"]) == kg_config["eta"]
        assert all(len(s_j) == 2 for s_j in sk_nid["s"])

    invalid_nid0 = "id_3"
    invalid_sk0 = kg.get_private_keys(invalid_nid0)
    assert invalid_sk0 == None
    invalid_nid1 = "nid_10"
    invalid_sk1 = kg.get_private_keys(invalid_nid1)
    assert invalid_sk1 == None

    # test dk generation
    label = "test-label"
    fusion_weight = {
        nid: [1 for _ in range(kg_config["eta"])] for nid in lst_nid_expected
    }
    lst_sid = ["sid_{}".format(i) for i in range(kg_config["s"])]
    for sid in lst_sid:
        dk_sid = kg.get_decryption_keys(
            sid, credentials={"fusion_weight": fusion_weight, "label": label}
        )
        # one aggregated share per server, nothing per client
        assert set(dk_sid) == {"d", "sid", "lst_sid", "weights_id"}
        assert len(dk_sid["d"]) == 2
        assert dk_sid["sid"] == sid


def test_entire_process(kg_config):
    kg = ThresholdMCFEDDHKeyGenerator(kg_config)
    kg.setup()

    precision = 3
    label = "test-label"
    lst_nid = kg_config["lst_nid"]
    lst_sid = kg_config["lst_sid"]
    threshold = kg_config["t"]

    # prepare the input
    dict_tmife_n_x = {}
    dict_tmife_n_y = {}
    for nid in lst_nid:
        sign = 1 if random.random() < 0.5 else -1
        dict_tmife_n_x[nid] = [sign * np.random.rand()]
        dict_tmife_n_y[nid] = [random.randint(1, 10)]
    logger.info("x: {}".format(list(dict_tmife_n_x.values())))
    logger.info("y: {}".format(list(dict_tmife_n_y.values())))
    # the inputs as encrypted: quantised to `precision` decimals (scale_to_int rounds); the
    # unquantised product differs by up to 0.5e-3 * sum(y), which can exceed 1e-2
    lst_x = [[float(np.rint(v * 10 ** precision)) / 10 ** precision for v in x] for x in dict_tmife_n_x.values()]
    lst_y = list(dict_tmife_n_y.values())
    expected_inner_prod = sum(lst_x[i][0] * lst_y[i][0] for i in range(len(lst_y)))
    logger.info("<x,y>: {}".format(expected_inner_prod))

    # encryption
    pp = kg.get_public_parameters()
    dict_tmife_n = {}
    dict_tmife_n_ct = {}
    for nid in lst_nid:
        sk_nid = kg.get_private_keys(nid)
        config_nid = {
            "id": nid,
            "precision": precision,
            "keys": {"pp": pp, "sk": sk_nid},
        }
        tmife_nid = ThresholdMCFEDDH(config_nid)
        ct_nid = tmife_nid.encrypt(dict_tmife_n_x[nid], label)
        assert isinstance(ct_nid, dict)
        assert set(ct_nid) == {"c", "label"}
        assert ct_nid["label"] == encode_label(label)
        dict_tmife_n_ct[nid] = ct_nid
        dict_tmife_n[nid] = tmife_nid

    # share decryption
    lst_sid_enrolled = random.sample(lst_sid, threshold)
    dict_tmife_s_ct = {}
    for sid in lst_sid_enrolled:
        dk_sid = kg.get_decryption_keys(
            sid, credentials={"fusion_weight": dict_tmife_n_y, "label": label}
        )
        config_sid = {
            "id": sid,
            "precision": precision,
            "keys": {"pp": pp, "dk": dk_sid},
        }
        tmife_sid = ThresholdMCFEDDH(config_sid)
        ct_sid = tmife_sid.share_decrypt(
            dict_tmife_n_ct, dict_tmife_n_y, dk_sid, lst_sid_enrolled, label
        )
        assert isinstance(ct_sid, dict)
        assert "c_y" in ct_sid
        assert "u_d" in ct_sid
        dict_tmife_s_ct[sid] = ct_sid

    # combine decryption
    for nid in lst_nid:
        tmife_nid = dict_tmife_n[nid]
        inner_prod = tmife_nid.combine_decrypt(dict_tmife_s_ct)
        assert abs(inner_prod - expected_inner_prod) < 1e-6
        logger.info("{}-inner prod-{}".format(nid, inner_prod))


def test_entire_process_lst_ndarray(kg_config):
    kg = ThresholdMCFEDDHKeyGenerator(kg_config)
    kg.setup()

    precision = 3
    label = "test-label"
    lst_nid = kg_config["lst_nid"]
    lst_sid = kg_config["lst_sid"]
    threshold = kg_config["t"]

    # prepare the input
    lst_ndarray_layer_shape = [(2, 4), (2, 3, 2), (5, 2)]
    dict_tmife_n_x = {}
    dict_tmife_n_y = {}
    for nid in lst_nid:
        dict_tmife_n_x[nid] = [
            np.random.random_sample(shape) for shape in lst_ndarray_layer_shape
        ]
        dict_tmife_n_y[nid] = [random.randint(1, 10)]
    lst_check_points = [[0, (0, 1)], [1, (1, 1, 1)], [2, (3, 1)]]
    lst_expected_inner_prod = []
    for cp in lst_check_points:
        # the inputs as encrypted: quantised to `precision` decimals (scale_to_int
        # rounds); the unquantised product differs by up to 0.5e-3 * sum(y) = 0.015
        lst_x = [float(np.rint(dict_tmife_n_x[nid][cp[0]][cp[1]] * 10 ** precision)) / 10 ** precision
                 for nid in lst_nid]
        lst_y = list(dict_tmife_n_y.values())
        logger.debug("x[{}][{}]: {}".format(cp[0], cp[1], lst_x))
        logger.debug("y: {}".format(lst_y))
        expected_inner_prod = sum(lst_x[i] * lst_y[i][0] for i in range(len(lst_y)))
        logger.info("<x,y>: {}".format(expected_inner_prod))
        lst_expected_inner_prod.append(expected_inner_prod)

    # encryption
    pp = kg.get_public_parameters()
    dict_tmife_n = {}
    dict_tmife_n_ct = {}
    for nid in lst_nid:
        sk_nid = kg.get_private_keys(nid)
        config_nid = {
            "id": nid,
            "precision": precision,
            "keys": {"pp": pp, "sk": sk_nid},
        }
        tmife_nid = ThresholdMCFEDDH(config_nid)
        ct_nid = tmife_nid.encrypt_lst_ndarray(dict_tmife_n_x[nid], label=label)
        assert isinstance(ct_nid, list)
        assert isinstance(ct_nid[0], np.ndarray)
        assert "c" in ct_nid[0][(0, 0)]
        # every element is encrypted under its own derived label
        assert ct_nid[0][(0, 0)]["label"] != ct_nid[0][(0, 1)]["label"]
        dict_tmife_n_ct[nid] = ct_nid
        dict_tmife_n[nid] = tmife_nid

    # share decryption
    lst_sid_enrolled = random.sample(lst_sid, threshold)
    dict_tmife_s_ct = {}
    for sid in lst_sid_enrolled:
        dk_sid = kg.get_decryption_keys(
            sid, credentials={"fusion_weight": dict_tmife_n_y, "label": label}
        )
        config_sid = {
            "id": sid,
            "precision": precision,
            "keys": {"pp": pp, "dk": dk_sid},
        }
        tmife_sid = ThresholdMCFEDDH(config_sid)
        ct_sid = tmife_sid.compute_lst_ndarray_ct(
            dict_tmife_n_ct, dict_tmife_n_y, dk_sid, lst_sid_enrolled, label
        )
        assert isinstance(ct_sid, list)
        assert isinstance(ct_sid[0], np.ndarray)
        assert "c_y" in ct_sid[0][(0, 0)]
        assert "u_d" in ct_sid[0][(0, 0)]
        dict_tmife_s_ct[sid] = ct_sid

    # combine decryption
    for nid in lst_nid:
        tmife_nid = dict_tmife_n[nid]
        for i, cp in enumerate(lst_check_points):
            dec_lst_ndarray = tmife_nid.decrypt_lst_ndarray_ct(dict_tmife_s_ct, label)
            assert isinstance(dec_lst_ndarray, list)
            assert (
                abs(dec_lst_ndarray[cp[0]][cp[1]] - lst_expected_inner_prod[i]) < 1e-6
            )
            logger.info(
                "{}-{}-inner prod-{}".format(nid, cp, dec_lst_ndarray[cp[0]][cp[1]])
            )


def _setup_round(n, s, t, eta, label, precision=0):
    lst_nid = ["nid_{}".format(i) for i in range(n)]
    lst_sid = ["sid_{}".format(i) for i in range(s)]
    kg = ThresholdMCFEDDHKeyGenerator(
        {
            "sec_param": 128,
            "lst_nid": lst_nid,
            "lst_sid": lst_sid,
            "eta": eta,
            "n": n,
            "s": s,
            "t": t,
        }
    )
    kg.setup()
    pp = kg.get_public_parameters()
    dct_x = {nid: [random.randint(-3, 3) for _ in range(eta)] for nid in lst_nid}
    dct_y = {nid: [random.randint(1, 3) for _ in range(eta)] for nid in lst_nid}
    expected = sum(
        x_i * y_i for nid in lst_nid for x_i, y_i in zip(dct_x[nid], dct_y[nid])
    )
    clients = {
        nid: ThresholdMCFEDDH(
            {
                "id": nid,
                "precision": precision,
                "keys": {"pp": pp, "sk": kg.get_private_keys(nid)},
            }
        )
        for nid in lst_nid
    }
    dct_ct = {nid: clients[nid].encrypt(dct_x[nid], label) for nid in lst_nid}
    return kg, pp, clients, dct_ct, dct_y, expected


def _share_decrypt(kg, pp, dct_ct, dct_y, label, lst_sid_enrolled, precision=0):
    shares = {}
    for sid in lst_sid_enrolled:
        dk_sid = kg.get_decryption_keys(
            sid, credentials={"fusion_weight": dct_y, "label": label}
        )
        server = ThresholdMCFEDDH(
            {"id": sid, "precision": precision, "keys": {"pp": pp, "dk": dk_sid}}
        )
        shares[sid] = server.share_decrypt(dct_ct, dct_y, dk_sid, lst_sid_enrolled, label)
    return shares


@pytest.mark.parametrize(
    "n, s, t, eta, enrolled",
    [
        (3, 3, 2, 1, ["sid_1", "sid_2"]),
        (3, 4, 2, 1, ["sid_1", "sid_3"]),
        (3, 4, 3, 1, ["sid_1", "sid_2", "sid_3"]),
        (3, 5, 3, 1, ["sid_4", "sid_0", "sid_2"]),
        (3, 4, 2, 1, ["sid_0", "sid_1", "sid_2", "sid_3"]),
        (2, 3, 2, 2, ["sid_1", "sid_2"]),
        (2, 3, 2, 3, ["sid_2", "sid_1"]),
        (2, 4, 3, 4, ["sid_1", "sid_2", "sid_3"]),
    ],
)
def test_threshold_subsets_and_eta(n, s, t, eta, enrolled):
    """Regression (C2/N3/N5): any >= t subset decrypts, for every eta.

    Covers subsets that exclude sid_0 (whose share used to be the secret
    itself), non-integer Lagrange coefficients (e.g. {sid_1, sid_3}) and
    eta >= 2 (setup used to raise IndexError, combine hard-coded eta = 2).
    """
    label = "test-label-subset"
    kg, pp, clients, dct_ct, dct_y, expected = _setup_round(n, s, t, eta, label)
    shares = _share_decrypt(kg, pp, dct_ct, dct_y, label, enrolled)
    for client in clients.values():
        assert client.combine_decrypt(shares) == expected


def test_single_server_cannot_decrypt():
    """Regression (N3): sid_0 alone must not be able to decrypt when t = 2."""
    label = "test-label-sid0"
    kg, pp, clients, dct_ct, dct_y, expected = _setup_round(3, 3, 2, 1, label)
    combiner = clients["nid_0"]

    # the protocol refuses fewer than t participants on both sides
    dk_sid0 = kg.get_decryption_keys(
        "sid_0", credentials={"fusion_weight": dct_y, "label": label}
    )
    server0 = ThresholdMCFEDDH({"id": "sid_0", "precision": 0, "keys": {"pp": pp, "dk": dk_sid0}})
    with pytest.raises(FESchemeError):
        server0.share_decrypt(dct_ct, dct_y, dk_sid0, ["sid_0"], label)
    shares = _share_decrypt(kg, pp, dct_ct, dct_y, label, ["sid_0", "sid_1"])
    with pytest.raises(FESchemeError):
        combiner.combine_decrypt({"sid_0": shares["sid_0"]})

    # and the single share is cryptographically useless: even with the
    # count checks bypassed (t forged to 1) it does not reveal the result
    forged_pp = dict(pp, t=1)
    forged_server = ThresholdMCFEDDH(
        {"id": "sid_0", "precision": 0, "keys": {"pp": forged_pp, "dk": dk_sid0}}
    )
    forged_combiner = ThresholdMCFEDDH(
        {
            "id": "nid_0",
            "precision": 0,
            "keys": {"pp": forged_pp, "sk": kg.get_private_keys("nid_0")},
        }
    )
    lone_share = forged_server.share_decrypt(dct_ct, dct_y, dk_sid0, ["sid_0"], label)
    assert forged_combiner.combine_decrypt({"sid_0": lone_share}) != expected


def test_shares_must_match_enrolled_set():
    label = "test-label-mismatch"
    kg, pp, clients, dct_ct, dct_y, _ = _setup_round(3, 3, 2, 1, label)
    shares = _share_decrypt(
        kg, pp, dct_ct, dct_y, label, ["sid_0", "sid_1", "sid_2"]
    )
    del shares["sid_2"]
    with pytest.raises(FESchemeError):
        clients["nid_0"].combine_decrypt(shares)


def test_invalid_threshold_rejected():
    with pytest.raises(FEValidationError):
        ThresholdMCFEDDHKeyGenerator(
            {
                "sec_param": 128,
                "lst_nid": ["nid_0", "nid_1"],
                "lst_sid": ["sid_0", "sid_1"],
                "eta": 1,
                "n": 2,
                "s": 2,
                "t": 3,
            }
        )


def test_duplicate_partial_decryption_rejected():
    """A share submitted twice under another key used to pass validation
    (contributors were compared as a set) and silently broke decryption."""
    label = "test-label-dup"
    kg, pp, clients, dct_ct, dct_y, _ = _setup_round(3, 3, 2, 1, label)
    shares = _share_decrypt(kg, pp, dct_ct, dct_y, label, ["sid_0", "sid_1"])
    shares["extra"] = shares["sid_0"]
    with pytest.raises(FESchemeError):
        clients["nid_0"].combine_decrypt(shares)


def test_key_is_label_independent():
    """One sharing of the functional key decrypts every label."""
    kg, pp, clients, _, dct_y, _ = _setup_round(3, 3, 2, 2, "unused")
    enrolled = ["sid_0", "sid_2"]
    dks = {
        sid: kg.get_decryption_keys(sid, credentials={"fusion_weight": dct_y})
        for sid in enrolled
    }
    for label in ["round-1", "round-2", "round-3"]:
        dct_x = {nid: [random.randint(-3, 3), random.randint(-3, 3)] for nid in clients}
        expected = sum(
            x * y for nid in clients for x, y in zip(dct_x[nid], dct_y[nid])
        )
        dct_ct = {nid: clients[nid].encrypt(dct_x[nid], label) for nid in clients}
        shares = {}
        for sid in enrolled:
            server = ThresholdMCFEDDH(
                {"id": sid, "precision": 0, "keys": {"pp": pp, "dk": dks[sid]}}
            )
            shares[sid] = server.share_decrypt(dct_ct, dct_y, dks[sid], enrolled, label)
        assert clients["nid_0"].combine_decrypt(shares) == expected


def test_same_weights_share_one_sharing():
    """Servers asking for the same weights must get shares of one polynomial."""
    kg, _, _, _, dct_y, _ = _setup_round(3, 3, 2, 1, "unused")
    first = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": dct_y})
    again = kg.get_decryption_keys(
        "sid_0", credentials={"fusion_weight": dict(reversed(list(dct_y.items())))}
    )
    assert first["d"] == again["d"]


def test_mixed_labels_rejected():
    label = "label-a"
    kg, pp, clients, dct_ct, dct_y, _ = _setup_round(3, 3, 2, 1, label)
    dct_ct["nid_1"] = clients["nid_1"].encrypt([1], "label-b")
    dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": dct_y})
    server = ThresholdMCFEDDH({"id": "sid_0", "precision": 0, "keys": {"pp": pp, "dk": dk}})
    with pytest.raises(FESchemeError):
        server.share_decrypt(dct_ct, dct_y, dk, ["sid_0", "sid_1"], label)


def test_relabelled_ciphertexts_do_not_decrypt():
    """A ciphertext only decrypts under the label it was produced for."""
    label = "label-true"
    kg, pp, clients, dct_ct, dct_y, expected = _setup_round(3, 3, 2, 1, label)
    forged = {nid: dict(ct, label=encode_label("label-forged")) for nid, ct in dct_ct.items()}
    # servers refuse ciphertexts that are not under the label they were asked for
    with pytest.raises(FESchemeError, match="requested label"):
        _share_decrypt(kg, pp, forged, dct_y, label, ["sid_0", "sid_1"])
    # and decrypting them under the forged label does not give the result
    shares = _share_decrypt(kg, pp, forged, dct_y, "label-forged", ["sid_0", "sid_1"])
    assert clients["nid_0"].combine_decrypt(shares) != expected
    with pytest.raises(FESchemeError, match="another label"):
        clients["nid_0"].combine_decrypt(shares, label)


def test_server_refuses_ciphertexts_of_another_round():
    """Replaying last round's ciphertexts to a server asked for this round fails."""
    kg, pp, clients, old_ct, dct_y, _ = _setup_round(3, 3, 2, 1, "round-1")
    with pytest.raises(FESchemeError, match="requested label"):
        _share_decrypt(kg, pp, old_ct, dct_y, "round-2", ["sid_0", "sid_1"])


def test_server_rejects_other_weights():
    """A key share only combines ciphertexts under the weights it was made for."""
    label = "weights"
    kg, pp, clients, dct_ct, dct_y, _ = _setup_round(3, 3, 2, 1, label)
    dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": dct_y})
    server = ThresholdMCFEDDH({"id": "sid_0", "precision": 0, "keys": {"pp": pp, "dk": dk}})
    other = {nid: [y[0] + 1] for nid, y in dct_y.items()}
    with pytest.raises(FESchemeError):
        server.share_decrypt(dct_ct, other, dk, ["sid_0", "sid_1"], label)


def test_dlog_bound_is_configurable():
    """|<x, y>| above the default 10^(precision+2) needs a larger dlog_bound."""
    lst_nid = ["nid_0", "nid_1", "nid_2"]
    kg = ThresholdMCFEDDHKeyGenerator(
        {"sec_param": 128, "lst_nid": lst_nid, "lst_sid": ["sid_0", "sid_1"],
         "eta": 2, "n": 3, "s": 2, "t": 2}
    )
    kg.setup()
    pp = kg.get_public_parameters()
    dct_x = {nid: [-9, -9] for nid in lst_nid}
    dct_y = {nid: [9, 9] for nid in lst_nid}
    dct_ct = {
        nid: ThresholdMCFEDDH({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}}).encrypt(dct_x[nid], "big")
        for nid in lst_nid
    }
    enrolled = ["sid_0", "sid_1"]
    shares = {}
    for sid in enrolled:
        dk = kg.get_decryption_keys(sid, credentials={"fusion_weight": dct_y})
        server = ThresholdMCFEDDH({"id": sid, "keys": {"pp": pp, "dk": dk}})
        shares[sid] = server.share_decrypt(dct_ct, dct_y, dk, enrolled, "big")
    assert ThresholdMCFEDDH({"id": "c", "keys": {"pp": pp}}).combine_decrypt(shares) is None
    combiner = ThresholdMCFEDDH({"id": "c", "dlog_bound": 500, "keys": {"pp": pp}})
    assert combiner.combine_decrypt(shares) == -486


def test_the_lagrange_helper_is_private():
    """ThresholdMCFEDDH.L, a public static method no caller used, is private in 1.0."""
    from pyfe4ai.schemes.mcfe.ddh_threshold import ThresholdMCFEDDH
    from pyfe4ai.schemes.threshold.sharing import lagrange_coefficient_at_zero

    assert not hasattr(ThresholdMCFEDDH, "L")
    sid_v = {"sid_0": 1, "sid_1": 2, "sid_2": 3}
    assert ThresholdMCFEDDH._lagrange_at_zero("sid_1", sid_v, ["sid_0", "sid_1"], 101) == \
        lagrange_coefficient_at_zero(2, [1, 2], 101)


@pytest.mark.parametrize("spelling", [True, 1.0])
def test_a_refused_weights_request_deals_no_sharing(kg_config, spelling):
    """{True: y} names the id 1 for the key generator (True == 1) but is refused by the weights digest; it must
    be refused before a sharing is dealt and kept, or {"true": y} (which names no client) would later get that
    sharing under a second digest."""
    kg = ThresholdMCFEDDHKeyGenerator(dict(kg_config, lst_nid=[0, 1, 2]))
    kg.setup()
    kg.get_decryption_keys("sid_0", credentials={"fusion_weight": {1: [1]}})
    dealt = len(kg.dict_dk)
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("sid_0", credentials={"fusion_weight": {spelling: [1]}})
    assert len(kg.dict_dk) == dealt
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("sid_0", credentials={"fusion_weight": {str(spelling).lower(): [1]}})
