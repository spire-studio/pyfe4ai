"""mcfe/uipfe_pairing_decentralized: malformed records are refused with the library's exceptions, a record is bound to
its user set and label, and the public keys of the other parties are checked."""

import copy
import json
import secrets

import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEKeyError, FEValidationError
from pyfe4ai.primitives.pairing.pairing_backend import G1, G2, pair
from pyfe4ai.schemes.common.ac_binding import pp_digest
from pyfe4ai.schemes.mcfe import uipfe_pairing_decentralized as dd
from pyfe4ai.schemes.mcfe.labels import encode_label
from pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized import DecentralizedMCFEUIPFEPairing
from pyfe4ai.schemes.mcfe.uipfe_pairing_decentralized import DecentralizedMCFEUIPFEPairingKeyGenerator

pytestmark = pytest.mark.usefixtures("own_parameter_cache")


@pytest.fixture
def dd_set(own_parameter_cache):
    kg = DecentralizedMCFEUIPFEPairingKeyGenerator({"n": 3, "bound_x": 100, "bound_y": 10,
                                                    "pairing_group_param": GROUP})
    kg.setup()
    pp = kg.get_public_parameters()
    parties = {nid: DecentralizedMCFEUIPFEPairing({"id": nid, "keys": {"pp": pp, "sk": kg.get_private_keys(nid)}})
               for nid in kg.lst_nid}
    agg = DecentralizedMCFEUIPFEPairing({"keys": {"pp": pp}})
    fw = {nid: [1] for nid in kg.lst_nid}
    shares = {nid: parties[nid].derive_function_decryption_key_share(fw) for nid in fw}
    dk = agg.combine_function_decryption_key_share(shares)
    return kg, pp, parties, agg, shares, dk


def forge(agg, records: dict, message: bytes) -> dict:
    """Replace the AoNE of every record by one whose key the test knows."""
    group, order = agg.group, agg.order
    g1, g2 = agg._generator("g1", G1), agg._generator("g2", G2)
    ss = {nid: g1 ** (secrets.randbelow(order - 1) + 1) for nid in records}
    total = None
    for s in ss.values():
        total = s if total is None else total * s
    out = {}
    for nid, rec in records.items():
        r = secrets.randbelow(order - 1) + 1
        aone = {"c": dd._cipher(group, pair(total, g2 ** r), message).hex(),
                "r": group.serialize(g2 ** r).decode("utf-8"), "s": group.serialize(ss[nid]).decode("utf-8")}
        out[nid] = dict(copy.deepcopy(rec), aone=aone)
    return out


DEEP = ("[" * 100000 + "]" * 100000).encode("ascii")


def test_decrypt_of_a_deeply_nested_aone_message_is_an_fe_error(dd_set):
    kg, pp, parties, agg, shares, dk = dd_set
    cts = {nid: parties[nid].encrypt([1], "L") for nid in kg.lst_nid}
    with pytest.raises(FEValidationError):
        agg.decrypt(forge(agg, cts, DEEP), dk)


def test_combine_of_a_deeply_nested_aone_message_is_an_fe_error(dd_set):
    kg, pp, parties, agg, shares, dk = dd_set
    with pytest.raises(FEValidationError):
        agg.combine_function_decryption_key_share(forge(agg, shares, DEEP))


@pytest.mark.parametrize("bad", [[["nid_0"], "nid_1", "nid_2"], [{"a": 1}, "nid_1", "nid_2"]])
def test_users_with_an_unhashable_entry_is_an_fe_error(dd_set, bad):
    kg, pp, parties, agg, shares, dk = dd_set
    cts = {nid: parties[nid].encrypt([1], "L") for nid in kg.lst_nid}
    with pytest.raises(FEValidationError):
        agg.combine_function_decryption_key_share(dict(shares, nid_0=dict(shares["nid_0"], users=bad)))
    with pytest.raises(FEValidationError):
        agg.decrypt(cts, dict(dk, users=bad))
    with pytest.raises(FEValidationError):
        agg.decrypt(dict(cts, nid_0=dict(cts["nid_0"], users=bad)), dk)


def test_a_round_relabelled_as_another_is_refused(dd_set):
    kg, pp, parties, agg, shares, dk = dd_set
    cts = {nid: parties[nid].encrypt([i + 1], "round-7") for i, nid in enumerate(kg.lst_nid)}
    assert agg.decrypt(cts, dk, label="round-7") == 6
    relabelled = {nid: dict(ct, label=encode_label("round-8")) for nid, ct in cts.items()}
    # the AoNE shares S_k were made for (U, round-7): the record's claim of round-8 must not be taken
    with pytest.raises((FEValidationError, FEKeyError)):
        agg.decrypt(relabelled, dk, label="round-8")


def _with_peer_nike(kg, pp, value):
    bad = copy.deepcopy(pp)
    bad["publics"]["nid_1"]["nike"] = value
    body = {k: v for k, v in bad.items() if k != "pp_binding"}
    bad["pp_binding"] = pp_digest(body, dd._PP_DOMAIN)
    sk = dict(kg.get_private_keys("nid_0"), pp_binding=bad["pp_binding"])
    return {"id": "nid_0", "keys": {"pp": bad, "sk": sk}}


def test_a_peer_nike_key_that_is_no_g1_element_is_refused(dd_set):
    kg, pp, parties, agg, shares, dk = dd_set
    group = agg.group
    for value in (pp["publics"]["nid_0"]["aone"],                 # a G2 element
                  group.serialize(group.init(G1)).decode("utf-8"),  # the identity of G1: a public shared seed
                  "zz"):                                            # no element
        with pytest.raises(FEValidationError):
            DecentralizedMCFEUIPFEPairing(_with_peer_nike(kg, pp, value)).encrypt([1], "L")
