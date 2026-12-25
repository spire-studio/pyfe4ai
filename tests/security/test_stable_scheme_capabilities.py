"""Experimental capabilities of stable schemes are marked (regression test).

The 1.0 stability rules mark the 0.7 capability ``distributed_keygen`` of the stable scheme ``sife/cp_ab_pairing``
experimental, in ``stability.EXPERIMENTAL_CAPABILITIES``; when the lines of 1.0 were merged, the table was left
empty, so the capability (and the key-issuance records) read as stable. The test of a key server forked while another
thread is inside ``issue`` is in tests/sife/test_cp_ab_pairing_keyissue.py.
"""

from pyfe4ai.core import registry, stability


def test_experimental_capabilities_of_stable_schemes_are_marked():
    assert "distributed_keygen" in stability.EXPERIMENTAL_CAPABILITIES.get("sife/cp_ab_pairing", frozenset())
    for scheme in registry.SCHEMES:
        if stability.tier(scheme.id) != stability.STABLE:
            continue
        for cap in scheme.capabilities:
            if "experimental" in registry.CAPABILITIES.get(cap, ""):
                assert cap in stability.EXPERIMENTAL_CAPABILITIES.get(scheme.id, frozenset()), (scheme.id, cap)
