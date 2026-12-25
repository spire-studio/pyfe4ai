"""``sife/kp_ab_pairing_adaptive``: NPP22 Sec. 4 Fig. 1 with the boxed components, and repeated labels.

A policy in which a label is on several rows needs one copy of the label per row (``max_copies``); with the default
(one copy) the key generator refuses it.
"""

import pytest

from tests.pairing_group import GROUP, skip_unless_available

skip_unless_available()

from pyfe4ai.core.exceptions import FEValidationError  # noqa: E402
from pyfe4ai.schemes.sife.kp_ab_pairing_adaptive import SIFEKPABPairingAdaptiveKeyGenerator  # noqa: E402

POLICY = "or(and(org:A, org:B), and(org:C, org:B))"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


def test_repeated_labels_are_refused_by_default():
    kg = SIFEKPABPairingAdaptiveKeyGenerator({"eta": 2, "bound_x": 10, "bound_y": 10, "pairing_group_param": GROUP})
    kg.setup()
    with pytest.raises(FEValidationError):
        kg.get_decryption_keys("s", credentials={"fusion_weight": [1, 1], "policy": POLICY})
