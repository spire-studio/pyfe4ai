"""The second acceleration round: regression tests of its option check and of its documentation.

Each test failed on the first version of that round for the reason its docstring states (two of low severity, two
informational).
"""

import warnings
from pathlib import Path

import pytest

from pyfe4ai.core import config as configs
from pyfe4ai.core.exceptions import FEConfigError, FEWarning

ROOT = Path(__file__).resolve().parents[2]


def test_standard_refuses_sec_level_on_a_scheme_that_ignores_it():
    """``sec_level`` is the ``k`` of k-Lin on ``mife/fh_multi_ipe_pairing``. In ``LEGACY_OPTIONS``, which applies
    to every scheme, it passes ``standard`` with a warning on the 42 schemes that ignore it, as ``m=4`` did before
    the option check was tightened. No config of versions <= 0.2.0 holds ``standard``: ``security_profile`` came in 0.3.0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FEWarning)
        with pytest.raises(FEConfigError, match="sec_level"):
            configs.check_options({"sec_level": 3, "security_profile": "standard"}, ("mcfe", "fh_multi_ipe_pairing"))


def test_the_documents_say_what_the_time_of_the_online_phase_shows():
    """One measurement of the online phase reads the share of negative coordinates to about 2%, as ``x % order``
    makes a negative plaintext a 255-bit exponent and no ``s`` adds noise. The time itself is measured outside the
    test suite. ``docs/security.rst`` did not mention it at first, and the module said only that the table reads depend
    on ``x``."""
    from pyfe4ai.schemes.sife import cp_ab_pairing

    assert "precompute" in (ROOT / "docs/security.rst").read_text("utf-8")
    online = cp_ab_pairing.__doc__.split("Offline / online:")[1].split("\n\n")[0]
    assert "negative" in online or "sign" in online


def test_the_docstring_of_encrypt_lists_every_refusal():
    """``encrypt`` also refuses a precomputation made in another process."""
    from pyfe4ai.schemes.sife.cp_ab_pairing import SIFECPABPairing

    assert "process" in SIFECPABPairing.encrypt.__doc__


def test_the_head_of_msm_rs_says_how_one_power_in_g2_is_taken():
    """The head of ``msm.rs`` called one exponentiation in G1 / G2 the one-term case of the GLV method, and
    the comment in ``g2_pow`` gave a carry past bit 63 as the reason for two limbs. The wNAF can end at bit 64, but
    U + 15 < 2^64 keeps its working value in one limb."""
    source = (ROOT / "rust/native/src/msm.rs").read_text("utf-8")
    assert "One\n//! exponentiation is the one-term case" not in source
    assert "can carry past bit 63" not in source
