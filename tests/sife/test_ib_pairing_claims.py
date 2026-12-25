"""The pairing identity-based IPFE schemes: an input check and two claims of the documentation. Before the fixes:

* the key generator of ``sife/ib_pairing`` raised ``AttributeError`` for a ``pairing_group_param`` that is not
  a str (``sife/ib_pairing_rom`` refuses it with ``FEValidationError``, as its docstring promises).
* the documentation said ET25 has a quantum random-oracle variant of its Sec. 5 scheme; ET25 proves only the
  lattice scheme of Sec. 4 in the QROM (Table 1: Sec. 5 is ROM, DBDH).
* the documentation called the composition ET25 Sec. 3 + ACGU20 the project's own, while ET25 states it
  (Sec. 1.2 and the row "Section 3 + ACGU20 [2]" of Table 1) and the registry files the scheme as ``adapted`` (a
  published construction), not ``ad-hoc`` (a composition with no published construction behind it).
"""

import re
from pathlib import Path

import pytest

from pyfe4ai.core import registry
from pyfe4ai.core.exceptions import FEValidationError
from tests.pairing_group import skip_unless_available

ROOT = Path(__file__).resolve().parents[2]


def _text(path):
    return re.sub(r"\s+", " ", (ROOT / path).read_text(encoding="utf-8"))


# --- the group parameter -------------------------------------------------


@pytest.mark.parametrize("value", [381, None, ["BLS12-381"]])
def test_ib_pairing_refuses_a_group_that_is_not_a_str(value):
    skip_unless_available()
    from pyfe4ai.schemes.sife.ib_pairing import SIFEIBPairingKeyGenerator

    with pytest.raises(FEValidationError):
        SIFEIBPairingKeyGenerator({"pairing_group_param": value})


# --- no QROM claim for ET25 Sec. 5 ---------------------------------------


@pytest.mark.parametrize("path", ["docs/security.rst", "pyfe4ai/schemes/sife/ib_pairing_rom.py"])
def test_no_qrom_variant_of_et25_sec5_is_claimed(path):
    text = _text(path)
    assert "QROM variant" not in text
    assert "quantum random-oracle variant" not in text


# --- the composition is ET25's ------------------------------------------

_OWN = ("composition is ours", "the composition of the two papers is ours", "composition is the project's own",
        "not stated in either paper", "a composition and a port of our own", "a composition of two published results")


@pytest.mark.parametrize("path", ["README.md", "SECURITY.md", "docs/security.rst", "docs/threat_model.rst",
                                  "docs/audit.rst", "site/index.html", "pyfe4ai/schemes/sife/ib_pairing.py"])
def test_the_composition_is_credited_to_et25(path):
    assert registry.get_scheme("sife/ib_pairing").status.fidelity == registry.ADAPTED     # a published construction
    text = _text(path)
    assert not [phrase for phrase in _OWN if phrase in text], "ET25 Sec. 1.2 / Table 1 state the composition"
