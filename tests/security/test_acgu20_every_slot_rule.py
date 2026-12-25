"""``mife/cp_ab_pairing`` (ACGU20 Sec. 6): the every-slot restriction is stated where the guarantee is (module
docstring, registry note, docs/security.rst).
"""

import re
from pathlib import Path

import pytest

from tests.pairing_group import skip_unless_available

skip_unless_available()

import pyfe4ai  # noqa: E402
from pyfe4ai.schemes.mife import cp_ab_pairing as mife_module  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYFE4AI_CACHE_DIR", str(tmp_path))


_RESTRICTION = re.compile(
    r"every (honest )?slot[^.;]{0,80}?(has|have|contributes|encrypts|is queried)[^.;]{0,40}?(ciphertext|challenge)"
    r"|at least one (challenge )?ciphertext"
    r"|all-or-nothing"
    r"|\bAoNE\b",
    re.IGNORECASE | re.DOTALL,
)


def _section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.find(end, i + len(start))
    return text[i:j if j >= 0 else None]


def test_the_guarantee_states_the_every_slot_restriction():
    places = {
        "module docstring": mife_module.__doc__,
        "registry note": pyfe4ai.get_scheme("mife/cp_ab_pairing").status.note,
    }
    security = ROOT / "docs" / "security.rst"
    if security.exists():
        places["docs/security.rst"] = _section(security.read_text("utf-8"), "``mife/cp_ab_pairing`` (Sec. 6 Fig. 13",
                                               "Known-insecure: mcfe/kp_ab_pairing and mcfe/kp_ab_pairing_per_client")
    missing = [name for name, text in places.items() if not _RESTRICTION.search(text or "")]
    assert not missing, "the SEL-IND claim does not state the every-slot restriction in: {}".format(missing)
