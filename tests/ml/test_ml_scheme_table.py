"""The table "Every registered scheme in machine learning" in docs/api/ml.rst: one row per registered scheme, a use from
a closed list, and a use that agrees with the adapter's refusal lists and scheme sets (NOT_FOR_ML, the access-control
and identity-based SIFE schemes it takes the arguments of, the multi-authority scheme it serves without the wrapper, the
quadratic schemes of its quadratic inference, the circuit schemes of its circuit inference) and with the registry's
capabilities (the multi-party variants it leaves to the scheme classes); the few cases the code has no list for are
named below. A scheme added to the registry fails here until it has its row. ``python benchmarks/run.py fl-coverage``
runs the aggregation path itself, scheme by scheme.
"""

import re
from pathlib import Path

from pyfe4ai.core import registry
from pyfe4ai.ml.circuit_inference import SCHEME_IDS as CIRCUIT_SCHEMES
from pyfe4ai.ml.inference import (
    ATTRIBUTE_SIFE, IDENTITY_SIFE, MULTI_AUTHORITY_SIFE, POLICY_SIFE, SINGLE_INPUT_QUADRATIC,
)
from pyfe4ai.ml.vertical import _refusal as vertical_refusal
from pyfe4ai.ml.wrapper import NOT_FOR_ML

ROOT = Path(__file__).resolve().parents[2]
USES = ("aggregation (adapter)", "aggregation (scheme classes)", "inference (adapter)",
        "inference (circuit adapter)", "inference (scheme classes)", "none")
#: Refused by encrypt_gradient although it is an MCFE scheme of one decryptor (docs/api/ml.rst says why).
REFUSED_MCFE = {"mcfe/kp_ab_pairing_per_client"}
#: Single-input schemes without an inference path: public encryption only in a public subspace.
NO_INFERENCE_SIFE = {"sife/part_fh_ipe_pairing"}
#: Quadratic FE with several inputs and no labels, like MIFE.
MULTI_INPUT_QUADRATIC = {"quadratic/miqfe"}


def _section() -> str:
    text = (ROOT / "docs" / "api" / "ml.rst").read_text("utf-8")
    section = text.split("Every registered scheme in machine learning\n", 1)[1].split("\n\n\n", 1)[0]
    return section.split(".. list-table::", 1)[1]


def _table() -> dict:
    rows = re.findall(r"^   \* - ``([a-z0-9_]+/[a-z0-9_]+)``\n     - ([^\n]+)\n", _section(), flags=re.MULTILINE)
    ids = [sid for sid, _ in rows]
    assert len(ids) == len(set(ids)), "a scheme has two rows"
    return dict(rows)


def _notes() -> dict:
    """The notes of each row, on one line (a note may continue on lines indented further)."""
    rows = re.findall(r"^   \* - ``([a-z0-9_]+/[a-z0-9_]+)``\n     - [^\n]+\n     -([^\n]*(?:\n       [^\n]*)*)",
                      _section(), flags=re.MULTILINE)
    return {sid: " ".join(note.split()) for sid, note in rows}


def _expected(scheme) -> str:
    sid, family = scheme.id, scheme.family
    multi_party = scheme.has(registry.THRESHOLD) or scheme.has(registry.DECENTRALIZED)
    if family == "bcfe":
        return "inference (circuit adapter)" if sid in CIRCUIT_SCHEMES else "inference (scheme classes)"
    if family == "mcfe":
        if sid in REFUSED_MCFE or (multi_party and not scheme.has(registry.ML_SERVERS)):
            return "aggregation (scheme classes)"
        return "aggregation (adapter)"
    if family == "sife":
        if scheme.key in NOT_FOR_ML or sid in NO_INFERENCE_SIFE:
            return "none"
        served = POLICY_SIFE | ATTRIBUTE_SIFE | MULTI_AUTHORITY_SIFE
        if scheme.has(registry.ACCESS_CONTROL) and scheme.key not in served:
            return "inference (scheme classes)"
        if scheme.has(registry.IDENTITY) and scheme.key not in IDENTITY_SIFE:
            return "inference (scheme classes)"
        return "inference (adapter)"
    if family == "quadratic":
        if scheme.key in SINGLE_INPUT_QUADRATIC:
            return "inference (adapter)"
        return "none" if sid in MULTI_INPUT_QUADRATIC else "inference (scheme classes)"
    return "none"                               # mife: no labels


def test_every_registered_scheme_has_one_row_with_a_known_use():
    table = _table()
    assert set(table) == {scheme.id for scheme in registry.SCHEMES}
    assert set(table.values()) <= set(USES)


def test_the_use_of_each_row_is_what_the_adapter_does():
    table = _table()
    wrong = {scheme.id: (table[scheme.id], _expected(scheme)) for scheme in registry.SCHEMES
             if table[scheme.id] != _expected(scheme)}
    assert not wrong, wrong


def test_the_schemes_refused_by_the_adapter_have_no_use():
    table = _table()
    for family, variant in NOT_FOR_ML:
        assert table["{}/{}".format(family, variant)] == "none"


def test_the_aggregation_rows_say_which_have_no_vertical_inference():
    """The text above the table: the MCFE schemes of the rows *aggregation (adapter)* also serve vertical inference,
    except those whose notes say *no vertical inference*. That agrees with what encrypt_features_vertical and
    compute_linear_vertical refuse, and no other scheme serves it."""
    table, notes = _table(), _notes()
    assert set(notes) == set(table)
    for scheme in registry.SCHEMES:
        served = vertical_refusal(scheme) is None
        if table[scheme.id] != "aggregation (adapter)":
            assert not served, scheme.id
            continue
        assert ("no vertical inference" in notes[scheme.id]) == (not served), scheme.id
