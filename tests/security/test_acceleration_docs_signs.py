"""The second acceleration round: what its documents say about the timing of the signs.

Each test failed on the documents as first fixed (test_acceleration_docs.py) for the reason its docstring states (one of
low severity, one informational). The timings behind them are measured outside the test suite.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _text(path: str) -> str:
    return " ".join((ROOT / path).read_text("utf-8").split())


def test_the_documents_do_not_call_one_path_the_weaker():
    """One timed call of the online phase shows the sizes and the zeros better than one of ``encrypt`` (11 to 17
    and 9 to 12 sigma against about 1 and 3 to 4), but the signs worse (0.2 to 0.4 sigma against 2.4 to 4.4). So neither
    path is the weaker one, and a reader who keeps ``encrypt`` to protect the signs gets the opposite."""
    assert "the online phase is the weaker of the two" not in _text("docs/security.rst")


def test_no_document_says_the_time_shows_nothing_of_the_signs():
    """Signs in a random order cost 0.012 ms more than signs in one block at eta = 1000, an effect of the branch
    on ``x_i < 0`` that 10000 rounds resolve and one call does not (0.3 sigma). The time hardly shows the signs."""
    for path in ("docs/security.rst", "CHANGELOG.md", "pyfe4ai/schemes/sife/cp_ab_pairing.py"):
        assert "does not show the signs" not in _text(path)


def test_precompute_does_not_say_it_cannot_be_copied():
    """The fix of the ``encrypt`` docstring (test_acceleration_docs.py) took this claim out of the changelog, as ``core/one_time.py`` says that copying the attributes by
    hand is not prevented; the same words stay in the Returns of ``precompute``."""
    from pyfe4ai.schemes.sife.cp_ab_pairing import SIFECPABPairing

    assert "cannot be copied" not in " ".join(SIFECPABPairing.precompute.__doc__.split())
