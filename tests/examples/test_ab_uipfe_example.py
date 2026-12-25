"""The example of ``mcfe/ab_uipfe_pairing`` behind the ML adapter: it runs as a script in a fresh interpreter, with a
parameter cache of its own, exits with 0 and no warning, and prints the aggregate of a policy every client's attributes
satisfy and the refusal of one that a client's attributes do not."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.pairing_group import skip_unless_available

skip_unless_available()

from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, pairing_available  # noqa: E402

if not pairing_available(DEFAULT_PAIRING_GROUP):
    pytest.skip("the example runs on {}, which no backend implements".format(DEFAULT_PAIRING_GROUP),
                allow_module_level=True)

pytestmark = pytest.mark.native

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = [
    "policy and(purpose:research, or(region:EU, region:CH)): FE result [22.  28.   3.5]",
    "policy and(purpose:research, region:EU): refused (nid_1's attributes do not satisfy the policy)",
]


def test_the_example_runs_and_shows_what_it_is_for(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, str(ROOT / "examples" / "ml_fl_aggregation_policy_uipfe.py")],
                         capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    lines = res.stdout.splitlines()
    for line in EXPECTED:
        assert line in lines
