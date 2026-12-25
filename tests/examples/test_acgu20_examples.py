"""The examples of the experimental ACGU20 schemes (``sife/cp_ab_pairing_adaptive``, ``mife/cp_ab_pairing`` and the
policy-gated inference): each runs as a script in a fresh interpreter, exits with 0 without a warning and prints the
lines that show what it is for."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.pairing_group import skip_unless_available

skip_unless_available()

from pyfe4ai.primitives.pairing.pairing_backend import DEFAULT_PAIRING_GROUP, pairing_available  # noqa: E402

if not pairing_available(DEFAULT_PAIRING_GROUP):
    pytest.skip("the examples run on {}, which no backend implements".format(DEFAULT_PAIRING_GROUP),
                allow_module_level=True)

pytestmark = pytest.mark.native

ROOT = Path(__file__).resolve().parents[2]
REFUSED = "refused (the attributes do not satisfy the policy)"

EXAMPLES = {
    "sife_cp_ab_pairing_adaptive_minimal.py": [
        "key for ['org:A', 'role:regulator']: <x, y> = 9",
        "key for ['org:A']: " + REFUSED,
    ],
    "mife_cp_ab_pairing_minimal.py": [
        "sum_j <x_j, y_j> = 6",
        "key for slot nid_1 with ['org:A']: " + REFUSED,
        "with a later ciphertext of nid_0: 9 -> difference 3",
    ],
    "ml_inference_policy.py": [
        "key for ['purpose:diagnosis', 'org:lab']: score = 2.15",
        "key for ['purpose:marketing', 'org:lab']: " + REFUSED,
        "key-policy and(purpose:diagnosis, or(org:hospital, org:lab)): score = 2.15",
        "key-policy and(purpose:marketing, org:hospital): " + REFUSED,
    ],
}


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_the_example_runs_and_shows_what_it_is_for(name, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, str(ROOT / "examples" / name)], capture_output=True, text=True,
                         env=env, cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    lines = res.stdout.splitlines()
    for line in EXAMPLES[name]:
        assert line in lines


def test_the_examples_are_listed_in_the_readme():
    readme = (ROOT / "examples" / "README.md").read_text("utf-8")
    pairing = readme.split("## Pairing-Based Examples", 1)[1]
    for name in EXAMPLES:
        assert "`{}`".format(name) in pairing
