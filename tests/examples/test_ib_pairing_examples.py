"""The examples of the pairing identity-based IPFEs: each runs as a script in a fresh interpreter, exits with 0
without a warning and prints the lines that show what it is for."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from pyfe4ai.primitives.pairing.pairing_backend import pairing_available

if not pairing_available("BLS12-381"):
    pytest.skip("the examples run on BLS12-381, which no backend implements here", allow_module_level=True)

pytestmark = pytest.mark.native

ROOT = Path(__file__).resolve().parents[2]
REFUSED = "refused (the ciphertext is for another identity)"

EXAMPLES = {
    "ml_inference_identity.py": [
        "key of hospital-a: score = 2.15",
        "key of hospital-b: refused (the features are encrypted for another identity)",
    ],
    "sife_ib_pairing_minimal.py": [
        "key of hospital-a: <x, y> = 4",
        "key of hospital-b: " + REFUSED,
    ],
    "sife_ib_pairing_rom_minimal.py": [
        "key of hospital-a: <x, y> = 4",
        "key of hospital-b: " + REFUSED,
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
