"""The example of sife/kp_ab_lwe (experimental, toy only): it runs as a script in a fresh interpreter, with a
parameter cache of its own, exits with 0, writes nothing to stderr, and prints the lines that show what it is for --
a key whose policy the ciphertext's labels satisfy decrypts, a key whose policy they do not satisfy is refused, and
the standard profile refuses the scheme.

On the native or the Python backend; without the extension the library's one missing-extension FEWarning is the only
stderr allowed.
"""

import os
import subprocess
import sys
from pathlib import Path

from pyfe4ai import backend
from pyfe4ai.backend import MISSING_EXTENSION_NOTICE

ROOT = Path(__file__).resolve().parents[2]
NAME = "sife_kp_ab_lwe_minimal.py"
EXPECTED = [
    "plain <x, y> = 3",
    "key for and(org:lab, or(role:analyst, role:auditor)): <x, y> = 3",
    "key for role:auditor: refused (the labels do not satisfy the policy)",
    "security_profile='standard': refused (toy only)",
]


def _without_the_missing_extension_notice(stderr: str) -> str:
    """*stderr* without the missing-extension notice (its warning line and the source line after it), which only a
    process without the extension gives; with the extension built nothing is removed."""
    if backend.available():
        return stderr
    out, skip = [], False
    for line in stderr.splitlines(keepends=True):
        if MISSING_EXTENSION_NOTICE in line:
            skip = True
            continue
        if skip and line.startswith(" "):
            skip = False
            continue
        skip = False
        out.append(line)
    return "".join(out)


def test_the_example_runs_and_shows_what_it_is_for(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYFE4AI_CACHE_DIR=str(tmp_path / "cache"))
    res = subprocess.run([sys.executable, str(ROOT / "examples" / NAME)], capture_output=True, text=True,
                         env=env, cwd=str(tmp_path), timeout=600)
    assert res.returncode == 0, res.stderr
    assert _without_the_missing_extension_notice(res.stderr) == ""
    lines = res.stdout.splitlines()
    for line in EXPECTED:
        assert line in lines


def test_the_example_is_listed_in_the_readme():
    readme = (ROOT / "examples" / "README.md").read_text("utf-8")
    assert "`{}`".format(NAME) in readme.split("## LWE Examples", 1)[1].split("## ", 1)[0]
