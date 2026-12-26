"""Check an installed pyfe4ai: the backend in use and the README's quick start.

Run by path from anywhere, so that ``import pyfe4ai`` finds the installed
package and not the source tree (which this script refuses)::

    python tools/smoke_test.py --expect native    # a wheel: the stable-ABI extension must be there
    python tools/smoke_test.py --expect source    # built from source: the extension, of either kind
    python tools/smoke_test.py --expect python    # installed without the extension

It runs the Python blocks of ``README.md`` that print a result, compares what
they print, and with the extension also one BLS12-381 scheme. The parameter
cache is a temporary directory. Exit status 0 if everything holds.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def readme_programs() -> list[tuple[str, str]]:
    """The README's Python blocks that end in a commented result (``# → 31``): (program, result)."""
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), flags=re.S)
    found = [(block, re.search(r"# → (.+)$", block, flags=re.M)) for block in blocks]
    return [(block, match.group(1).strip()) for block, match in found if match]


def check_backend(expect: str) -> None:
    import pyfe4ai

    if ROOT / "pyfe4ai" in Path(pyfe4ai.__file__).resolve().parents:
        sys.exit("pyfe4ai was imported from the source tree, not from an installation")
    info = pyfe4ai.backend_info()
    print("pyfe4ai", info["version"], "on Python", sys.version.split()[0], "--", info["native_path"] or "no extension")
    if expect != "python":
        assert info["native_available"], info["import_error"]
        assert info["backend"] == "native", info["backend"]
        assert expect == "source" or info["native_path"].endswith(".abi3.so"), info["native_path"]
    else:
        assert not info["native_available"], info["native_path"]


def check_readme(expect: str) -> None:
    programs = readme_programs()
    assert len(programs) == 2, "expected two README programs with a result, found {}".format(len(programs))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for program, result in programs:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(program, "README.md", "exec"), {"__name__": "__main__"})
            printed = out.getvalue().strip()
            assert printed.endswith(result), "the README says {!r}, the program printed {!r}".format(result, printed)
            print("README program printed", printed)
    notices = [w for w in caught if "the native extension" in str(w.message)]
    assert len(notices) == (1 if expect == "python" else 0), [str(w.message) for w in caught]


def check_pairing() -> None:
    """A function-hiding inner product on BLS12-381, which only the extension provides."""
    import pyfe4ai

    x, y = [2, 1, 3], [4, 5, 6]
    kg, crypto = pyfe4ai.create("sife/fh_ipe_pairing", {"eta": 3, "bound_x": 10, "bound_y": 10})
    kg.setup()
    dk = kg.get_decryption_keys("sid_0", credentials={"fusion_weight": y})
    pp = kg.get_public_parameters()
    ct = crypto({"keys": {"pp": pp, "sk": kg.get_private_keys()}}).encrypt(x)
    result = crypto({"keys": {"pp": pp}}).decrypt(ct, dk, y)
    assert result == 31, result
    print("BLS12-381:", crypto.__name__, "decrypted", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expect", choices=["native", "source", "python"], required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["PYFE4AI_CACHE_DIR"] = cache
        check_backend(args.expect)
        check_readme(args.expect)
        if args.expect != "python":
            check_pairing()


if __name__ == "__main__":
    main()
