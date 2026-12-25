"""Build the Rust extension pyfe4ai._rust_native (no maturin needed).

Runs ``cargo build --release`` in ``rust/native`` for this interpreter
(``PYO3_PYTHON``) and copies the library to
``pyfe4ai/_rust_native<EXT_SUFFIX>``, where
:mod:`pyfe4ai.backend` finds it, or to ``--dest`` (what
``setup.py`` does for ``pip install``). Needs a Rust toolchain and, the first
time, the crates of ``rust/native/Cargo.toml`` from crates.io (``--offline``
uses only cached ones). ``rust/core`` alone needs no crates: ``cargo test``
there runs offline.

``--abi3`` (or ``PYFE4AI_ABI3=1`` in the environment) builds for the stable
ABI instead: one library, ``pyfe4ai/_rust_native.abi3.so``
(``_rust_native.pyd`` on Windows), for CPython 3.10 and later (the cargo
feature ``abi3``, which enables PyO3's ``abi3-py310``). The version-specific
build stays the default; the stable-ABI one is what a wheel for several
Python versions carries; ``--no-abi3`` builds the default one also when
``PYFE4AI_ABI3`` is set. An in-place stable-ABI build removes the
version-specific libraries in ``pyfe4ai/`` (of any Python version), which
their interpreters would load first.

Usage::

    python tools/build_rust.py [--offline] [--debug] [--abi3 | --no-abi3] [--dest PATH]
"""

from __future__ import annotations

import argparse
import importlib.machinery
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "rust" / "native"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="use only crates already in the cargo cache")
    parser.add_argument("--debug", action="store_true", help="debug build")
    parser.add_argument("--abi3", action=argparse.BooleanOptionalAction, default=abi3_requested(),
                        help="build for the stable ABI, CPython 3.10 and later; the default is set by PYFE4AI_ABI3")
    parser.add_argument("--dest", default=None, help="where to put the library (default: in the source tree)")
    args = parser.parse_args()
    cargo = shutil.which("cargo") or shutil.which("cargo", path="/opt/homebrew/opt/rustup/bin")
    if cargo is None:
        sys.exit("cargo not found (install Rust, or add it to PATH)")
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    target_dir = Path(env.get("CARGO_TARGET_DIR", CRATE / "target"))
    cmd = [cargo, "build", "--manifest-path", str(CRATE / "Cargo.toml")]
    if not args.debug:
        cmd.append("--release")
    if args.offline:
        cmd.append("--offline")
    if args.abi3:
        cmd += ["--features", "abi3"]
    subprocess.run(cmd, check=True, env=env, cwd=CRATE)  # build.rs of the crate adds the link arguments
    profile = "debug" if args.debug else "release"
    names = {"darwin": "lib_rust_native.dylib", "win32": "_rust_native.dll"}
    built = target_dir / profile / names.get(sys.platform, "lib_rust_native.so")
    dest = Path(args.dest) if args.dest else ROOT / "pyfe4ai" / ("_rust_native" + suffix(args.abi3))
    dest.parent.mkdir(parents=True, exist_ok=True)
    # copy to a new file and rename it over the old one: overwriting a loaded
    # library in place makes macOS kill the next process that maps it (the
    # kernel caches the code signature per file)
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.copy2(built, tmp)
    os.replace(tmp, dest)
    print("built", dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest)
    if args.abi3 and not args.dest:
        for shadow in version_specific(dest.parent):
            shadow.unlink()
            print("removed", shadow.relative_to(ROOT), "(its Python version would load it instead)")


def abi3_requested() -> bool:
    """Whether ``PYFE4AI_ABI3`` asks for the stable-ABI build (set, and neither empty nor ``0``)."""
    return os.environ.get("PYFE4AI_ABI3", "") not in ("", "0")


def version_specific(package: Path) -> list[Path]:
    """The version-specific builds of the extension in *package* (``_rust_native.cpython-*.so``,
    ``_rust_native.cp3*.pyd``): each interpreter loads its own before ``_rust_native.abi3.so``."""
    pattern = re.compile(r"_rust_native\.(cpython-[^.]+|cp3\d+-[^.]+)\.(so|pyd)$")
    return sorted(f for f in package.glob("_rust_native.*") if pattern.match(f.name))


def suffix(abi3: bool) -> str:
    """The library's file suffix: this interpreter's ``EXT_SUFFIX``, or the stable-ABI suffix
    (``.abi3.so``; ``.pyd`` on Windows), as setuptools names an extension with ``py_limited_api``."""
    if not abi3:
        return sysconfig.get_config_var("EXT_SUFFIX")
    for s in importlib.machinery.EXTENSION_SUFFIXES:
        if ".abi3" in s or s == ".pyd":
            return s
    sys.exit("this interpreter loads no stable-ABI extensions")


if __name__ == "__main__":
    main()
