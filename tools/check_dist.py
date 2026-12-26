"""Check the files of a release before they are uploaded.

::

    python tools/check_dist.py dist/            # wheels and sdist, whatever is there
    python tools/check_dist.py dist/ --release  # the whole set of a release

For every wheel and sdist in the directory: the version is that of
``pyproject.toml``, a wheel is ``cp310-abi3`` and carries the extension, both
carry the licenses, and nothing is in them that is not expected (each file
must be of a known place and kind) or names a home directory of a build
machine other than a CI runner's. ``--release`` also asks for exactly one
wheel per platform of ``PLATFORMS`` and one sdist.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: the platform tags a release has a wheel for
PLATFORMS = {
    "Linux x86-64": r"manylinux_\d+_\d+_x86_64",
    "Linux ARM64": r"manylinux_\d+_\d+_aarch64",
    "macOS Intel": r"macosx_\d+_\d+_x86_64",
    "macOS Apple silicon": r"macosx_\d+_\d+_arm64",
}
LICENSES = ("LICENSE", "NOTICE-THIRD-PARTY")

#: what a wheel may contain (``{v}``: the version)
WHEEL = [
    r"pyfe4ai/(\w+/)*\w+\.py", r"pyfe4ai/py\.typed", r"pyfe4ai/_rust_native\.abi3\.so",
    r"pyfe4ai-{v}\.dist-info/(METADATA|WHEEL|RECORD|top_level\.txt|licenses/(LICENSE|NOTICE-THIRD-PARTY))",
    r"pyfe4ai-{v}\.dist-info/sboms/[\w.-]+\.json",      # written by auditwheel when it grafts a library
]
#: what an sdist may contain, below ``pyfe4ai-{v}/``
SDIST = [
    r"(CHANGELOG\.md|CITATION\.cff|LICENSE|MANIFEST\.in|NOTICE-THIRD-PARTY|PKG-INFO|README\.md|pyproject\.toml|"
    r"setup\.cfg|setup\.py)",
    r"pyfe4ai/(\w+/)*\w+\.py", r"pyfe4ai/py\.typed", r"pyfe4ai\.egg-info/[\w.-]+",
    r"rust/(core|native)/(Cargo\.(toml|lock)|build\.rs|(src|tests|examples)/([\w-]+/)*[\w-]+\.(rs|inc))",
    r"tests/([\w.-]+/)*[\w.-]+\.(py|json|txt|md)",
    r"tools/(build_rust|third_party_licenses)\.py",
]
#: a home directory in a file: a path of the machine that built it
HOME = re.compile(rb"(?:/Users/|/home/)(?!runner/)[A-Za-z0-9._-]+/")


def version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', text, flags=re.M).group(1)


def contents(path: Path) -> dict[str, bytes]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    with tarfile.open(path) as t:
        odd = [m.name for m in t if not (m.isfile() or m.isdir())]
        assert not odd, "links or devices in the sdist: {}".format(odd)
        return {m.name: t.extractfile(m).read() for m in t if m.isfile()}


def check(path: Path, v: str) -> list[str]:
    """The problems of one file."""
    problems = []
    files = contents(path)
    if path.suffix == ".whl":
        if not re.fullmatch(r"pyfe4ai-{}-cp310-abi3-.+\.whl".format(re.escape(v)), path.name):
            problems.append("not a cp310-abi3 wheel of version " + v)
        prefix, allowed = "", WHEEL
        needed = ["pyfe4ai/_rust_native.abi3.so"] + ["pyfe4ai-{}.dist-info/licenses/{}".format(v, n) for n in LICENSES]
    else:
        if path.name != "pyfe4ai-{}.tar.gz".format(v):
            problems.append("not the sdist of version " + v)
        prefix, allowed = "pyfe4ai-{}/".format(v), SDIST
        needed = [prefix + n for n in LICENSES + ("setup.py", "rust/native/Cargo.lock", "tools/build_rust.py")]
    problems += ["missing: " + n for n in needed if n not in files]
    patterns = [re.compile(p.replace("{v}", re.escape(v))) for p in allowed]
    for name, data in sorted(files.items()):
        if not name.startswith(prefix) or not any(p.fullmatch(name[len(prefix):]) for p in patterns):
            problems.append("unexpected file: " + name)
        for home in sorted(set(HOME.findall(data)))[:3]:
            problems.append("{} names {}".format(name, home.decode()))
    return problems


def missing_platforms(paths: list[Path]) -> list[str]:
    wheels = [p.name for p in paths if p.suffix == ".whl"]
    problems = []
    for platform, tag in PLATFORMS.items():
        n = sum(bool(re.search(r"-(.+\.)?{}(\..+)?\.whl$".format(tag), name)) for name in wheels)
        if n != 1:
            problems.append("{} wheels for {}, expected 1".format(n, platform))
    if len(wheels) != len(PLATFORMS):
        problems.append("{} wheels, expected {}".format(len(wheels), len(PLATFORMS)))
    if len(paths) - len(wheels) != 1:
        problems.append("{} sdists, expected 1".format(len(paths) - len(wheels)))
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--release", action="store_true", help="ask for every platform's wheel and the sdist")
    args = parser.parse_args()
    paths = sorted([*args.directory.glob("*.whl"), *args.directory.glob("*.tar.gz")])
    if not paths:
        sys.exit("no wheel or sdist in {}".format(args.directory))
    v, failed = version(), False
    for path in paths:
        problems = check(path, v)
        failed |= bool(problems)
        print("{}  {} ({} files)".format("FAIL" if problems else "ok  ", path.name, len(contents(path))))
        for problem in problems[:20]:
            print("      " + problem)
    if args.release:
        for problem in missing_platforms(paths):
            failed = True
            print("FAIL  " + problem)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
