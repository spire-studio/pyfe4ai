"""What a release on PyPI needs from the repository: one version everywhere, a README that works outside the
repository, and tools/check_dist.py, which looks through the files before an upload."""

import importlib.util
import pathlib
import re
import zipfile

import pytest

import pyfe4ai

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _text(name):
    path = ROOT / name
    if not path.exists():       # a source distribution carries neither every tool nor the site
        pytest.skip("no {} here".format(name))
    return path.read_text(encoding="utf-8")


def _version(name, pattern):
    return re.search(pattern, _text(name), flags=re.M).group(1)


def test_the_package_version_is_the_same_everywhere():
    assert _version("pyproject.toml", r'^version = "([^"]+)"') == pyfe4ai.__version__
    base = re.match(r"\d+\.\d+\.\d+", pyfe4ai.__version__).group(0)     # a release candidate is of this version
    for crate in ("core", "native"):
        assert _version("rust/{}/Cargo.toml".format(crate), r'^version = "([^"]+)"') == base
        for name in re.findall(r'name = "pyfe4ai-(?:core|native)"\nversion = "([^"]+)"',
                               _text("rust/{}/Cargo.lock".format(crate))):
            assert name == base
    assert _version("CITATION.cff", r'^version: "([^"]+)"') == base
    assert _version("README.md", r"^  version = \{([^}]+)\}") == base


def test_the_readme_has_no_relative_link():
    """PyPI shows the README on a page of its own, where a path of the repository leads nowhere."""
    text = _text("README.md")
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:href|src|srcset)="([^"]+)"', text)
    assert len(targets) > 50
    assert [t for t in targets if not t.startswith(("https://", "#"))] == []


def test_the_readme_links_to_files_that_exist():
    prefixes = ("https://github.com/spire-studio/pyfe4ai/blob/main/",
                "https://raw.githubusercontent.com/spire-studio/pyfe4ai/main/")
    if not (ROOT / "docs").is_dir():
        pytest.skip("not a checkout of the repository")
    found = [t[len(p):] for p in prefixes for t in re.findall(re.escape(p) + r"[^)\"\s#]+", _text("README.md"))]
    assert len(found) > 15
    assert [name for name in found if not (ROOT / name).exists()] == []


@pytest.fixture
def check_dist():
    path = ROOT / "tools" / "check_dist.py"
    if not path.exists():
        pytest.skip("no tools/check_dist.py here")
    spec = importlib.util.spec_from_file_location("check_dist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(folder, extra=(), tag="cp310-abi3-manylinux_2_28_x86_64"):
    v = pyfe4ai.__version__
    path = folder / "pyfe4ai-{}-{}.whl".format(v, tag)
    info = "pyfe4ai-{}.dist-info/".format(v)
    files = {"pyfe4ai/__init__.py": "", "pyfe4ai/_rust_native.abi3.so": "", info + "METADATA": "",
             info + "licenses/LICENSE": "", info + "licenses/NOTICE-THIRD-PARTY": "", **dict(extra)}
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_check_dist_accepts_the_files_of_a_wheel(check_dist, tmp_path):
    ci = {"pyfe4ai/core/a.py": "/Users/runner/.cargo/registry"}      # a CI machine's path is no leak
    assert check_dist.check(_wheel(tmp_path, ci), pyfe4ai.__version__) == []


@pytest.mark.parametrize("extra, word", [
    ({"notes/plan.md": ""}, "unexpected file: notes/plan.md"),
    ({"pyfe4ai/notes.md": ""}, "unexpected file: pyfe4ai/notes.md"),
    ({"tests/test_a.py": ""}, "unexpected file: tests/test_a.py"),
    # (in two parts: the check reads this file too, in the sdist)
    ({"pyfe4ai/core/a.py": "/Users" + "/someone/src"}, "names /Users" + "/someone/"),
    ({"pyfe4ai/core/a.py": "/home" + "/someone/src"}, "names /home" + "/someone/"),
])
def test_check_dist_refuses_what_does_not_belong(check_dist, tmp_path, extra, word):
    problems = check_dist.check(_wheel(tmp_path, extra), pyfe4ai.__version__)
    assert len(problems) == 1 and word in problems[0], problems


def test_check_dist_asks_for_the_extension_and_the_stable_abi(check_dist, tmp_path):
    path = _wheel(tmp_path, tag="cp310-cp310-manylinux_2_28_x86_64")
    assert any("not a cp310-abi3 wheel" in p for p in check_dist.check(path, pyfe4ai.__version__))
    with zipfile.ZipFile(tmp_path / "empty.whl", "w"):
        pass
    problems = check_dist.check(tmp_path / "empty.whl", pyfe4ai.__version__)
    assert "missing: pyfe4ai/_rust_native.abi3.so" in problems


def test_check_dist_asks_for_every_platform(check_dist, tmp_path):
    tags = ["manylinux_2_28_x86_64", "manylinux_2_27_aarch64.manylinux_2_28_aarch64", "macosx_10_13_x86_64",
            "macosx_11_0_arm64"]
    paths = [_wheel(tmp_path, tag="cp310-abi3-" + tag) for tag in tags]
    sdist = tmp_path / "pyfe4ai-{}.tar.gz".format(pyfe4ai.__version__)
    assert check_dist.missing_platforms([*paths, sdist]) == []
    assert check_dist.missing_platforms([*paths[1:], sdist]) == ["0 wheels for Linux x86-64, expected 1",
                                                                 "3 wheels, expected 4"]
    assert check_dist.missing_platforms(paths) == ["0 sdists, expected 1"]
