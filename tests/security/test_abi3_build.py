"""The stable-ABI (abi3) build of pyfe4ai._rust_native (regression tests, November 2026).

The abi3 build replaces the C API calls the stable ABI lacks with fallbacks
(``values.rs`` and ``sampling.rs``, module ``limited``). These tests run on
either build: some pin a behaviour both builds must share, some pin a
difference between them (``_abi3()`` below), and some failed before the fixes
of the defects they describe.
``tools/third_party_licenses.py`` (the notice of the crates in the wheel) is
checked at the end.
"""

from __future__ import annotations

import ctypes
import importlib.machinery
import os
import pickle
import re
import runpy
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from pathlib import Path

import gmpy2 as gp
import pytest

from pyfe4ai import backend as native_backend
from pyfe4ai.primitives.lattice import ring_lwe_utils as rlu

ROOT = Path(__file__).resolve().parents[2]
needs_ext = pytest.mark.skipif(not native_backend.available(), reason="native extension not built")


def _ext():
    return native_backend.ext()


def _abi3() -> bool:
    return _ext().__file__.endswith((".abi3.so", ".pyd")) and ".cp3" not in os.path.basename(_ext().__file__)


def _ring(bits=40, n=8):
    from pyfe4ai.backend import native_impl

    q = rlu.next_ntt_prime(gp.mpz(2) ** (bits - 1), n)
    return int(q), native_impl.RingContext(q, n, rlu._get_ntt_root(q, n))


def _share_inputs(ring, n, c1):
    """read_plain (gather) of one ciphertext whose ct1 is *c1* (ct0 one row of plain values)."""
    return _ext().share_inputs(ring.cap, ['"c0"'], [n], [([["1"] * n], c1)], 1)


# ---------------------------------------------------------------- gather


@needs_ext
def test_gather_does_not_encode_text_the_reader_does_not_take():
    """Failed on the abi3 build before the fix: an exact str longer than the reader's limit goes
    to Python unread in the version-specific build. The abi3 gather called PyUnicode_AsUTF8AndSize on
    every exact str first, which for a non-ASCII str encodes all of it and keeps the UTF-8 copy in the
    str object for its lifetime (here 2 bytes per character more), however long it is; it now checks
    the length first."""
    q, ring = _ring()
    n = 8
    long_text = "é" * 200_000                  # latin-1, not ASCII, far beyond 20 digits
    short_text = "é"
    before = (sys.getsizeof(long_text), sys.getsizeof(short_text))
    c1 = [long_text, short_text] + ["1"] * (n - 2)
    assert _share_inputs(ring, n, c1) is None      # both builds: Python reads these values
    after = (sys.getsizeof(long_text), sys.getsizeof(short_text))
    assert after[0] == before[0], "the long str grew by {} bytes (its UTF-8 copy)".format(after[0] - before[0])


def _noncanonical(text: str) -> str:
    """A 1-byte str holding only ASCII characters but not flagged ASCII (PyUnicode_New(n, 255) filled in
    place), as a C extension can make one."""
    new = ctypes.pythonapi.PyUnicode_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_ssize_t, ctypes.c_uint32]
    probe = "xxxxxé"
    offset = ctypes.string_at(id(probe), 160).find(probe.encode("latin-1"))
    s = new(len(text), 255)
    ctypes.memmove(id(s) + offset, text.encode("ascii"), len(text))
    return s


@needs_ext
def test_strings_classified_differently_give_the_same_values():
    """Both builds pass: a str not flagged ASCII but holding ASCII text (or, on 3.10/3.11,
    a not-ready legacy str) goes to Python in the version-specific build and to the native parser in
    the abi3 build; the values are the same either way (here: the native reader returns them, or
    returns None so that the caller's Python path reads them)."""
    q, ring = _ring()
    n = 8
    base = [str((7 ** k) % q) for k in range(n)]
    plain = _share_inputs(ring, n, list(base))
    assert plain is not None
    got = _share_inputs(ring, n, [_noncanonical(base[0])] + base[1:])
    assert got == (plain if _abi3() else None)
    bad = _share_inputs(ring, n, [_noncanonical("12a")] + base[1:])
    assert bad is None


_GC_SCRIPT = textwrap.dedent("""
    import gc, json, sys
    import gmpy2 as gp
    from pyfe4ai import backend as nb
    from pyfe4ai.backend import native_impl
    from pyfe4ai.primitives.lattice import ring_lwe_utils as rlu
    N = nb.ext()
    n = 16
    q = rlu.next_ntt_prime(gp.mpz(2) ** 39, n)
    ring = native_impl.RingContext(q, n, rlu._get_ntt_root(q, n))
    fresh = lambda k: "".join(["1", chr(0xD800), str(k % 3)])   # a new object every call
    def run(z):
        try:
            return ["ok", repr(N.share_inputs(ring.cap, ['"c0"'], [n], [([["1"] * n], z)], 1)),
                    repr(N.decrypt_tensor(ring.cap, [[([["0"] * n], ["0"] * n)]], [z], [1], [b"\\0" * 8], [[1]],
                                          1, 1, 1))]
        except Exception as e:
            return ["err", type(e).__name__, str(e)]
    reference = run([fresh(k) for k in range(n)])
    z = [fresh(k) for k in range(n)]
    def cb(phase, info):
        if phase == "start":
            for k in range(n):
                z[k] = fresh(k)                  # drops the str the extension may be reading
    gc.callbacks.append(cb)
    gc.set_threshold(1, 1, 1)
    results = {json.dumps(run(z)) for _ in range(300)}
    gc.set_threshold(700, 10, 10)
    gc.callbacks.remove(cb)
    print(json.dumps([reference, sorted(results)]))
""")


@needs_ext
def test_lone_surrogates_with_a_collector_that_replaces_the_items():
    """Both builds pass: the abi3 gather keeps borrowed references to the items, and only a failing
    PyUnicode_AsUTF8AndSize (a lone surrogate) can run Python code (the collector, inline on 3.10 and
    3.11, here with a gc callback that replaces every item). The run neither crashes nor changes the
    result (a new process, so that a crash fails this test only)."""
    import json

    env = dict(os.environ, PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, "-c", _GC_SCRIPT], capture_output=True, text=True, env=env, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    reference, results = json.loads(res.stdout.strip().splitlines()[-1])
    assert results == [json.dumps(reference)]


# ---------------------------------------------------------------- decimal text out


@needs_ext
def test_one_character_values_are_shared_objects_only_on_abi3():
    """Both builds pass; pins the difference: the abi3 dec_list / DecBuf::list make strs
    with PyUnicode_DecodeASCII, which returns CPython's cached one-character str for a one-digit value
    (the Python backend's gmpy2.digits does too); the version-specific build makes a new str each time.
    The values are equal; object identity, and so pickle and marshal output, differ (and the cache is
    indexed by the digit)."""
    q, ring = _ring()
    n = 8
    out = _ext().lincomb(ring.cap, [ring.pack([k % 4 for k in range(n)])], [1])
    assert out == ["0", "1", "2", "3", "0", "1", "2", "3"]
    assert (out[0] is out[4]) == _abi3()
    assert pickle.loads(pickle.dumps(out)) == out


# ---------------------------------------------------------------- wide samplers, fork


_FORK_SCRIPT = textwrap.dedent("""
    import os, sys
    from pyfe4ai import backend as nb
    N = nb.ext()
    prec, mant, exp = 256, (5 << 100).to_bytes(16, "little"), 80
    b1, b2 = bytes(range(32)), bytes(range(32, 64))
    pid = os.fork()                              # before any call that converts a magnitude
    if pid == 0:
        r = N.gauss_bigint_approx(prec, mant, exp, b1, b2)
        v = N.gauss_bigint(64, prec, mant, exp, seed=b"s" * 32, threads=4)
        os.write(1, (repr((r, v)) + "\\n").encode())
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    r = N.gauss_bigint_approx(prec, mant, exp, b1, b2)
    v = N.gauss_bigint(64, prec, mant, exp, seed=b"s" * 32, threads=4)
    print(repr((r, v)))
    sys.exit(os.waitstatus_to_exitcode(status))
""")


@needs_ext
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_converts_wide_samples_like_the_parent():
    """Both builds pass: the abi3 long_from_le reads int.from_bytes from a static built at import, so a
    child forked before any wide sample converts them (also on worker threads) as the parent does."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, "-c", _FORK_SCRIPT], capture_output=True, text=True, env=env, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    child, parent = res.stdout.strip().splitlines()[-2:]
    assert child == parent


# ---------------------------------------------------------------- build switch


def test_the_stable_abi_library_has_the_name_every_version_loads(monkeypatch):
    """Failed on CPython 3.15 before the fix: tools/build_rust.py and setuptools took its new suffix
    .abi3-<platform>.so, which 3.10 to 3.14 do not load, for a wheel that says it is for them too."""
    build_rust = runpy.run_path(str(ROOT / "tools" / "build_rust.py"))
    assert build_rust["suffix"](False) == sysconfig.get_config_var("EXT_SUFFIX")
    abi3 = build_rust["suffix"](True)
    assert abi3 in importlib.machinery.EXTENSION_SUFFIXES and abi3 in (".abi3.so", ".pyd")

    setuptools = pytest.importorskip("setuptools")
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("no extension on a free-threaded build")
    monkeypatch.setenv("PYFE4AI_ABI3", "1")
    monkeypatch.delenv("PYFE4AI_NO_NATIVE", raising=False)
    calls = []
    monkeypatch.setattr(setuptools, "setup", lambda **kw: calls.append(kw))
    runpy.run_path(str(ROOT / "setup.py"))
    cmd = setuptools.Distribution({"name": "pyfe4ai", **calls[0]}).get_command_obj("build_ext")
    cmd.ensure_finalized()
    assert os.path.basename(cmd.get_ext_filename("pyfe4ai._rust_native")) == "_rust_native" + abi3


# ---------------------------------------------------------------- NOTICE-THIRD-PARTY


@pytest.mark.parametrize("version, value, abi3", [
    ((3, 13), None, False), ((3, 13), "0", False), ((3, 13), "1", True),
    ((3, 14), None, True), ((3, 14), "0", True), ((3, 15), None, True),
])
def test_the_stable_abi_is_the_default_from_python_3_14_on(monkeypatch, version, value, abi3):
    """Failed before the fix: the version-specific build calls a C API function that CPython 3.14 took
    away, so an installation from source had no extension there, and pip said nothing."""
    setuptools = pytest.importorskip("setuptools")

    monkeypatch.delenv("PYFE4AI_NO_NATIVE", raising=False)
    monkeypatch.delenv("PYFE4AI_ABI3", raising=False)
    if value is not None:
        monkeypatch.setenv("PYFE4AI_ABI3", value)
    monkeypatch.setattr(sys, "version_info", version)
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: None)
    calls = []
    monkeypatch.setattr(setuptools, "setup", lambda **kw: calls.append(kw))
    runpy.run_path(str(ROOT / "setup.py"))
    assert [e.py_limited_api for e in calls[0]["ext_modules"]] == [abi3]
    assert runpy.run_path(str(ROOT / "tools" / "build_rust.py"))["abi3_requested"]() == abi3


def test_free_threaded_python_gets_no_extension(monkeypatch):
    setuptools = pytest.importorskip("setuptools")

    monkeypatch.delenv("PYFE4AI_NO_NATIVE", raising=False)
    monkeypatch.setattr(sysconfig, "get_config_var", lambda name: 1 if name == "Py_GIL_DISABLED" else None)
    calls = []
    monkeypatch.setattr(setuptools, "setup", lambda **kw: calls.append(kw))
    runpy.run_path(str(ROOT / "setup.py"))
    assert calls[0]["ext_modules"] == []


def _licenses():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import third_party_licenses
    finally:
        sys.path.pop(0)
    return third_party_licenses


def test_the_project_has_one_license_file():
    """A second file named like a license in the root makes GitHub report the license of the
    repository as "other" instead of Apache-2.0: the notice of the crates needs another name."""
    names = [p.name for p in ROOT.iterdir() if re.search(r"licen[cs]e|copying|copyright", p.name, re.I)]
    assert names == ["LICENSE"]


def test_the_notice_goes_into_the_wheel(monkeypatch):
    """setuptools copies the files its license-files patterns match into every wheel and sdist; the
    notice of the crates must be one of them, next to LICENSE."""
    dist = pytest.importorskip("setuptools", minversion="77").Distribution()     # PEP 639, as pyproject.toml asks
    monkeypatch.chdir(ROOT)
    dist.parse_config_files(["pyproject.toml"])
    assert {"LICENSE", _licenses().OUT.name} <= set(dist.metadata.license_files)
    assert _licenses().OUT.is_file()


@pytest.mark.parametrize("expr", ["MIT and GPL-3.0", "MIT GPL-3.0", "MIT, GPL-3.0", "(MIT"])
def test_license_expressions_are_read_whole(expr):
    """Failed before the fix: the SPDX reader stopped at the first token it did not expect and
    returned what it had read, so a lower-case operator (which crates.io's lax parser accepts) or a
    malformed expression ended up as its first license: "MIT and GPL-3.0" was "used under MIT", and the
    copyleft part was not reported. Expected: None (a problem, exit status 2) or an error."""
    t = _licenses()
    try:
        chosen = t.choose(expr)
    except (ValueError, IndexError, SystemExit):
        return
    assert chosen is None, "{!r} read as {}".format(expr, chosen)


def _cargo():
    return shutil.which("cargo") or shutil.which("cargo", path="/opt/homebrew/opt/rustup/bin")


@pytest.mark.skipif(_cargo() is None, reason="needs cargo")
def test_listed_crates_are_built_into_the_extension():
    """Failed before the fix: the notice listed getrandom 0.3.4, which is not compiled
    into the extension on any target: cargo metadata keeps rand_core 0.9's optional dependency reached
    through its weak feature ``std = ["getrandom?/std"]`` in the resolve graph; cargo's feature
    resolver (cargo tree, cargo build) does not enable it. The script now keeps only what cargo tree
    builds."""
    t = _licenses()
    target = "x86_64-unknown-linux-gnu"
    res = subprocess.run([_cargo(), "tree", "--offline", "--locked", "-e", "normal", "--target", target,
                          "--prefix", "none", "--format", "{p}", "--manifest-path", str(t.NATIVE / "Cargo.toml")],
                         capture_output=True, text=True)
    if res.returncode:
        pytest.skip("cargo tree failed offline: " + res.stderr.strip()[-300:])
    built = {" ".join(line.split()[:2]) for line in res.stdout.splitlines() if line.strip()}
    crates, problems = t.collect()
    assert problems == []
    listed = {"{} v{}".format(c["name"], c["version"]) for c in crates if target in c["targets"]}
    assert listed and listed - built == set()
