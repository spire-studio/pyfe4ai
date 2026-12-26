"""Build of the optional native extension; the package metadata is in pyproject.toml.

``pyfe4ai._rust_native`` (Rust and PyO3, sources in ``rust/``) runs the
Ring-LWE, dense-LWE and ristretto255 hot paths and provides the BLS12-381
pairing group; see :mod:`pyfe4ai.backend`. It is built with
cargo (``tools/build_rust.py``) when a Rust toolchain is on the ``PATH``. The
extension is optional: if it does not build, the package installs without it,
the schemes run their Python implementation, and pairing-based schemes need
a charm-crypto group (BLS12-381 comes only from the extension). Set
``PYFE4AI_NO_NATIVE=1`` to skip it. ``PYFE4AI_ABI3=1`` builds it for the
stable ABI instead of this interpreter (``_rust_native.abi3.so``, one library
for CPython 3.10 and later, and a ``cp310-abi3`` wheel); on CPython 3.14 and
later that is the default. The free-threaded builds of CPython get no
extension. In a source checkout::

    python tools/build_rust.py [--abi3]
"""

import os
import re
import subprocess
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

_HERE = os.path.dirname(os.path.abspath(__file__))


class BuildRust(build_ext):
    """build_ext that builds the Rust extension with cargo instead of a C compiler."""

    def get_ext_filename(self, fullname: str) -> str:
        # setuptools names a stable-ABI library .abi3-<platform>.so on CPython 3.15, which the versions
        # before it do not load, although the wheel (cp310-abi3) is for them too
        return re.sub(r"\.abi3-[^.]+\.so$", ".abi3.so", super().get_ext_filename(fullname))

    def build_extension(self, ext) -> None:
        dest = os.path.abspath(self.get_ext_fullpath(ext.name))
        script = os.path.join(_HERE, "tools", "build_rust.py")
        cmd = [sys.executable, script, "--dest", dest, "--abi3" if ext.py_limited_api else "--no-abi3"]
        try:
            subprocess.run(cmd, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            self.warn("{} not built ({}); the package uses its Python implementation".format(ext.name, exc))

    def copy_extensions_to_source(self) -> None:
        # in-place and editable builds: copy the extension only if it was built
        inplace, self.inplace = self.inplace, False
        built = all(os.path.exists(self.get_ext_fullpath(ext.name)) for ext in self.extensions)
        self.inplace = inplace
        if built:
            super().copy_extensions_to_source()
            # a version-specific library left in the tree (of any Python version) would be loaded
            # instead of the abi3 one
            if any(ext.py_limited_api for ext in self.extensions):
                package = os.path.join(_HERE, "pyfe4ai")
                for name in os.listdir(package):
                    if re.match(r"_rust_native\.(cpython-[^.]+|cp3\d+-[^.]+)\.(so|pyd)$", name):
                        os.remove(os.path.join(package, name))


def _abi3() -> bool:
    """``PYFE4AI_ABI3`` set, and neither empty nor ``0``, or CPython 3.14 or later (as in ``tools/build_rust.py``)."""
    return os.environ.get("PYFE4AI_ABI3", "") not in ("", "0") or sys.version_info >= (3, 14)


def _extensions() -> list:
    if os.environ.get("PYFE4AI_NO_NATIVE") or sysconfig.get_config_var("Py_GIL_DISABLED"):
        return []
    return [Extension("pyfe4ai._rust_native", sources=[], optional=True, py_limited_api=_abi3())]


_EXTENSIONS = _extensions()
# a stable-ABI extension makes a cp310-abi3 wheel (one for every CPython from 3.10 on)
_OPTIONS = {"bdist_wheel": {"py_limited_api": "cp310"}} if any(e.py_limited_api for e in _EXTENSIONS) else {}

setup(ext_modules=_EXTENSIONS, cmdclass={"build_ext": BuildRust}, options=_OPTIONS)
