Installation
============

PyFE4AI needs Python 3.10 or later, ``gmpy2`` and ``numpy``; an optional Rust
extension makes the lattice schemes much faster and provides the BLS12-381
pairing group.

.. code-block:: bash

   pip install pyfe4ai

What ``pip`` installs depends on the platform:

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Platform
     - What you get
   * - Linux, x86-64 and ARM64, with glibc 2.28 or later (Debian 10,
       Ubuntu 20.04, RHEL 8 or newer); macOS 11 or later on Apple silicon,
       10.13 or later on Intel
     - a binary wheel with the Rust extension, for every CPython from 3.10
       on; no compiler is needed
   * - other platforms, such as Alpine Linux
     - the source distribution: the extension is built if a Rust toolchain
       is on the ``PATH``, and left out otherwise, without an error.
       ``gmpy2`` may have to be built too, which needs a C compiler, GMP,
       MPFR and MPC
   * - the free-threaded builds of CPython
     - the source distribution, without the extension, which does not
       support them
   * - Windows
     - the source distribution too. PyFE4AI has not been built or tested on
       Windows; the Windows Subsystem for Linux takes the Linux wheel

Whether the extension is there is easy to check, see `The Rust extension`_.

The files on `PyPI <https://pypi.org/project/pyfe4ai/>`__ are built and
uploaded by the repository's GitHub workflow ``wheels.yml`` (Trusted
Publishing, no stored token); PyPI shows for each file which repository and
workflow produced it.

From a clone
------------

The examples, benchmarks and tools these pages name (``examples/``,
``benchmarks/``, ``tools/``) are in the repository, not in the package that
``pip`` installs. To run them, to work on the library, or for the current
``main``, clone it:

.. code-block:: bash

   git clone https://github.com/spire-studio/pyfe4ai.git
   cd pyfe4ai
   conda env create -f environment.yml    # Python and gmpy2 from conda-forge
   conda activate pyfe4ai
   pip install -e .                       # the package (".[test]" adds pytest)

The clone gives the current ``main``. For a release, check out its tag
after cloning, for example ``git checkout v1.0.1``. ``pip install -e
".[test]"`` adds what the test suite needs.

The dependencies are declared in ``pyproject.toml``; ``environment.yml``
only adds what conda provides better than pip (Python itself and ``gmpy2``
built against conda-forge's GMP and MPFR). Without conda, a virtual
environment with ``pip install -e .`` works as well where ``gmpy2``
wheels exist for the platform.

The Rust extension
------------------

The native extension ``pyfe4ai._rust_native`` (sources in ``rust/``) is in the
binary wheels. In a clone, and from the source distribution, ``pip install``
builds it with a Rust toolchain (``cargo``, 1.87 or later) on the ``PATH``.
It runs the Ring-LWE, dense-LWE and threshold hot paths natively, provides
ristretto255 and the BLS12-381 pairing group that the pairing-based schemes
use by default, and computes the same values as the Python code, which
remains the reference and the fallback.

* The first build downloads the Rust crates of ``rust/native/Cargo.toml``
  from crates.io; later builds use cargo's cache.
* In a source checkout, ``python tools/build_rust.py`` builds (or rebuilds)
  the extension in place, ``--offline`` with cached crates only.
* ``PYFE4AI_NO_NATIVE=1 pip install -e .`` skips it.
* ``PYFE4AI_ABI3=1 pip install -e .`` (or ``tools/build_rust.py --abi3``)
  builds it for the stable ABI: one library, ``_rust_native.abi3.so``, for
  every CPython from 3.10 on, a few percent slower than the default
  version-specific build on decimal-text ciphertexts and the wide Gaussian
  sampler. On CPython 3.14 and later this is the only build. The licenses of the Rust crates it links are in
  ``NOTICE-THIRD-PARTY``.
* Without a toolchain, or if the build fails, the installation does not fail:
  the package runs its Python implementation. ``pip`` shows the reason only
  with ``-v``.

Check what you got:

.. code-block:: python

   import pyfe4ai

   info = pyfe4ai.backend_info()
   print(info["native_available"], info["native_version"], info["backend"])

``backend_info()`` reports the library version, whether the extension is
available (or why it could not be imported), its version and build, the
backend the calling thread uses, the threads per native call, the Gaussian
sampler and the parameter cache directory. Without the extension, the first
operation that falls back to Python issues one
:class:`~pyfe4ai.core.exceptions.FEWarning` per process saying so; the
Python implementation is about 5 to 40 times slower on the lattice schemes.
:doc:`environment` lists the environment variables that select the backend
and the threads.

Other pairing curves
--------------------

The pairing-based schemes run on BLS12-381 from the Rust extension;
``sife/ma_ab_pairing`` and ``sife/ib_pairing_rom`` run on it only. Other curves
(``pairing_group_param = "MNT224"``, ``"BN254"``, ...) need
`charm-crypto-framework <https://github.com/JHUISI/charm>`_, which is built
from source and needs GMP, OpenSSL and PBC 1.0.0 first:

.. code-block:: bash

   pip install "pyfe4ai[pairing]"         # in a clone: pip install -e ".[test,pairing]"

The repository's ``docker/Dockerfile.pairing`` builds an image with all of
them (``docker build -f docker/Dockerfile.pairing -t pyfe4ai-pairing .``).
Without the extension and without charm-crypto, the pairing-based schemes
are not available; every other scheme is.

Running the tests
-----------------

In a clone:

.. code-block:: bash

   python -m pytest -q             # all tests
   python -m pytest -m core -q     # everything that needs no pairing backend
   python -m pytest -m "not slow" -q

With the extension built, run the suite on both backends
(``PYFE4AI_BACKEND=native`` and ``PYFE4AI_BACKEND=python``): the native
code must match the Python reference bit for bit. ``CONTRIBUTING.md`` in the
repository describes the test groups and marks.

Building this documentation
---------------------------

.. code-block:: bash

   pip install -e ".[doc]"
   cd docs && make html            # _build/html/index.html
