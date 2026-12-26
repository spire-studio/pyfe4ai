Native Backend
==============

The optional Rust extension ``pyfe4ai._rust_native`` (sources in ``rust/``)
runs the Ring-LWE, dense-LWE and threshold hot paths, ristretto255 and the
BLS12-381 pairing group. The binary wheels contain it; from source,
``pip install`` builds it when ``cargo`` is on the ``PATH`` (in a source checkout also ``python tools/build_rust.py``;
``PYFE4AI_NO_NATIVE=1`` skips it). The Python code stays the reference and
the fallback: the native code computes the same values, and the tests check
it bit for bit. The backend is chosen per process, per block or with the
``PYFE4AI_BACKEND`` environment variable (``"auto"``, ``"python"`` or
``"native"``), and the threads of one native call with ``PYFE4AI_THREADS``:

.. code-block:: python

   import pyfe4ai
   from pyfe4ai import backend

   pyfe4ai.backend_info()         # what runs in this thread, the build, threads, sampler, cache directory
   backend.describe()             # build and selection, for benchmark records
   backend.set_backend("python")  # the whole process: "auto" (default), "python", "native"
   with backend.backend("native"):
       ...                        # this thread, inside the block (ImportError if not built)
   backend.set_threads(4)         # threads per native call (default 1)

Without the extension the schemes run their Python implementation, about 5
to 35 times slower on the lattice schemes (one thread), and the first such fallback gives
one :class:`~pyfe4ai.core.exceptions.FEWarning` per process saying so (not
under an explicit ``"python"`` selection). ``PYFE4AI_BACKEND=native`` without
the extension still runs Python, with the notice; only
:func:`~pyfe4ai.backend.set_backend` and :func:`~pyfe4ai.backend.backend`
refuse ``"native"`` with ``ImportError``. To silence the notice select
``"python"`` or filter the warning:

.. code-block:: python

   import warnings
   from pyfe4ai import FEWarning

   warnings.filterwarnings("ignore", message="the native extension", category=FEWarning)

.. automodule:: pyfe4ai.backend
   :members:

The interface
-------------

The scheme and primitive layers call the operations of
:mod:`pyfe4ai.backend.interface` on :func:`pyfe4ai.backend.ops` and
:func:`pyfe4ai.backend.ring`, never the extension:
:class:`~pyfe4ai.backend.python_impl.PythonBackend` implements every
operation in Python (the reference), and
:class:`~pyfe4ai.backend.native_impl.NativeBackend` subclasses it with the
extension's kernels, keeping the reference for every input they do not take.
``tests/backend/test_backend_interface.py`` checks both: that no module outside
:mod:`pyfe4ai.backend` reaches the extension, and that each operation gives
the same outputs (for the same random bytes) in both implementations.

.. automodule:: pyfe4ai.backend.interface
   :members:

Python implementation
---------------------

.. automodule:: pyfe4ai.backend.python_impl
   :members:

Native implementation
---------------------

.. automodule:: pyfe4ai.backend.native_impl
   :members:
