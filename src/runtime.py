"""Native-runtime guard that must run before PyTorch / XGBoost / scikit-learn import.

Why this exists
---------------
On macOS the PyTorch wheel ships its own copy of LLVM's OpenMP runtime
(``torch/lib/libomp.dylib``) and the scikit-learn wheel ships a second, unrelated
copy (``sklearn/.dylibs/libomp.dylib``). XGBoost links against ``@rpath/libomp.dylib``
and therefore brings up a second OpenMP runtime in the same process. Two OpenMP
runtimes that each build a multi-threaded team collide during libomp initialisation,
which kills the interpreter with ``OMP: Error #179`` or a bare ``Segmentation fault``.

Pinning OpenMP to one thread, before either library creates its thread pool, keeps
both copies harmless. The pin only applies on macOS; Linux and the Docker image keep
multi-threaded OpenMP.
"""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

_OPENMP_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _needs_single_threaded_openmp() -> bool:
    """Return True on macOS, where torch and sklearn each ship their own libomp."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64", "x86_64"}


def configure_native_runtime() -> dict[str, str]:
    """Set process-wide native runtime env vars before native extensions load.

    Called automatically when the ``src`` package is imported.
    """
    applied: dict[str, str] = {}

    # The default matplotlib config dir (~/.matplotlib) is often unwritable on
    # managed machines, which makes matplotlib warn and rebuild its font cache
    # on every run. Keep it inside the repo instead (data/ is gitignored).
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = ROOT_DIR / "data" / ".cache" / "matplotlib"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(cache_dir)
            applied["MPLCONFIGDIR"] = str(cache_dir)
        except OSError:
            pass

    if _needs_single_threaded_openmp():
        for var in _OPENMP_THREAD_VARS:
            os.environ.setdefault(var, "1")
            applied[var] = os.environ[var]
        # Intel's OpenMP runtime aborts on duplicate runtimes; make it warn instead.
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        applied["KMP_DUPLICATE_LIB_OK"] = os.environ["KMP_DUPLICATE_LIB_OK"]

    return applied


CONFIGURED_ENV = configure_native_runtime()
