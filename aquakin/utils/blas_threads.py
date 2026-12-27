"""One linear-algebra thread for the implicit solves, set when aquakin is imported.

JAX's dense factorizations on a CPU call LAPACK through SciPy, whose OpenBLAS
starts one thread per core in every process. The matrices of an implicit step
are too small to gain from them, and when several processes solve at once the
threads compete for the same cores until the solves all but stop: two BSM2 runs
on four cores did not finish in ten minutes that take seconds each with one
thread.

``aquakin/__init__.py`` calls :func:`limit_scipy_openblas` once, beside its
other process-wide setting (JAX's 64-bit mode). The limit is set for the whole
process rather than around each solve because a solve inside a user's own
``jax.jit`` runs outside any Python wrapper, and because two overlapping solves
would undo each other's limits.
"""

import os
import re
from collections.abc import Mapping
from pathlib import Path

import scipy.linalg
import threadpoolctl

#: The variables OpenBLAS reads its thread count from. Setting any of them is a
#: choice of the user's.
THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_DEFAULT_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
)


def user_set_threads(environ: Mapping[str, str]) -> bool:
    """Whether the environment sets a thread count that OpenBLAS uses.

    OpenBLAS reads a variable's leading integer and ignores one that is not
    positive, so an empty value or ``0`` is no choice, and ``OMP_NUM_THREADS``
    may be a list (``"4,2"``).

    Parameters
    ----------
    environ : Mapping of str to str
        The environment variables.

    Returns
    -------
    bool
    """
    return any(re.match(r"\s*\+?0*[1-9]", environ.get(name, "")) for name in THREAD_VARIABLES)


def scipy_openblas_paths(libraries: list[tuple[str, str]], site: Path) -> list[str]:
    """The loaded OpenBLAS libraries SciPy's LAPACK runs on.

    A SciPy wheel carries its own copy, apart from NumPy's. Elsewhere (a conda
    environment, a Linux distribution) SciPy links a copy installed outside the
    Python packages, which NumPy usually shares. A copy inside another package
    is that package's own and is never returned.

    Parameters
    ----------
    libraries : list of (str, str)
        The ``(internal_api, filepath)`` of each loaded thread-pool library.
    site : Path
        The directory holding the ``scipy`` package.

    Returns
    -------
    list of str
        The file paths, empty when SciPy runs on another library (MKL,
        Accelerate).
    """
    openblas = [path for api, path in libraries if api == "openblas"]
    site = site.resolve()
    owner = {
        path: Path(path).resolve().relative_to(site).parts[0]
        for path in openblas
        if Path(path).resolve().is_relative_to(site)
    }
    own = [path for path in openblas if owner.get(path) in ("scipy", "scipy.libs")]
    return own or [path for path in openblas if path not in owner]


def limit_scipy_openblas() -> None:
    """Limit SciPy's OpenBLAS to one thread, unless the user set a thread count.

    Does nothing when one of :data:`THREAD_VARIABLES` holds a count, when SciPy
    does not run on OpenBLAS, or when the loaded libraries cannot be listed. The
    limit lasts for the process; a caller who wants more threads calls
    ``threadpoolctl.threadpool_limits`` after importing aquakin.
    """
    if user_set_threads(os.environ):
        return
    try:
        controller = threadpoolctl.ThreadpoolController()
    except OSError:  # the system would not list the loaded libraries: leave them as they are
        return
    libraries = [(lib.internal_api, lib.filepath) for lib in controller.lib_controllers]
    paths = scipy_openblas_paths(libraries, Path(scipy.linalg.__file__).parents[2])
    controller.select(filepath=paths).limit(limits=1)
