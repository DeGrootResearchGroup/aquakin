"""One JAX persistent compilation cache directory per pytest-xdist worker.

With no size bound (CI's setting), JAX's file cache writes an entry in place,
without a lock, and reads one without a lock, so a worker can read an entry
another worker is still writing: the truncated entry fails to decompress, JAX
warns, and the test settings turn the warning into an error. A size bound
would make JAX lock every read and write, but it then rescans the whole
directory on every write.

So each worker uses a directory of its own, ``<cache>-<worker>``, seeded with
hard links to the entries of the shared directory ``<cache>`` (what CI
restores), and at the end of its session links the entries it wrote back into
the shared directory (what CI saves). A hard link is safe to share because an
unbounded JAX cache never rewrites an entry: ``put`` returns when the key
exists, and a new entry is a new file. Linking a finished file into place is
atomic, so the shared directory never holds a partial entry either.
"""

import os
import shutil
from pathlib import Path

CACHE_DIR_VARIABLE = "JAX_COMPILATION_CACHE_DIR"
SWITCHED_VARIABLE = "AQUAKIN_TEST_WORKER_JAX_CACHE"


def use_worker_cache(environ=os.environ):
    """Point this xdist worker's JAX cache at a directory of its own.

    Must run before JAX is imported, since JAX reads the variable then (the
    root ``conftest.py`` calls it at import, which precedes the first
    ``import jax`` in a worker).

    Parameters
    ----------
    environ : MutableMapping[str, str]
        The environment to read and update (``os.environ`` in use).

    Returns
    -------
    tuple[Path, Path] or None
        The shared directory and this worker's directory, or ``None`` when no
        cache is configured, the process is not an xdist worker, or it inherited
        an environment already switched (a subprocess of a worker), in which
        case nothing is changed.
    """
    shared = environ.get(CACHE_DIR_VARIABLE)
    worker = environ.get("PYTEST_XDIST_WORKER")
    if not shared or not worker or SWITCHED_VARIABLE in environ:
        return None
    shared_dir = Path(shared)
    worker_dir = shared_dir.with_name(f"{shared_dir.name}-{worker}")
    shared_dir.mkdir(parents=True, exist_ok=True)
    # A directory left by an earlier run that stopped before merging: its
    # entries are complete files, but starting afresh from the shared directory
    # keeps the seeding a plain copy of it.
    shutil.rmtree(worker_dir, ignore_errors=True)
    worker_dir.mkdir()
    _link_new_entries(shared_dir, worker_dir)
    environ[CACHE_DIR_VARIABLE] = str(worker_dir)
    # A pytest a test starts in a subprocess inherits both variables; it keeps
    # its parent worker's directory rather than nesting one of its own.
    environ[SWITCHED_VARIABLE] = "1"
    return shared_dir, worker_dir


def merge_worker_cache(shared_dir, worker_dir):
    """Link the entries a worker wrote into the shared directory, then remove its own.

    Parameters
    ----------
    shared_dir : Path
        The directory every worker was seeded from.
    worker_dir : Path
        The worker's directory, as :func:`use_worker_cache` returned it.
    """
    _link_new_entries(worker_dir, shared_dir)
    shutil.rmtree(worker_dir)


def _link_new_entries(source, target):
    """Hard-link each file of ``source`` that ``target`` lacks into ``target``."""
    for entry in source.iterdir():
        if not entry.is_file():
            continue
        try:
            os.link(entry, target / entry.name)
        except FileExistsError:
            # Another worker linked the same program first; the entries are
            # the same compiled program, so keeping either is right.
            continue
