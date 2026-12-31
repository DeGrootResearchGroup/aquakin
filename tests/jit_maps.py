"""Release the compiled programs a test module leaves behind.

JAX keeps every compiled program until the process exits, with its buffers
and, on XLA's CPU backend, its pages: each compiled kernel is linked into its
own code, read-only data and writable data pages, each a separate entry in
``/proc/self/maps``. One distinct batch-reactor solve adds about 180 entries; a
plant solve adds thousands. So a test process only grows, in memory and in
mappings, until it reaches the runner's memory or the kernel's
``vm.max_map_count`` (65530 by default; past it the next compile fails with
``JaxRuntimeError: INTERNAL: Failed to materialize symbols``).

The suite therefore calls :func:`release_compiled_programs` after every test
module (the module-scoped autouse fixture in ``tests/conftest.py``), which
bounds a worker by its largest module rather than by everything it has run.
On a fast-tier integration shard this halves a worker's peak memory for
about 45 % more compiles and no measurable change in wall time
(``.claude/notes/test-memory-log.md``). Tests within one module still share
their compiled solves.

Dropping the programs frees their memory to the C allocator, which on glibc
keeps freed heap for reuse rather than returning it: without more, a worker's
resident memory still only grows, to 3.0-3.5 GB over the whole fast tier, and
four of them tripped the memory watchdog on a 16 GB machine. So the release
then asks glibc to return its free pages (``malloc_trim``), which keeps a
worker near its largest module and costs no measurable time
(``.claude/notes/test-memory-log.md``, 2026-12-25).

The mapping counts below are Linux only; elsewhere they read ``None``.
"""

import ctypes
import sys


def map_count():
    """The number of memory mappings this process holds, or ``None``.

    Returns
    -------
    int or None
        The line count of ``/proc/self/maps``; ``None`` where it cannot be
        read (not Linux).
    """
    try:
        with open("/proc/self/maps", "rb") as fh:
            return sum(1 for _ in fh)
    except OSError:
        return None


#: The share of the kernel's per-process mapping limit (``vm.max_map_count``)
#: a test module may hold at its end; past it the module fails (#1867), long
#: before a later compile aborts the whole process at the limit itself.
MODULE_MAP_SHARE = 0.75


def map_limit():
    """The kernel's per-process mapping limit, or ``None``.

    Returns
    -------
    int or None
        ``/proc/sys/vm/max_map_count`` (65530 by default); ``None`` where it
        cannot be read (not Linux).
    """
    try:
        with open("/proc/sys/vm/max_map_count") as fh:
            return int(fh.read())
    except (OSError, ValueError):
        return None


def module_mapping_problem(module, count=None, limit=None):
    """What is wrong when a test module ends holding too many mappings.

    Parameters
    ----------
    module : str
        The module, as its message names it.
    count, limit : int or None, optional
        The mappings held and the kernel's limit; read from this process
        (:func:`map_count`, :func:`map_limit`) when not given.

    Returns
    -------
    str or None
        The failure message when ``count`` exceeds :data:`MODULE_MAP_SHARE`
        of ``limit``; ``None`` within it, or where either cannot be read.
    """
    count = map_count() if count is None else count
    limit = map_limit() if limit is None else limit
    if count is None or limit is None or count <= MODULE_MAP_SHARE * limit:
        return None
    return (
        f"{module} ended holding {count} memory mappings, over "
        f"{MODULE_MAP_SHARE:.0%} of this machine's limit of {limit} (vm.max_map_count); "
        "a process past the limit aborts at its next compile. A module that compiles "
        "many distinct programs releases them within itself: a function fixture calling "
        "tests.jit_maps.release_compiled_programs() after each test that compiles its own "
        "(as _released_after in tests/integration/test_species_renaming_invariance.py)."
    )


def jit_code_count():
    """The number of anonymous executable mappings, or ``None``.

    Each kernel XLA's CPU backend compiles gets one anonymous executable
    mapping for its code (beside its data pages), and ``jax.clear_caches()``
    unmaps it. Nothing else in the process maps anonymous executable memory, so
    this counts the JIT's code alone, while :func:`map_count` also counts what
    the C allocator and new threads map and keep (an arena, a stack and its
    guard page), which no clear returns.

    Returns
    -------
    int or None
        The lines of ``/proc/self/maps`` with ``x`` permission and no backing
        path; ``None`` where it cannot be read (not Linux).
    """
    try:
        with open("/proc/self/maps", "rb") as fh:
            return sum(1 for line in fh if _anonymous_executable(line.split()))
    except OSError:
        return None


def _anonymous_executable(fields):
    """Whether a split ``/proc/self/maps`` line is executable with no path:
    the permissions are the second field, the path the optional sixth."""
    return len(fields) == 5 and fields[1][2:3] == b"x"


def release_compiled_programs():
    """Drop every compiled program JAX holds, returning their memory and pages.

    Called between test modules. A module's later tests recompile what they
    need, so a test that asserts nothing recompiles warms its solve up itself.
    """
    import jax

    from aquakin.integrate._cache import _SOLVER_CACHE

    _SOLVER_CACHE.clear()  # it holds its programs whatever JAX lets go
    jax.clear_caches()
    return_freed_heap()


def _malloc_trim():
    """glibc's ``malloc_trim``, or ``None`` where the C library has none (macOS,
    Windows, musl)."""
    if not sys.platform.startswith("linux"):
        return None
    return getattr(ctypes.CDLL(None), "malloc_trim", None)


_MALLOC_TRIM = _malloc_trim()


def return_freed_heap():
    """Return the C allocator's free heap pages to the operating system.

    Calls glibc's ``malloc_trim(0)``, which releases every whole free page of
    every arena, not only the top of the heap. A no-op where the C library has
    no such call.

    Returns
    -------
    bool
        Whether the call was made.
    """
    if _MALLOC_TRIM is None:
        return False
    _MALLOC_TRIM(0)
    return True
