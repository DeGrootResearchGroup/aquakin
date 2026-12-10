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

The mapping counts below are Linux only; elsewhere they read ``None``.
"""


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

    jax.clear_caches()
