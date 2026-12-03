"""Keep a long test process under the kernel's memory-map limit.

XLA's CPU backend links each compiled kernel into its own small pages: a code
page, a read-only data page and a writable data page, each a separate entry in
``/proc/self/maps``. One distinct batch-reactor solve adds about 180 entries; a
plant solve adds thousands. JAX keeps every compiled program in its caches for
the life of the process, so the count only grows. Linux refuses ``mmap`` once a
process holds ``vm.max_map_count`` entries (65530 by default), and the next XLA
compile then fails with ``JaxRuntimeError: INTERNAL: Failed to materialize
symbols: { (<xla_jit_dylib_N>, ...) }``, or aborts the interpreter with
``LLVM ERROR: Unable to allocate section memory!``. A serial run of
``tests/integration`` holds about 50000 entries a sixth of the way in.

``jax.clear_caches()`` drops the compiled programs and their pages are unmapped.
It also discards every compiled program the rest of the session could have
reused, so the suite calls it only when a process has used half its map budget
(:func:`should_release`), at a module boundary. A CI worker, which runs about a
twelfth of the integration set, stays near or below that; a long local run pays
one round of recompiles each time it passes it.

Linux only in effect: elsewhere :func:`map_count` reads ``None`` and nothing is
released.
"""

#: The fraction of ``vm.max_map_count`` past which the compiled programs are
#: dropped. The largest single test module measured adds about 6000 entries,
#: so half the default limit leaves room for any module to finish.
RELEASE_FRACTION = 0.5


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


def map_limit():
    """The kernel's per-process mapping limit ``vm.max_map_count``, or ``None``.

    Returns
    -------
    int or None
        The value of ``/proc/sys/vm/max_map_count``; ``None`` where it cannot
        be read (not Linux).
    """
    try:
        with open("/proc/sys/vm/max_map_count") as fh:
            return int(fh.read())
    except OSError:
        return None


def should_release(count, limit, fraction=RELEASE_FRACTION):
    """Whether a process holding ``count`` of ``limit`` mappings should release.

    Parameters
    ----------
    count : int or None
        Mappings held (:func:`map_count`).
    limit : int or None
        The per-process limit (:func:`map_limit`).
    fraction : float
        The share of ``limit`` past which to release.

    Returns
    -------
    bool
        True when both readings exist and ``count`` exceeds
        ``fraction * limit``. A missing reading never releases.
    """
    return count is not None and limit is not None and count > fraction * limit


def release_if_near_limit():
    """Drop JAX's compiled programs when this process is past its map budget.

    Returns
    -------
    bool
        True when the caches were cleared.
    """
    if not should_release(map_count(), map_limit()):
        return False
    import jax

    jax.clear_caches()
    return True
