"""Release what JAX keeps of programs no plant uses any more.

JAX and Equinox cache what they trace. A trace of a plant's solve holds the
plant's right-hand side, and through it can keep itself alive, so an edited or
discarded plant's traces are never dropped: a loop that edits BSM1 and solves it
grows by some 43 MB a time, and one that builds a new plant for each value keeps
the compiled code too, until the process has no memory maps left and the next
compile fails with "Failed to materialize symbols" (after about 100 plants of
one tank).

:func:`program_added` is called for every program a plant compiles. Now and then
it clears the tracing caches. The compiled programs themselves stay: a plant (or
any jitted function) holds its own, so it does not compile again. What is
traced again is what the next compile shares with earlier ones, which costs that
one compile about as long again; :data:`PROGRAMS_BETWEEN` spreads that cost.

The tracing caches are cleared through a function private to JAX. The public
``jax.clear_caches()`` also drops every compiled program in the process, so it is
the last resort: called only when the maps still run low after a release, where
the next compile would otherwise fail. A gradient taken outside ``jax.jit``, which
compiles afresh on every call, comes to that.
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax

#: How many programs plants compile between two releases.
PROGRAMS_BETWEEN = 20

#: The share of the memory maps Linux allows a process at which the caches are
#: released early. A large plant's programs hold over a thousand maps each.
MAPS_SHARE = 0.5

_added = 0


def program_added() -> None:
    """Count one more program about to be compiled, and release what it is time to."""
    global _added
    _added += 1
    low = _maps_run_low()
    if low or _added >= PROGRAMS_BETWEEN:
        release_traces()
    if low:
        gc.collect()  # the released traces are cyclic, and hold compiled code
        if _maps_run_low():
            _cleared(jax.clear_caches)


def release_traces() -> None:
    """Drop the traces JAX and Equinox keep, but no compiled program in use."""
    global _added
    eqx.clear_caches()
    clear_traces = _jax_trace_clearer()
    if clear_traces is None or _cleared(clear_traces):
        _added = 0


def _cleared(clear: Callable[[], None]) -> bool:
    """Call ``clear``, and say whether it ran.

    JAX lists its caches before it clears any, and fails if another thread adds
    one meanwhile (the editor solves on threads). Nothing is cleared then, and
    the count stands, so the next program tries again.
    """
    try:
        clear()
    except RuntimeError as err:
        if "changed size during iteration" not in str(err):
            raise
        return False
    return True


def _jax_trace_clearer() -> Callable[[], None] | None:
    """JAX's function that clears its tracing caches alone, or ``None``.

    It is private, so a JAX release may move it. Solves then still work, and
    memory grows between the last resorts of :func:`program_added`; a test
    fails, so the new place is found.
    """
    try:
        from jax._src.util import clear_all_caches
    except ImportError:
        return None
    return clear_all_caches


def _maps_run_low() -> bool:
    """Whether the process holds over :data:`MAPS_SHARE` of the maps it may have."""
    maps = _held_maps()
    return maps is not None and maps[0] > MAPS_SHARE * maps[1]


def _held_maps() -> tuple[int, int] | None:
    """The memory maps this process holds and may hold, or ``None`` where there
    is no such limit to read (only Linux has one)."""
    if not sys.platform.startswith("linux"):
        return None
    limit = int(Path("/proc/sys/vm/max_map_count").read_text())
    with open("/proc/self/maps", "rb") as maps:
        return sum(1 for _ in maps), limit
