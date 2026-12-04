"""Memory watchdog: turn a silent OOM runner-reclaim into a named test failure.

Every sharded CI job (the fast gate's ``-n auto`` workers, and the ``-n 1``
slow / validation / heavy / xheavy / smoke / refresh shards) accumulates XLA
compilation cache + live JAX buffers as it runs. When a shard's footprint grows
past the hosted runner's RAM -- which happens *silently* as new heavy tests are
added and a shard tips over -- the runner is OOM-reclaimed mid-suite: no test
fails, the job surfaces only as a generic ``"the runner has received a shutdown
signal" / "the operation was canceled"`` cancellation with nothing to point at.
Sharding bounds each process to ~1/N but does not *prevent* this -- more shards
only relocate an overweight one (see ``docs/ci.md``).

This watchdog samples the **system-wide available memory** after every test and,
the moment it falls to a floor, fails the currently-finishing test *loudly* --
naming the test, the worker, and the process peak RSS -- before the OS reclaim.
It is a symptom guard (it does not care *which* solve is heavy), so it never
misfires on the ~80 legitimately-large-but-cheap plant solves the fast gate
already runs (state sizes up to BSM1-scale); it fires only when a shard is
genuinely about to exhaust the runner. That converts the confusing silent
cancellation into an actionable failure: mark the heaviest whole-plant / adjoint
solve in the shard ``@pytest.mark.slow`` (or ``heavy``), or raise the shard
count.

Shared available memory (not per-process RSS) is the signal because the OOM
condition is aggregate: under ``-n auto`` one worker can balloon while its
siblings stay small, and it is the *sum* that reclaims the runner. Reading the
shared figure catches that regardless of which worker grew, with no
per-job / per-worker-count cap tuning.

That figure is the smaller of the system's ``MemAvailable`` and the headroom
under any memory limit on this process's cgroup or its ancestors. A container
(a Claude Code cloud session among them) can be held to a cgroup limit well
below the machine's memory: there ``MemAvailable`` stays high while the kernel
kills an xdist worker, and xdist reports whichever test that worker was running
as an unexplained failure. The headroom counts the cgroup's usage less its
inactive file cache, which the kernel reclaims before it kills anything.

Enabled by ``AQUAKIN_TEST_MEM_WATCHDOG=1`` (set at the workflow level in
``.github/workflows/ci.yml`` so every test job inherits it); off by default so a
local run is never surprised (``scripts/session_start.py`` sets it in a cloud
session). Linux-only in effect -- ``/proc/meminfo`` and the cgroup files are the
sources, so on macOS / Windows the watchdog reads ``None`` and no-ops. Tunable:
``AQUAKIN_TEST_MEM_FLOOR_MB`` (default 2048) is the available-memory floor.
"""

import os
import sys
from pathlib import Path

# --- configuration (read once at import) ------------------------------------

_TRUE = {"1", "true", "yes", "on"}


def watchdog_enabled() -> bool:
    """True when ``AQUAKIN_TEST_MEM_WATCHDOG`` is set to a truthy value."""
    return os.environ.get("AQUAKIN_TEST_MEM_WATCHDOG", "").strip().lower() in _TRUE


def mem_floor_mb() -> float:
    """Available-memory floor in MB (``AQUAKIN_TEST_MEM_FLOOR_MB``, default 2048).

    When available memory (:func:`mem_available_mb`) drops below this, the
    watchdog fires. The default leaves ~2 GB of headroom on the 16 GB hosted
    runner -- enough to fail cleanly in a test's teardown before the *next*
    (multi-GB) solve tips the runner into an OS reclaim.
    """
    raw = os.environ.get("AQUAKIN_TEST_MEM_FLOOR_MB", "").strip()
    if not raw:
        return 2048.0
    try:
        return float(raw)
    except ValueError:
        return 2048.0


# --- measurement (pure, testable) -------------------------------------------


def meminfo_available_mb():
    """System available memory in MB from ``/proc/meminfo``, or ``None``.

    Returns ``None`` when ``/proc/meminfo`` is absent or has no
    ``MemAvailable`` line (non-Linux, where the watchdog then no-ops).
    """
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    # "MemAvailable:   12345678 kB" -> MB
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


#: A cgroup v1 limit at or above this is the kernel's "no limit" value.
_UNLIMITED_BYTES = 1 << 60

#: Per hierarchy: the limit file, the usage file, and the ``memory.stat`` key of
#: the inactive file cache.
_V1_FILES = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
_V2_FILES = ("memory.max", "memory.current", "inactive_file")


def _read_bytes(path: Path):
    """An integer cgroup file's value, or ``None`` when absent, ``max`` or unreadable."""
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def _stat_value(folder: Path, key: str) -> int:
    """``key``'s value in ``folder/memory.stat``, or 0 when it cannot be read."""
    try:
        for line in (folder / "memory.stat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name == key and value.strip().isdigit():
                return int(value)
    except OSError:
        return 0
    return 0


def _headroom_bytes(folder: Path, files) -> int | None:
    """Bytes left under ``folder``'s memory limit, or ``None`` when it has none.

    Usage counts the cgroup's page cache, but the kernel reclaims the inactive
    part of it before it kills a process, so that part is left out.
    """
    limit_name, usage_name, inactive_key = files
    limit = _read_bytes(folder / limit_name)
    usage = _read_bytes(folder / usage_name)
    if limit is None or limit >= _UNLIMITED_BYTES or usage is None:
        return None
    working = max(usage - _stat_value(folder, inactive_key), 0)
    return limit - working


def cgroup_headroom_mb(proc_cgroup="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """The smallest headroom under a memory limit on this process's cgroups, in MB.

    Reads ``proc_cgroup`` for the process's cgroup paths and checks each one and
    its ancestors, in the v1 ``memory`` hierarchy (``<root>/memory``) and in v2
    (``<root>``, or ``<root>/unified`` on a hybrid system).

    Parameters
    ----------
    proc_cgroup : str or Path
        The process's cgroup membership file.
    root : str or Path
        Where the cgroup filesystems are mounted.

    Returns
    -------
    float or None
        The headroom in MB, or ``None`` when no cgroup on the path sets a limit
        or ``proc_cgroup`` cannot be read (non-Linux).
    """
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
    except OSError:
        return None
    root = Path(root)
    found = []
    for line in lines:
        hierarchy, controllers, path = line.split(":", 2)
        if hierarchy == "0" and not controllers:
            places = [(root, _V2_FILES), (root / "unified", _V2_FILES)]
        elif "memory" in controllers.split(","):
            places = [(root / "memory", _V1_FILES)]
        else:
            continue
        parts = [p for p in path.split("/") if p]
        for base, files in places:
            for depth in range(len(parts), -1, -1):
                headroom = _headroom_bytes(base.joinpath(*parts[:depth]), files)
                if headroom is not None:
                    found.append(headroom)
    return min(found) / (1024.0 * 1024.0) if found else None


def mem_available_mb():
    """The memory this process's tests can still use, in MB, or ``None``.

    The smaller of :func:`meminfo_available_mb` and :func:`cgroup_headroom_mb`,
    whichever can be read; ``None`` when neither can (non-Linux).
    """
    readings = [r for r in (meminfo_available_mb(), cgroup_headroom_mb()) if r is not None]
    return min(readings) if readings else None


def peak_rss_mb() -> float:
    """This process's peak resident set size in MB (``getrusage``).

    ``ru_maxrss`` is bytes on macOS/BSD and kilobytes on Linux; normalize both.
    Returns ``nan`` if :mod:`resource` is unavailable (e.g. Windows).
    """
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # resource missing / unusable (e.g. Windows)
        return float("nan")
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


def watchdog_should_fire(available_mb, floor_mb) -> bool:
    """Fire iff a reading was obtained and it is below the floor.

    A ``None`` reading (non-Linux, or nothing readable) never
    fires, so the watchdog is inert off-CI.
    """
    return available_mb is not None and available_mb < floor_mb


def watchdog_message(nodeid: str, available_mb: float, floor_mb: float) -> str:
    """The failure message: what tripped, on which test/worker, and the fix."""
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    rss = peak_rss_mb()
    rss_note = "" if rss != rss else f" (this process peak RSS {rss:.0f} MB)"  # nan check
    return (
        f"[memory watchdog] available memory fell to {available_mb:.0f} MB "
        f"(floor {floor_mb:.0f} MB) after {nodeid} on worker {worker}{rss_note}. "
        f"This shard is accumulating memory (XLA compile cache + live JAX buffers) "
        f"toward the runner's OOM limit; the reclaim that would follow is silent -- "
        f"a generic runner cancellation with no failing test. Mark the heaviest "
        f"whole-plant / adjoint solve in this shard @pytest.mark.slow (or heavy), "
        f"or raise the shard count. See docs/ci.md and issue #337."
    )
