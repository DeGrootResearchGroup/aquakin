"""Unit tests for the CI memory watchdog (``tests/mem_watchdog.py`` + the
``pytest_runtest_teardown`` hook in ``tests/conftest.py``, which calls
``check_memory``).

The watchdog converts a silent OOM runner-reclaim into a named test failure
(issue #337). These pin the pure decision/measurement helpers and the hook's
fire / no-fire / fire-once behaviour, driving memory readings by monkeypatch so
the tests are deterministic and platform-independent (the real reading is
Linux-only, from ``/proc/meminfo`` and the cgroup files; the cgroup tests build
their own trees).
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest, mem_watchdog


class _FakeItem:
    """Minimal stand-in for a pytest item (only ``nodeid`` is read)."""

    def __init__(self, nodeid):
        self.nodeid = nodeid


@pytest.fixture(autouse=True)
def _reset_watchdog_state():
    """Each test starts with the once-per-worker fire latch cleared."""
    conftest._watchdog_fired = False
    yield
    conftest._watchdog_fired = False


# --- pure helpers -----------------------------------------------------------


def test_should_fire_below_floor():
    assert mem_watchdog.watchdog_should_fire(1000.0, 2048.0) is True


def test_should_not_fire_at_or_above_floor():
    assert mem_watchdog.watchdog_should_fire(2048.0, 2048.0) is False
    assert mem_watchdog.watchdog_should_fire(4096.0, 2048.0) is False


def test_should_not_fire_on_unavailable_reading():
    # None reading (non-Linux / unreadable) is inert, whatever the floor.
    assert mem_watchdog.watchdog_should_fire(None, 2048.0) is False


def test_mem_available_is_none_or_positive():
    # Linux: a positive MB reading; elsewhere: None. Never negative/zero-garbage.
    val = mem_watchdog.mem_available_mb()
    assert val is None or val > 0.0


# --- the cgroup headroom ----------------------------------------------------

MB = 1024 * 1024


def _group(folder, files):
    """Write a cgroup folder's files (``memory.stat`` lines as a dict)."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        if isinstance(value, dict):
            value = "".join(f"{k} {v}\n" for k, v in value.items())
        (folder / name).write_text(f"{value}\n" if not isinstance(value, str) else value)


def _membership(tmp_path, *lines):
    path = tmp_path / "cgroup"
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


def test_cgroup_v1_limit_on_the_processs_own_group(tmp_path):
    """The case that killed xdist workers unseen: a v1 limit on a nested group,
    unlimited above it. Headroom is the limit less usage, the inactive file
    cache (reclaimed before any kill) not counted as used."""
    root = tmp_path / "fs"
    _group(root / "memory", {"memory.limit_in_bytes": 9223372036854771712, "memory.usage_in_bytes": 900 * MB})
    _group(
        root / "memory/session/shell",
        {
            "memory.limit_in_bytes": 14000 * MB,
            "memory.usage_in_bytes": 12000 * MB,
            "memory.stat": {"cache": 3000 * MB, "total_inactive_file": 1000 * MB},
        },
    )
    proc = _membership(tmp_path, "8:pids:/session", "4:memory:/session/shell", "0::/")
    assert mem_watchdog.cgroup_headroom_mb(proc, root) == pytest.approx(3000.0)


def test_cgroup_v2_takes_the_tightest_ancestor(tmp_path):
    """A v2 limit on a parent binds a child with a looser one; ``max`` is no
    limit, and a hybrid system's v2 tree under ``unified`` is read too."""
    root = tmp_path / "fs"
    _group(root / "unified/a", {"memory.max": 6000 * MB, "memory.current": 5000 * MB})
    _group(
        root / "unified/a/b",
        {"memory.max": "max", "memory.current": 5000 * MB, "memory.stat": {"inactive_file": 0}},
    )
    proc = _membership(tmp_path, "0::/a/b")
    assert mem_watchdog.cgroup_headroom_mb(proc, root) == pytest.approx(1000.0)


def test_cgroup_without_a_limit_or_files_reads_none(tmp_path):
    root = tmp_path / "fs"
    _group(root / "memory/x", {"memory.limit_in_bytes": 9223372036854771712, "memory.usage_in_bytes": MB})
    assert mem_watchdog.cgroup_headroom_mb(_membership(tmp_path, "4:memory:/x"), root) is None
    assert mem_watchdog.cgroup_headroom_mb(_membership(tmp_path, "4:memory:/gone"), root) is None
    assert mem_watchdog.cgroup_headroom_mb(tmp_path / "no-such-file", root) is None


def test_mem_available_is_the_smaller_reading(monkeypatch):
    """The watchdog fires on the cgroup limit when it binds before the
    machine's memory does, and on ``MemAvailable`` otherwise."""
    monkeypatch.setattr(mem_watchdog, "meminfo_available_mb", lambda: 15000.0)
    monkeypatch.setattr(mem_watchdog, "cgroup_headroom_mb", lambda: 1500.0)
    assert mem_watchdog.mem_available_mb() == 1500.0
    monkeypatch.setattr(mem_watchdog, "cgroup_headroom_mb", lambda: None)
    assert mem_watchdog.mem_available_mb() == 15000.0
    monkeypatch.setattr(mem_watchdog, "meminfo_available_mb", lambda: None)
    assert mem_watchdog.mem_available_mb() is None


def test_peak_rss_is_positive_or_nan():
    rss = mem_watchdog.peak_rss_mb()
    assert math.isnan(rss) or rss > 0.0


def test_floor_default_and_override(monkeypatch):
    monkeypatch.delenv("AQUAKIN_TEST_MEM_FLOOR_MB", raising=False)
    assert mem_watchdog.mem_floor_mb() == 2048.0
    monkeypatch.setenv("AQUAKIN_TEST_MEM_FLOOR_MB", "512")
    assert mem_watchdog.mem_floor_mb() == 512.0
    # Garbage falls back to the default rather than raising.
    monkeypatch.setenv("AQUAKIN_TEST_MEM_FLOOR_MB", "not-a-number")
    assert mem_watchdog.mem_floor_mb() == 2048.0


def test_enabled_flag_parsing(monkeypatch):
    for truthy in ("1", "true", "YES", "on"):
        monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", truthy)
        assert mem_watchdog.watchdog_enabled() is True
    for falsy in ("0", "false", "", "no"):
        monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", falsy)
        assert mem_watchdog.watchdog_enabled() is False


def test_message_names_test_and_floor():
    msg = mem_watchdog.watchdog_message("tests/x.py::test_y", 900.0, 2048.0)
    assert "tests/x.py::test_y" in msg
    assert "900" in msg and "2048" in msg
    assert "memory watchdog" in msg


# --- the hook (fire / no-fire / fire-once) ----------------------------------


def test_hook_fires_when_low(monkeypatch):
    monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", "1")
    monkeypatch.setattr(mem_watchdog, "mem_available_mb", lambda: 100.0)
    with pytest.raises(pytest.fail.Exception, match="memory watchdog"):
        conftest.check_memory(_FakeItem("tests/x.py::test_low"))


def test_hook_noop_when_disabled(monkeypatch):
    monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", "0")
    monkeypatch.setattr(mem_watchdog, "mem_available_mb", lambda: 1.0)
    # Disabled: no raise even though memory is (fake-)critically low.
    conftest.check_memory(_FakeItem("tests/x.py::test_disabled"))


def test_hook_noop_when_memory_healthy(monkeypatch):
    monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", "1")
    monkeypatch.setattr(mem_watchdog, "mem_available_mb", lambda: 8192.0)
    conftest.check_memory(_FakeItem("tests/x.py::test_healthy"))


def test_hook_noop_when_reading_unavailable(monkeypatch):
    monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", "1")
    monkeypatch.setattr(mem_watchdog, "mem_available_mb", lambda: None)
    conftest.check_memory(_FakeItem("tests/x.py::test_no_reading"))


def test_hook_fires_only_once_per_worker(monkeypatch):
    monkeypatch.setenv("AQUAKIN_TEST_MEM_WATCHDOG", "1")
    monkeypatch.setattr(mem_watchdog, "mem_available_mb", lambda: 100.0)
    with pytest.raises(pytest.fail.Exception, match=r"\[memory watchdog\] available memory fell to"):
        conftest.check_memory(_FakeItem("tests/x.py::test_first"))
    # Latch set: a second low reading does not raise again (no per-test flood).
    conftest.check_memory(_FakeItem("tests/x.py::test_second"))



# Run pytest with the machine's memory reading faked to 100 MB, as ``/proc``
# would give it, and no cgroup limit; ``sys.argv[1:]`` are pytest's arguments.
_LOW_MEMORY_PYTEST = """
import sys

import pytest

from tests import mem_watchdog

mem_watchdog.meminfo_available_mb = lambda: 100.0
mem_watchdog.cgroup_headroom_mb = lambda: None
sys.exit(pytest.main(sys.argv[1:]))
"""


def test_a_watchdog_failure_blames_only_the_test_it_followed():
    """In a real run the watchdog's failure is one teardown error and the next
    test still passes. Failing before the item was torn down made pytest refuse
    the next test's setup too, blaming an innocent test for the same warning.
    The ``/proc`` reading is faked below the floor, so the watchdog fires on a
    platform without ``/proc`` too (macOS, #1288)."""
    root = Path(__file__).resolve().parents[2]
    spelling = "tests/unit/test_spelling.py::"
    run = subprocess.run(
        [
            sys.executable,
            "-c",
            _LOW_MEMORY_PYTEST,
            spelling + "test_stems_come_from_z_spellings_only",
            spelling + "test_prose_skips_code_and_keeps_lines",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "-q",
        ],
        cwd=root,
        # The faked 100 MB is below this floor, so the watchdog fires after the first test.
        env={**os.environ, "AQUAKIN_TEST_MEM_WATCHDOG": "1", "AQUAKIN_TEST_MEM_FLOOR_MB": "2048"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert "memory watchdog" in run.stdout, run.stdout[-2000:]
    assert "available memory fell to 100 MB" in run.stdout, run.stdout[-2000:]
    assert run.stdout.strip().splitlines()[-1].startswith("2 passed, 1 error"), run.stdout[-2000:]
