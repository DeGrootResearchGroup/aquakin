"""The per-xdist-worker JAX compilation cache (tests/jax_cache.py)."""

import os
import subprocess
import sys
from pathlib import Path

from jax._src.lru_cache import LRUCache

from tests.jax_cache import (
    CACHE_DIR_VARIABLE,
    SWITCHED_VARIABLE,
    merge_worker_cache,
    use_worker_cache,
)

REPO = Path(__file__).resolve().parents[2]


def test_nothing_changes_outside_a_worker_or_without_a_cache(tmp_path):
    no_worker = {CACHE_DIR_VARIABLE: str(tmp_path / "cache")}
    no_cache = {"PYTEST_XDIST_WORKER": "gw0"}
    assert use_worker_cache(no_worker) is None
    assert use_worker_cache(no_cache) is None
    assert no_worker == {CACHE_DIR_VARIABLE: str(tmp_path / "cache")}
    assert no_cache == {"PYTEST_XDIST_WORKER": "gw0"}
    assert list(tmp_path.iterdir()) == []


def test_a_worker_is_seeded_with_links_to_the_shared_entries(tmp_path):
    shared = tmp_path / "cache"
    shared.mkdir()
    (shared / "a-cache").write_bytes(b"program a")
    stale = tmp_path / "cache-gw1"
    stale.mkdir()
    (stale / "left-over-cache").write_bytes(b"from a run that stopped early")
    environ = {CACHE_DIR_VARIABLE: str(shared), "PYTEST_XDIST_WORKER": "gw1"}

    assert use_worker_cache(environ) == (shared, stale)

    assert environ[CACHE_DIR_VARIABLE] == str(stale)
    assert environ[SWITCHED_VARIABLE] == "1"
    assert sorted(p.name for p in stale.iterdir()) == ["a-cache"]
    assert os.path.samefile(stale / "a-cache", shared / "a-cache")


def test_a_subprocess_of_a_worker_keeps_the_worker_directory(tmp_path):
    """A pytest started by a test inherits the switched environment and must not nest ``<dir>-gw0-gw0``."""
    environ = {CACHE_DIR_VARIABLE: str(tmp_path / "cache"), "PYTEST_XDIST_WORKER": "gw0"}
    use_worker_cache(environ)
    child = dict(environ)

    assert use_worker_cache(child) is None
    assert child == environ
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache", "cache-gw0"]


def test_a_reader_cannot_see_an_entry_another_worker_is_writing(tmp_path):
    """The race closed: JAX's unbounded cache in one worker's directory does not see the other's files."""
    shared = tmp_path / "cache"
    dirs = [
        use_worker_cache({CACHE_DIR_VARIABLE: str(shared), "PYTEST_XDIST_WORKER": w})[1]
        for w in ("gw0", "gw1")
    ]
    writer, reader = (LRUCache(str(d), max_size=-1) for d in dirs)
    # A half-written entry, as JAX's in-place write leaves it mid-way.
    (dirs[0] / "k-cache").write_bytes(b"trunc")

    assert reader.get("k") is None
    writer.put("other", b"x")
    assert reader.get("other") is None


def test_merging_links_each_worker_entry_into_the_shared_directory(tmp_path):
    shared = tmp_path / "cache"
    shared.mkdir()
    (shared / "old-cache").write_bytes(b"restored")
    workers = [
        use_worker_cache({CACHE_DIR_VARIABLE: str(shared), "PYTEST_XDIST_WORKER": w})[1]
        for w in ("gw0", "gw1")
    ]
    (workers[0] / "a-cache").write_bytes(b"compiled by gw0")
    (workers[1] / "b-cache").write_bytes(b"compiled by gw1")
    # Both workers compiled the same program: the first to merge keeps its file.
    (workers[0] / "both-cache").write_bytes(b"gw0")
    (workers[1] / "both-cache").write_bytes(b"gw1")

    for worker in workers:
        merge_worker_cache(shared, worker)

    contents = {p.name: p.read_bytes() for p in shared.iterdir()}
    assert contents == {
        "old-cache": b"restored",
        "a-cache": b"compiled by gw0",
        "b-cache": b"compiled by gw1",
        "both-cache": b"gw0",
    }
    assert not any(w.exists() for w in workers)


def test_jax_imported_after_the_switch_writes_to_the_worker_directory(tmp_path):
    """The root conftest's call precedes ``import jax``; JAX then caches in the worker's directory."""
    shared = tmp_path / "cache"
    program = (
        "from tests.jax_cache import use_worker_cache\n"
        "use_worker_cache()\n"
        "import jax, jax.numpy as jnp\n"
        "jax.jit(lambda x: x * 3.0 + 1.0)(jnp.ones(3)).block_until_ready()\n"
    )
    # Without the switched marker, which this test's own worker may have set.
    inherited = {k: v for k, v in os.environ.items() if k != SWITCHED_VARIABLE}
    env = {
        **inherited,
        CACHE_DIR_VARIABLE: str(shared),
        "PYTEST_XDIST_WORKER": "gw5",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
    }
    subprocess.run([sys.executable, "-c", program], cwd=REPO, env=env, check=True)

    written = [p.name for p in (tmp_path / "cache-gw5").iterdir()]
    assert any(name.startswith("jit__lambda") and name.endswith("-cache") for name in written), (
        written
    )
    assert list(shared.iterdir()) == []
