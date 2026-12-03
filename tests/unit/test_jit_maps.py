"""Unit tests for the memory-map guard (``tests/jit_maps.py`` and the
module-scoped fixture in ``tests/conftest.py`` that calls it).

A long test process that keeps every compiled XLA program reaches the kernel's
``vm.max_map_count`` and then fails every compile with "Failed to materialize
symbols". These pin the release decision, the readings it is made from, and
that releasing really unmaps the compiled code.
"""

import mmap
import sys

import jax
import jax.numpy as jnp
import pytest

import aquakin
from tests import jit_maps

linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="/proc/self/maps exists only on Linux"
)


def test_should_release_only_past_the_fraction_of_the_limit():
    assert jit_maps.should_release(501, 1000, fraction=0.5) is True
    assert jit_maps.should_release(500, 1000, fraction=0.5) is False
    assert jit_maps.should_release(10, 1000, fraction=0.5) is False


def test_should_release_never_without_a_reading():
    assert jit_maps.should_release(None, 1000) is False
    assert jit_maps.should_release(10**9, None) is False


@linux_only
def test_map_count_counts_a_new_mapping(tmp_path):
    """A file-backed mapping is its own entry (it cannot merge with an anonymous
    neighbour), so mapping one adds one and closing it removes it."""
    path = tmp_path / "page"
    path.write_bytes(b"\0" * mmap.PAGESIZE)
    before = jit_maps.map_count()
    with open(path, "r+b") as fh:
        mapped = mmap.mmap(fh.fileno(), mmap.PAGESIZE)
        assert jit_maps.map_count() == before + 1
        mapped.close()
    assert jit_maps.map_count() == before


@linux_only
def test_map_limit_reads_the_kernel_setting():
    with open("/proc/sys/vm/max_map_count") as fh:
        assert jit_maps.map_limit() == int(fh.read())


def test_release_if_near_limit_clears_the_compiled_programs_only_past_the_budget(
    monkeypatch,
):
    f = jax.jit(lambda x: x * 3.0)
    f(1.0)
    assert f._cache_size() == 1
    monkeypatch.setattr(jit_maps, "map_limit", lambda: 1000)

    monkeypatch.setattr(jit_maps, "map_count", lambda: 500)
    assert jit_maps.release_if_near_limit() is False
    assert f._cache_size() == 1

    monkeypatch.setattr(jit_maps, "map_count", lambda: 501)
    assert jit_maps.release_if_near_limit() is True
    assert f._cache_size() == 0


@linux_only
def test_clearing_the_caches_unmaps_a_solves_compiled_code(simple_model):
    """The guard relies on ``jax.clear_caches()`` returning the JIT's pages to
    the kernel. A solve compiles dozens of kernels, each with its own
    executable code mapping, and clearing unmaps every one of them, so
    compiling and clearing does not accumulate code.

    The JIT's code is counted on its own (:func:`jit_maps.jit_code_count`):
    the whole map also holds what the allocator and new threads keep, which a
    clear does not return and which made an exact comparison of
    :func:`jit_maps.map_count` fail by one entry at random."""
    reactor = aquakin.BatchReactor(simple_model, aquakin.SpatialConditions.uniform(1, T=293.15))
    C0 = jnp.asarray([1.0, 0.0])
    params = simple_model.default_parameters()

    def compile_and_solve():
        reactor.solve(C0, params=params, t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 3))

    compile_and_solve()
    jax.clear_caches()
    before = jit_maps.jit_code_count()
    compile_and_solve()
    # This solve compiles about 70 kernels, one code mapping each.
    assert jit_maps.jit_code_count() - before > 50
    total_with_code = jit_maps.map_count()
    jax.clear_caches()
    assert jit_maps.jit_code_count() == before
    # The guard reads the whole map, so the clear must lower that count too.
    assert jit_maps.map_count() < total_with_code - 50


@linux_only
def test_the_jit_code_count_ignores_other_mappings(tmp_path):
    """A writable anonymous mapping (an allocator arena, a thread stack) and a
    file-backed one change the whole map, not the JIT's code count."""
    path = tmp_path / "page"
    path.write_bytes(b"\0" * mmap.PAGESIZE)
    code, total = jit_maps.jit_code_count(), jit_maps.map_count()
    with open(path, "r+b") as fh:
        anonymous = mmap.mmap(-1, 4 * mmap.PAGESIZE)
        backed = mmap.mmap(fh.fileno(), mmap.PAGESIZE)
        assert jit_maps.map_count() >= total + 1
        assert jit_maps.jit_code_count() == code
        anonymous.close()
        backed.close()


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (b"7f00-7f01 r-xp 00000000 00:00 0", True),
        (b"7f00-7f01 r-xp 00000000 08:01 1234 /usr/lib/libc.so.6", False),
        (b"7f00-7f01 r-xp 00000000 00:00 0 [vdso]", False),
        (b"7f00-7f01 rw-p 00000000 00:00 0", False),
        (b"7f00-7f01 ---p 00000000 00:00 0", False),
    ],
)
def test_an_anonymous_executable_line_is_jit_code(line, expected):
    assert jit_maps._anonymous_executable(line.split()) is expected
