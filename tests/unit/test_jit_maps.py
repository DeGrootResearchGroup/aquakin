"""Unit tests for the release of compiled programs between test modules
(``tests/jit_maps.py`` and the module-scoped fixture in ``tests/conftest.py``
that calls it).

A test process that keeps every compiled XLA program grows in memory and in
memory mappings until it outgrows its runner or the kernel's
``vm.max_map_count``. These pin that a release drops the programs and really
unmaps their code, and the mapping counts that show it.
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


def _resident_mb():
    """This process's resident memory, MB (the second field of statm, pages)."""
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * mmap.PAGESIZE / 2**20


glibc_only = pytest.mark.skipif(
    jit_maps._MALLOC_TRIM is None, reason="malloc_trim is glibc's; this C library has none"
)


@glibc_only
def test_the_release_returns_freed_heap_to_the_system():
    """Freed heap stays resident under glibc until it is trimmed: 200 MB of
    2 kB blocks (above Python's small-object allocator, so from ``malloc``),
    freed below a block still in use, keep the process's resident memory up;
    the release (through ``return_freed_heap``) gives it back.

    The heap is trimmed before ``base`` is read: freed heap left by earlier
    tests would otherwise take the blocks, and the memory would grow by less
    than their size."""
    jit_maps.return_freed_heap()
    base = _resident_mb()
    blocks = [bytes(2048) + bytes([i % 256]) for i in range(100_000)]
    pinned = bytes(2048) + b"top"  # still in use, above the freed blocks
    grown = _resident_mb()
    assert grown - base > 150
    del blocks
    freed = _resident_mb()
    assert freed - base > 150
    jit_maps.release_compiled_programs()
    assert freed - _resident_mb() > 150
    assert pinned.endswith(b"top")


def test_release_compiled_programs_drops_a_jitted_functions_program():
    f = jax.jit(lambda x: x * 3.0)
    f(1.0)
    assert f._cache_size() == 1
    jit_maps.release_compiled_programs()
    assert f._cache_size() == 0
    assert float(f(2.0)) == 6.0


@linux_only
def test_clearing_the_caches_unmaps_a_solves_compiled_code(simple_model):
    """The release relies on ``jax.clear_caches()`` returning the JIT's pages
    to the kernel. A solve compiles dozens of kernels, each with its own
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
    jit_maps.release_compiled_programs()
    before = jit_maps.jit_code_count()
    compile_and_solve()
    # This solve compiles about 70 kernels, one code mapping each.
    assert jit_maps.jit_code_count() - before > 50
    total_with_code = jit_maps.map_count()
    jit_maps.release_compiled_programs()
    assert jit_maps.jit_code_count() == before
    # The whole map must drop too, not only the JIT's code count.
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


def test_a_module_within_three_quarters_of_the_mapping_limit_passes():
    """At exactly three quarters of the limit, and below, nothing is wrong."""
    assert jit_maps.module_mapping_problem("tests/x.py", count=49_147, limit=65_530) is None
    assert jit_maps.module_mapping_problem("tests/x.py", count=1_000, limit=65_530) is None
    assert jit_maps.module_mapping_problem("tests/x.py", count=750, limit=1_000) is None


def test_a_module_past_three_quarters_of_the_mapping_limit_is_named_with_the_remedy():
    """One mapping past three quarters of the limit fails the module, which the
    message names with its count, the limit, and the fixture that fixes it."""
    message = jit_maps.module_mapping_problem("tests/x.py", count=49_148, limit=65_530)
    assert message.startswith("tests/x.py ended holding 49148 memory mappings, over 75% of")
    assert "limit of 65530 (vm.max_map_count)" in message
    assert "release_compiled_programs()" in message
    assert "_released_after in tests/integration/test_species_renaming_invariance.py" in message
    assert jit_maps.module_mapping_problem("tests/x.py", count=751, limit=1_000) is not None


def test_where_the_counts_cannot_be_read_nothing_is_checked(monkeypatch):
    """Off Linux neither the count nor the limit exists: the check passes
    rather than guess."""
    monkeypatch.setattr(jit_maps, "map_limit", lambda: None)
    assert jit_maps.module_mapping_problem("tests/x.py", count=10**6) is None
    monkeypatch.setattr(jit_maps, "map_count", lambda: None)
    assert jit_maps.module_mapping_problem("tests/x.py", limit=1_000) is None


@linux_only
def test_the_mapping_limit_is_the_kernels():
    with open("/proc/sys/vm/max_map_count") as fh:
        assert jit_maps.map_limit() == int(fh.read()) > 0


@linux_only
def test_this_process_is_checked_against_its_own_counts():
    """Read from the process, a test process holds far fewer mappings than
    three quarters of the limit; a limit just below its count fails it."""
    assert jit_maps.module_mapping_problem("tests/x.py") is None
    held = jit_maps.map_count()
    assert jit_maps.module_mapping_problem("tests/x.py", limit=held) is not None
