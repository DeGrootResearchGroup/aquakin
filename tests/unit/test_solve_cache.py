"""Unit tests for the SolveCache collaborator (issue #507)."""

from aquakin.plant.solve_cache import SolveCache


def test_solve_cache_starts_empty():
    sc = SolveCache()
    assert sc.jit == {}
    assert sc.steady_jit == {}
    assert sc.continuation_kernels == {}
    assert sc.arclength_kernels == {}


def test_invalidate_clears_every_cache():
    """One invalidate() drops every compiled artefact -- the single point that
    stops a mutator from clearing one cache and forgetting another."""
    sc = SolveCache()
    for cache in (sc.jit, sc.steady_jit, sc.continuation_kernels, sc.arclength_kernels):
        cache["k"] = object()

    sc.invalidate()

    assert sc.jit == {}
    assert sc.steady_jit == {}
    assert sc.continuation_kernels == {}
    assert sc.arclength_kernels == {}


def test_invalidate_keeps_the_same_dict_objects():
    """invalidate() clears in place, so a holder of a reference (a live solve
    reading the dict) sees the cleared cache rather than a detached stale one."""
    sc = SolveCache()
    jit = sc.jit
    jit["k"] = object()
    sc.invalidate()
    assert sc.jit is jit  # same object, now empty
    assert jit == {}


def test_each_store_keeps_its_most_recently_used_programs():
    """Past PLANT_LIMIT entries the least recently used program goes first; the
    newest are kept in the order they were put."""
    from aquakin.plant.solve_cache import PLANT_LIMIT

    sc = SolveCache()
    for i in range(PLANT_LIMIT + 3):
        sc.put("jit", ("solve", i), f"program {i}")
    assert list(sc.jit) == [("solve", i) for i in range(3, PLANT_LIMIT + 3)]
    assert sc.get("jit", ("solve", 0)) is None
    assert sc.get("jit", ("solve", PLANT_LIMIT + 2)) == f"program {PLANT_LIMIT + 2}"


def test_a_program_read_again_is_kept_over_newer_unused_ones():
    """A hit makes the entry the most recently used, so a program a loop keeps
    reusing survives while one-off programs come and go."""
    from aquakin.plant.solve_cache import PLANT_LIMIT

    sc = SolveCache()
    sc.put("jit", "reused", "program r")
    for i in range(PLANT_LIMIT * 2):
        sc.put("jit", ("once", i), i)
        assert sc.get("jit", "reused") == "program r"
    assert len(sc.jit) == PLANT_LIMIT
    assert next(reversed(sc.jit)) == "reused"


def test_the_two_stores_are_bounded_apart():
    """Filling the dynamic-solve store drops nothing from the steady-state one."""
    from aquakin.plant.solve_cache import PLANT_LIMIT

    sc = SolveCache()
    sc.put("steady_jit", "steady", "program s")
    for i in range(PLANT_LIMIT * 2):
        sc.put("jit", i, i)
    assert sc.get("steady_jit", "steady") == "program s"
    assert len(sc.jit) == PLANT_LIMIT
