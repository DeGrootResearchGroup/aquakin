"""When the traces of dropped programs are released, and what a release keeps."""

import jax
import jax._src.util
import jax.numpy as jnp
import pytest

from aquakin.integrate import trace_release
from aquakin.integrate.steady import solve_steady_state


@pytest.fixture
def releases(monkeypatch):
    """Counts the releases instead of making them, from a count of zero programs."""
    made = []

    def record():
        made.append(trace_release._added)
        trace_release._added = 0

    monkeypatch.setattr(trace_release, "_added", 0)
    monkeypatch.setattr(trace_release, "release_traces", record)
    monkeypatch.setattr(jax, "clear_caches", lambda: made.append("everything"))
    return made


def test_the_traces_are_released_after_every_so_many_programs(releases, monkeypatch):
    monkeypatch.setattr(trace_release, "PROGRAMS_BETWEEN", 3)
    monkeypatch.setattr(trace_release, "_maps_run_low", lambda: False)

    for _ in range(7):
        trace_release.program_added()

    assert releases == [3, 3]


@pytest.mark.parametrize(("still_low", "made"), [(False, [1]), (True, [1, "everything"])])
def test_low_maps_release_early_and_clear_everything_only_if_that_is_not_enough(
    releases, monkeypatch, still_low, made
):
    answers = iter([True, still_low])
    monkeypatch.setattr(trace_release, "_maps_run_low", lambda: next(answers))

    trace_release.program_added()

    assert releases == made


@pytest.mark.skipif(trace_release._held_maps() is None, reason="only Linux limits the maps")
def test_the_maps_run_low_past_the_share_of_the_limit(monkeypatch):
    held, limit = trace_release._held_maps()
    assert 0 < held < limit

    monkeypatch.setattr(trace_release, "MAPS_SHARE", 0.5 * held / limit)
    assert trace_release._maps_run_low()
    monkeypatch.setattr(trace_release, "MAPS_SHARE", 2.0 * held / limit)
    assert not trace_release._maps_run_low()


def test_a_system_that_gives_no_limit_never_runs_low(monkeypatch):
    monkeypatch.setattr(trace_release.sys, "platform", "darwin")
    assert trace_release._held_maps() is None
    assert not trace_release._maps_run_low()


def test_a_release_keeps_a_compiled_function(xla_compiles):
    """A user's own jitted function is neither traced nor compiled again."""
    traced = []

    @jax.jit
    def f(x):
        traced.append(None)
        return jnp.sin(x) * 2.0

    x = jnp.asarray(0.5)
    before = float(f(x))
    trace_release.release_traces()
    xla_compiles.clear()

    assert float(f(x)) == before
    assert len(traced) == 1
    assert xla_compiles == []


def test_jax_still_has_the_private_function_that_clears_only_its_traces():
    """If this fails after an update of jax, find where the function went: without
    it a sweep over plants grows again (``trace_release._jax_trace_clearer``)."""
    assert callable(trace_release._jax_trace_clearer())


def test_a_release_works_without_that_function(monkeypatch):
    monkeypatch.delattr(jax._src.util, "clear_all_caches")

    assert trace_release._jax_trace_clearer() is None
    trace_release.release_traces()


def _failing(message):
    def clear():
        raise RuntimeError(message)

    return clear


def test_a_release_another_thread_disturbs_is_tried_again_at_the_next_program(monkeypatch):
    """JAX walks its caches as it clears them, and Python stops the walk when a
    thread that solves meanwhile adds one."""
    monkeypatch.setattr(trace_release, "_added", 5)
    monkeypatch.setattr(jax._src.util, "clear_all_caches", _failing("dictionary changed size during iteration"))
    trace_release.release_traces()
    assert trace_release._added == 5

    monkeypatch.setattr(jax._src.util, "clear_all_caches", lambda: None)
    trace_release.release_traces()
    assert trace_release._added == 0


def test_another_error_of_a_release_is_not_hidden(monkeypatch):
    monkeypatch.setattr(jax._src.util, "clear_all_caches", _failing("something else"))
    with pytest.raises(RuntimeError, match="something else"):
        trace_release.release_traces()


def test_a_steady_state_counts_as_a_program(monkeypatch):
    """No cache sees this solve (a gradient of a plant's steady state, a biofilm
    or plug-flow reactor's own)."""
    monkeypatch.setattr(trace_release, "_added", 0)

    found = solve_steady_state(lambda y, p: p - y, jnp.asarray([2.0]), jnp.asarray([1.0]))

    assert trace_release._added == 1
    assert float(found.state[0]) == pytest.approx(2.0, rel=1e-6)
