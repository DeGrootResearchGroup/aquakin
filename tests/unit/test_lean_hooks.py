"""``scripts/_lean_hooks.py``: the probes' hooks into the lean loop survive a new parameter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin.integrate.forward_solve as fs
from aquakin.integrate.forward_solve import StepControl
from tests.script_repo import load_script

hooks = load_script("_lean_hooks")


@pytest.fixture
def restored(monkeypatch):
    """Put back every function a hook replaces when the test ends."""
    for name in ("_integrate", "_wrms", "_stage_solve"):
        monkeypatch.setattr(fs, name, getattr(fs, name))


def _attempt(t, z, h):
    """A step whose error is ``h / 0.1``: steps of 0.1 or less are accepted."""
    return fs._Attempt(z + h, h / 0.1, jnp.asarray(0.0), jnp.asarray(True), z, z)


def test_attempts_are_observed_and_every_argument_reaches_the_loop(restored):
    """A real ``_integrate`` call passing ``step_ts`` by keyword, the argument
    whose addition broke the probes' wrappers: each attempt is observed, and the
    loop still ends its steps on ``step_ts`` (0.25 is a step boundary)."""
    seen = []
    hooks.observe_attempts(
        lambda t, h, a: jax.debug.callback(
            lambda tt, hh, en: seen.append((float(tt), float(hh), float(en))), t, h, a.en
        )
    )
    control = StepControl(h0=0.1, dtmax=0.1)
    t_eval = jnp.array([0.0, 0.3])
    zs, stats, _ = fs._integrate(
        _attempt, jnp.zeros(()), 0.0, 0.3, t_eval, control, step_ts=jnp.array([0.25])
    )
    jax.effects_barrier()
    assert len(seen) == int(stats.attempted)
    starts = np.array([t for t, _, en in seen if en <= 1.0])
    assert np.any(np.isclose(starts, 0.25))
    assert float(zs[-1]) == pytest.approx(0.3)  # z accumulates the accepted steps


def _decay_solve(control=StepControl()):
    """``y' = -y`` on ``[0, 1]`` through the shipped ``forward_solve``."""
    return fs.forward_solve(
        lambda t, y, p: -y, lambda t, y, p: -jnp.eye(2), jnp.array([1.0, 2.0]), None,
        0.0, 1.0, jnp.array([1.0]), rtol=1e-6, atol=1e-9, control=control,
    )


def test_the_attempts_of_a_shipped_solve_are_observed(restored):
    """The step function ``forward_solve`` itself builds, whatever arguments the
    loop hands it: a hook that knew only ``(t, z, h)`` failed once the loop also
    passed the slope. The solve gives the same bits as without the hook."""
    plain, _ = _decay_solve()
    seen = []
    hooks.observe_attempts(lambda t, h, a: jax.debug.callback(lambda tt: seen.append(float(tt)), t))
    observed, _ = _decay_solve()
    jax.effects_barrier()
    np.testing.assert_array_equal(observed, plain)
    assert min(seen) == 0.0 and len(seen) > 3


def test_the_newton_probe_reads_the_stages_of_a_shipped_solve(restored):
    """``probe_newton_drift.py`` solves with the factorization the loop hands its
    stage solver, so its form matters and not only its name."""
    probe = load_script("probe_newton_drift")
    recorder = probe.StageRecorder()
    probe.install(recorder)
    _decay_solve()
    jax.effects_barrier()
    assert recorder.records
    # The factored matrix is exact for a linear problem, so nothing is left to iterate.
    assert all(r["cls"] == "fast" and r["rho"] < 1e-9 for r in recorder.records)


def test_a_call_observer_reads_the_arguments_it_names_and_the_result(restored):
    seen = {}

    def observer(en, scale, **_):
        seen.update(en=en, scale=scale)

    hooks.observe_calls("_wrms", observer)
    v, scale = jnp.array([3.0, 4.0]), jnp.array([1.0, 1.0])
    en = fs._wrms(v, scale=scale)
    assert float(seen["en"]) == float(en) == pytest.approx(np.sqrt(12.5))
    assert seen["scale"] is scale


def test_a_parameter_the_function_no_longer_has_fails_when_installed(restored):
    def observer(out, guess, preconditioner, **_):
        pass

    with pytest.raises(TypeError, match=r"_stage_solve has no parameter preconditioner"):
        hooks.observe_calls("_stage_solve", observer)
    with pytest.raises(TypeError, match=r"its parameters are residual, guess, lu, scale"):
        hooks.observe_calls("_stage_solve", observer)


@pytest.mark.parametrize(
    ("script", "install", "wrapped"),
    [
        ("probe_newton_drift", lambda m: m.install(None), {"_stage_solve"}),
        ("probe_settler_accuracy", lambda m: m.record_lean([]), {"_integrate"}),
        ("probe_step_rejections", lambda m: m.install(None), {"_integrate", "_wrms", "_stage_solve"}),
    ],
)
def test_each_probe_installs_against_the_current_loop(restored, script, install, wrapped):
    """The parameters each probe reads are still the loop's: a rename fails here,
    on every pull request, rather than in the weekly run of the scripts."""
    names = ("_integrate", "_wrms", "_stage_solve")
    before = {n: getattr(fs, n) for n in names}
    install(load_script(script))
    assert {n for n in names if getattr(fs, n) is not before[n]} == wrapped
