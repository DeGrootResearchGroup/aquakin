"""A solve that runs out of integrator steps raises aquakin's own error, quietly.

The step budget is checked on the host from the solve's ``result``, so hitting it
raises one ``RuntimeError`` naming the remedies, with nothing printed before it:
no JAX callback traceback and no Equinox banner. Under an outer trace (a
gradient) the result cannot be read on the host, and the solve still fails.
"""

import logging

import diffrax
import jax
import jax.numpy as jnp
import pytest

import aquakin
from aquakin import Event
from aquakin.integrate._solver import (
    StepBudgetError,
    StepCollapseError,
    StepRecorder,
    _run_diffeqsolve,
    build_step_controller,
    check_solve_result,
    solve_status,
    with_controller_state,
)
from aquakin.integrate.discrete_adjoint import esdirk_adjoint_solve

BUDGET = r"step budget \(max_steps=2\)"
TIGHT = aquakin.IntegratorConfig(max_steps=2)


def _batch(simple_model):
    return aquakin.BatchReactor(
        simple_model, aquakin.SpatialConditions.uniform(T=293.15), settings=aquakin.SolverSettings(
            integrator=TIGHT,
        )
    )


def _batch_solve(simple_model, _make_plant):
    _batch(simple_model).solve(jnp.asarray([1.0, 0.0]), t_span=(0.0, 20.0))


def _batch_solve_on_grid(simple_model, _make_plant):
    _batch(simple_model).solve(
        jnp.asarray([1.0, 0.0]), t_span=(0.0, 20.0), t_eval=jnp.linspace(0.0, 20.0, 5)
    )


def _batch_events(simple_model, _make_plant):
    _batch(simple_model).solve(
        jnp.asarray([1.0, 0.0]),
        t_span=(0.0, 20.0),
        events=[Event(at_times=[10.0], apply=lambda t, y, args: y)],
    )


def _pfr(simple_model, _make_plant):
    reactor = aquakin.PlugFlowReactor(
        simple_model,
        aquakin.SpatialConditions.uniform(T=293.15),
        n_points=5,
        length=20.0,
        velocity=1.0,
        settings=aquakin.SolverSettings(integrator=TIGHT),
    )
    reactor.solve(jnp.asarray([1.0, 0.0]))


def _plant(simple_model, make_plant):
    make_plant().solve(t_span=(0.0, 1000.0), integrator=TIGHT)


def _plant_events(simple_model, make_plant):
    make_plant().solve(
        t_span=(0.0, 1000.0),
        integrator=TIGHT,
        events=[Event(at_times=[500.0], apply=lambda t, y, args: y)],
    )


def _batch_sensitivity(simple_model, _make_plant):
    _batch(simple_model).solve_sensitivity(
        jnp.asarray([1.0, 0.0]),
        (0.0, 20.0),
        params=simple_model.default_parameters(),
        sens_params=["A_to_B.k"],
    )


def _batch_sensitivity_own_tolerance(simple_model, _make_plant):
    """Its own ``sens_atol`` takes the uncached forward-sensitivity path."""
    _batch(simple_model).solve_sensitivity(
        jnp.asarray([1.0, 0.0]),
        (0.0, 20.0),
        params=simple_model.default_parameters(),
        sens_params=["A_to_B.k"],
        options=aquakin.SensitivityConfig(atol=1e-8),
    )


def _plant_forward_fast(simple_model, make_plant):
    make_plant().solve(
        t_span=(0.0, 1000.0), t_eval=jnp.asarray([0.0, 1000.0]), integrator=TIGHT,
        forward_fast=True,
    )


def _plant_sensitivity(corrector):
    def run(simple_model, make_plant):
        plant = make_plant()
        plant.solve_sensitivity(
            plant.default_parameters(),
            ["simple_decay.A_to_B.k"],
            t_span=(0.0, 1000.0),
            settings=aquakin.plant.PlantSensitivitySettings(max_steps=2, corrector=corrector),
        )

    run.__name__ = f"_plant_sensitivity_{corrector}"
    return run


@pytest.mark.parametrize(
    "run",
    [
        _batch_solve,
        _batch_solve_on_grid,
        _batch_events,
        _pfr,
        _plant,
        _plant_events,
        _batch_sensitivity,
        _batch_sensitivity_own_tolerance,
        _plant_forward_fast,
        _plant_sensitivity("staggered"),
        _plant_sensitivity("simultaneous"),
    ],
    ids=lambda run: run.__name__.lstrip("_"),
)
def test_step_budget_raises_without_a_banner(run, simple_model, make_cstr_plant, capfd, caplog):
    """The error names the budget, and nothing reaches stderr or the log first.
    The absence of output is the property under test."""
    caplog.set_level(logging.DEBUG)
    with pytest.raises(RuntimeError, match=BUDGET):
        run(simple_model, make_cstr_plant)
    err = capfd.readouterr().err
    assert "pure_callback" not in err
    assert "Equinox" not in err and "equinox" not in err
    assert not [r for r in caplog.records if "pure_callback" in r.getMessage()]


def test_step_budget_under_a_gradient_still_fails(simple_model):
    """Under ``jax.grad`` the result is traced, so the solve keeps the runtime
    check: the budget is still enforced rather than returning a gradient of an
    unfinished solve."""
    reactor = _batch(simple_model)

    def final_a(params):
        sol = reactor.solve(jnp.asarray([1.0, 0.0]), params=params, t_span=(0.0, 20.0))
        return sol.C[-1, 0]

    with pytest.raises(RuntimeError, match=BUDGET):
        jax.block_until_ready(jax.grad(final_a)(simple_model.default_parameters()))


def test_sensitivity_step_budget_under_a_gradient_still_fails(make_cstr_plant):
    """The simultaneous plant sensitivity is the differentiable one: under
    ``jax.grad`` its result is traced, so the runtime check stays in the
    program and the budget is still enforced."""
    plant = make_cstr_plant()

    def final_s(params):
        _t, _ys, S = plant.solve_sensitivity(
            params, ["simple_decay.A_to_B.k"], t_span=(0.0, 1000.0),
            settings=aquakin.plant.PlantSensitivitySettings(max_steps=2, corrector="simultaneous"),
        )
        return S[-1].sum()

    with pytest.raises(RuntimeError, match=BUDGET):
        jax.block_until_ready(jax.grad(final_s)(plant.default_parameters()))


# --- a step size that collapsed (issue #1401) ----------------------------------
#
# ``y' = -sign(y)`` from ``y(0) = 1`` reaches zero at ``t = 1`` and then
# chatters: every step across zero is rejected, so the controller shrinks the
# step to the floating-point spacing of ``t`` (and below) and uses up its budget
# there. It is the one-line analogue of the iron kink of the bounded
# metal-phosphate model, cheap enough for the fast tier.

COLLAPSE = r"stopped advancing: its step size fell to the floating-point spacing of t"


def _sign_rhs(t, y, args):
    return -jnp.sign(y)


def _sign_solve(y0, *, t1=2.0, rhs=_sign_rhs, max_steps=500):
    return _run_diffeqsolve(
        rhs, t0=0.0, t1=t1, y0=y0, args=None, saveat=diffrax.SaveAt(t1=True),
        rtol=1e-6, atol=1e-10, max_steps=max_steps, order=3,
    )


def test_a_collapsed_step_size_raises_step_collapse_error_at_the_time_it_stopped():
    """The budget ran out at ``t = 1`` with a step far below the spacing of
    ``t``: the error is a ``StepCollapseError`` (still a ``StepBudgetError``)
    that gives that time and says a larger budget will not help."""
    sol = _sign_solve(jnp.array([1.0]))
    status = solve_status(sol)
    assert float(status.last_step.t) == pytest.approx(1.0, rel=1e-12, abs=0)
    assert abs(float(status.last_step.dt)) <= 100 * float(jnp.spacing(1.0))
    with pytest.raises(StepCollapseError, match=COLLAPSE + r" at t ~ 1 \(a step of") as info:
        check_solve_result(status, sol.ys, max_steps=500, what="sign solve")
    assert isinstance(info.value, StepBudgetError)
    assert "A larger max_steps or a looser rtol will not help" in str(info.value)
    assert "central finite difference of solve" in str(info.value)


def test_a_long_transient_that_runs_out_of_steps_stays_a_plain_step_budget_error():
    """A solve still taking ordinary steps when its budget runs out is not a
    collapse: the error is exactly ``StepBudgetError`` with the budget message."""
    sol = _sign_solve(jnp.array([1.0]), max_steps=3)
    status = solve_status(sol)
    assert float(status.last_step.dt) > 1e-6
    with pytest.raises(StepBudgetError, match=r"step budget \(max_steps=3\)") as info:
        check_solve_result(status, sol.ys, max_steps=3, what="sign solve")
    assert type(info.value) is StepBudgetError


def test_the_collapsed_element_of_a_batch_is_the_one_reported():
    """Under ``vmap`` the first batch element finishes (its zero crossing is at
    ``t = 3``, past the end) and the second collapses at ``t = 1``: the error
    gives the second one's time."""
    ys, status = jax.vmap(lambda y0: (lambda s: (s.ys, solve_status(s)))(_sign_solve(y0)))(
        jnp.array([[3.0], [1.0]])
    )
    assert diffrax.is_okay(status.result).tolist() == [True, False]
    with pytest.raises(StepCollapseError, match=r"at t ~ 1 \("):
        check_solve_result(status, ys, max_steps=500, what="sign solve")


@pytest.mark.parametrize(
    ("max_steps", "message"),
    [(500, COLLAPSE + r", and it then used up"), (3, r"step budget \(max_steps=3\)")],
    ids=["collapsed", "budget"],
)
def test_under_a_trace_the_collapse_and_the_budget_keep_their_own_messages(max_steps, message):
    """Under ``jax.jit`` the check goes back into the program; a collapse gives
    the collapse message (without the time, which is traced) and a plain budget
    failure the budget message, never both."""

    @jax.jit
    def run(y0):
        sol = _sign_solve(y0, max_steps=max_steps)
        return check_solve_result(solve_status(sol), sol.ys, max_steps=max_steps, what="sign solve")

    with pytest.raises(jax.errors.JaxRuntimeError, match=message) as info:
        jax.block_until_ready(run(jnp.array([1.0])))
    other = "hit its integrator step budget" if max_steps == 500 else "stopped advancing"
    assert other not in str(info.value)


def test_the_step_recorder_takes_the_bare_controllers_steps():
    """Recording the last step changes no step: with diffrax's own Kvaerno3,
    whose root finder takes its tolerances from the controller (so through the
    recorder's ``rtol`` / ``atol`` / ``norm``), the recorded and the bare solve
    give bit-identical states and step counts. The recorder's last step is the
    end of the span; a solve without one reports none."""

    def decay(t, y, args):
        return -3.0 * y

    def solve(controller, saveat):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(decay), diffrax.Kvaerno3(), 0.0, 2.0, None, jnp.array([1.0, 2.0]),
            saveat=saveat, stepsize_controller=controller, throw=False,
        )

    grid = diffrax.SaveAt(ts=jnp.linspace(0.0, 2.0, 5))
    bare = solve(build_step_controller(1e-6, 1e-9), grid)
    recorded = solve(StepRecorder(build_step_controller(1e-6, 1e-9)), with_controller_state(grid))
    assert jnp.array_equal(bare.ys, recorded.ys)
    assert int(bare.stats["num_steps"]) == int(recorded.stats["num_steps"])
    assert solve_status(bare).last_step is None
    assert float(solve_status(recorded).last_step.t) == 2.0
    # The closed form, so the shared steps are also right ones.
    assert jnp.allclose(recorded.ys[-1], jnp.array([1.0, 2.0]) * jnp.exp(-6.0), rtol=1e-4, atol=0)


def test_the_stable_adjoint_forward_reports_a_collapse_too():
    """The discrete adjoint's forward wraps the recorder in a
    ``ClipStepSizeController``; the collapse is still found in its state."""
    with pytest.raises(StepCollapseError, match=COLLAPSE):
        esdirk_adjoint_solve(
            lambda t, y, p: -p[0] * jnp.sign(y), jnp.array([1.0]), jnp.array([1.0]),
            (0.0, 2.0), order=3, rtol=1e-6, atol=1e-10, max_steps=500,
        )


# The lean ESDIRK loop (Plant.solve(forward_fast=True) and the plant's default
# staggered solve_sensitivity) keeps its own step control, not a diffrax
# controller. It stops by itself once its step falls below the spacing of t,
# where a step no longer moves t: the same collapse, found the same way.


def _lean_sign_solve(staggered, y0=1e4, atol=1e-8, max_steps=500):
    """``y' = -sign(y)`` from ``y0`` on ``[0, 2 y0]`` through the lean loop: the
    rate flips at ``t = y0``, where the step size collapses."""
    from aquakin.integrate.forward_solve import (
        StepControl,
        forward_solve,
        staggered_sensitivity_solve,
    )

    def rhs(t, y, p):
        return -p[0] * jnp.sign(y)

    def jac(t, y, p):
        return jnp.zeros((1, 1))

    args = (rhs, jac, jnp.array([y0]), jnp.array([1.0]))
    span = (0.0, 2 * y0, jnp.array([0.0, 2 * y0]))
    opts = {"rtol": 1e-6, "atol": atol, "control": StepControl(max_steps=max_steps)}
    if staggered:
        res = staggered_sensitivity_solve(*args, jnp.array([0]), *span, **opts)
        return res.ys, res.result
    return forward_solve(*args, *span, **opts)


@pytest.mark.parametrize("staggered", [False, True], ids=["forward_solve", "staggered"])
def test_the_lean_loop_reports_a_collapse_at_the_time_it_stopped(staggered):
    """The lean loop records the step it would take next, so its budget
    running out at ``t = 1e4`` on a step a few dozen spacings long raises
    ``StepCollapseError`` at that time, not the plain budget error."""
    ys, status = _lean_sign_solve(staggered, max_steps=63)
    assert status.result == diffrax.RESULTS.max_steps_reached
    t, dt = float(status.last_step.t), float(status.last_step.dt)
    # The loop meets the crossing at 1e4 after about 50 attempts, and each one
    # after that cuts the step by four: the 63rd leaves it 8 spacings long, short
    # of the length at which the loop stops by itself.
    assert t == pytest.approx(1e4, rel=1e-11, abs=0)
    assert 0.0 < dt <= 100 * float(jnp.spacing(1e4))
    with pytest.raises(StepCollapseError, match=COLLAPSE + r" at t ~ 10000 \(a step of"):
        check_solve_result(status, ys, max_steps=63, what="lean sign solve")


def test_the_lean_loop_records_the_step_it_proposes_next():
    """A lean solve that finishes records its next step from the end of the
    span, of zero length (clipped to ``t1``), after a finite state; its states
    match the closed form, so recording changed nothing it computed."""
    from aquakin.integrate.forward_solve import forward_solve

    te = jnp.linspace(0.0, 2.0, 5)
    ys, status = forward_solve(
        lambda t, y, p: -p[0] * y, lambda t, y, p: -p[0] * jnp.eye(1), jnp.array([1.0]),
        jnp.array([3.0]), 0.0, 2.0, te, rtol=1e-8, atol=1e-12,
    )
    assert status.result == diffrax.RESULTS.successful
    assert float(status.last_step.t) == 2.0 and float(status.last_step.dt) == 0.0
    assert bool(status.last_step.finite)
    assert jnp.allclose(ys[:, 0], jnp.exp(-3.0 * te), rtol=1e-6, atol=0)


FLOOR = r"stopped advancing: its step size fell below the floating-point spacing of t"


@pytest.mark.parametrize("staggered", [False, True], ids=["forward_solve", "staggered"])
def test_the_lean_loop_reports_its_step_floor_as_a_collapse(staggered):
    """The lean loop's step proposal at the sign flip falls below the spacing of
    ``t`` before the budget runs out; the loop stops there
    (``dt_min_reached``), and the check reports it as ``StepCollapseError``
    naming that floor and the time, not Diffrax's generic minimum-step error."""
    ys, status = _lean_sign_solve(staggered, y0=1.0, atol=1e-10, max_steps=2000)
    assert status.result == diffrax.RESULTS.dt_min_reached
    t, dt = float(status.last_step.t), float(status.last_step.dt)
    # The loop stops within a few spacings of the flip at t = 1.
    assert t == pytest.approx(1.0, rel=1e-10, abs=0)
    assert 0.0 < dt < 1e-13
    assert bool(status.last_step.finite)
    match = FLOOR + r" at t ~ 1 \(a proposed step of 2\.\de-17\), so it stopped there, within"
    with pytest.raises(StepCollapseError, match=match):
        check_solve_result(status, ys, max_steps=2000, what="lean sign solve")


def test_the_lean_loop_floor_reports_a_collapse_under_jit():
    """Under ``jax.jit`` the check stays in the program with the floor's
    message (without the time, which is traced), not the generic one."""

    @jax.jit
    def solve_and_check():
        ys, status = _lean_sign_solve(False, y0=1.0, atol=1e-10, max_steps=2000)
        return check_solve_result(status, ys, max_steps=2000, what="lean sign solve")

    with pytest.raises(jax.errors.JaxRuntimeError, match=FLOOR + ", so it stopped") as info:
        jax.block_until_ready(solve_and_check())
    assert "minimum step size was reached" not in str(info.value)


def test_a_non_finite_state_on_the_lean_loop_floor_keeps_the_generic_error():
    """A NaN state also drives the step to the floor, but that is not a
    collapse: it keeps Diffrax's minimum-step reason."""
    import equinox as eqx

    from aquakin.integrate.forward_solve import forward_solve

    ys, status = forward_solve(
        lambda t, y, p: -p[0] * y, lambda t, y, p: -p[0] * jnp.eye(1), jnp.array([jnp.nan]),
        jnp.array([1.0]), 0.0, 1.0, jnp.array([0.0, 1.0]), rtol=1e-6, atol=1e-8,
    )
    assert status.result == diffrax.RESULTS.dt_min_reached
    assert not bool(status.last_step.finite)
    with pytest.raises(eqx.EquinoxRuntimeError, match="minimum step size"):
        check_solve_result(status, ys, max_steps=100, what="nan solve")
