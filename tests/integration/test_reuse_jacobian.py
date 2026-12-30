"""``IntegratorConfig(reuse_jacobian=True)``: one Jacobian kept over many steps.

The kept Jacobian only steers each stage's iteration, so a solve must still reach
the closed form, or a tight solve's answer, with fewer Jacobians, and its
gradients must be the solution's. What cannot take the setting refuses it.
"""

import dataclasses
import warnings

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import (
    BatchReactor,
    BiofilmReactor,
    DifferentiationConfig,
    Event,
    IntegratorConfig,
    SolverSettings,
    TanksInSeries,
)
from aquakin.integrate._solver import build_implicit_solver, configured_solver
from aquakin.integrate.reused_jacobian import (
    MAX_AGE,
    KeptJacobian,
    ReusedJacobianKvaerno3,
)
from tests.helpers import dosed_tank_plant
from tests.integration.test_jacobian_builds_per_step import ATOL, RTOL, _Counted, _solve

REUSE = IntegratorConfig(reuse_jacobian=True)
TIGHT = dict(rtol=1e-9, atol=1e-12)
SPAN, T_EVAL, Y0 = (0.0, 20.0), jnp.linspace(0.0, 20.0, 6), jnp.array([1.0, 0.0])
FORWARD = DifferentiationConfig(mode="forward", method="through_solve")


def _reactor(model, conditions, **settings):
    settings = {**TIGHT, "integrator": REUSE, **settings}
    return BatchReactor(model, conditions, settings=SolverSettings(**settings))


def _reused(rtol=RTOL, atol=ATOL):
    return build_implicit_solver(rtol, atol, solver=configured_solver(REUSE))


# --- the solution and what it costs ------------------------------------------


def test_a_reactor_reaches_the_closed_form(simple_model, uniform_conditions):
    sol = _reactor(simple_model, uniform_conditions).solve(Y0, SPAN, t_eval=T_EVAL)
    np.testing.assert_allclose(sol.C_named("A"), np.exp(-0.1 * T_EVAL), rtol=1e-7)


def test_a_stiff_solve_forms_far_fewer_jacobians_for_the_same_answer():
    """The default forms one per attempted step. Reuse forms at most a third of
    that here, and at least the one per ``MAX_AGE`` steps its age limit asks."""
    counted = _Counted()
    solver = _reused()
    assert type(solver) is ReusedJacobianKvaerno3
    jax.effects_barrier()
    counted.linearizations = 0
    sol = _solve(counted.rhs, solver)
    jax.effects_barrier()
    steps = int(sol.stats["num_steps"])
    assert steps / MAX_AGE <= counted.linearizations <= steps / 3
    tight = _solve(counted.rhs, build_implicit_solver(1e-5, 1e-8, order=5))
    np.testing.assert_allclose(sol.ys, tight.ys, rtol=20 * RTOL, atol=20 * ATOL)


@pytest.mark.parametrize("scale", [0.0, -1.0, 0.5, 30.0])
def test_a_wrong_kept_jacobian_does_not_change_the_step(scale):
    """What a retried step may start from is a matrix of an earlier state. However
    wrong it is, the stages either meet their equations with it or form it anew,
    so the step ends where one from a new matrix does."""
    exact = jnp.array([[-1e3, 1e3], [1e3, -1.001e3]])
    terms = diffrax.ODETerm(lambda t, y, args: exact @ y - y**3)
    solver, y0 = _reused(1e-10, 1e-12), jnp.array([1.0, 1.0])
    span = jnp.array(0.0), jnp.array(0.1)

    def step(kept):
        first, f0, _ = solver.init(terms, *span, y0, None)
        state = (first, f0, kept)
        y1, error, _, state, result = solver.step(terms, *span, y0, None, state, False)
        return y1, error, state[2], result

    y1, error, formed, fine = step(KeptJacobian(jnp.zeros((2, 2)), jnp.asarray(MAX_AGE)))
    ours, our_error, kept, result = step(KeptJacobian(scale * formed.matrix, jnp.asarray(3)))
    assert fine == result == diffrax.RESULTS.successful
    np.testing.assert_allclose(ours, y1, rtol=1e-8)
    np.testing.assert_allclose(our_error, error, rtol=1e-6)
    # A step that could not converge with the kept matrix hands on the new one.
    np.testing.assert_allclose(kept.matrix, formed.matrix, rtol=1e-12)


def test_a_batch_of_solves_gives_each_solves_own_answer():
    """Under ``vmap`` each member keeps its own Jacobian and its own decision."""
    counted, solver = _Counted(), _reused()
    ks = jnp.array([0.2, 1.0, 5.0])
    batch = jax.vmap(lambda k: _solve(counted.rhs, solver, k).ys)(ks)
    alone = [_solve(counted.rhs, solver, k).ys for k in ks]
    np.testing.assert_allclose(batch, np.stack(alone), rtol=1e-10)


def test_a_solve_backward_in_time_returns_to_its_start():
    """The step's sign comes from the term, so a solve may run back in time."""

    def run(t0, t1, y0):
        return diffrax.diffeqsolve(
            diffrax.ODETerm(lambda t, y, k: -k * y + jnp.sin(t)),
            _reused(1e-9, 1e-12),
            t0=t0, t1=t1, dt0=None, y0=y0, args=0.3,
            stepsize_controller=diffrax.PIDController(rtol=1e-9, atol=1e-12),
        ).ys[-1]

    there = run(0.0, 2.0, jnp.array([1.0]))
    np.testing.assert_allclose(run(2.0, 0.0, there), 1.0, rtol=1e-7)


def test_a_line_of_tanks_and_a_banded_matrix(simple_model, uniform_conditions):
    """A tanks-in-series line, dense and coloured
    with the block-tridiagonal factorization, against the default solver."""

    def solve(**kw):
        reactor = TanksInSeries(
            simple_model, uniform_conditions, 30, 20.0,
            settings=SolverSettings(rtol=1e-8, integrator=IntegratorConfig(**kw)),
        )
        return reactor.solve(jnp.zeros(2), (0.0, 15.0), inlet={"A": 1.0}).profile

    default = solve()
    for colored in (False, True):
        ours = solve(reuse_jacobian=True, colored_jacobian=colored)
        np.testing.assert_allclose(ours, default, atol=1e-6)


def test_a_layered_state(simple_model, uniform_conditions):
    """A biofilm's state is one row per layer, with an ``atol`` per species."""

    def solve(**kw):
        reactor = BiofilmReactor(
            simple_model, uniform_conditions, n_layers=4, thickness=0.01,
            area_per_volume=100.0, diffusivity=1e-3, boundary_layer=1e-3,
            settings=SolverSettings(
                rtol=1e-8, atol=jnp.array([1e-10, 1e-9]), integrator=IntegratorConfig(**kw)
            ),
        )
        return reactor.solve(Y0, SPAN, t_eval=T_EVAL)

    ours, default = solve(reuse_jacobian=True), solve()
    np.testing.assert_allclose(ours.C, default.C, atol=1e-6)
    assert float(default.C_named("A")[-1]) < 0.5


# --- gradients ----------------------------------------------------------------


def test_reactor_gradients_match_the_closed_form(simple_model, uniform_conditions):
    """``d A(t) / dk = -t exp(-k t)``, in reverse and in forward mode."""
    p0, i = simple_model.default_parameters(), simple_model.param_index["A_to_B.k"]
    exact = -20.0 * np.exp(-2.0)

    def end(k, reactor):
        return reactor.solve(Y0, SPAN, params=p0.at[i].set(k)).C[-1, 0]

    reverse = _reactor(simple_model, uniform_conditions)
    assert float(jax.grad(end)(0.1, reverse)) == pytest.approx(exact, rel=1e-6)
    forward = _reactor(simple_model, uniform_conditions, diff=FORWARD)
    assert float(jax.jacfwd(end)(0.1, forward)) == pytest.approx(exact, rel=1e-6)


def _tank_end(plant, k, **kw):
    params = plant.default_parameters().at[0].set(k)
    sol = plant.solve(SPAN, jnp.asarray([0.0, 20.0]), params=params, y0=Y0, **TIGHT, **kw)
    return sol.state[-1, 0]


def _tank_exact(k):
    """``A(20)`` of the tank, ``dA/dt = 0.1 (1 - A) - k A`` from ``A = 1``."""
    rest = 0.1 / (0.1 + k)
    return rest + (1.0 - rest) * jnp.exp(-(0.1 + k) * 20.0)


@pytest.mark.parametrize(
    "diff, derivative",
    [
        (DifferentiationConfig(), jax.grad),
        (DifferentiationConfig(method="through_solve"), jax.grad),
        (FORWARD, jax.jacfwd),
    ],
    ids=["stable", "reverse", "forward"],
)
def test_plant_gradients_match_the_closed_form(make_cstr_plant, diff, derivative):
    plant = make_cstr_plant()
    ours = derivative(lambda k: _tank_end(plant, k, integrator=REUSE, diff=diff))(0.1)
    assert float(ours) == pytest.approx(float(jax.grad(_tank_exact)(0.1)), rel=1e-6)


def test_a_calibration_recovers_the_rate_constant(simple_model, uniform_conditions):
    """``calibrate`` fits through the discrete adjoint with the reactor's solver."""
    t_obs = jnp.linspace(1.0, 12.0, 8)
    fit = aquakin.calibrate(
        _reactor(simple_model, uniform_conditions),
        Y0,
        observations=jnp.exp(-0.25 * t_obs),
        t_obs=t_obs,
        free_params=["A_to_B.k"],
        observed_species=["A"],
    )
    assert float(fit.params[simple_model.param_index["A_to_B.k"]]) == pytest.approx(0.25, rel=1e-4)


# --- the plant's other solves -------------------------------------------------


def test_an_evented_plant_solve(make_cstr_plant):
    """A dose at ``t = 5`` sets ``A`` to 2; each segment starts its own Jacobian."""
    dose = Event(at_times=[5.0], apply=lambda t, y, a: y.at[0].set(2.0), name="dose")
    sol = make_cstr_plant().solve(
        SPAN, jnp.asarray([20.0]), y0=Y0, events=[dose], integrator=REUSE, **TIGHT
    )
    exact = 0.5 + 1.5 * np.exp(-0.2 * 15.0)
    assert float(sol.state[-1, 0]) == pytest.approx(exact, rel=1e-6)


def test_the_integrated_balance_leaves_the_states_and_closes(asm1):
    plant, *_ = dosed_tank_plant(asm1)
    t_eval = jnp.linspace(0.0, 1.0, 5)
    plain = plant.solve((0.0, 1.0), t_eval, integrator=REUSE)
    sol = plant.solve((0.0, 1.0), t_eval, integrator=REUSE, balance=True)
    np.testing.assert_array_equal(sol.state, plain.state)
    balance = plant.mass_balance(sol, effluent_ports=["tank.out"], components=("COD", "N"))
    for component in ("COD", "N"):
        assert abs(balance[component].relative_imbalance) < 1e-7


def test_the_setting_compiles_apart_from_the_default(make_cstr_plant):
    plant = make_cstr_plant()
    _tank_end(plant, 0.1)
    before = set(plant._jit_cache)
    _tank_end(plant, 0.1, integrator=REUSE)
    (added,) = set(plant._jit_cache) - before
    _tank_end(plant, 0.1, integrator=dataclasses.replace(REUSE))  # an equal config
    assert set(plant._jit_cache) == before | {added}


# --- what refuses it ----------------------------------------------------------


@pytest.mark.parametrize(
    "given, message",
    [
        ({"solver": diffrax.Kvaerno3()}, "an explicit `solver` cannot be given with it"),
        ({"order": 5}, "third-order method only; got order=5"),
        ({"persistent_newton": True}, "use persistent_newton=True alone"),
    ],
)
def test_the_config_refuses_what_it_cannot_combine(given, message):
    with pytest.raises(ValueError, match=message):
        IntegratorConfig(reuse_jacobian=True, **given)


def test_the_fast_loop_refuses_it(make_cstr_plant):
    with pytest.raises(ValueError, match="forward_fast cannot honour integrator reuse_jacobian"):
        make_cstr_plant().solve(SPAN, y0=Y0, integrator=REUSE, forward_fast=True)


def test_the_low_memory_adjoint_refuses_it(make_cstr_plant):
    plant, diff = make_cstr_plant(), DifferentiationConfig(adjoint_low_memory=True)
    with pytest.raises(ValueError, match=r"does not allow.*Drop one of the two"):
        jax.grad(lambda k: _tank_end(plant, k, integrator=REUSE, diff=diff))(0.1)


def test_reactor_settings_refuse_the_low_memory_adjoint():
    """A reactor's ``solve`` never reads ``adjoint_low_memory``, so nothing after
    this would refuse the pair. A derivative through the solve ignores it."""
    with pytest.raises(ValueError, match=r"does not allow.*Drop one of the two"):
        SolverSettings(integrator=REUSE, diff=DifferentiationConfig(adjoint_low_memory=True))
    through = DifferentiationConfig(method="through_solve", adjoint_low_memory=True)
    assert SolverSettings(integrator=REUSE, diff=through).diff is through


def test_a_reactors_solve_sensitivity_refuses_it(simple_model, uniform_conditions):
    reactor = _reactor(simple_model, uniform_conditions)
    with pytest.raises(ValueError, match="solve_sensitivity cannot reuse the Jacobian"):
        reactor.solve_sensitivity(
            Y0, SPAN, params=simple_model.default_parameters(), sens_params=["A_to_B.k"]
        )


def _clipped(model):
    return dataclasses.replace(model, clip_negative_states=True)


def test_a_reactor_warns_of_a_model_that_lets_states_go_negative(simple_model, uniform_conditions):
    """It is told when the reactor is built, once the option is on, and not for a
    model that clips."""
    with pytest.warns(aquakin.UnclippedReuseWarning, match="clip_negative_states.*'simple_decay'") as told:
        _reactor(simple_model, uniform_conditions)
    assert told[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.UnclippedReuseWarning)
        _reactor(simple_model, uniform_conditions, integrator=IntegratorConfig())
        _reactor(_clipped(simple_model), uniform_conditions)


@pytest.mark.parametrize("run", [
    lambda plant, **kw: plant.solve(SPAN, y0=Y0, **kw),
    lambda plant, **kw: plant.adjoint_trajectory(("tank", "A"), SPAN, [0.0], y0=Y0, **kw),
], ids=["solve", "adjoint_trajectory"])
def test_a_plant_warns_of_a_model_that_lets_states_go_negative(make_cstr_plant, run):
    plant = make_cstr_plant()
    with pytest.warns(aquakin.UnclippedReuseWarning, match="clip_negative_states.*'simple_decay'"):
        run(plant, integrator=REUSE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", aquakin.UnclippedReuseWarning)
        run(plant, integrator=IntegratorConfig())


def test_a_failed_solve_does_not_advise_the_pair(simple_model, uniform_conditions):
    """The budget error advises ``persistent_newton``, which cannot be added to
    ``reuse_jacobian``; it says to give it in its place."""
    integrator = dataclasses.replace(REUSE, max_steps=2)
    with pytest.raises(aquakin.integrate.StepBudgetError, match="in place of reuse_jacobian=True"):
        _reactor(simple_model, uniform_conditions, integrator=integrator).solve(Y0, SPAN)
