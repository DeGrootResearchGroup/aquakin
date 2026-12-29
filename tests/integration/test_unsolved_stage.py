"""A stage equation left unsolved is not accepted (issue #2148).

A substrate ``A`` is taken up at ``V A / (Ks + A)`` with a ``Ks`` far below the
tolerance, while its supply ``1 + 0.1 max(t - 50, 0)`` rises. It is held near zero
until the supply passes ``V = 2`` at ``t = 60``, and is then ``0.05 (t - 60)^2``: 80 at
``t = 100``. Near zero the uptake's derivative is about ``V / Ks``, so a Newton
correction is tiny while the stage equation is off by as much as the net supply, and a
test of the correction alone kept ``A`` at zero past ``t = 60``, with no message.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import forward_solve
from aquakin.integrate._solver import build_implicit_solver
from aquakin.plant import CSTRUnit, InfluentSeries, Plant

END, ONSET, RIGHT = 100.0, 60.0, 80.0

_MODEL = """
model: {{name: starved_and_refed, version: "1.0", description: "A substrate used up, then supplied again."}}
clip_negative_states: true
species:
  - {{name: A, description: substrate, units: g/m3, default_concentration: 0.0}}
  - {{name: C, description: clock, units: d, default_concentration: 0.0}}
conditions:
  - {{name: T, description: temperature, units: K, default: 293.15}}
reactions:
  - name: supply
    description: a supply that rises from day 50
    rate: "1.0 + 0.1*max([C] - 50, 0)"
    stoichiometry: {{A: 1}}
  - name: tick
    description: the clock
    rate: "one"
    parameters: {{one: {{value: 1.0, units: "-"}}}}
    stoichiometry: {{C: 1}}
  - name: uptake
    description: saturated uptake
    rate: "V*[A]/(Ks + [A])"
    parameters:
      V: {{value: 2.0, units: g/m3/d}}
      Ks: {{value: {ks}, units: g/m3}}
    stoichiometry: {{A: -1}}
"""


@pytest.fixture
def refed(tmp_path):
    """Load the model with a given half-saturation constant."""

    def load(ks):
        path = tmp_path / f"refed_{ks:g}.yaml"
        path.write_text(_MODEL.format(ks=ks))
        return aquakin.load_model_from_file(path)

    return load


def _reactor(model, rtol, atol, order):
    settings = aquakin.SolverSettings(
        rtol=rtol, atol=atol, integrator=aquakin.IntegratorConfig(order=order))
    return aquakin.BatchReactor(model, model.default_conditions(), settings=settings)


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("ks, rtol, atol", [(1e-11, 1e-4, 1e-3), (1e-9, 1e-3, 1e-2), (1e-5, 1e-4, 1e-3)])
def test_a_substrate_supplied_again_returns_on_time(refed, ks, rtol, atol, order):
    """The whole return, not only its end, within 0.1 % of the final value (it was up
    to 6 % low)."""
    t = np.linspace(0.0, END, 21)
    sol = _reactor(refed(ks), rtol, atol, order).solve([0.0, 0.0], (0.0, END), t)
    right = np.where(t > ONSET, 0.05 * (t - ONSET) ** 2, 0.0)
    np.testing.assert_allclose(np.asarray(sol.C)[:, 0], right, atol=1e-3 * RIGHT)


@pytest.mark.parametrize("ks, rtol, atol", [(1e-11, 1e-4, 1e-3), (1e-9, 1e-3, 1e-2), (1e-5, 1e-4, 1e-3)])
def test_a_jacobian_kept_from_before_the_return_does_not_hide_it(refed, ks, rtol, atol):
    """``reuse_jacobian`` runs its own stages, with the slope near zero kept over steps."""
    t = np.linspace(0.0, END, 21)
    settings = aquakin.SolverSettings(
        rtol=rtol, atol=atol, integrator=aquakin.IntegratorConfig(reuse_jacobian=True))
    model = refed(ks)
    sol = aquakin.BatchReactor(model, model.default_conditions(), settings=settings).solve(
        [0.0, 0.0], (0.0, END), t)
    right = np.where(t > ONSET, 0.05 * (t - ONSET) ** 2, 0.0)
    np.testing.assert_allclose(np.asarray(sol.C)[:, 0], right, atol=1e-3 * RIGHT)


@pytest.mark.parametrize("order", [3, 5])
def test_its_gradient_is_the_closed_form(refed, order):
    """``dA(100)/dV = -(100 - 60)``: each unit of uptake capacity counts from the
    time the supply passes it."""
    model = refed(1e-9)
    reactor = _reactor(model, 1e-4, 1e-3, order)
    v = model.param_index["uptake.V"]

    def final(value):
        params = model.default_parameters().at[v].set(value)
        return reactor.solve(jnp.zeros(2), (0.0, END), jnp.array([END]), params=params).C[-1, 0]

    assert float(jax.grad(final)(2.0)) == pytest.approx(-(END - ONSET), rel=2e-2)


@pytest.mark.parametrize("ks", [1e-7, 1e-11])
def test_the_lean_solve_returns_on_time_too(refed, ks):
    """``forward_fast`` has its own stage iteration; there ``A`` stayed at zero to the end."""
    model = refed(ks)
    plant = Plant("one", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries(
        t=jnp.array([0.0, 200.0]), Q=jnp.full(2, 1e-12), C=jnp.zeros((2, 2)), model=model), to="tank.inlet")
    sol = plant.solve((0.0, END), t_eval=jnp.array([END]), y0=jnp.zeros(2), rtol=1e-4, atol=1e-3, forward_fast=True)
    assert float(sol.state[-1, 0]) == pytest.approx(RIGHT, rel=1e-3)


def _stage(limit, rounding=0.0):
    """Solve ``x = 1`` from 0 with a factorization 1e8 times too large."""
    lu = jax.scipy.linalg.lu_factor(jnp.array([[1e8]]))
    return forward_solve._stage_solve(lambda x: x - 1.0, jnp.zeros(1), lu, forward_solve._StageTest(jnp.ones(1), limit, rounding))


def test_a_small_correction_of_an_unsolved_equation_fails_the_stage():
    """The first correction, 1e-8, is far inside the tolerance and the residual is
    not. It is not accepted alone, and the second one, which leaves the residual as
    it was, fails the stage."""
    _, _, converged, iterations = _stage(limit=jnp.full(1, 1e-3))
    assert not bool(converged) and int(iterations) == 2


def test_a_residual_within_its_limit_does_not_hold_a_stage():
    _, _, converged, iterations = _stage(limit=jnp.full(1, 2.0))
    assert bool(converged) and int(iterations) == 1


def test_a_correction_that_is_only_rounding_does_not_hold_a_stage():
    """The residual of two fast opposite rates is the rounding of their difference: large,
    and no correction reduces it, but the one it asks for is lost in the state's own
    rounding. A solve of a reversible reaction at 1e14 per day stopped on it."""
    _, _, converged, iterations = _stage(limit=jnp.full(1, 1e-3), rounding=jnp.full(1, 1e-7))
    assert bool(converged) and int(iterations) == 1


@pytest.mark.parametrize("correction, held", [(1e-9, True), (1e-16, False)])
def test_the_default_solver_counts_a_residual_only_above_rounding(correction, held):
    """The same rule in the default solver's stage iteration. Over a step of 0.1 d a residual
    of 1, as large as the one before it, would move the state of 10 by far more than its
    tolerance; it holds the stage where its correction moves the state visibly."""
    chord = build_implicit_solver(1e-6, 1e-6).root_finder
    one = jnp.ones(1)
    args = (jnp.asarray(1), 0.4, None, lambda slope, dt: slope * dt, 0.0, 10.0 * one, None, 0.1)
    assert bool(chord._held(one, 10.0 * correction * one, one, args)) is held


class _CostlyTerm(diffrax.ODETerm):
    """A term diffrax takes to be expensive, for which it poses the stage equation in the
    increment ``k = f(y) dt`` instead of the slope ``f(y)``."""

    def is_vf_expensive(self, t0, t1, y, args):
        return True


@pytest.mark.parametrize("term, ks", [(diffrax.ODETerm, 1e-11), (_CostlyTerm, 1e-5)])
def test_both_forms_of_the_stage_equation_and_a_state_in_parts(term, ks):
    """The same substrate as a state of two arrays, one for the clock. No solve of the
    package poses the equation in the increment; for the smaller ``ks`` that form runs out
    of steps, with or without the test of the residual."""

    def rhs(t, y, args):
        a, clock = y
        supply = 1.0 + 0.1 * jnp.maximum(clock - 50.0, 0.0)
        held = jnp.maximum(a, 0.0)
        return supply - 2.0 * held / (ks + held), jnp.ones(1)

    controller = diffrax.PIDController(rtol=1e-4, atol=1e-3)
    sol = diffrax.diffeqsolve(
        term(rhs), build_implicit_solver(1e-4, 1e-3, order=3), 0.0, END, 0.01, (jnp.zeros(1), jnp.zeros(1)),
        stepsize_controller=controller, max_steps=20_000)
    assert float(sol.ys[0][-1, 0]) == pytest.approx(RIGHT, rel=1e-3)
