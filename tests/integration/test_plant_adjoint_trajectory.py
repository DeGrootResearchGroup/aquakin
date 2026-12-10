"""Tests for ``Plant.adjoint_trajectory``: the influence of the plant state at
earlier times on an output at the end of a run.

On the single-CSTR plant (``dA/dt = 0.1 (1 - A) - k A``, B produced from A) the
adjoint of the tank's A is the closed form ``exp(-(0.1 + k)(T - t))`` on A, and
the parameter and initial-state gradients equal ``jax.grad`` through
``plant.solve`` (the same stable discrete adjoint).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import PlantAdjointTrajectory, UnknownUnitError

_T = 20.0
_TEVAL = jnp.array([0.0, 5.0, 10.0, _T])
_TIGHT = dict(rtol=1e-10, atol=1e-12)


def test_tank_adjoint_matches_closed_form_and_solve_gradients(cstr_plant):
    """lam_A(t) = exp(-(0.1 + k)(T - t)), lam_B = 0 (B does not feed A); the
    parameter and initial-state gradients equal jax.grad through plant.solve."""
    out = cstr_plant.adjoint_trajectory(("tank", "A"), (0.0, _T), _TEVAL, **_TIGHT)
    assert isinstance(out, PlantAdjointTrajectory)
    p = cstr_plant.default_parameters()
    k = float(p[0])
    exact = np.exp(-(0.1 + k) * (_T - np.asarray(_TEVAL)))
    np.testing.assert_allclose(out.lam[:, 0], exact, rtol=1e-8)
    np.testing.assert_array_equal(out.lam[:, 1], 0.0)
    tank = out.by_unit()["tank"]
    np.testing.assert_array_equal(tank, out.lam)

    def g(pp, y0):
        return cstr_plant.solve((0.0, _T), params=pp, y0=y0, **_TIGHT).state[-1][0]

    gp, gy0 = jax.grad(g, argnums=(0, 1))(p, cstr_plant.initial_state())
    np.testing.assert_allclose(out.params_grad, gp, rtol=1e-10, atol=0)
    np.testing.assert_allclose(out.y0_grad, gy0, rtol=1e-10, atol=0)
    np.testing.assert_allclose(out.lam[0], gy0, rtol=1e-10, atol=0)


def test_several_outputs_a_callable_and_a_time_unit(cstr_plant):
    """A list of outputs stacks one row each (the second, B, sees A through the
    decay); a callable of the final state gives the same rows; t_span and t_eval
    in minutes report t in minutes and give the adjoint of the run in seconds."""
    both = cstr_plant.adjoint_trajectory(
        [("tank", "A"), ("tank", "B")], (0.0, _T), _TEVAL, **_TIGHT
    )
    single = cstr_plant.adjoint_trajectory(("tank", "B"), (0.0, _T), _TEVAL, **_TIGHT)
    np.testing.assert_allclose(both.lam[1], single.lam, rtol=1e-13, atol=0)
    assert both.by_unit()["tank"].shape == (2, 4, 2)
    by_fn = cstr_plant.adjoint_trajectory(
        lambda y: jnp.stack([y[0], y[1]]), (0.0, _T), _TEVAL, **_TIGHT
    )
    np.testing.assert_allclose(by_fn.lam, both.lam, rtol=1e-13, atol=0)

    in_min = cstr_plant.adjoint_trajectory(
        ("tank", "A"), (0.0, _T / 60.0), _TEVAL / 60.0, time_unit="min", **_TIGHT
    )
    np.testing.assert_allclose(in_min.t, _TEVAL / 60.0, rtol=1e-14)
    np.testing.assert_allclose(in_min.lam, both.lam[0], rtol=1e-10, atol=0)


def test_stops_at_the_integrators_max_steps(cstr_plant):
    """The forward solve honours the integrator's ``max_steps`` as well as
    ``adjoint_max_steps``: either one far too small for the run stops it with
    the step-budget error."""
    budget = r"step budget \(max_steps=2\)"
    with pytest.raises(RuntimeError, match=budget):
        cstr_plant.adjoint_trajectory(
            ("tank", "A"), (0.0, _T), _TEVAL, integrator=aquakin.IntegratorConfig(max_steps=2)
        )
    with pytest.raises(RuntimeError, match=budget):
        cstr_plant.adjoint_trajectory(
            ("tank", "A"),
            (0.0, _T),
            _TEVAL,
            diff=aquakin.DifferentiationConfig(adjoint_max_steps=2),
        )


def test_refuses_what_it_cannot_serve(cstr_plant, make_small_sbr_plant):
    span = (0.0, _T)
    with pytest.raises(TypeError, match=r"unexpected options \['dtmax'\]"):
        cstr_plant.adjoint_trajectory(("tank", "A"), span, _TEVAL, dtmax=1.0)
    with pytest.raises(ValueError, match="is the stable discrete adjoint"):
        cstr_plant.adjoint_trajectory(
            ("tank", "A"), span, _TEVAL, diff=aquakin.DifferentiationConfig(method="through_solve")
        )
    with pytest.raises(ValueError, match="takes no dtmax cap"):
        cstr_plant.adjoint_trajectory(
            ("tank", "A"), span, _TEVAL, integrator=aquakin.IntegratorConfig(dtmax=1.0)
        )
    with pytest.raises(ValueError, match="output names no state"):
        cstr_plant.adjoint_trajectory([], span, _TEVAL)
    with pytest.raises(TypeError, match="an output is a \\(unit, state name\\) pair"):
        cstr_plant.adjoint_trajectory(["tank.A"], span, _TEVAL)
    with pytest.raises(UnknownUnitError, match="no unit with a state named 'tnak'"):
        cstr_plant.adjoint_trajectory(("tnak", "A"), span, _TEVAL)
    sbr = make_small_sbr_plant()
    with pytest.raises(ValueError, match="does not support a plant with located events"):
        sbr.adjoint_trajectory(("sbr", "A"), (0.0, 27.0), jnp.array([0.0, 27.0]))


@pytest.mark.slow
def test_bsm1_intermediate_adjoint_matches_segment_chaining(asm1):
    """On BSM1 (recycles, a settler, the coloured backward), lam of the tank-5
    ammonia at an intermediate time equals the initial-state gradient of a fresh
    solve over the rest of the run started at the trajectory's own state there.

    The two runs take different step sequences, and the stiff settler modes are
    stepped over differently by each, so they agree to a tolerance that shrinks
    with ``rtol`` (relative 5e-4 at rtol 1e-6, 2e-5 at 1e-8, on the entries
    above a thousandth of the largest); 1e-4 at rtol 1e-8 leaves a margin."""
    from aquakin.plant.bsm import bsm1_warm_start, build_bsm1, load_bsm1_influent

    plant = build_bsm1(asm1)
    plant.add_influent("influent", load_bsm1_influent("dry", asm1))
    y0 = bsm1_warm_start(plant)
    T = 0.2
    kw = dict(rtol=1e-8, atol=1e-11)
    out = plant.adjoint_trajectory(
        ("tank5", "SNH"), (0.0, T), jnp.array([0.0, 0.1, T]), y0=y0, **kw
    )
    target = plant.state_from_named({"tank5": {"SNH": 1.0}}, base=jnp.zeros_like(y0))

    seg = jax.grad(lambda ya: plant.solve((0.1, T), y0=ya, **kw).state[-1] @ target)(out.states[1])
    scale = float(jnp.max(jnp.abs(seg)))
    assert scale > 0.0
    np.testing.assert_allclose(out.lam[1], seg, rtol=1e-4, atol=1e-3 * scale)
    np.testing.assert_array_equal(out.lam[-1], target)
