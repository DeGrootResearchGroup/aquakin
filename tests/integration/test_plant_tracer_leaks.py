"""A plant keeps no JAX tracer after a traced solve, sensitivity or fit.

A plant caches what it builds (its compiled solves, its state layout). When that
build runs inside a trace -- the first solve under ``jax.jit``, a Jacobian, a
fit's start gradient -- any ``jnp`` value it makes is a tracer of that trace, and
a cache that keeps one carries it into every later trace. There it fails with
an XLA argument-count mismatch that says nothing about the cause: a plant
Gauss-Newton fit with ``method="through_solve"`` once failed that way on every
residual call after the first, because the cached solve closed over a start
time built with ``jnp.asarray`` inside the fit's start-gradient trace.

Each test builds a fresh plant, so the traced call is the one that builds its
caches, runs one traced entry point, then walks everything the plant references
(``tests/tracer_leaks.py``) and requires that none of it is a tracer. A leak
then fails here, at the call that stored it, with the path to the value.
"""

import jax
import jax.numpy as jnp
import pytest

import aquakin
import aquakin.plant.calibrate as plant_cal
from aquakin.plant import HeatBalanceTemperature
from tests.helpers import gauss_newton_through_solve_fit, single_cstr_plant
from tests.tracer_leaks import held_tracers

PARAM = "simple_decay.A_to_B.k"
T_SPAN = (1.0, 20.0)
T_EVAL = jnp.linspace(*T_SPAN, 5)
FORWARD = aquakin.DifferentiationConfig(mode="forward", method="through_solve")


def _plant(model, heat_balance):
    """The one-tank decay plant; with ``heat_balance``, its tank temperature is
    a state, so the plant's temperature block is built too."""
    plant = single_cstr_plant(model)
    if heat_balance:
        plant.set_temperature_model(HeatBalanceTemperature())
    return plant


def _summed_b(plant, params, **solve):
    sol = plant.solve(t_span=T_SPAN, t_eval=T_EVAL, params=params, **solve)
    return jnp.sum(plant.stream(sol, "tank", params).C_named("B"))


#: Each runs the plant under a trace, or runs a call that traces internally.
ENTRY_POINTS = {
    "jit-solve": lambda plant, p: jax.jit(lambda q: _summed_b(plant, q))(p),
    "jacfwd-solve": lambda plant, p: jax.jacfwd(lambda q: _summed_b(plant, q, diff=FORWARD))(p),
    "grad-solve": lambda plant, p: jax.grad(lambda q: _summed_b(plant, q))(p),
    "solve-sensitivity": lambda plant, p: plant.solve_sensitivity(
        p, [PARAM], t_span=T_SPAN, t_eval=T_EVAL
    ),
    # The plant's default atol is scaled off y0, so a solve traced in y0 hands
    # the event segments a traced atol, a runtime argument of the cached segment.
    "jit-events-solve": lambda plant, p: jax.jit(
        lambda y: plant.solve(
            t_span=T_SPAN, t_eval=T_EVAL, params=p, y0=y,
            events=[aquakin.Event(at_times=[5.0])],
        ).state
    )(plant.initial_state()),
    "steady-state": lambda plant, p: plant.steady_state(p),
    "grad-steady-state": lambda plant, p: jax.grad(lambda q: jnp.sum(plant.steady_state(q).state))(p),
}


@pytest.mark.parametrize("heat_balance", [False, True], ids=["algebraic", "heat-balance"])
@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
def test_a_traced_call_leaves_no_tracer_on_the_plant(simple_model, entry, heat_balance):
    plant = _plant(simple_model, heat_balance)
    ENTRY_POINTS[entry](plant, plant.default_parameters())
    assert held_tracers(plant, "plant") == []


class _Captured(Exception):
    """Stops a fit once its objective is built, before any optimizer step."""


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_the_gauss_newton_fit_set_up_leaves_no_tracer_on_the_plant(simple_model, mode, monkeypatch):
    """The fit whose cached solve once kept its start-gradient trace's start
    time: the set-up builds the compiled solve inside that trace."""
    plant, base, t_obs, obs_B, fit = gauss_newton_through_solve_fit(simple_model, mode, PARAM)

    def capture(*args, **kwargs):
        raise _Captured("objective built")

    monkeypatch.setattr(plant_cal, "_run_multistart", capture)
    with pytest.raises(_Captured, match="objective built"):
        plant.calibrate(obs_B, t_obs, [PARAM], params=base, **fit)
    assert held_tracers(plant, "plant") == []
