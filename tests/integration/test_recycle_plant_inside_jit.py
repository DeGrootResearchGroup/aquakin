"""A plant with a recycle solved inside ``jax.jit`` over something else (a cost weight).

Its parameters and start are then ordinary values, but JAX traces every operation there,
one on constants too, so the checks before a solve have to be worked out outside the trace,
and nothing the plant keeps may hold a value of it (#1981).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin import IntegratorConfig
from aquakin.plant import CSTRUnit, MixerUnit, Plant, RatioSplitter
from aquakin.plant.errors import WiringError
from aquakin.plant.sensitivity_settings import PlantSensitivitySettings

SPAN = (0.0, 10.0)
COLOURED = IntegratorConfig(colored_jacobian=True)


def _plant(model, back=0.4):
    """A tank whose outlet returns the fraction ``back`` to its inlet."""
    plant = Plant("loop", time_unit="s")
    plant.add_unit(MixerUnit("mix", ["fresh", "back"], model=model))
    plant.add_unit(CSTRUnit("tank", model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", model, {"back": back, "out": 1.0 - back}))
    plant.connect("mix.out", "tank.in")
    plant.connect("tank.out", "split.in")
    plant.connect("split.back", "mix.back")
    plant.add_influent("feed", model.influent({"A": 1.0}, Q=50.0), to="mix.fresh")
    return plant


def _sensitivity(corrector):
    def run(plant, params, y0):
        free = ["simple_decay.A_to_B.k"]
        settings = PlantSensitivitySettings(corrector=corrector)
        return plant.solve_sensitivity(params, free, t_span=SPAN, y0=y0, settings=settings)[2]

    return run


CALLS = {
    "steady state": lambda p, params, y0: p.steady_state(params, y0=y0).state,
    "coloured steady state": lambda p, params, y0: p.steady_state(
        params, y0=y0, colored_jacobian=True).state,
    "solve": lambda p, params, y0: p.solve(SPAN, params=params, y0=y0).state,
    "coloured solve": lambda p, params, y0: p.solve(
        SPAN, params=params, y0=y0, integrator=COLOURED).state,
    "forward_fast": lambda p, params, y0: p.solve(SPAN, params=params, y0=y0, forward_fast=True).state,
    "sensitivity": _sensitivity("simultaneous"),
    "staggered sensitivity": _sensitivity("staggered"),
}


@pytest.mark.parametrize("given", [True, False], ids=["given", "defaults"])
@pytest.mark.parametrize("name", CALLS)
def test_a_solve_inside_jit_gives_what_it_gives_outside(simple_model, name, given):
    """The first call on the plant is the one inside; the plant then solves outside too,
    with the programs and patterns the first call left on it."""
    call, plant, other = CALLS[name], _plant(simple_model), _plant(simple_model)
    params = plant.default_parameters()
    y0 = plant.initial_state() if given else None
    expected = np.asarray(call(other, params, y0))
    inside = jax.jit(lambda weight: weight * call(plant, params, y0))(2.0)
    np.testing.assert_allclose(inside, 2.0 * expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(call(plant, params, y0), expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name", ["steady state", "solve", "sensitivity"])
def test_a_loop_without_an_outlet_is_refused_inside_jit_too(simple_model, name):
    plant = _plant(simple_model, back=1.0)
    params = plant.default_parameters()
    with pytest.raises(WiringError, match="has no outlet"):
        jax.jit(lambda weight: weight * CALLS[name](plant, params, None))(1.0)


def test_a_gradient_by_the_parameters_is_the_same_after_a_solve_inside_jit(simple_model):
    """The traced parameters skip the checks; what the plant kept from the solve inside
    the trace of a weight serves them."""
    plant = _plant(simple_model)
    params, y0 = plant.default_parameters(), plant.initial_state()
    k = plant.parameter_index("simple_decay.A_to_B.k")

    def end(value, on):
        return jnp.sum(on.solve(SPAN, params=params.at[k].set(value), y0=y0).state[-1][:1])

    jax.jit(lambda weight: weight * plant.solve(SPAN, params=params, y0=y0).state)(1.0)
    slope = jax.jit(jax.grad(lambda v: end(v, plant)))(params[k])
    step = 1e-4 * params[k]
    by_steps = (end(params[k] + step, plant) - end(params[k] - step, plant)) / (2 * step)
    np.testing.assert_allclose(slope, by_steps, rtol=1e-4)
