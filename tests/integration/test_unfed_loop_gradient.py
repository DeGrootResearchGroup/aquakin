"""The derivative of a recycle loop that no water enters (#2149).

A loop whose only feed is closed, or comes through a delay that starts empty, runs at
exactly the flow its pumps ask for. Computed, the flow can come out a round-off short
of it. Read as a shortage, that returns every outlet to the loop, and the equation of
the recycle flows is singular. Which settings round that way depends on the machine,
so the loops here are tried at many.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    HydraulicDelayUnit,
    IdealClarifier,
    MBRUnit,
    MixerUnit,
    Plant,
    RatioSplitter,
    SetpointSplitter,
)
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.streams import Stream
from tests.finite_difference import central_fd

T20 = {"T": 293.15}

#: Units that pump a set flow back and pass the rest on: how each is built, its outlets
#: (pumped, the rest) and its pump's setting.
PUMPED = {
    "underflow": (lambda m: IdealClarifier("u", m, underflow_Q=500.0, particulate_species=[]),
                  "underflow", "overflow", "underflow_Q"),
    "overflow": (lambda m: IdealClarifier("u", m, overflow_Q=500.0, particulate_species=[]),
                 "overflow", "underflow", "overflow_Q"),
    "splitter": (lambda m: SetpointSplitter("u", m, {"back": 500.0}, "out"), "back", "out", "back"),
    "mbr": (lambda m: MBRUnit("u", m, 100.0, waste_flow=500.0, conditions=T20,
                              particulate_species=["B"]), "waste", "permeate", "waste_flow"),
}


def _loop(model, kind, delayed=True, fed=0.0):
    """``feed -> mix -> tank -> half back to mix, half to the unit``, which pumps back
    to the mixer too. The feed passes a delay first, or is direct; ``fed`` is what it
    brings to the loop at the start, held in the delay or as its own flow."""
    build, back, _, _ = PUMPED[kind]
    unit = build(model)
    plant = Plant("loop", time_unit="s")
    plant.add_unit(MixerUnit("mix", ["fresh", "side", "pumped"], model))
    plant.add_unit(CSTRUnit("tank", model, 400.0, ["in"], conditions=T20))
    plant.add_unit(RatioSplitter("split", model, {"side": 0.5, "on": 0.5}))
    plant.add_unit(unit)
    feed = InfluentSeries.constant(model, {"A": 1.0}, Q=1000.0 if delayed else fed)
    if delayed:
        plant.add_unit(HydraulicDelayUnit("delay", model, tau=0.1, initial_flow=fed))
        plant.add_influent("feed", feed, to="delay.in")
        plant.connect("delay", "mix.fresh")
    else:
        plant.add_influent("feed", feed, to="mix.fresh")
    plant.connect("mix", "tank.in")
    plant.connect("tank", "split.in")
    plant.connect("split.side", "mix.side")
    plant.connect("split.on", f"u.{unit.input_ports[0]}")
    plant.connect(f"u.{back}", "mix.pumped")
    return plant


def _settings(plant, kind, n):
    """The plant's parameters at ``n`` random recycle shares and pump flows."""
    names, base = plant.parameter_names(), np.asarray(plant.default_parameters())
    rng = np.random.default_rng(0)
    out = np.tile(base, (n, 1))
    out[:, names.index("split.side")] = rng.uniform(0.05, 0.9, n)
    out[:, names.index(f"u.{PUMPED[kind][3]}")] = rng.uniform(100.0, 900.0, n)
    return jnp.asarray(out)


@pytest.mark.parametrize("kind", PUMPED)
@pytest.mark.parametrize("delayed", [True, False], ids=["empty delay", "closed feed"])
def test_the_rates_derivative_at_no_inflow_is_the_one_from_a_little(kind, delayed, simple_model):
    """At 200 settings, the Jacobian of the right-hand side is that of the loop fed
    a millionth of what its pumps move."""
    found = []
    for fed in (0.0, 1e-4):
        plant = _loop(simple_model, kind, delayed, fed)
        y0, settings = plant.initial_state(), _settings(plant, kind, 200)

        def rates(y, params, plant=plant):
            return plant._rhs(jnp.asarray(0.0), y, params)

        jac = np.asarray(jax.jit(jax.vmap(jax.jacfwd(rates), (None, 0)))(y0, settings))
        # A delay that passes no water passes none of the load it holds, so the
        # derivative by that load is its own; the loads come first in the state.
        found.append(jac[:, :, simple_model.n_species if delayed else 0 :])
    none, little = found
    np.testing.assert_allclose(none, little, rtol=0, atol=1e-5)


def test_the_gradient_of_a_solve_from_an_empty_delay_matches_finite_differences(simple_model):
    """At 40 settings, by the recycle share, the pump and the rate constant. (The
    reverse pass takes most of the time to compile.)"""
    plant = _loop(simple_model, "underflow")
    y0, settings = plant.initial_state(), _settings(plant, "underflow", 40)
    config = aquakin.IntegratorConfig(rtol=1e-8, atol=1e-10)

    def held(params):
        sol = plant.solve((0.0, 0.2), y0=y0, params=params, t_eval=jnp.asarray([0.2]),
                          integrator=config)
        return sol.C_named("tank", "B")[-1]

    names, value, grad = plant.parameter_names(), jax.jit(held), jax.jit(jax.grad(held))
    found = np.asarray([grad(p) for p in settings])
    assert np.isfinite(found).all()
    for name in ("u.underflow_Q", "split.side", "simple_decay.A_to_B.k"):
        j = names.index(name)
        for params, got in zip(settings[::10], found[::10, j], strict=True):
            assert got == pytest.approx(central_fd(value, params, j, 1e-3), rel=1e-5, abs=1e-9), name


@pytest.mark.parametrize("kind", PUMPED)
def test_a_shortage_of_round_off_is_a_tie_and_a_real_one_is_not(kind, simple_model):
    """The outlets' values are those of the limited pump either side; their derivative
    by the inflow is the full pump's down to round-off, then the starved one's."""
    build, pumped, rest, _ = PUMPED[kind]
    unit = build(simple_model)
    params = jnp.concatenate(
        [simple_model.default_parameters(), jnp.asarray(unit.flow_param_defaults())])
    y, C = unit.initial_state(), simple_model.default_concentrations()

    def flows(Q):
        feed = {unit.input_ports[0]: Stream(Q=Q, C=C, model=simple_model)}
        out = unit.compute_outputs(jnp.asarray(0.0), y, feed, params)
        return jnp.stack([out[pumped].Q, out[rest].Q])

    for share, want in ((1e-3, [0.0, 1.0]), (0.0, [0.0, 1.0]), (-1e-13, [0.0, 1.0]),
                        (-1e-9, [1.0, 0.0]), (-1e-3, [1.0, 0.0])):
        Q = 500.0 * (1.0 + share)
        np.testing.assert_allclose(flows(Q), [min(Q, 500.0), max(Q - 500.0, 0.0)], rtol=1e-15)
        for slope in (jax.jacfwd(flows)(Q), jax.jacrev(flows)(Q)):
            np.testing.assert_allclose(slope, want, atol=1e-12, err_msg=f"{share}")
