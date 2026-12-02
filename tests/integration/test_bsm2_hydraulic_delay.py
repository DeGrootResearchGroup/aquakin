"""BSM2 influent hydraulic-delay tests.

Covers the :class:`HydraulicDelayUnit` first-order flow/load lag (fast, no plant
solve) and the wired ``build_bsm2(hydraulic_delay=HydraulicDelay())`` plant.
"""

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant.bsm import (
    HydraulicDelay,
    bsm2_constant_influent,
    bsm2_parameters,
    bsm2_warm_start,
    build_bsm2,
)
from aquakin.plant.delay import HydraulicDelayUnit
from aquakin.plant.streams import Stream
from aquakin.plant.units import FlowContext
from tests.helpers import inlet_stream


def _delay(asm1, tau=0.02, Q0=100.0):
    return HydraulicDelayUnit(name="d", model=asm1, tau=tau, initial_flow=Q0,
                              initial_concentrations=asm1.default_concentrations())


# ----- HydraulicDelayUnit (no plant solve) --------------------------------

def test_state_size_and_initial_state(bsm2_asm1):
    d = _delay(bsm2_asm1, Q0=150.0)
    assert d.state_size == bsm2_asm1.n_species + 1
    y0 = d.initial_state()
    assert float(y0[-1]) == pytest.approx(150.0)               # held flow
    # Held loads = Q0 * C0.
    assert jnp.allclose(y0[:-1], 150.0 * bsm2_asm1.default_concentrations())


def test_tau_validation(bsm2_asm1):
    with pytest.raises(ValueError, match="tau must be"):
        HydraulicDelayUnit(name="d", model=bsm2_asm1, tau=0.0)


def test_outputs_are_load_over_flow(bsm2_asm1):
    """The outlet concentration is the held load divided by the held flow."""
    d = _delay(bsm2_asm1, Q0=120.0)
    state = d.initial_state()
    out = d.compute_outputs(0.0, state, inlet_stream(bsm2_asm1, 200.0), None)["out"]
    assert float(out.Q) == pytest.approx(120.0)                # held flow
    assert jnp.allclose(out.C, bsm2_asm1.default_concentrations())  # load/flow = C0


def test_flow_outputs_use_held_flow(bsm2_asm1):
    d = _delay(bsm2_asm1, Q0=137.0)
    state = d.initial_state()
    flows = d.flow_outputs({"in": jnp.asarray(200.0)}, None, FlowContext(state=state))
    assert float(flows["out"]) == pytest.approx(137.0)


@pytest.mark.parametrize("ctx", [None, FlowContext(state=None)])
def test_flow_outputs_without_the_state_names_it(bsm2_asm1, ctx):
    """The outlet flow is the held-flow state; without it the unit says so,
    naming itself, rather than failing on ``None``."""
    d = _delay(bsm2_asm1)
    with pytest.raises(ValueError, match="unit 'd' splits its flow by its own state"):
        d.flow_outputs({"in": jnp.asarray(200.0)}, None, ctx)


def test_inlet_is_a_fixed_point(bsm2_asm1):
    """When the held state matches the inlet (load=Q_in*C_in, flow=Q_in), the
    derivative is zero -- the delay is a pass-through at steady state."""
    d = _delay(bsm2_asm1, Q0=100.0)
    C_in = bsm2_asm1.default_concentrations()
    Q_in = 250.0
    state = jnp.concatenate([Q_in * C_in, jnp.asarray([Q_in])])
    dstate = d.rhs(0.0, state, {"in": Stream(Q=jnp.asarray(Q_in), C=C_in,
                                             model=bsm2_asm1)}, None)
    assert jnp.allclose(dstate, 0.0, atol=1e-9)


def test_first_order_lag_response(bsm2_asm1):
    """Forward-Euler the lag from rest: after one time constant the held flow has
    covered ~1-1/e (~63%) of a step, the first-order signature."""
    d = _delay(bsm2_asm1, tau=0.02, Q0=100.0)
    state = d.initial_state()
    inlet = inlet_stream(bsm2_asm1, 200.0)
    dt = 2e-5
    for _ in range(int(0.02 / dt)):                       # integrate one tau
        state = state + dt * d.rhs(0.0, state, inlet, None)
    Q = float(d.compute_outputs(0.0, state, inlet, None)["out"].Q)
    frac = (Q - 100.0) / (200.0 - 100.0)
    assert frac == pytest.approx(1.0 - 1.0 / jnp.e, abs=0.02)


# ----- Wired BSM2 plant ----------------------------------------------------


@pytest.fixture(scope="module")
def delay_run(bsm2_asm1, adm1):
    plant = build_bsm2(bsm2_asm1, adm1, hydraulic_delay=HydraulicDelay())
    plant.add_influent("feed", bsm2_constant_influent(bsm2_asm1))
    params = bsm2_parameters(bsm2_asm1, adm1)
    y0 = bsm2_warm_start(plant)
    sol = plant.solve((0.0, 80.0), t_eval=jnp.array([0.0, 80.0]),
                      params=params, y0=jnp.asarray(y0),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=600_000))
    return plant, sol, params


def test_delay_is_front_most_unit(delay_run):
    plant, _, _ = delay_run
    assert plant._unit_order[0] == "influent_delay"


def test_plant_finite_and_steady_state_unchanged(delay_run):
    """At steady state the lag is a pass-through, so the activated-sludge state
    matches the no-delay plant and the delayed flow equals the influent."""
    plant, sol, params = delay_run
    assert jnp.all(jnp.isfinite(sol.state))
    assert float(sol.C_named("tank5", "XB_H")[-1]) > 2000.0
    assert float(sol.C_named("tank5", "SNH")[-1]) < 1.0
    out = plant.stream(sol, "influent_delay.out", params)
    from aquakin.plant.bsm.bsm2 import BSM2_Q_REF
    assert float(out.Q[-1]) == pytest.approx(BSM2_Q_REF, rel=1e-4)


def test_grad_through_delay_plant_matches_closed_form(bsm2_asm1):
    """jax.grad flows through a HydraulicDelayUnit solve. Its outlet is the held
    load over the held flow (a 1/Q division) and the lag divides by tau -- exactly
    where a reverse-mode NaN could hide -- so differentiate a short solve w.r.t.
    the initial state (load + flow) and check it against the closed form."""
    import jax

    from aquakin.plant import Plant
    plant = Plant("t", time_unit="d")
    plant.add_unit(HydraulicDelayUnit(
        name="d", model=bsm2_asm1, tau=0.02, initial_flow=100.0,
        initial_concentrations=bsm2_asm1.default_concentrations()))
    plant.add_influent("feed", bsm2_asm1.influent({"SS": 60.0}, Q=150.0), to="d.in")
    y0 = plant.initial_state()

    def loss(y0_):
        # jax_adjoint (reverse-mode through the solve) suits a small non-stiff
        # delay plant and exercises the load/flow (1/Q) reverse division.
        # (stable_adjoint w.r.t. y0 currently leaks a tracer -- issue #420.)
        sol = plant.solve((0.0, 0.2), t_eval=jnp.array([0.2]), y0=y0_,
                          diff=aquakin.DifferentiationConfig(
                              mode="reverse", method="through_solve"))
        return jnp.sum(sol.state)

    g = jax.grad(loss)(y0)
    assert jnp.all(jnp.isfinite(g))
    # The lag is linear, d(state)/dt = (inlet - state) / tau, so every held
    # component forgets its initial value as exp(-t / tau) and the gradient of
    # the summed state is exp(-0.2 / 0.02) = exp(-10) in every component. The
    # sensitivity starts at 1, so the solve's error is absolute on that scale.
    assert jnp.allclose(g, jnp.exp(-10.0), rtol=0.0, atol=1e-6)
