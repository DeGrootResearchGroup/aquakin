"""A solve crosses a switch of its inputs in a step of its own (#2086, #2101).

A step that ended on the switch saw both sides of it in its error estimate, and
stopped where the jump was large for the tolerance.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._solver import (
    SampledCallable,
    StepTimes,
    landing_controller,
    recording_step_controller,
    sample_times,
    with_jumps,
    with_sample_times,
)
from aquakin.plant import HydraulicDelayUnit, Plant
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.storage import StorageTank
from tests.helpers import constant_feed

ROUTES = {
    "default": {},
    "order 5": {"integrator": aquakin.IntegratorConfig(order=5)},
    "persistent newton": {"integrator": aquakin.IntegratorConfig(persistent_newton=True)},
    "forward_fast": {"forward_fast": True},
}


def _pumped(model, flow, unit, port, **constants):
    """``unit`` fed by a pump whose flow (m³/d) is the expression ``flow``."""
    plant = Plant("p", time_unit="d")
    extra = {"constants": constants} if constants else {}
    plant.add_unit(SetpointSplitter("pump", model, {"on": flow}, remainder_port="rest", **extra))
    plant.add_unit(unit)
    plant.add_influent("feed", constant_feed(model, Q=1000.0, C=(100.0, 2.0)), to="pump")
    plant.connect("pump.on", port)
    return plant


@pytest.mark.parametrize("route", ROUTES.values(), ids=ROUTES)
@pytest.mark.parametrize("times", [(0.0, 5.0, 5.25, 6.0, 8.0), (0.0, 5.0)], ids=["past", "ends on it"])
def test_a_delay_answers_a_flow_that_starts_late(simple_model, route, times):
    """Its flow is ``Q (1 - exp(-(t - 5)/tau))`` once 100 m³/d starts at day 5. Its
    states start at zero, so their tolerance is tiny and no step passed."""
    plant = _pumped(simple_model, "100*step(t-5)", HydraulicDelayUnit("delay", simple_model, tau=0.5), "delay")
    sol = plant.solve((0.0, times[-1]), t_eval=jnp.asarray(times), **route)
    late = np.maximum(np.asarray(times) - 5.0, 0.0)
    np.testing.assert_allclose(sol.stream("delay.out").Q, 100.0 * (1.0 - np.exp(-late / 0.5)), atol=5e-4)


@pytest.mark.parametrize("route", [ROUTES["default"], ROUTES["forward_fast"]], ids=["default", "forward_fast"])
@pytest.mark.parametrize("on, start", [(5.0, 0.0), (0.0, -2.0), (0.0, 0.0)],
                         ids=["day 5", "zero, passed", "zero, at the start"])
@pytest.mark.parametrize("apart", [0.0, 1e-14, 1e-12, 1e-7])
def test_switches_closer_than_a_crossing_all_take_effect(simple_model, route, on, start, apart):
    """A crossing is a share of ``t`` wide: at day 5 the nearer pairs lie within one,
    and at time zero it has no width."""
    unit = HydraulicDelayUnit("delay", simple_model, tau=0.5)
    plant = _pumped(simple_model, f"50*step(t-{on})+50*step(t-{on + apart!r})", unit, "delay")
    times = np.asarray([start, on + 0.25, on + 3.0])
    sol = plant.solve((start, times[-1]), t_eval=jnp.asarray(times), **route)
    late = np.maximum(times - on, 0.0)
    np.testing.assert_allclose(sol.stream("delay.out").Q, 100.0 * (1.0 - np.exp(-late / 0.5)), atol=5e-4)


@pytest.mark.parametrize("route", [ROUTES["default"], ROUTES["forward_fast"]], ids=["default", "forward_fast"])
def test_a_pulsed_flow_delivers_its_whole_volume(simple_model, route):
    """240 m³/d for the first twentieth of each day is 12 m³ a day. Between two
    switches the volume is a straight line, which any step gets exactly; a step
    that saw a switch added up to 1e-3 m³."""
    tank = StorageTank("tank", simple_model, volume=5000.0, initial_fraction=0.01)
    plant = _pumped(simple_model, "240*step(0.05-mod(t,1))", tank, "tank.in")
    days = np.asarray([0.0, 0.5, 5.5, 29.5])
    sol = plant.solve((0.0, 29.5), t_eval=jnp.asarray(days), **route)
    np.testing.assert_allclose(
        sol.unit_state("tank")[:, -1], 50.0 + 12.0 * np.ceil(days), rtol=1e-9)


@pytest.mark.parametrize("mode", ["reverse", "forward"])
def test_derivatives_across_a_switch(simple_model, mode):
    """A tank filled at ``rate`` from day 5 and emptied at 2 m³/d holds
    ``V0 + 2 rate - 14`` at day 7: 2 by the rate, -7 by the release."""
    tank = StorageTank("tank", simple_model, volume=100.0, output_flow=2.0, size_parameters=True)
    plant = _pumped(simple_model, "rate*step(t-5)", tank, "tank.in", rate=10.0)
    p0 = plant.default_parameters()
    at = jnp.asarray([plant.parameter_index("pump.rate"), plant.parameter_index("tank.output_flow")])
    diff = aquakin.DifferentiationConfig()
    if mode == "forward":
        diff = aquakin.DifferentiationConfig(mode="forward", method="through_solve")

    def level(x):
        sol = plant.solve((0.0, 7.0), params=p0.at[at].set(x), t_eval=jnp.asarray([7.0]), diff=diff)
        return sol.unit_state("tank")[-1, -1]

    np.testing.assert_allclose(level(p0[at]), 56.0, rtol=1e-8)
    derivative = jax.grad(level) if mode == "reverse" else jax.jacfwd(level)
    np.testing.assert_allclose(derivative(p0[at]), [2.0, -7.0], rtol=1e-6)


def _steps(rhs, t0, t1, wrap=lambda c: c):
    controller = wrap(recording_step_controller(1e-6, 1e-9, step_ts=sample_times(rhs)))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs), diffrax.Kvaerno3(), t0, t1, None, jnp.asarray([0.0]),
        saveat=diffrax.SaveAt(steps=True), stepsize_controller=controller, max_steps=500)
    n = int(sol.stats["num_accepted_steps"])
    return np.asarray(sol.ts)[:n], np.asarray(sol.ys)[:n, 0]


@pytest.mark.parametrize("t0, t1", [(0.0, 3.0), (1.0, 3.0), (0.0, 1.0), (3.0, 0.0)],
                         ids=["over it", "from it", "up to it", "backwards"])
def test_steps_end_just_before_and_after_a_jump(t0, t1):
    """A jump to 1e6 at 1: the solve ends a step on each side of it, within 1e-13,
    and the integral is exact, whichever way it runs."""
    rhs = SampledCallable(lambda t, y, a: jnp.where(t >= 1.0, 1e6, 0.0) + 0.0 * y,
                          jnp.zeros((0,)), None, jnp.asarray([1.0]))
    ts, ys = _steps(rhs, t0, t1)
    assert ts[-1] == t1
    assert ys[-1] == pytest.approx(1e6 * (max(t1, 1.0) - max(t0, 1.0)), rel=1e-9, abs=1e-5)
    if {t0, t1} == {0.0, 3.0}:
        near = ts[np.abs(ts - 1.0) < 1e-13]
        assert near.size == 2 and (near - 1.0).prod() < 0.0


def test_next_crossing_is_the_first_jump_ahead():
    """Jumps that happen once and those that repeat, taken together; one that is
    not finite (its constant switched it off) is no jump."""
    times = StepTimes(jnp.zeros((0,)), jnp.asarray([[0.25, 1.0], [-jnp.inf, jnp.inf]]),
                      jnp.asarray([-jnp.inf, 2.0, jnp.inf]))
    for t, jump in ((0.0, 0.25), (0.25, 0.25), (0.3, 1.25), (0.9, 1.25), (1.3, 2.0), (2.1, 2.25), (99.8, 100.25)):
        start, end = times.next_crossing(jnp.asarray(t))
        assert float(start) < jump < float(end)
        np.testing.assert_allclose([start, end], jump, rtol=2e-14)
        assert bool(times.next_boundary(start)[1]) and not bool(times.next_boundary(end)[1])
    none = StepTimes(jnp.zeros((0,)), jnp.zeros((0, 2)), jnp.zeros((0,)))
    assert np.isinf(none.next_crossing(jnp.asarray(1.0))[0])


@pytest.mark.parametrize("off", [-5e-13, 5e-13])
def test_a_crossing_covers_the_rounding_of_the_jumps_time(off):
    """The jump to 1e6 is ``off`` from the time given for it, 50 times further than the
    crossing of an exact time reaches. Told so, the solve still crosses it in one step,
    kept beside the jumps and the samples the function had."""
    def f(t, y, a):
        return jnp.where(t >= 1.0 + off, 1e6, 0.0) + 0.0 * y

    jumping = with_jumps(f, jnp.asarray([1.0]), rounding=1e-12)
    assert jumping.repeats is None and jumping.step_ts.shape == (0,)
    rhs = with_sample_times(with_jumps(jumping, jnp.asarray([0.5])), jnp.asarray([2.0]))
    np.testing.assert_array_equal(rhs.jumps, [0.5, 1.0])
    ts, ys = _steps(rhs, 0.0, 3.0)
    near = ts[np.abs(ts - 1.0) < 2e-12]
    np.testing.assert_allclose(near - 1.0, [-1.01e-12, 1.01e-12], rtol=1e-3)
    assert 2.0 in ts
    assert ys[-1] == pytest.approx(2e6, rel=1e-9)
    times = sample_times(rhs)
    assert times.with_times(jnp.asarray([0.1])).jump_rounding == 1e-12


def test_samples_alone_are_landed_on_as_before():
    """A record without a switch gives the solve plain times, bound by diffrax's own
    clipping, so its steps are those it always took."""
    def f(t, y, a):
        return y

    sampled = SampledCallable(f, jnp.asarray([1.0, 2.0]))
    assert sample_times(sampled) is sampled.step_ts
    controller = landing_controller(recording_step_controller(1e-6, 1e-9), sampled.step_ts)
    assert type(controller) is diffrax.ClipStepSizeController
