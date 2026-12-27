"""A plant solve steps onto its influent record's samples.

A record is interpolated between samples, and the step controller sees the
influent only at a step's stages. Once a plant is quiet the step grows, so a
short pulse in the record could fall inside one step with no stage in it: the
error estimate is then zero and the step is accepted, and the pulse is lost.
Every dynamic solve route now ends a step on each sample of a time-varying
record, so the pulse is integrated wherever it lies.

The plant is the one-tank CSTR on ``A -> B`` (``V = 100``, ``Q = 10``,
``k = 0.1``), started empty at its steady state and fed ``A = 1`` for
``WIDTH`` seconds from ``T_PULSE``. With ``lam = Q / V + k`` and ``D = Q / V``,
the tank ``s`` seconds after the pulse ends holds

``A = (D / lam) (1 - exp(-lam WIDTH)) exp(-lam s)``.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate._solver import StepBudgetError, StepTimes
from aquakin.plant import CSTRUnit, Plant
from aquakin.plant.influent import InfluentSeries

T_PULSE = 300.0
WIDTH = 2.0
AFTER = 5.0
T_END = 400.0
T_QUERY = T_PULSE + WIDTH + AFTER
DILUTION = 0.1
K = "simple_decay.A_to_B.k"


def _pulse_value(k):
    """The closed-form ``A(T_QUERY)``, as a function of the rate constant."""
    lam = DILUTION + k
    return DILUTION / lam * (1.0 - jnp.exp(-lam * WIDTH)) * jnp.exp(-lam * AFTER)


@pytest.fixture(scope="module")
def pulse_plant(simple_model):
    """The one-tank plant fed a ``WIDTH``-second pulse of ``A`` at ``T_PULSE``,
    and its empty steady start."""
    plant = Plant("pulse", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=simple_model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
        )
    )
    t = [0.0, T_PULSE, T_PULSE, T_PULSE + WIDTH, T_PULSE + WIDTH, T_END]
    a = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    feed = InfluentSeries(
        t=jnp.asarray(t),
        Q=jnp.full((6,), 10.0),
        C=jnp.asarray([[ai, 0.0] for ai in a]),
        model=simple_model,
    )
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, jnp.zeros(2)


@pytest.mark.parametrize(
    "route",
    [{}, {"forward_fast": True}, {"events": [aquakin.Event(at_times=[350.0])]}],
    ids=["diffrax", "forward_fast", "events"],
)
def test_short_influent_pulse_is_not_stepped_over(pulse_plant, route):
    """Each forward route gives the closed-form response to a 2 s pulse 300 s
    into a quiet run (it used to return 0: the step spanned the pulse)."""
    plant, y0 = pulse_plant
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=y0, **route)
    # An adaptive solve at the default rtol 1e-6, held two decades above it.
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)


def test_stable_adjoint_gradient_through_a_short_pulse(pulse_plant):
    """The default reverse route (the discrete adjoint) steps onto the record's
    samples too: ``d A(T_QUERY) / dk`` matches the closed form."""
    plant, y0 = pulse_plant
    params = plant.default_parameters()
    i = plant.parameter_index(K)

    def response(p):
        sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), params=p, y0=y0)
        return sol.C_named("tank", "A")[0]

    g = jax.grad(response)(params)
    expected = float(jax.grad(_pulse_value)(0.1))
    assert float(response(params)) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)
    assert float(g[i]) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("corrector", ["staggered", "simultaneous"])
def test_sensitivity_through_a_short_pulse(pulse_plant, corrector):
    """``Plant.solve_sensitivity`` steps onto the record's samples with either
    corrector: ``dA(T_QUERY)/dk`` matches the closed form."""
    plant, y0 = pulse_plant
    settings = aquakin.plant.PlantSensitivitySettings(corrector=corrector)
    _, _, S = plant.solve_sensitivity(
        plant.default_parameters(),
        [K],
        t_span=(0.0, T_END),
        t_eval=jnp.asarray([T_QUERY]),
        y0=y0,
        settings=settings,
    )
    expected = float(jax.grad(_pulse_value)(0.1))
    assert float(np.asarray(S)[0, 0, 0]) == pytest.approx(expected, rel=1e-3)


def _kla_pulse_plant(model, source):
    """A tank fed nothing, aerated on ``A`` (saturation 4) with a kLa read
    from the signal bus, which a 2 s pulse of 1 at ``T_PULSE`` drives: played
    back by a ``RecordedSignal`` (``source="recorded"``), or the noise of a
    sensor whose own reading is 0 (it lags a signal held at 0)."""
    from aquakin.plant import (
        Aeration,
        ExpressionController,
        RecordedSignal,
        Sensor,
        SignalRecord,
    )
    from aquakin.plant.noise import NoiseRecord

    plant = Plant("kla_pulse", time_unit="s")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=model,
            volume=100.0,
            input_port_names=["inlet"],
            conditions={"T": 293.15},
            aeration=Aeration(species="A", kla_signal="kla", do_sat=4.0),
        )
    )
    plant.add_influent(
        "feed",
        InfluentSeries(t=jnp.asarray([0.0, T_END]), Q=jnp.full((2,), 10.0),
                       C=jnp.zeros((2, 2)), model=model),
        to="tank.inlet",
    )
    t = [0.0, T_PULSE - 1e-3, T_PULSE, T_PULSE + WIDTH, T_PULSE + WIDTH + 1e-3, T_END]
    value = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    if source == "recorded":
        plant.add_unit(RecordedSignal("log", signal_name="kla", record=SignalRecord(t, value)))
    else:
        plant.add_unit(ExpressionController("zero", signal_name="u", law="0"))
        plant.add_unit(Sensor("probe", measured_signal="u", signal_name="kla", tau=1.0,
                              noise=NoiseRecord(t, value)))
    return plant


@pytest.mark.parametrize("source", ["recorded", "noise"])
def test_a_short_pulse_in_a_unit_record_is_not_stepped_over(simple_model, source):
    """A 2 s kLa pulse 300 s into a quiet run, from a played-back signal or a
    sensor's noise record, raises ``A`` (to about 1.115 five seconds later). It
    used to leave ``A = 0``: the step spanned the pulse. The reference is the
    same solve with its step capped at 0.05 s (``dtmax``, through the solve),
    which resolves the pulse without landing on the samples."""
    plant = _kla_pulse_plant(simple_model, source)
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    window = dict(t_eval=jnp.asarray([T_QUERY]), y0=y0)
    default = plant.solve((0.0, T_END), **window)
    capped = plant.solve(
        (0.0, T_END),
        integrator=aquakin.IntegratorConfig(dtmax=0.05),
        diff=aquakin.DifferentiationConfig(method="through_solve"),
        **window,
    )
    a = float(default.C_named("tank", "A")[0])
    # The ideal 2 s pulse gives 4/1.2 (1 - exp(-2.4)) exp(-1) = 1.115; the
    # record's 1 ms ramps move it in the fourth figure.
    assert a == pytest.approx(1.115, rel=1e-2)
    # Two adaptive solves at rtol 1e-6, held two decades above it.
    assert a == pytest.approx(float(capped.C_named("tank", "A")[0]), rel=1e-4)


def _law_pulse_plant(model, law, constants=None):
    """The aerated tank of :func:`_kla_pulse_plant`, its kLa the value of an
    ``ExpressionController`` law of the clock (a 2 s pulse of 1), which senses
    the tank."""
    from aquakin.plant import Aeration, ExpressionController

    plant = Plant("law_pulse", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15},
                 aeration=Aeration(species="A", kla_signal="kla", do_sat=4.0))
    )
    plant.add_influent(
        "feed",
        InfluentSeries(t=jnp.asarray([0.0, T_END]), Q=jnp.full((2,), 10.0),
                       C=jnp.zeros((2, 2)), model=model),
        to="tank.inlet",
    )
    plant.add_unit(ExpressionController("pulse", model=model, signal_name="kla", law=law,
                                        constants=constants or {}))
    plant.connect("tank.out", "pulse.measured")
    return plant


#: ``A`` 5 s after an ideal 2 s kLa pulse of 1 into the empty tank: it relaxes
#: to the saturation 4 at the rate kLa + D + k = 1.2, then decays at D + k = 0.2.
_LAW_PULSE = 4.0 / 1.2 * (1.0 - np.exp(-1.2 * WIDTH)) * np.exp(-0.2 * AFTER)


@pytest.mark.parametrize(
    "route",
    [{}, {"forward_fast": True}, {"events": [aquakin.Event(at_times=[350.0])]}],
    ids=["diffrax", "forward_fast", "events"],
)
def test_a_step_pulse_in_a_control_law_is_not_stepped_over(simple_model, route):
    """A law ``step(t - 300) - step(t - 302)`` driving the kLa: its switches
    are located as an influent expression's are, so every forward route gives
    the closed-form response. It used to give 0 (#1640)."""
    plant = _law_pulse_plant(simple_model, "step(t - 300) - step(t - 302)")
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=y0, **route)
    # An adaptive solve at the default rtol 1e-6, held two decades above it.
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(_LAW_PULSE, rel=1e-4)


def test_a_control_law_pulse_set_by_a_constant_follows_its_parameter(simple_model):
    """``step(t - t_on) - step(t - t_on - 2)`` with ``t_on`` the plant parameter
    ``pulse.t_on``, moved from 300 to 200: the switch is located where the
    parameter puts it, and a step that reads the state (``step([A] - 1)``) is
    left to the step controller rather than located."""
    plant = _law_pulse_plant(
        simple_model, "(step(t - t_on) - step(t - t_on - 2)) * (1 + 0*step([A] - 1))",
        constants={"t_on": 300.0},
    )
    unit = plant.units["pulse"]
    params = plant.default_parameters().at[plant.parameter_index("pulse.t_on")].set(200.0)
    np.testing.assert_array_equal(
        np.sort(np.asarray(unit.setpoint_switch_times(plant._params_for_unit("pulse", params)))),
        [200.0, 202.0],
    )
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([207.0]), params=params, y0=y0)
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(_LAW_PULSE, rel=1e-4)


# --- a step() in an expression of time -----------------------------------------


def _expression_pulse_plant(model, composition, constants=None):
    """The one-tank plant, empty, fed ``Q = 10`` of a patterned influent whose
    ``A`` is ``composition`` (a 2 s pulse of 1)."""
    from aquakin.plant.influent import InfluentExpression

    plant = Plant("expression_pulse", time_unit="s")
    plant.add_unit(
        CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15})
    )
    feed = InfluentExpression(model, Q=10.0, composition={"A": composition},
                              time_unit="s", constants=constants)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant


@pytest.mark.parametrize(
    "route",
    [{}, {"forward_fast": True}, {"events": [aquakin.Event(at_times=[350.0])]}],
    ids=["diffrax", "forward_fast", "events"],
)
def test_a_step_pulse_in_an_influent_expression_is_not_stepped_over(simple_model, route):
    """``A = step(t - 300) - step(t - 302)``: a 2 s pulse in a pattern, 300 s
    into a quiet run, gives the closed-form response on every forward route.
    It used to give 0: no stage landed in the pulse."""
    plant = _expression_pulse_plant(simple_model, "step(t - 300) - step(t - 302)")
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=jnp.zeros(2), **route)
    # An adaptive solve at the default rtol 1e-6, held two decades above it.
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)


def test_a_step_pulse_set_by_a_constant_follows_its_parameter(simple_model):
    """``step(t - t_on) - step(t - t_on - 2)``: the pulse's start is the plant
    parameter ``feed.t_on``. Moved from its 300 to 200, the switch is located
    where the parameter puts it, and the response 7 s after it is the closed
    form; through the default reverse gradient too (the parameters traced)."""
    plant = _expression_pulse_plant(
        simple_model, "step(t - t_on) - step(t - t_on - 2)", constants={"t_on": 300.0}
    )
    params = plant.default_parameters().at[plant.parameter_index("feed.t_on")].set(200.0)
    i_k = plant.parameter_index(K)

    def response(p):
        sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([207.0]), params=p, y0=jnp.zeros(2))
        return sol.C_named("tank", "A")[0]

    assert float(response(params)) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)
    g = jax.grad(response)(params)
    assert float(g[i_k]) == pytest.approx(float(jax.grad(_pulse_value)(0.1)), rel=1e-3)


def _setpoint_pulse_plant(model):
    """A splitter whose pump to an empty tank runs ``10 (step(t - 300) - step(t -
    302))``: 10 of ``A = 1`` for 2 s, which the tank then holds (no flow out)."""
    from aquakin.plant import SetpointSplitter

    plant = Plant("pumped_pulse", time_unit="s")
    plant.add_unit(
        SetpointSplitter(name="split", model=model,
                         output_port_flows={"dose": "10*(step(t - 300) - step(t - 302))"},
                         remainder_port="rest")
    )
    plant.add_unit(
        CSTRUnit(name="tank", model=model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15})
    )
    plant.connect("split.dose", "tank.inlet")
    plant.add_influent(
        "feed",
        InfluentSeries(t=jnp.asarray([0.0, T_END]), Q=jnp.full((2,), 40.0),
                       C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=model),
        to="split",
    )
    return plant


def test_a_step_pulse_in_a_setpoint_expression_is_not_stepped_over(simple_model):
    """The tank of :func:`_setpoint_pulse_plant` decays after its dose, ``A = (1 -
    exp(-0.2 * 2)) / 2 * exp(-0.1 * 5)`` at 307 s. It used to stay 0."""
    plant = _setpoint_pulse_plant(simple_model)
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=y0)
    expected = 0.5 * (1.0 - np.exp(-0.2 * WIDTH)) * np.exp(-0.1 * AFTER)
    # An adaptive solve at the default rtol 1e-6, held two decades above it.
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(expected, rel=1e-4)


#: Every source of a jump at a time the plant knows, each a pulse of 2 s at 300 s.
_JUMPS = {
    "influent record": lambda model: None,  # the ``pulse_plant`` fixture
    "recorded signal": lambda model: _kla_pulse_plant(model, "recorded"),
    "sensor noise": lambda model: _kla_pulse_plant(model, "noise"),
    "influent step()": lambda model: _expression_pulse_plant(
        model, "step(t - 300) - step(t - 302)"
    ),
    "setpoint step()": _setpoint_pulse_plant,
    "control-law step()": lambda model: _law_pulse_plant(model, "step(t - 300) - step(t - 302)"),
}


@pytest.mark.parametrize("source", _JUMPS)
def test_the_fast_loop_reuses_its_last_slope_across_every_known_jump(
    simple_model, pulse_plant, source
):
    """The fast loop starts a step from the slope the last one ended with. At a
    jump in an input that slope must still be the right-hand side at the step's
    start, so saves just before, during and after the pulse agree with the
    ordinary solve, which has its own stage solve and step control: the states of
    ``forward_fast`` and the sensitivities of the default ``solve_sensitivity``
    (against the simultaneous corrector)."""
    plant = pulse_plant[0] if source == "influent record" else _JUMPS[source](simple_model)
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    params, span = plant.default_parameters(), (0.0, T_END)
    te = jnp.asarray([T_PULSE - 1.0, T_PULSE + 0.5, T_PULSE + WIDTH + 0.01, T_QUERY])

    reference = np.asarray(plant.solve(span, t_eval=te, y0=y0, params=params).state)
    fast = np.asarray(plant.solve(span, t_eval=te, y0=y0, params=params, forward_fast=True).state)
    assert np.abs(reference[1:]).max() > 0.05  # the pulse did reach the tank
    # Two adaptive solves at rtol 1e-6, held two decades above it.
    np.testing.assert_allclose(fast, reference, rtol=1e-4, atol=1e-7)

    by = {
        corrector: np.asarray(plant.solve_sensitivity(
            params, [K], t_span=span, t_eval=te, y0=y0,
            settings=aquakin.plant.PlantSensitivitySettings(corrector=corrector),
        )[2])
        for corrector in ("staggered", "simultaneous")
    }
    assert np.abs(by["simultaneous"]).max() > 0.01
    np.testing.assert_allclose(by["staggered"], by["simultaneous"], rtol=1e-3, atol=1e-6)


def _scheduled_clarifier(asm1, underflow_Q):
    """A Takács clarifier fed 2e4 m³/d of a constant mixed liquor, its
    underflow set by ``underflow_Q`` (a flow or a schedule)."""
    from aquakin.plant.takacs import TakacsClarifier

    plant = Plant("scheduled_settler", time_unit="d")
    plant.add_unit(
        TakacsClarifier(name="s", model=asm1, area=1500.0, height=4.0, underflow_Q=underflow_Q)
    )
    feed = asm1.concentrations(
        {"XB_H": 2000.0, "XS": 500.0, "XI": 1000.0, "SS": 5.0, "SNH": 2.0, "SALK": 5.0, "SI": 30.0}
    )
    plant.add_influent(
        "feed",
        InfluentSeries(t=jnp.asarray([0.0, 20.0]), Q=jnp.full((2,), 2.0e4),
                       C=jnp.stack([feed, feed]), model=asm1),
        to="s",
    )
    return plant


def test_a_scheduled_clarifier_declares_its_break_times(asm1):
    """A Takács clarifier whose underflow is a schedule declares its break
    times as sample times (``SampledInputUnit``), which the plant collects;
    one on a fixed flow declares none. The fast-tier check of the slow value
    test below."""
    from aquakin.plant.schedule import PiecewiseConstantSchedule
    from aquakin.plant.units import SampledInputUnit

    scheduled = _scheduled_clarifier(
        asm1, PiecewiseConstantSchedule([5.0, 5.01], [1.8e4, 1.0e3, 1.8e4])
    )
    assert isinstance(scheduled.units["s"], SampledInputUnit)
    np.testing.assert_array_equal(scheduled.units["s"].input_sample_times(), [5.0, 5.01])
    assert _scheduled_clarifier(asm1, 1.8e4).units["s"].input_sample_times() is None


@pytest.mark.slow
def test_a_short_interval_of_a_clarifier_schedule_is_not_stepped_over(asm1):
    """A Takács underflow schedule that drops the pump from 1.8e4 to 1e3 m³/d
    for 0.01 d at day 5, from the steady state at 1.8e4, moves the layers by
    up to 25 % by day 5.05. The default solve used to step over the interval
    and stay 20 % off; it now matches the solve capped at 0.001 d (``dtmax``,
    through the solve), which resolves the interval without landing on the
    breaks."""
    from aquakin.plant.schedule import PiecewiseConstantSchedule

    y0 = _scheduled_clarifier(asm1, 1.8e4).steady_state().state
    plant = _scheduled_clarifier(
        asm1, PiecewiseConstantSchedule([5.0, 5.01], [1.8e4, 1.0e3, 1.8e4])
    )
    window = dict(t_eval=jnp.asarray([5.05]), y0=y0)
    # The window opens at day 4.9, the plant still at its steady state, so the
    # capped reference takes ~150 steps rather than ~10 000.
    default = np.asarray(plant.solve((4.9, 10.0), **window).state[0])
    capped = np.asarray(
        plant.solve(
            (4.9, 5.05),
            integrator=aquakin.IntegratorConfig(dtmax=0.001),
            diff=aquakin.DifferentiationConfig(method="through_solve"),
            **window,
        ).state[0]
    )
    # The interval is resolved: the state moved well away from the start.
    assert np.max(np.abs(capped - np.asarray(y0)) / (np.abs(np.asarray(y0)) + 1e-6)) > 0.1
    # Two adaptive solves at rtol 1e-6, held a decade or two above it
    # (measured 5e-6 on the solids layers).
    np.testing.assert_allclose(default, capped, rtol=1e-4, atol=1e-6)


# --- a pulse that repeats ----------------------------------------------------
# On for 2 s of every 100 s. The tank forgets a pulse by the next one (its
# slowest rate is 0.2 / s, so e^-20), so 5 s after the pulse at 300 s it holds
# what one pulse alone gives.

_REPEATED = [
    "step(2 - mod(t, 100))",
    "1 - step(mod(t, 100) - 2)",
    "floor(t/100) - floor((t - 2)/100)",
    "step(t - 250)*step(2 - mod(t, 100))",  # with a switch that happens once
]


@pytest.mark.parametrize("text", _REPEATED)
@pytest.mark.parametrize(
    "route",
    [
        {},
        {"forward_fast": True},
        {"events": [aquakin.Event(at_times=[350.0])]},
        # Order 5 lands on the save times too. Its larger steps leave an error near
        # 1e-4 at a jump at the default rtol, which falls with it.
        {"integrator": aquakin.IntegratorConfig(order=5, rtol=1e-8)},
    ],
    ids=["diffrax", "forward_fast", "events", "order5"],
)
def test_a_repeating_pulse_is_not_stepped_over(simple_model, route, text):
    """Only a ``step`` on a straight line in ``t`` was found before a solve, so a
    quiet solve stepped over the pulses of a cycle and gave 0 (#2087)."""
    plant = _expression_pulse_plant(simple_model, text)
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=jnp.zeros(2), **route)
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(float(_pulse_value(0.1)), rel=1e-4)


def test_a_repeating_pulse_in_a_control_law_follows_its_period(simple_model):
    """A cycle of an aeration law, its period the plant parameter ``pulse.P``:
    moved from 100 s to 60 s, the pulse at 300 s is still found, and the default
    reverse gradient, the parameters traced, is the closed form's."""
    plant = _law_pulse_plant(simple_model, "step(2 - mod(t, P))", constants={"P": 100.0})
    params = plant.default_parameters().at[plant.parameter_index("pulse.P")].set(60.0)
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})

    def response(p):
        sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), params=p, y0=y0)
        return sol.C_named("tank", "A")[0]

    def closed(k):
        lam = 1.0 + DILUTION + k
        return 4.0 / lam * (1.0 - jnp.exp(-lam * WIDTH)) * jnp.exp(-(DILUTION + k) * AFTER)

    # What is left of the pulse 60 s before is e^-11.6 of it.
    assert float(response(params)) == pytest.approx(float(closed(0.1)), rel=1e-4)
    g = jax.grad(response)(params)
    assert float(g[plant.parameter_index(K)]) == pytest.approx(float(jax.grad(closed)(0.1)), rel=1e-3)


def test_a_repeating_pulse_in_a_setpoint_is_not_stepped_over(simple_model):
    """A pump that runs for 2 s of every 100 s into a tank with no way out, which
    decays at 0.1 / s: the closed form of the pulse at 300 s."""
    from aquakin.plant import SetpointSplitter

    plant = Plant("pumped_cycle", time_unit="s")
    plant.add_unit(
        SetpointSplitter(name="split", model=simple_model,
                         output_port_flows={"dose": "10*step(2 - mod(t, 100))"},
                         remainder_port="rest")
    )
    plant.add_unit(
        CSTRUnit(name="tank", model=simple_model, volume=100.0, input_port_names=["inlet"],
                 conditions={"T": 293.15})
    )
    plant.connect("split.dose", "tank.inlet")
    plant.add_influent(
        "feed",
        InfluentSeries(t=jnp.asarray([0.0, T_END]), Q=jnp.full((2,), 40.0),
                       C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]), model=simple_model),
        to="split",
    )
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    sol = plant.solve((0.0, T_END), t_eval=jnp.asarray([T_QUERY]), y0=y0)
    # The doses before it add their remains: e^-10 of each, 100 s apart.
    expected = 0.5 * (1.0 - np.exp(-0.2 * WIDTH)) * np.exp(-0.1 * AFTER)
    assert float(sol.C_named("tank", "A")[0]) == pytest.approx(expected, rel=2e-4)


@pytest.mark.parametrize(
    "route",
    [
        {},
        {"forward_fast": True},
        {"events": [aquakin.Event(at_times=[399.0])]},
    ],
    ids=["diffrax", "forward_fast", "events"],
)
def test_a_budget_used_up_by_short_cycles_names_them(simple_model, route):
    """2000 s of a cycle of 1 s, whose size hardly matters, takes a step for each of
    its switches: the error says how many it had passed, not that the plant is stiff."""
    plant = _expression_pulse_plant(simple_model, "1 + 0.0001*step(0.5 - mod(t, 1))")
    y0 = plant.initial_state(overrides={"tank": jnp.zeros(2)})
    integrator = aquakin.IntegratorConfig(max_steps=600)
    with pytest.raises(StepBudgetError, match=r"\(max_steps=600\)") as info:
        plant.solve((0.0, 2000.0), y0=y0, integrator=integrator, **route)
    said = str(info.value)
    passed = int(re.search(r"had passed (\d+) switches of the repeating", said)[1])
    assert 10 < passed < 600 and "stiff transient" not in said


def test_a_reactors_budget_used_up_by_short_cycles_names_them(simple_model):
    reactor = aquakin.DispersedFlowReactor(
        simple_model, aquakin.SpatialConditions.uniform(1, T=293.15), aquakin.AxialGeometry(1.0, 4),
        0.05, dispersion_number=0.1, inlet={"A": "1 + 0.0001*step(0.5 - mod(t, 1))"},
        settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(max_steps=600)),
    )
    with pytest.raises(StepBudgetError, match=r"had passed \d+ switches"):
        reactor.solve(jnp.zeros(2), (0.0, 2000.0))


def test_the_routes_of_a_derivative_name_the_cycles_too(simple_model):
    """The forward sensitivities and the solve the default gradient replays."""
    plant = _expression_pulse_plant(simple_model, "1 + 0.0001*step(0.5 - mod(t, 1))")
    y0, params = plant.initial_state(overrides={"tank": jnp.zeros(2)}), plant.default_parameters()
    integrator = aquakin.IntegratorConfig(max_steps=600)

    def end(p):
        return plant.solve((0.0, 2000.0), params=p, y0=y0, integrator=integrator).state[-1, 0]

    with pytest.raises(StepBudgetError, match=r"had passed \d+ switches"):
        jax.grad(end)(params)
    with pytest.raises(StepBudgetError, match=r"had passed \d+ switches"):
        plant.solve_sensitivity(
            params, [K], t_span=(0.0, 2000.0), y0=y0,
            settings=aquakin.plant.PlantSensitivitySettings(max_steps=600),
        )


def test_a_budget_used_up_otherwise_does_not_blame_a_rare_switch(simple_model):
    """A cycle of 100 s ends few of the steps, so the usual advice stands."""
    plant = _expression_pulse_plant(simple_model, "step(50 - mod(t, 100))")
    with pytest.raises(StepBudgetError, match="stiff transient") as info:
        plant.solve((0.0, T_END), y0=plant.initial_state(),
                    integrator=aquakin.IntegratorConfig(max_steps=30, rtol=1e-10))
    assert "switches" not in str(info.value)


def test_the_switches_a_solve_passed_are_those_of_its_span():
    times = StepTimes(jnp.zeros((0,)), jnp.asarray([[0.5, 1.0], [0.0, 4.0], [-jnp.inf, jnp.inf]]))
    assert float(times.passed(0.0, 8.0)) == 8 + 2
    assert float(times.passed(-3.0, 1.0)) == 4 + 1
    assert float(times.passed(2.0, 2.0)) == 0
