"""The validation tests' forward integrator (``plant_steady.ImplicitEuler``)
against ``plant.solve`` and a closed form.

It only supplies the state a full-scale steady-state solve starts from, so it has
to arrive where the plant goes; its accuracy on the way is first order.
"""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import LinAlgWarning

from aquakin.plant import Plant
from aquakin.plant.cstr import Aeration, CSTRUnit
from tests.validation import plantwide_full_scale as fs
from tests.validation.plant_steady import ImplicitEuler

FEED = {"SS": 200.0, "XS": 100.0, "SNH": 30.0, "SALK": 7.0, "XB_H": 20.0, "XB_A": 1.0}


def tank_plant(model, feed, aeration=None):
    """One aerated tank, under oxygen control (a state that is no concentration)
    unless given another ``aeration``, fed at a five-day residence time, long enough to nitrify."""
    plant = Plant("tank", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank", model=model, volume=1000.0, input_port_names=["in"],
            conditions={"T": 293.15}, aeration=aeration or Aeration(do_setpoint=2.0),
        )
    )  # fmt: skip
    plant.add_influent("feed", model.influent(feed, Q=200.0), to="tank.in")
    return plant


@pytest.fixture(scope="module")
def tank(asm1):
    """``tank_plant`` on ``FEED`` and its start."""
    plant = tank_plant(asm1, FEED)
    warm = asm1.concentrations({**FEED, "SO": 2.0, "XB_H": 500.0, "XB_A": 50.0}, base="zero")
    return plant, plant.initial_state(overrides={"tank": warm})


def test_it_agrees_with_plant_solve(tank):
    """The tank after 2 days, mid-transient, and after 200, at rest: within
    the first-order method's 1 % (and 0.02 g/m3) of ``plant.solve`` at 1e-8."""
    plant, y0 = tank
    params = plant.default_parameters()
    run = ImplicitEuler(plant, rtol=1e-4, atol=1e-4)
    exact = plant.solve(t_span=(0.0, 200.0), t_eval=np.array([0.0, 2.0, 200.0]), y0=y0, rtol=1e-8, atol=1e-8)
    concentrations = np.asarray(plant.states_by_unit(np.arange(y0.size))["tank"], dtype=int)
    assert concentrations.size < y0.size  # the controller's state is there, and left out
    for days, expected in zip((2.0, 200.0), np.asarray(exact.state)[1:], strict=True):
        assert not np.allclose(expected, np.asarray(y0), rtol=0.05)  # it moved
        reached = run(params, y0, days)
        np.testing.assert_allclose(
            reached[concentrations], expected[concentrations], rtol=1e-2, atol=2e-2
        )


def test_an_absent_population_stays_absent_and_a_trace_grows(asm1, tank):
    """Nitrifiers at 1e-25 g/m3, the size of a rounding error, stay out of a tank
    fed none; at 1e-10 they take over within 400 days."""
    _, y0 = tank
    plant = tank_plant(asm1, {**FEED, "XB_A": 0.0})
    params = plant.default_parameters()
    run = ImplicitEuler(plant)
    nitrifiers = plant.states_by_unit(np.arange(y0.size))["tank"][asm1.species_index["XB_A"]]
    reached = {}
    for seed in (1e-25, 1e-10):
        start = np.array(y0)
        start[int(nitrifiers)] = seed
        reached[seed] = run(params, start, 400.0)[int(nitrifiers)]
    assert reached[1e-25] == 0.0
    assert reached[1e-10] > 1.0


def test_it_reports_a_run_that_does_not_finish(tank):
    plant, y0 = tank
    with pytest.raises(RuntimeError, match=r"3 steps reached .* of 200 days"):
        ImplicitEuler(plant, max_steps=3)(plant.default_parameters(), y0, 200.0)


def equations(derivative, size):
    """The part of a plant the integrator uses, for ``derivative(y)`` of one tank's ``size`` states."""
    return SimpleNamespace(
        derivative=lambda y, params: derivative(y),
        activated_sludge_reactors=lambda: ["tank"],
        states_by_unit=lambda y: {"tank": y[:size]},
        units={"tank": SimpleNamespace(model=SimpleNamespace(populations=()))},
    )


def test_a_step_whose_newton_iterate_has_no_rate_is_cut():
    """dy/dt = -ln y from 50, in a first step as long as the run: Newton's first
    iterate is negative, where the rate is NaN. The run still reaches y = 1."""
    run = ImplicitEuler(equations(lambda y: -jnp.log(y), 1))
    y = np.array([50.0])
    rate, slope = -np.log(50.0), -1.0 / 50.0
    assert y[0] + 100.0 * rate / (1.0 - 100.0 * slope) < 0.0
    assert run(None, y, 100.0, h=100.0) == pytest.approx([1.0], abs=1e-3)


def test_a_step_with_a_singular_matrix_is_cut():
    """dy/dt = (y0, -y1) in a first step of 1, where I - hJ is exactly singular.
    From y0 = 0 any y0 satisfies its row, but only 0 is the solution."""
    run = ImplicitEuler(equations(lambda y: y * jnp.array([1.0, -1.0]), 2), rtol=1e-4, atol=1e-4)
    with pytest.warns(LinAlgWarning, match="Singular matrix"):
        reached = run(None, np.array([0.0, 1.0]), 1.0, h=1.0)
    assert reached == pytest.approx([0.0, np.exp(-1.0)], abs=1e-2)


def test_other_tolerances_share_the_compiled_plant(tank):
    """The same run as an instance built at those tolerances, not the looser one it
    came from, which it leaves as it was."""
    plant, y0 = tank
    params = plant.default_parameters()
    loose = ImplicitEuler(plant)
    tight = loose.at_tolerances(1e-4, 1e-4)
    assert tight._rhs is loose._rhs and tight._jacobian is loose._jacobian
    assert (loose.rtol, loose.atol) == (1e-2, 1e-1)
    reached = tight(params, y0, 2.0)
    np.testing.assert_array_equal(reached, ImplicitEuler(plant, rtol=1e-4, atol=1e-4)(params, y0, 2.0))
    assert not np.array_equal(reached, loose(params, y0, 2.0))


def test_the_full_scale_balance_closes_at_rest_and_sees_a_loss(asm2d):
    """``fs.imbalances`` over a day of a tank at rest, and of the same day by a run
    that loses 1 % of what the tank holds each quarter."""
    feed = {"SF": 200.0, "XS": 100.0, "SNH4": 30.0, "SPO4": 6.0, "SALK": 0.007, "XH": 20.0, "XAUT": 1.0}
    plant = tank_plant(asm2d, feed, Aeration(kla=120.0, do_sat=8.0, species="SO2"))
    params = plant.default_parameters()
    run = ImplicitEuler(plant).at_tolerances(**fs.PRECISE)
    rest = run(params, plant.initial_state(), 1e4)
    assert max(fs.imbalances(plant, params, rest, run).values()) < fs.BALANCE_TOLERANCE

    def losing(p, y, days):
        return 0.99 * run(p, y, days)

    assert min(fs.imbalances(plant, params, rest, losing).values()) > fs.BALANCE_TOLERANCE
