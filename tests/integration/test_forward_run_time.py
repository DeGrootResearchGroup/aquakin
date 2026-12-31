"""A forward run to a steady state may take 1000 days to settle, on any clock (#2243).

One aerated ASM1 tank, started with a trace of nitrifiers that needs about 100 days to
grow, is run on clocks in days, hours, minutes and seconds by ``run_to_steady_state`` and
by the forward run ``steady_state`` falls back on. The reference is the algebraic steady
state of the tank on days, found without either.
"""

import inspect

import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, InfluentSeries, Plant
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.clock_defaults import Days, time_on_clock

CLOCKS = ("d", "h", "min", "s")


def _tank(asm1, time_unit):
    """The tank on ``time_unit`` and its start with 0.01 g/m³ of nitrifiers."""
    plant = Plant("p", time_unit=time_unit)
    plant.add_unit(CSTRUnit(
        name="tank", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15},
        aeration=Aeration(kla=100.0 / per_day_factor(plant), do_sat=8.0)))
    feed = InfluentSeries.constant(asm1, SS=60.0, SNH=30.0, XB_H=10.0, SALK=7.0, Q=100.0)
    plant.add_influent("feed", feed, to="tank.inlet")
    return plant, plant.initial_state().at[asm1.species_index["XB_A"]].set(0.01)


def _run(plant, y0, **options):
    return plant.run_to_steady_state(y0=y0, **options)


def _fallback(plant, y0, tol=1e-6, **options):
    """The forward run of ``steady_state``, its search stopped after one step."""
    return plant.steady_state(y0=y0, max_iter=1, tol=tol, fallback_kwargs=options)


FORWARD = pytest.mark.parametrize("forward", [_run, _fallback], ids=["run", "fallback"])


@pytest.fixture(scope="module")
def settled(asm1):
    """The tank's steady state, from the search alone."""
    plant, _ = _tank(asm1, "d")
    found = plant.steady_state(tol=1e-10, fallback=False)
    assert found.converged and found.method == "ptc"
    return np.asarray(found.state)


@FORWARD
@pytest.mark.parametrize("time_unit", CLOCKS)
def test_the_tank_settles_on_every_clock(asm1, settled, time_unit, forward):
    """``tol`` is a rate per clock unit, so it is given here as 1e-6 per day on each.
    The slowest mode here decays over the residence time of 10 days, so each state ends
    within about 1e-5 of its size, which is its start value where it washes out (the inerts
    are not fed), as the solver measures it."""
    plant, y0 = _tank(asm1, time_unit)
    day = per_day_factor(plant)
    result = forward(plant, y0, tol=1e-6 / day)
    assert result.converged and result.method.endswith("forward")
    assert 42.0 < result.time / day < 1000.0
    size = np.maximum(np.abs(settled), np.abs(np.asarray(y0)))
    np.testing.assert_allclose(np.asarray(result.state) / size, settled / size, rtol=0, atol=1e-4)


@FORWARD
def test_a_max_time_passed_is_on_the_plants_clock(asm1, forward):
    """1000 is 1000 h on an hour clock, the same number as the default's 1000 days."""
    plant, y0 = _tank(asm1, "h")
    result = forward(plant, y0, max_time=1000.0)
    assert not result.converged
    assert result.time == 1000.0


def test_the_default_is_a_thousand_days_on_each_clock():
    default = inspect.signature(Plant.run_to_steady_state).parameters["max_time"].default
    assert repr(default) == "Days(1000)"
    assert [time_on_clock(default, u) for u in CLOCKS] == [1e3, 24e3, 1.44e6, 8.64e7]
    assert time_on_clock(float(default), "h") == 1000.0  # a plain number stays as given
    assert repr(Days(0.5)) == "Days(0.5)"
