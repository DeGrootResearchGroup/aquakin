"""The default tolerance of a steady state is per day on every clock (#2016)."""

import inspect

import jax.numpy as jnp
import pytest

import aquakin
from aquakin.integrate.day_tolerance import PerDay, rate_on_clock
from aquakin.plant import Plant


@pytest.mark.parametrize("time_unit, per_day", [("d", 1), ("h", 24), ("min", 1440), ("s", 86400), (None, 1)])
def test_a_default_is_the_same_rate_on_every_clock(time_unit, per_day):
    on_clock = rate_on_clock(PerDay(1e-6), time_unit)
    assert on_clock == 1e-6 / per_day  # on days, the number itself, bit for bit
    assert type(on_clock) is float


def test_a_number_passed_stays_on_the_clock():
    """Also one equal to the default, and an array."""
    assert rate_on_clock(1e-6, "s") == 1e-6
    given = jnp.asarray(1e-6)
    assert rate_on_clock(given, "s") is given


@pytest.mark.parametrize("function, name, shown", [
    (Plant.steady_state, "tol", "PerDay(1e-06)"),
    (Plant.run_to_steady_state, "tol", "PerDay(1e-06)"),
    (Plant.run_to_steady_state, "ss_rtol", "PerDay(0.001)"),
    (Plant.run_to_steady_state, "ss_atol", "PerDay(0.001)"),
    (aquakin.BiofilmReactor.steady_state, "rtol", "PerDay(1e-06)"),
])
def test_the_help_states_the_default_with_its_unit(function, name, shown):
    assert repr(inspect.signature(function).parameters[name].default) == shown
