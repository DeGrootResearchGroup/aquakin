"""A table of a unit's state names each column for what it holds, for every
unit kind of the catalogue."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, PIController, Plant, Sensor
from aquakin.plant.plant import PlantSolution
from aquakin.plant.unit_group import UnitGroup
from tests.one_unit_plants import catalogue_kinds, one_unit_plant

#: The kinds whose state is something other than their species' concentrations.
OTHER_STATES = {"chlorine_contact", "clarifier", "delay", "pi_controller", "sensor"}


def _solution(kind, clock="d"):
    """A solution whose every state entry holds a value of its own, so a column
    read from the wrong place shows. No solve is needed to name columns."""
    plant = one_unit_plant(kind, clock=clock, sinks=False).plant
    size = plant.initial_state().size
    state = 1.0 + jnp.arange(2.0 * size).reshape(2, size)
    return plant, PlantSolution(t=jnp.array([0.0, 1.0]), state=state, plant=plant)


@pytest.mark.parametrize("kind", catalogue_kinds())
def test_every_column_is_the_state_it_is_headed_with(kind):
    """Against ``named_state``, which names each entry of the flat state."""
    plant, sol = _solution(kind)
    named = plant.named_state(sol.final_state)
    for name, unit in plant.units.items():
        if unit.state_size == 0 and unit.output_ports:
            stream = re.escape(f"plant.stream(sol, '{name}.{unit.output_ports[0]}')")
            with pytest.raises(KeyError, match=f"'{name}' holds no state .*{stream}"):
                sol.to_dataframe(name)
            continue
        df = sol.to_dataframe(name)
        assert bool(len(df.columns)) == bool(unit.state_size)  # no state: an empty table
        for column in df.columns:
            assert df[column].iloc[-1] == named[name][column], (name, column)


def test_the_kinds_whose_state_is_not_concentrations():
    """The list the cases below stand for: a new such kind joins it."""
    found = set()
    for kind in catalogue_kinds():
        one = one_unit_plant(kind, sinks=False)
        if isinstance(one.unit, UnitGroup):
            continue
        if one.unit.state_size and not one.plant._is_concentration_unit(one.unit):
            found.add(kind)
    assert found == OTHER_STATES


def test_a_layered_clarifier_is_tabulated_by_layer():
    """Layer solids, not the soluble species at the same position."""
    plant, sol = _solution("clarifier")
    df = sol.to_dataframe("u")
    assert list(df.columns) == list(plant.state_names()["u"])
    assert df.columns[0].startswith("layer1.")
    assert not {"SI", "SS", "SNH"} & set(df.columns)


@pytest.mark.parametrize("clock", ["d", "h"])
def test_a_delay_is_tabulated_as_loads_on_the_plant_s_clock(clock):
    """A delay's states are concentration times flow, and say so."""
    _, sol = _solution("delay", clock)
    units = sol.to_dataframe("u").attrs["units"]
    assert units["SI"] == f"g_COD/m³·m3/{clock}"
    assert units["Q"] == f"m3/{clock}"
    assert all(unit.endswith(f"m3/{clock}") for unit in units.values()), units
    assert f"SI [g_COD/m³·m3/{clock}]" in sol.to_csv(unit="u").splitlines()[0].split(",")


def test_a_chlorine_tank_is_tabulated_as_its_residual():
    _, sol = _solution("chlorine_contact")
    df = sol.to_dataframe("u")
    assert list(df.columns) == ["residual"]
    assert df.attrs["units"] == {"residual": "g/m3"}
    np.testing.assert_array_equal(df.iloc[:, 0], np.asarray(sol.unit_state("u"))[:, 0])


@pytest.mark.parametrize("kind", sorted(OTHER_STATES))
def test_species_units_are_refused_where_no_column_is_a_species(kind):
    _, sol = _solution(kind)
    with pytest.raises(ValueError, match="holds no species concentrations"):
        sol.to_dataframe("u", units="mg/L")


def test_a_controller_without_a_model_is_tabulated_by_its_state_s_name(asm1):
    """One that controls a sensor's reading has no model of its own."""
    plant = Plant("loop", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}, aeration=Aeration(kla_signal="kla")))
    plant.add_unit(Sensor("probe", model=asm1, measured="SO", signal_name="so", tau=0.01))
    plant.add_unit(PIController(
        "pi", None, None, setpoint=2.0, Kp=25.0, Ti=0.002, Tt=0.001, offset=120.0,
        out_min=0.0, out_max=360.0, signal_name="kla", measured_signal="so"))
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=100.0), to="tank.in")
    plant.connect("tank", "probe")
    size = plant.initial_state().size
    state = jnp.arange(1.0, 2.0 * size + 1.0).reshape(2, size)
    df = PlantSolution(t=jnp.array([0.0, 1.0]), state=state, plant=plant).to_dataframe("pi")
    assert list(df.columns) == ["integral"]
    assert df["integral"].iloc[-1] == plant.named_state(state[-1])["pi"]["integral"]
