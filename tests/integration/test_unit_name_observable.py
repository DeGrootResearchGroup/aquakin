"""An observable naming a catalogue unit reads its outlet, except what the unit
holds only in its headspace (#1611, step 1).

The owner's rule (#1636, fixed by #1694): ``("u", [species])`` reads the unit's
outlet, as ``"u.<port>"`` does, except for a species the unit's declared state
layout holds in one entry, in the ``"gas"`` compartment, carrying that species
alone; that is read from the state, since the liquid outlet carries none of it
(an ADM1 digester's ``S_gas_*``). Each unit kind with one material outlet is
built from its case (:mod:`tests.one_unit_plants`) and solved, and every
species of its stream model read both ways must match, bit for bit. Before the
fix the digester's ``S_gas_*`` read the outlet's 0.

A unit with no outlet (a controller, a sensor) or with several (a clarifier, a
splitter) has no single outlet for its name to stand for, and a unit group (the
zoned activated-sludge tank) is no unit of the plant: its members are
(``plant.list_units()``), so its name names no unit to read.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import PlantObservable
from aquakin.plant.saved.writer import measured_columns
from aquakin.plant.units import DeclaredStateUnit, UnitGroup
from tests.one_unit_plants import (
    CASES,
    build_case,
    catalogue_kinds,
    one_unit_plant,
    stream_model_of,
)

WINDOW = (0.0, 1.0)
SAVED = jnp.asarray([0.5, 1.0])

#: Kinds whose case took over 15 s (17-30 s measured: the digesters and the
#: IFAS film); the rest take 3-15 s.
SLOW = {"digester", "headspace_digester", "ifas"}



def _named_by_one_outlet(kind: str) -> bool:
    """Whether ``kind``'s unit is a unit of the plant with one material outlet."""
    unit = build_case(kind)
    return not isinstance(unit, UnitGroup) and len(unit.output_ports) == 1


SINGLE_OUTLET = [k for k in catalogue_kinds() if k in CASES and _named_by_one_outlet(k)]
KINDS = [pytest.param(k, marks=pytest.mark.slow) if k in SLOW else k for k in SINGLE_OUTLET]


def headspace_entries(unit, species) -> dict:
    """``{species: state entry index}`` of each species ``unit`` holds only in
    its headspace: one entry of its layout carries it, in the ``"gas"``
    compartment, and carries nothing else."""
    if not isinstance(unit, DeclaredStateUnit):
        return {}
    entries = unit.state_layout().entries
    held = {}
    for name in species:
        rows = [k for k, e in enumerate(entries) if name in dict(e.carries)]
        if len(rows) == 1 and entries[rows[0]].compartment == "gas":
            if entries[rows[0]].carries == ((name, 1.0),):
                held[name] = rows[0]
    return held


def test_the_digester_holds_its_gas_only_in_its_headspace():
    """The rule's exception is reached: the ADM1 digester's case holds each
    ``S_gas_*`` in its headspace alone, and is among the kinds tested."""
    unit = build_case("digester")
    held = headspace_entries(unit, stream_model_of(unit, CASES["digester"]).species)
    assert set(held) == {"S_gas_h2", "S_gas_ch4", "S_gas_co2"}
    assert "digester" in SINGLE_OUTLET


@pytest.mark.parametrize("kind", KINDS)
def test_a_unit_s_name_reads_its_outlet_or_its_headspace(kind):
    """Every species read through ``("u", [...])``: the state entry of one the
    unit holds only in its headspace, else the outlet's column."""
    case = one_unit_plant(kind)
    plant, unit = case.plant, case.unit
    species = list(stream_model_of(unit, CASES[kind]).species)
    sol = plant.solve(WINDOW, t_eval=SAVED)
    params = plant.default_parameters()
    columns = measured_columns(plant, sol, [PlantObservable("u", species)], params)
    outlet = np.asarray(plant.stream(sol, case.outlets[0], params).C)
    held = headspace_entries(unit, species)
    state = np.asarray(sol.unit_state("u")) if held else None
    for j, name in enumerate(species):
        expected = state[:, held[name]] if name in held else outlet[:, j]
        np.testing.assert_array_equal(columns[f"u.{name}"], expected, err_msg=name)
    for name in held:
        assert state[-1, held[name]] > 0.0  # the headspace holds the gas
