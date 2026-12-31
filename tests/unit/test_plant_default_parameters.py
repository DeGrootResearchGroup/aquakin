"""``Plant.default_parameters``: the values a builder or a file sets for the
models' parameters, read by name into the flat vector.

Every solve given no ``params`` reads it, so its cost must not grow with the
number of values set, and an edit of the plant must show in it.
"""

import dataclasses

import numpy as np
import pytest

from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from aquakin.plant.calibrate import _PlantParamNamespace
from tests.helpers import count_calls, single_cstr_plant


def _expected(plant, given):
    """The defaults by name: ``given``, else the models' own, else a tank's own kLa."""
    values = {}
    for unit in plant.units.values():
        model = getattr(unit, "model", None)
        if model is not None:
            own = np.asarray(model.default_parameters())
            values |= {f"{model.name}.{n}": own[i] for n, i in model.param_index.items()}
    return values | given


def _assert_defaults(plant, given):
    got = dict(zip(plant.parameter_names(), np.asarray(plant.default_parameters()), strict=True))
    expected = _expected(plant, given)
    assert {name: got[name] for name in expected} == expected
    return got


@pytest.mark.parametrize("compiled", [False, True])
def test_the_names_are_read_once_whatever_the_number_of_defaults(asm1, monkeypatch, compiled):
    """They were read again for each of BSM1's 19 values, a fifth of a steady state's time."""
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))
    plant = plant.compile() if compiled else plant
    given = {f"asm1.{name}": value for name, value in BSM2_ASM1_PARAMETERS.items()}
    _assert_defaults(plant, given)
    calls = count_calls(monkeypatch, type(plant), "_plant_param_index")
    plant.default_parameters()
    assert len(given) == 19 and len(calls) == 1


def test_an_edit_of_the_plant_shows_in_its_defaults(asm1, simple_model):
    """A setting edited and a unit added after a compile, which the compiled plant does not take."""
    plant = build_bsm1(asm1)
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=18446.0))
    given = {f"asm1.{name}": value for name, value in BSM2_ASM1_PARAMETERS.items()}
    before = plant.compile()
    old = _assert_defaults(before, given)

    plant.units["tank3"].aeration = Aeration(kla=99.0)
    assert _assert_defaults(plant, given)["tank3.kla"] == 99.0
    # A second model's block goes before the settings', so their places move.
    plant.add_unit(CSTRUnit("extra", simple_model, volume=1.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    now = _assert_defaults(plant, given)
    assert now["tank3.kla"] == 99.0
    assert plant.parameter_index("tank3.kla") > before.parameter_index("tank3.kla")
    assert _assert_defaults(before, given) == old != now


def test_a_replaced_model_gives_its_own_values(simple_model):
    """A tank given another model of the same name has that one's values."""
    plant = single_cstr_plant(simple_model)
    name = f"{simple_model.name}.A_to_B.k"
    first = _assert_defaults(plant, {})[name]
    values = np.asarray(simple_model.default_parameters()) * 3.0
    edited = dataclasses.replace(simple_model, _default_parameters=values)
    plant.units["tank"].model = edited
    assert _assert_defaults(plant, {})[name] == 3.0 * first


def test_a_fit_reads_the_names_once(asm1, monkeypatch):
    """They were read again for each parameter: 0.2 s for BSM2's 143."""
    plant = build_bsm1(asm1)
    expected = {name: plant.parameter_index(name) for name in plant.parameter_names()}
    calls = count_calls(monkeypatch, Plant, "_plant_param_index")
    assert _PlantParamNamespace(plant).param_index == expected
    assert len(expected) == 44 and len(calls) == 1
