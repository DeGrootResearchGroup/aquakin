"""Solids declared in moles, which a settler or a thickener reads as g/m3 (#2194).

They cannot be converted without a molar mass, so the solve runs and says so.
"""

import dataclasses
import warnings

import pytest

import aquakin
from aquakin.plant import CSTRUnit, IdealThickener, Plant, TakacsClarifier
from aquakin.plant.a2o import build_a2o

#: g COD per mole of biomass, and the biomass fed, g COD/m3.
COD_PER_MOLE, BIOMASS = 160.0, 3000.0
MESSAGE = "assume species 'XB_H' in 'g/m3', but model 'asm1' declares it in 'mol/m3'"


def _molar(asm1):
    return dataclasses.replace(asm1, species_units={**asm1.species_units, "XB_H": "mol/m3"})


def _thickener(model):
    return IdealThickener("separator", model, target_tss_percent=7.0)


def _settler(model):
    return TakacsClarifier("separator", model, area=10.0, height=4.0, underflow_Q=20.0)


def _plant(model, separator, biomass=BIOMASS):
    plant = Plant("line", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 1.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(separator(model))
    feed = model.influent({"XB_H": biomass, "XI": 1000.0}, Q=100.0, T=293.15)
    plant.add_influent("feed", feed, to="tank.in")
    plant.connect("tank", "separator")
    return plant


def _solids_warnings(run):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in caught if "internals assume" in str(w.message)]


def _solve(plant):
    return lambda: plant.solve(t_span=(0.0, 0.1))


@pytest.mark.parametrize("separator", [_thickener, _settler])
def test_a_solve_warns_with_the_text_of_the_check(asm1, separator):
    plant = _plant(_molar(asm1), separator, BIOMASS / COD_PER_MOLE)
    (message,) = _solids_warnings(_solve(plant))
    assert "unit 'separator'" in message and MESSAGE in message
    (error,) = plant.check().unit_errors
    assert error.detail in message


@pytest.mark.parametrize("separator", [_thickener, _settler])
def test_solids_in_grams_give_no_warning(asm1, separator):
    assert _solids_warnings(_solve(_plant(asm1, separator))) == []


def test_the_thickened_flow_is_the_one_the_warning_is_about(asm1):
    """By hand, 98 % of the solids leave at 7 % (70 000 g/m3): 4.2 m3/d for
    3000 g/m3, and 1.07 when the 18.75 mol/m3 of biomass count as grams."""
    solids = {"grams": 0.75 * (BIOMASS + 1000.0), "moles": 0.75 * (BIOMASS / COD_PER_MOLE + 1000.0)}
    plants = {
        "grams": _plant(asm1, _thickener),
        "moles": _plant(_molar(asm1), _thickener, BIOMASS / COD_PER_MOLE),
    }
    for name, plant in plants.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the one tested above
            solution = plant.solve(t_span=(0.0, 1.0))
        flow = float(plant.stream(solution, "separator.underflow").Q[-1])
        assert flow == pytest.approx(0.98 * 100.0 * solids[name] / 70000.0, rel=1e-3)


def test_iron_solids_in_moles_beside_a_solids_total_give_no_warning():
    """``asm2d_chemp`` declares its precipitates in mol/m3 and counts them in
    its own total, in g/m3, which is what these units read."""
    model = aquakin.load_model("asm2d_chemp")
    plant = build_a2o(model=model)
    assert _solids_warnings(plant.initial_state) == []
    assert plant.check_units().errors == []
    solids = [s for s in model.species if s.startswith("X")]
    thickener = IdealThickener(
        "thickener", model, target_tss_percent=7.0,
        settling_species=solids, tss_species=["XTSS"], tss_factor=1.0,
    )  # fmt: skip
    alone = Plant("alone", time_unit="d")
    alone.add_unit(thickener)
    alone.add_influent("feed", model.influent(Q=1.0, T=293.15), to="thickener")
    assert _solids_warnings(alone.initial_state) == []
    assert alone.check_units().errors == []
