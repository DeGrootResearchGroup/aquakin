"""Every plant unit refuses a negative physical quantity (#2046).

A unit's constructor is the one place its limits are stated: an edited unit, a
parameter given to a solve and a fit's bound are all held to it. So a quantity it
does not limit is limited nowhere, and a negative area or viscosity gave a result.
"""

import dataclasses

import pytest

from aquakin.plant import Aeration, CSTRUnit, Plant, SBRPhase
from aquakin.plant.derived import settings
from aquakin.plant.sbr import SBRUnit
from aquakin.plant.settling import InterfaceSettling, LayeredSettling
from tests.integration.test_operating_parameters import (  # noqa: F401  (build: the fixture)
    CASES,
    build,
)

#: The numbers that may be negative, or whose sign another object checks: a gain, an
#: offset, a clock's origin, a reference temperature, a control signal's own range, a
#: model's conditions.
SIGNED = {
    "Kp", "Ti", "Tt", "gain", "kla_offset", "flow_offset", "offset", "out_min", "out_max",
    "level_gain", "output_flow_bias", "cycle_origin", "ref_T", "constants", "conditions",
}


def _accepted_negatives(owner):
    """The settings of ``owner``, and of the setting objects it holds, whose
    constructor takes -1."""
    found = []
    for f in dataclasses.fields(owner):
        if not f.init or f.name in SIGNED:
            continue
        value = getattr(owner, f.name)
        if isinstance(value, Aeration):
            found += _accepted_negatives(value)
        if isinstance(value, dict) and value and all(isinstance(v, float) for v in value.values()):
            changes = {f"{f.name}[{k}]": {**value, k: -1.0} for k in value}
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            changes = {f.name: type(value)(-1)}
        elif value is None and "float" in str(f.type):
            changes = {f.name: -1.0}
        else:
            continue
        for name, change in changes.items():
            try:
                dataclasses.replace(owner, **{f.name: change})
            except (ValueError, TypeError):
                continue
            found.append(f"{type(owner).__name__}.{name}")
    return found


@pytest.mark.parametrize("case_id", CASES)
def test_no_unit_takes_a_negative_quantity(case_id, build):  # noqa: F811  (the fixture)
    for name, unit in build(CASES[case_id]).units.items():
        # A controller's setpoint is in the unit of whatever signal it reads.
        signal = {"PIController.setpoint"}
        assert set(_accepted_negatives(unit)) <= signal, name


@pytest.mark.parametrize("settling", [
    InterfaceSettling(400.0, 200.0), LayeredSettling(400.0, 200.0),
    Aeration(kla=10.0), Aeration(do_setpoint=2.0)], ids=lambda s: type(s).__name__)
def test_no_setting_object_takes_a_negative_quantity(settling):
    assert _accepted_negatives(settling) == []


def test_an_sbr_phase_with_a_negative_kla_is_refused(asm1):
    """A phase of negative kLa was read as an unaerated one, without a word."""
    phases = [SBRPhase("fill", 0.1, feed=True), SBRPhase("react", 0.3, kla=-240.0),
              SBRPhase("decant", 0.1, decant=True)]
    with pytest.raises(ValueError, match=r"react.kla must be >= 0; got -240.0"):
        SBRUnit("sbr", asm1, phases, 1000.0, 5000.0, 5000.0, InterfaceSettling(400.0, 200.0),
                feed="batch", conditions={"T": 293.15})


def test_zero_is_a_quantity(simple_model):
    """A lamp switched off is a plant to compare with, not an error."""
    unit = CASES["uv"].build(simple_model).units["uv"]
    assert settings(dataclasses.replace(unit, intensity=0.0))["intensity"] == 0.0


def test_a_refusal_no_unit_makes_itself_is_the_controllers(asm1):
    """A tank takes an aeration with an integral time of zero, which only the
    controller made from it can refuse."""
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 1000.0, ["in"], conditions={"T": 288.15},
                            aeration=Aeration(do_setpoint=2.0)))
    plant.add_influent("feed", asm1.influent({"SS": 60.0}, Q=1000.0), to="tank.in")
    plant.initial_state()
    plant.units["tank"].aeration = Aeration(do_setpoint=2.0, Ti=0.0)
    with pytest.raises(ValueError, match="PIController 'tank_aeration': Ti must be > 0"):
        plant.initial_state()
