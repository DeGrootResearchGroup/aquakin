"""The ``precipitation:`` block resolved once (``core/precipitation_plan.py``).

``compile_model`` builds one :class:`PrecipitationPlan` from the
schema-validated block, and both precipitation engines build from it. These
tests pin what the plan holds: the block's settings with the schema's defaults,
each ion and solid at its state index, the distinct ions of the ionic strength,
and the condition fields an engine reads.
"""

from importlib.resources import files

import pytest
import yaml

import aquakin
from aquakin.core.precipitation_plan import PlannedIon, plan_precipitation
from aquakin.schema.model_spec import PrecipitationSpec

_EQ = "precipitation_metal_phosphate_equilibrium"


def _plan(name, **overrides):
    block = yaml.safe_load((files("aquakin.models") / f"{name}.yaml").read_text())
    block = {**block["precipitation"], **overrides}
    net = aquakin.load_model(name)
    validated = PrecipitationSpec.model_validate(block).model_dump()
    return plan_precipitation(validated, net.species_index), net.species_index


def test_plan_resolves_ions_and_solids_to_state_indices():
    plan, si = _plan(_EQ)
    assert [m.name for m in plan.minerals] == ["FePO4", "AlPO4", "FeOH3", "AlOH3"]
    fepo4, _, feoh3, _ = plan.minerals
    assert fepo4.solid == si["X_FePO4"]
    assert fepo4.ions == (
        PlannedIon(si["S_Fe3"], 1000.0, 1, 9.0, None),
        PlannedIon(si["S_PO4"], 1000.0, 1, 9.0, "phosphate"),
    )
    # A pH special has no species, so no state index.
    assert feoh3.ions[1].index == -1 and feoh3.ions[1].fraction == "hydroxide"
    assert plan.of_mode("equilibrium") == plan.minerals
    assert plan.of_mode("kinetic") == ()


def test_plan_carries_the_schema_defaults():
    # The model file sets no order, dH_sp, supersaturation_form or
    # ionic_strength_field: the plan has the schema's values for them.
    plan, _ = _plan(_EQ)
    assert (plan.minerals[0].order, plan.minerals[0].dH_sp) == (1.0, 0.0)
    assert plan.minerals[0].supersaturation_form == "power"
    assert plan.ionic_strength_field is None
    assert (plan.temperature_units, plan.activity_model) == ("kelvin", "davies")
    assert plan.ionic_strength_offset == pytest.approx(0.02)


def test_ionic_strength_ions_count_each_ion_once():
    # S_Fe3 and S_PO4 each appear in two minerals; the hydroxide is a pH special.
    plan, si = _plan(_EQ)
    assert plan.ionic_strength_ions == (
        (si["S_Fe3"], 1000.0, 9.0, None),
        (si["S_PO4"], 1000.0, 9.0, "phosphate"),
        (si["S_Al"], 1000.0, 9.0, None),
    )


@pytest.mark.parametrize(
    "activity_model, expected", [("davies", {"pH", "T", "I_aq"}), ("none", {"pH", "T"})]
)
def test_required_fields_read_the_ionic_strength_only_with_an_activity_model(
    activity_model, expected
):
    plan, _ = _plan(_EQ, ionic_strength_field="I_aq", activity_model=activity_model)
    assert plan.required_fields() == expected
