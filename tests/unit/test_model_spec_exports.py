"""``aquakin.schema.model_spec`` keeps the names it had before the
precipitation synthesis and the molar-mass audit moved to
``schema/precipitation.py``.

The list below is every name the module defined before the move except
``_MIN_MASS_MOLAR_MASS``, the audit's threshold, which nothing imported from it.
``_is_power_of_ten`` and ``_units_measure`` stay importable because
``test_speciation_units_audit.py`` imports them from here.
"""

import importlib

import pytest

EXPORTED = [
    "ConditionSpec",
    "GasEntrySpec",
    "GasesSpec",
    "MineralIonSpec",
    "MineralSpec",
    "ModelMeta",
    "ModelSpec",
    "ParameterSpec",
    "PopulationSpec",
    "PositivityLimiterSpec",
    "PrecipitationSpec",
    "PriorSpec",
    "ReactionSpec",
    "SpeciationSpec",
    "SpeciationUnitsWarning",
    "SpeciesSpec",
    "StrongIonSpec",
    "TemperatureCorrectionSpec",
    "TotalSpec",
    "_VALID_TRANSFORMS",
    "_audit_speciation_molar_mass",
    "_check_composition_declared",
    "_check_limiter_species",
    "_check_populations",
    "_is_power_of_ten",
    "_synthesize_precipitation_reactions",
    "_units_measure",
]


@pytest.mark.parametrize("name", EXPORTED)
def test_name_still_importable(name):
    """Each name is an attribute of the module, as ``from ... import`` needs."""
    module = importlib.import_module("aquakin.schema.model_spec")
    assert hasattr(module, name), f"aquakin.schema.model_spec lost {name!r}"
