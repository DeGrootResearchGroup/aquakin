"""A model-file warning is an error in the integration tests.

``tests/integration/conftest.py`` marks every test here with
``filterwarnings("error::aquakin.ModelFileWarning")``, because a test model that
warns on load can take a calculation path the test was not written for and
still pass. Each case below is a model one of the load-time advisories fires
for; the tests check that the guard turns each into an error, and that a test
of the warning itself still sees it as a warning.
"""

import warnings

import pytest

import aquakin
from aquakin.schema.model_spec import SpeciationUnitsWarning
from tests.helpers import write_yaml

_LIMITER = """
model: {name: molar_decay}
species:
  - {name: A, units: mol/L, default_concentration: 1.0e-5, phase: soluble}
  - {name: B, units: mol/L, phase: soluble}
reactions:
  - name: A_to_B
    rate: "k * [A]"
    parameters: {k: {value: 0.1, units: "1/s"}}
    stoichiometry: {A: -1, B: 1}
positivity_limiter: {}
"""

_UNLUMPED_TSS = """
model: {name: tss_toy}
species:
  - {name: XB, units: g_COD/m3, phase: particulate}
  - {name: solids, units: g_TSS/m3, phase: particulate}
parameters: {k: {value: 1.0}}
reactions:
  - {name: growth, rate: "k * [XB]", stoichiometry: {XB: 1, solids: 0.9}}
"""

_PRECIPITATION_SCALE = """
model: {name: scale, version: "1.0", description: "x"}
species: [{name: S_Ca, default_concentration: 1.0, units: "mol/m3", phase: soluble}]
conditions: [{name: T, units: K, default: 298.15}, {name: pH, default: 8.0}]
precipitation:
  minerals:
    - {name: m, pKsp: 8.0, order: 1, ions: [
        {species: S_Ca, molar_mass: 1000, count: 1, charge: 2},
        {count: 2, charge: 1, fraction: hydroxide}]}
parameters: {k: {value: 1.0}}
reactions: [{name: r, rate: "k * [S_Ca]", stoichiometry: {S_Ca: -1.0}}]
"""

# (model, the warning's class, a fragment of its message)
CASES = {
    "limiter": (_LIMITER, aquakin.ModelFileWarning, r"default threshold 0\.001"),
    "unlumped_tss": (_UNLUMPED_TSS, aquakin.ModelFileWarning, r"particulates in a TSS unit"),
    "precipitation_scale": (
        _PRECIPITATION_SCALE,
        SpeciationUnitsWarning,
        r"temperature_units is not given",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_model_file_warning_is_an_error_here(case, tmp_path):
    """Loading the model raises its warning as an exception, of its own class."""
    body, category, message = CASES[case]
    with pytest.raises(category, match=message) as raised:
        aquakin.load_model_from_file(write_yaml(tmp_path, body))
    assert type(raised.value) is category


@pytest.mark.parametrize("case", sorted(CASES))
def test_pytest_warns_still_sees_it_as_a_warning(case, tmp_path):
    """A test of the warning catches it with ``pytest.warns`` and gets the model."""
    body, category, message = CASES[case]
    with pytest.warns(category, match=message) as record:
        model = aquakin.load_model_from_file(write_yaml(tmp_path, body))
    assert [type(w.message) for w in record] == [category]
    first = {"limiter": "A", "unlumped_tss": "XB", "precipitation_scale": "S_Ca"}[case]
    assert model.species_index[first] == 0


@pytest.mark.filterwarnings("ignore::aquakin.ModelFileWarning")
def test_a_tests_own_filterwarnings_mark_takes_precedence(tmp_path):
    """The guard is prepended, so a test that ignores the warning loads the model."""
    with warnings.catch_warnings(record=True) as record:
        model = aquakin.load_model_from_file(write_yaml(tmp_path, _LIMITER))
    assert list(model.species_index) == ["A", "B"]
    assert record == []


def test_every_load_advisory_is_a_model_file_warning():
    """``SpeciationUnitsWarning`` is a ``ModelFileWarning``, which is a ``UserWarning``,
    so a user's existing filter on either keeps working."""
    assert SpeciationUnitsWarning.__mro__[1:3] == (aquakin.ModelFileWarning, UserWarning)
