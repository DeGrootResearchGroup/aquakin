"""A BSM2 flowsheet that aquakin 0.6.0 saved still opens as the same plant.

``tests/fixtures/bsm2_project_0_6_0`` is the flowsheet of 0.6.0's own ``bsm2``
project. Its two interfaces name five nitrogen contents that are no longer
settings (:mod:`aquakin.plant.former_settings`). Never regenerate it with a
later version: it stands for the files users have.
"""

import copy
import warnings

import numpy as np
import pytest

from aquakin.plant import Plant, SpecError, SpecWarning, spec_inputs, write_spec
from aquakin.plant.interfaces import FORMER_NITROGEN_SETTINGS
from aquakin.plant.spec import load_spec_file
from tests.conftest import FIXTURES
from tests.golden_numbers import PROJECTS

SAVED = FIXTURES / "bsm2_project_0_6_0" / "flowsheet.yaml"
FORMER = {"fnaa", "fnxc", "fnbac", "fxni", "fsni_adm"}


def _translators(spec):
    return [c["translator"] for c in spec["connections"] if isinstance(c, dict) and "translator" in c]


def _saved(kind=None, models=None, **change):
    """The saved spec, with settings of one interface or its models changed."""
    spec = copy.deepcopy(load_spec_file(SAVED))
    for translator in _translators(spec):
        if translator["kind"] == kind:
            translator.update(change)
    for name, extra in (models or {}).items():
        spec["models"][name].update(extra)
    return spec


def _open(spec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SpecWarning)  # the shipped adm1 has changed since
        return Plant.from_spec(spec, base_dir=SAVED.parent)


def test_the_saved_flowsheet_names_the_former_settings():
    translators = _translators(load_spec_file(SAVED))
    assert [t["kind"] for t in translators] == list(FORMER_NITROGEN_SETTINGS)
    assert all(set(t) >= FORMER for t in translators)


def test_the_saved_flowsheet_builds_todays_bsm2():
    current = PROJECTS / "bsm2" / "flowsheet.yaml"
    old, new = _open(load_spec_file(SAVED)), Plant.from_spec(current)
    np.testing.assert_array_equal(old.default_parameters(), new.default_parameters())
    a, b = old.to_spec(), new.to_spec()
    assert a["models"].keys() == b["models"].keys()
    # 0.6.0 did not know a plant's design flow, so its file has none and warns of no feed.
    assert a.pop("design_flow") is None and b.pop("design_flow") > 0
    # The two read their model files from their own folders.
    assert {**a, "models": None} == {**b, "models": None}
    assert spec_inputs(SAVED) == spec_inputs(current)


@pytest.mark.parametrize("kind", sorted(FORMER_NITROGEN_SETTINGS))
@pytest.mark.parametrize("name", sorted(FORMER))
def test_a_changed_value_is_refused_by_name(kind, name):
    spec = _saved(kind, **{name: 0.05})
    parameter = FORMER_NITROGEN_SETTINGS[kind][name][1]
    with pytest.raises(SpecError, match=rf"'{name}' is 0.05 here and .* \({parameter}\)") as error:
        _open(spec)
    assert not [other for other in FORMER - {name} if f"'{other}'" in str(error.value)]


@pytest.mark.parametrize(("kind", "name"), [("asm1_to_adm1", "pK_a_ac_base"), ("adm1_to_asm1", "pK_w_base")])
def test_a_changed_pka_that_never_had_an_effect_is_refused_with_its_default(kind, name):
    """The file holds these at their defaults, and opens (above)."""
    with pytest.raises(SpecError, match=rf"{name} has no effect.*restore the default") as error:
        _open(_saved(kind, **{name: 5.5}))
    assert "connections[" in str(error.value)


def test_a_value_that_is_no_number_is_refused():
    with pytest.raises(SpecError, match="'fnaa' is 'x' here"):
        _open(_saved("asm1_to_adm1", fnaa="x"))


def test_the_values_are_compared_with_the_specs_own_parameters():
    """``parameters:`` of a model entry are the plant's defaults, so they are
    what the interface reads, and what a saved value must equal."""
    raised = {"asm1_bsm2": {"parameters": {"i_XB": 0.086}}}
    with pytest.raises(SpecError, match=r"'fnbac' is 0.08 here and 0.086 in the models \(i_XB of ASM1\)"):
        _open(_saved(models=raised))
    _open(_saved("asm1_to_adm1", models=raised, fnbac=0.086))


def test_plain_asm1_is_refused(tmp_path):
    """Its ``i_XB`` is 0.086 and the saved ``fnbac`` 0.08: dropping the setting
    would change the plant."""
    spec = _saved()
    del spec["models"]["asm1_bsm2"]
    spec["models"]["asm1"] = {"source": "shipped"}
    for unit in spec["units"].values():
        if unit.get("model") == "asm1_bsm2":
            unit["model"] = "asm1"
        if (unit.get("reagent") or {}).get("model") == "asm1_bsm2":
            unit["reagent"]["model"] = "asm1"
    with pytest.raises(SpecError, match=r"'fnbac' is 0\.08 here and 0\.086 in the models"):
        _open(spec)


def test_saving_the_file_again_drops_the_settings(tmp_path):
    written = write_spec(load_spec_file(SAVED), tmp_path / "flowsheet.yaml", base_dir=SAVED.parent)
    for spec in (written, load_spec_file(tmp_path / "flowsheet.yaml")):
        assert not [t for t in _translators(spec) if FORMER & set(t)]
    assert spec_inputs(tmp_path / "flowsheet.yaml") == spec_inputs(SAVED)


def test_saving_does_not_drop_a_changed_value(tmp_path):
    """The editor's Save must not lose a value the reader would refuse."""
    path = tmp_path / "flowsheet.yaml"
    with pytest.raises(SpecError, match=r"'fxni' is 0\.05 here"):
        write_spec(_saved("adm1_to_asm1", fxni=0.05), path, base_dir=SAVED.parent)
    assert not path.exists()


def test_a_unit_that_names_no_model_is_what_the_reader_reports():
    """The former settings cannot be compared then, and are not the problem."""
    spec = _saved()
    del spec["units"]["digester"]["model"]
    with pytest.raises(SpecError, match=r"units\.digester: 'model' is required"):
        _open(spec)
