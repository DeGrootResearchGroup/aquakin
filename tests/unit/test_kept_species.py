"""The names two models share for different things."""

import pytest

import aquakin
from aquakin.plant.kept_species import kept_species_changes


@pytest.mark.parametrize(
    ("old", "new", "names"),
    [
        ("asm1", "asmn_n2o", ["SNO"]),  # nitrate, nitric oxide
        ("asm1", "asm3", ["SALK"]),  # mol/m3, kmol/m3
        ("asm1", "asm3_2step_n2o", ["SNO", "SALK"]),
        ("asm1", "asm1_ammonia_limitation", []),
        ("asm1", "asm1", []),
        ("asm1", "uv_h2o2", []),  # a model with no composition
    ],
)
def test_the_names_that_change_are_listed_with_both_meanings(old, new, names):
    models = aquakin.load_model(old), aquakin.load_model(new)
    found = kept_species_changes(*models)
    assert [f["name"] for f in found] == names
    for f in found:
        for side, model in zip(("old", "new"), models, strict=True):
            assert f[side] == {
                "description": model.species_descriptions[f["name"]],
                "unit": model.species_units[f["name"]],
            }


def test_another_phase_is_another_species(tmp_path):
    """The solids of one model named as the solutes of another."""
    path = tmp_path / "m.yaml"
    path.write_text("model: {name: m, extends: asm1}\nspecies:\n  - {name: SI, phase: particulate}\n")
    found = kept_species_changes(aquakin.load_model("asm1"), aquakin.load_model_from_file(path))
    assert [f["name"] for f in found] == ["SI"]
