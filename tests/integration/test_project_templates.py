"""Project templates: the example projects shipped in ``aquakin/projects``,
listed from their folders and copied into a user's folder without writing over
anything there."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from aquakin.study import (
    StudyError,
    check_study,
    new_project,
    project_templates,
    read_named_values,
    run_study,
)

#: The recorded numbers of the benchmark plants.
GOLDEN = Path(__file__).parents[1] / "golden"

#: The templates, read straight from the package's folders.
TEMPLATES = Path(__file__).parents[2] / "aquakin" / "projects"


def _files_on_disk(template: str) -> list[str]:
    """Every file of a template folder, as a project path."""
    folder = TEMPLATES / template
    return sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


def test_the_templates_are_the_package_folders_holding_a_flowsheet():
    listed = project_templates()
    folders = sorted(p.parent.name for p in TEMPLATES.glob("*/flowsheet.yaml"))
    assert [t["name"] for t in listed] == folders == ["bsm1", "bsm2"]
    for template in listed:
        spec = yaml.safe_load((TEMPLATES / template["name"] / "flowsheet.yaml").read_text())
        assert template["plant"] == spec["name"]
        assert template["models"] == list(spec["models"])
        assert template["units"] == len(spec["units"])
        assert sorted(template["files"]) == _files_on_disk(template["name"])
    bsm2 = listed[1]
    assert bsm2["models"] == ["asm1_bsm2", "adm1"] and "models/asm1_bsm2.yaml" in bsm2["files"]
    for template in listed:
        dry, steady = template["studies"]
        assert steady["name"] == "steady" and steady["kind"] == "simulate"
        assert steady["description"].startswith("The plant's steady state")
        assert dry["name"] == "dry_weather" and dry["kind"] == "simulate"
        assert dry["description"].startswith("Two weeks of dry weather")


@pytest.mark.parametrize("template", ["bsm1", "bsm2"])
def test_a_new_project_is_the_template_copied_and_its_studies_check_clean(template, tmp_path):
    """Each file is copied byte for byte, and the copied study reads its
    flowsheet and models from the new folder: it has not been run and nothing
    it reads is missing."""
    folder = tmp_path / "plant"
    made = new_project(folder, template)
    assert made == {
        "project": str(folder),
        "flowsheet": str(folder / "flowsheet.yaml"),
        "files": _files_on_disk(template),
        "studies": [str(folder / "studies" / s) for s in ("dry_weather", "steady")],
    }
    for path in made["files"]:
        assert (folder / path).read_bytes() == (TEMPLATES / template / path).read_bytes()
    for study in made["studies"]:
        status = check_study(study)
        assert status.state == "not run" and status.reasons == []


def test_a_new_project_goes_into_a_folder_with_other_files(tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    new_project(tmp_path, "bsm1")
    assert (tmp_path / "notes.txt").read_text() == "mine"
    assert (tmp_path / "flowsheet.yaml").is_file()


def test_a_folder_holding_a_templates_file_or_study_is_refused_and_left_alone(tmp_path):
    (tmp_path / "flowsheet.yaml").write_text("my own plant")
    (tmp_path / "studies" / "steady").mkdir(parents=True)
    (tmp_path / "studies" / "steady" / "study.yaml").write_text("my own study")
    with pytest.raises(
        StudyError,
        match=r"already holds studies/steady, flowsheet\.yaml: start the bsm2 project in an "
        r"empty folder, or one without these$",
    ):
        new_project(tmp_path, "bsm2")
    assert (tmp_path / "flowsheet.yaml").read_text() == "my own plant"
    assert (tmp_path / "studies" / "steady" / "study.yaml").read_text() == "my own study"
    assert not (tmp_path / "models").exists()
    # Following the advice: an empty folder.
    made = new_project(tmp_path / "empty", "bsm2")
    assert (
        Path(made["flowsheet"]).read_bytes() == (TEMPLATES / "bsm2" / "flowsheet.yaml").read_bytes()
    )


def test_an_unknown_template_or_a_file_for_a_folder_is_refused(tmp_path):
    with pytest.raises(StudyError, match="no template 'bsm3': the templates are bsm1, bsm2"):
        new_project(tmp_path, "bsm3")
    (tmp_path / "plant").write_text("")
    with pytest.raises(StudyError, match="plant is a file: a project is a folder"):
        new_project(tmp_path / "plant", "bsm1")


@pytest.mark.slow
def test_the_bsm1_templates_steady_study_runs_to_the_recorded_benchmark_steady_state(tmp_path):
    """The copied study runs at once, and the state it ends in is the BSM1
    steady state recorded from ``build_bsm1`` (``tests/golden/bsm1.json``),
    unit by unit. The two steady solves start from different states, so they
    agree to the solver's convergence, not bit for bit."""
    new_project(tmp_path, "bsm1")
    run_study(tmp_path / "studies" / "steady")
    assert check_study(tmp_path / "studies" / "steady").state == "fresh"
    final = read_named_values(tmp_path / "studies" / "steady" / "results" / "final_state.yaml")
    recorded = json.loads((GOLDEN / "bsm1.json").read_text())["steady"]
    assert set(final) == set(recorded)
    for unit, states in recorded.items():
        names = list(states)
        np.testing.assert_allclose(
            [final[unit][n] for n in names], [states[n] for n in names], rtol=1e-6, atol=1e-9
        )


def test_a_template_lists_and_copies_only_its_flowsheet_models_and_studies(tmp_path, monkeypatch):
    """A template is read from whatever folder holds it: hidden and private
    files are not part of it, a study folder without a study file is not a
    study, and a template may have no studies at all."""
    import aquakin.study.templates as templates

    root = tmp_path / "templates"
    bare = root / "bare"
    (bare / "studies" / "notes").mkdir(parents=True)
    (bare / "flowsheet.yaml").write_text("name: Bare plant\nmodels: {asm1: asm1}\nunits: {}\n")
    (bare / ".DS_Store").write_text("")
    (bare / "__pycache__").mkdir()
    (bare / "studies" / "notes" / "readme.txt").write_text("not a study")
    (root / "no_flowsheet").mkdir()
    monkeypatch.setattr(templates, "files", lambda _package: root)

    assert project_templates() == [
        {
            "name": "bare",
            "plant": "Bare plant",
            "models": ["asm1"],
            "units": 0,
            "studies": [],
            "files": ["flowsheet.yaml", "studies/notes/readme.txt"],
        }
    ]
    made = new_project(tmp_path / "plant", "bare")
    assert made["studies"] == [] and made["files"] == ["flowsheet.yaml", "studies/notes/readme.txt"]
    assert not (tmp_path / "plant" / ".DS_Store").exists()
    (root / "bare" / "studies" / "notes" / "readme.txt").unlink()
    (root / "bare" / "studies" / "notes").rmdir()
    (root / "bare" / "studies").rmdir()
    assert project_templates()[0]["studies"] == []


@pytest.mark.parametrize("template", ["bsm1", "bsm2"])
def test_the_dry_weather_table_is_the_benchmarks_dry_influent(template):
    """The table the dry-weather study feeds is the shipped BSM dry-weather
    influent, number for number (BSM2's temperature in kelvin, as an influent
    table holds it, where the package file holds °C)."""
    import aquakin
    from aquakin.plant.bsm import bsm2_asm1_model
    from aquakin.plant.influent import load_bsm1_influent, load_bsm2_influent, read_influent_table

    if template == "bsm1":
        want = load_bsm1_influent("dry", aquakin.load_model("asm1"))
    else:
        want = load_bsm2_influent("dry", bsm2_asm1_model())
    got = read_influent_table(
        TEMPLATES / template / "studies" / "dry_weather" / "dry_weather.csv", want.model
    )
    for field in ("t", "Q", "C"):
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field))
    if template == "bsm1":
        assert got.T is None
    else:
        np.testing.assert_array_equal(got.T, want.T)
        assert float(np.min(got.T)) > 284.0 and float(np.max(got.T)) < 292.0


@pytest.mark.parametrize("template", ["bsm1", "bsm2"])
def test_the_dry_weather_study_starts_from_the_recorded_steady_state(template):
    """Its initial state is the benchmark's steady state under the constant
    average influent, as recorded from the builders (``tests/golden``), which
    the steady study reaches; two steady solves from different starts agree to
    the solver's convergence, not bit for bit."""
    start = read_named_values(
        TEMPLATES / template / "studies" / "dry_weather" / "steady_state.yaml"
    )
    recorded = json.loads((GOLDEN / f"{template}.json").read_text())["steady"]
    assert set(start) == set(recorded)
    for unit, states in recorded.items():
        names = list(states)
        np.testing.assert_allclose(
            [start[unit][n] for n in names], [states[n] for n in names], rtol=1e-6, atol=1e-9
        )


@pytest.mark.slow
def test_the_bsm1_templates_dry_weather_study_runs_on_its_table(tmp_path):
    """The copied study runs at once: it starts from its steady state, and the
    influent it saved is the table's at every saved time."""
    import aquakin
    from aquakin.plant.influent import read_influent_table
    from aquakin.study import read_results

    new_project(tmp_path, "bsm1")
    folder = tmp_path / "studies" / "dry_weather"
    run_study(folder)
    assert check_study(folder).state == "fresh"
    table = read_influent_table(folder / "dry_weather.csv", aquakin.load_model("asm1"))
    saved = read_results(folder, "streams", columns=["influent.Q", "influent.SNH"])
    t = np.asarray(saved["t"])
    assert t[0] == 0.0 and t[-1] == 14.0 and len(t) == 1345
    # The saved times fall on the table's (every 15 minutes), so no interpolation.
    np.testing.assert_allclose(
        saved["columns"]["influent.Q"], np.interp(t, table.t, table.Q), rtol=1e-12
    )
    snh = table.C[:, table.model.species_index["SNH"]]
    np.testing.assert_allclose(
        saved["columns"]["influent.SNH"], np.interp(t, table.t, snh), rtol=1e-12
    )
    start = read_named_values(folder / "steady_state.yaml")
    states = read_results(folder, "states/tank5", columns=["tank5.SNH"])
    assert states["columns"]["tank5.SNH"][0] == start["tank5"]["SNH"]
