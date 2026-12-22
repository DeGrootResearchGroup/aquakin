"""Where a project's studies name a species a model edit removes
(``aquakin.study.species_references``), and the worker's save that reads them."""

import shutil
from pathlib import Path

import pytest

from aquakin.plant.model_edit import SpeciesReferenceError, plan_model_save, write_model_save
from aquakin.plant.spec import load_spec_file
from aquakin.study.species_references import study_references
from tests.conftest import FIXTURES
from tests.helpers import serve_lines

BSM1 = Path(__file__).parents[2] / "aquakin" / "projects" / "bsm1"

CHANNELS = """study:
  kind: simulate
  observables:
    - stream: effluent
      channels: [SNH, "N = [SNH] + [SNO]", TSS, "S = [SS]"]
"""

REACTOR = """study:
  kind: fisher
  reactor: {model: ../../models/decay.yaml}
  experiments: [{initial: {A: 1.0, B: 0.5}}]
  observed: [A, B]
  t_obs: [1, 2]
  free: [A_to_B.k]
  sigma: 0.1
"""


def _study(project: Path, name: str, text: str) -> Path:
    folder = project / "studies" / name
    folder.mkdir(parents=True)
    (folder / "study.yaml").write_text(text)
    return folder


@pytest.fixture
def project(tmp_path):
    """The BSM1 project (its dry-weather study reads an influent table and an
    initial state naming every species) with the decay model as a project
    model, and studies of each sort."""
    root = tmp_path / "bsm1"
    shutil.copytree(BSM1, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "models").mkdir()
    shutil.copyfile(FIXTURES / "simple_model.yaml", root / "models" / "decay.yaml")
    _study(root, "channels", CHANNELS)
    _study(root, "frozen", CHANNELS)
    (root / "studies" / "frozen" / "frozen.yaml").write_text("{}\n")
    _study(root, "elsewhere", CHANNELS.replace("study:\n", "study:\n  flowsheet: ../../other.yaml\n"))
    _study(root, "broken", "study: [\n")
    _study(root, "fit", REACTOR)
    _study(root, "fit_shipped", REACTOR.replace("../../models/decay.yaml", "asm1"))
    _study(root, "evaluation", "study:\n  kind: evaluate\n  simulation: steady\n")
    _study(root, "gone", "study:\n  kind: simulate\n  initial_state: gone.yaml\n")
    return root


def test_each_live_study_of_the_flowsheet_that_names_a_removed_species_is_reported(project):
    """A measured channel, a measure expression and the dry-weather study's
    files name SNH; a frozen study, one of another flowsheet, one that cannot
    be read, one that reads another study's results, a file that is not there
    and a reactor study of another model are not read."""
    found = study_references(project, project / "flowsheet.yaml", ["SNH"])
    assert [(r["action"], r["path"], r["message"]) for r in found] == [
        ("block", ["studies", "channels", "study", "observables", 0, "channels", 0],
         "study 'channels': observables.0.channels.0 names SNH"),
        ("block", ["studies", "channels", "study", "observables", 0, "channels", 1],
         "study 'channels': observables.0.channels.1 names SNH"),
        ("block", ["studies", "dry_weather", "study", "influents", "influent"],
         "study 'dry_weather': its file dry_weather.csv names SNH"),
        ("block", ["studies", "dry_weather", "study", "initial_state"],
         "study 'dry_weather': its file steady_state.yaml names SNH"),
    ]
    assert study_references(project, project / "flowsheet.yaml", []) == []
    assert study_references(project / "nothing", project / "flowsheet.yaml", ["SNH"]) == []


def test_a_reactor_study_of_the_edited_model_file_is_read(project):
    found = study_references(
        project, project / "flowsheet.yaml", ["B"], model_file=project / "models" / "decay.yaml"
    )
    assert [r["message"] for r in found] == [
        "study 'fit': experiments.0.initial names B",
        "study 'fit': observed.1 names B",
    ]
    assert study_references(project, project / "flowsheet.yaml", ["B"]) == []


def test_text_that_reads_as_no_measure_names_nothing(project):
    """A description with an ``=`` in it is not a measure expression that reads;
    a study whose own measure does not read is unreadable, so not read at all."""
    (project / "studies" / "channels" / "study.yaml").write_text(
        CHANNELS.replace("study:\n", "study:\n  description: 'SNH = [SNH high'\n")
    )
    found = study_references(project, project / "flowsheet.yaml", ["SNH"])
    assert [r["path"][-1] for r in found if r["path"][1] == "channels"] == [0, 1]
    (project / "studies" / "channels" / "study.yaml").write_text(
        CHANNELS.replace('"S = [SS]"', '"S = [SNH"')
    )
    found = study_references(project, project / "flowsheet.yaml", ["SNH"])
    assert [r for r in found if r["path"][1] == "channels"] == []


def test_a_save_blocked_by_a_study_writes_nothing_and_the_worker_reports_it(project):
    """XND, removed with the reaction that used it, is dropped from the
    flowsheet, but the dry-weather study's files name it: the worker's save
    reports both and refuses."""
    spec_path = project / "flowsheet.yaml"
    edits = {"remove": {"species": ["XND"], "reactions": ["hydrolysis_organic_n"]}}
    before = spec_path.read_bytes()
    planned, refused = serve_lines(
        {"id": 1, "command": "save_model_edits", "spec": load_spec_file(spec_path),
         "path": str(spec_path), "model": "asm1", "edits": edits, "name": "asm1_x",
         "dry_run": True},
        {"id": 2, "command": "save_model_edits", "spec": load_spec_file(spec_path),
         "path": str(spec_path), "model": "asm1", "edits": edits, "name": "asm1_x"},
    )
    actions = [(r["action"], r["path"][0]) for r in planned["result"]["references"]]
    assert ("drop", "units") in actions and ("block", "studies") in actions
    assert refused["ok"] is False and refused["type"] == "SpeciesReferenceError"
    assert "study 'dry_weather': its file dry_weather.csv names XND" in refused["error"]
    assert spec_path.read_bytes() == before
    assert not (project / "models" / "asm1_x.yaml").exists()
    plan = plan_model_save(load_spec_file(spec_path), spec_path, model="asm1", edits=edits,
                           name="asm1_x")
    plan.references += study_references(project, spec_path, ["XND"])
    with pytest.raises(SpeciesReferenceError,
                       match=r"its file steady_state\.yaml names XND"):
        write_model_save(plan)
