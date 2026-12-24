"""Where a project's studies name a species a model edit removes
(``aquakin.study.species_references``), and the worker's save that reads them."""

import shutil
from pathlib import Path

import pytest

from aquakin.plant import Plant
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


# --- Models that extend the edited one (#1799) --------------------------------

CHAIN = """model: {name: chain}
species:
  - {name: A, units: g/m3, phase: soluble}
  - {name: B, units: g/m3, phase: soluble}
  - {name: D, units: g/m3, phase: soluble}
parameters: {k: {value: 1.0, units: 1/d}, kd: {value: 1.0, units: 1/d}}
expressions: {share: "[B] / (1.0 + [B])"}
reactions:
  - {name: A_to_B, rate: "k * [A]", stoichiometry: {A: -1, B: 1}}
  - {name: D_loss, rate: "kd * [D]", stoichiometry: {D: -1}}
"""
#: Reads B, the species of its base that chain's edit removes.
CHAIN2 = """model: {name: chain2, extends: ./chain.yaml}
species:
  - {name: C, units: g/m3, phase: soluble}
reactions:
  - {name: B_to_C, rate: "k * [B]", stoichiometry: {B: -1, C: 1}}
"""
#: Extends chain through chain2, and removes the reaction that read B.
CHAIN3 = """model: {name: chain3, extends: chain2.yaml}
remove: {reactions: [B_to_C]}
"""
#: Extends chain and names nothing of it, so it loads without B too.
PLAIN = """model: {name: plain, extends: ./chain.yaml}
species:
  - {name: E, units: g/m3, phase: soluble}
"""
SHEET = """format: 2
name: two
options: {time_unit: d}
models:
  chain: {source: models/chain.yaml}
  %(name)s: {source: models/%(name)s.yaml}
units:
  feed: {kind: influent, model: %(name)s, Q: 10.0, composition: {A: 5.0, B: 1.0}}
  tank: {kind: cstr, model: %(name)s, volume: 10.0, input_port_names: [in]}
connections: [feed.out -> tank.in]
"""
#: What removes B from chain, and its reaction's use of it.
NO_B = {"remove": {"species": ["B"], "reactions": ["A_to_B"]}}


def _chains(tmp_path, name, **models) -> Path:
    """A project with ``chain`` and ``models``, whose flowsheet's tank runs ``name``."""
    (tmp_path / "models").mkdir()
    for stem, text in {"chain": CHAIN, **models}.items():
        (tmp_path / "models" / f"{stem}.yaml").write_text(text)
    path = tmp_path / "flowsheet.yaml"
    path.write_text(SHEET % {"name": name})
    return path


def _save(path, edits, **request):
    """The worker's answer to a save of ``edits`` to the project's ``chain``."""
    (answer,) = serve_lines(
        {"id": 1, "command": "save_model_edits", "spec": load_spec_file(path),
         "path": str(path), "model": "chain", "edits": edits, **request}
    )
    return answer


def _blocked(answer) -> list[str]:
    return [r["message"] for r in answer["result"]["references"] if r["action"] == "block"]


def test_an_edit_that_breaks_a_model_extending_it_is_refused(tmp_path):
    """``chain2`` has a reaction on B: a save that removes B from ``chain`` left it,
    and the flowsheet of its tank, unable to load. ``chain3`` extends ``chain``
    through ``chain2`` and removes that reaction, so it would still load."""
    path = _chains(tmp_path, "chain2", chain2=CHAIN2, chain3=CHAIN3)
    before = (tmp_path / "models" / "chain.yaml").read_bytes()
    broken = ("models/chain2.yaml extends the edited model and would no longer load: Reaction "
              "'B_to_C' stoichiometry references undeclared species 'B'")
    (message,) = _blocked(_save(path, NO_B, dry_run=True))
    assert message.startswith(broken)
    refused = _save(path, NO_B)
    assert refused["type"] == "SpeciesReferenceError"
    assert f"the edits break a model that extends this one: {broken}" in refused["error"]
    assert (tmp_path / "models" / "chain.yaml").read_bytes() == before


def test_following_the_refusal_saves_the_edit(tmp_path):
    """With ``chain2``'s reaction on B gone, ``chain`` is saved, and the flowsheet,
    B left out of the influent of ``chain2``, builds."""
    path = _chains(tmp_path, "chain2", chain2=CHAIN2)
    (tmp_path / "models" / "chain2.yaml").write_text(CHAIN2.split("reactions:")[0])
    saved = _save(path, NO_B)
    assert saved["ok"], saved
    assert load_spec_file(path)["units"]["feed"]["composition"] == {"A": 5.0}
    plant = Plant.from_spec(path)
    assert list(plant.units["tank"].model.species) == ["A", "D", "C"]


def test_an_edit_that_breaks_a_derived_model_through_another_is_refused(tmp_path):
    """The lost name need not be a species, nor the base the edited model:
    ``chain4`` extends ``plain``, which extends ``chain``, and its rate reads
    ``chain``'s expression of B, which goes with B; ``chain5`` removes a
    reaction ``chain`` loses."""
    chain4 = """model: {name: chain4, extends: ./plain.yaml}
reactions:
  - {name: D_to_E, rate: "k * share * [D]", stoichiometry: {D: -1, E: 1}}
"""
    chain5 = "model: {name: chain5, extends: ./chain.yaml}\nremove: {reactions: [A_to_B]}\n"
    path = _chains(tmp_path, "plain", plain=PLAIN, chain4=chain4, chain5=chain5)
    messages = _blocked(_save(path, NO_B, dry_run=True))
    assert [m.split(" extends")[0] for m in messages] == ["models/chain4.yaml", "models/chain5.yaml"]
    assert "share" in messages[0] and "A_to_B" in messages[1]


def test_what_uses_a_derived_model_that_still_loads_is_held_to_what_it_loses(tmp_path):
    """``plain`` loses B with ``chain`` and still loads: B is dropped from the
    influent of ``plain``, and a reactor study of ``plain``, or of a file of its
    own that extends ``chain``, that names B blocks the save."""
    path = _chains(tmp_path, "plain", plain=PLAIN)
    fit = REACTOR.replace("../../models/decay.yaml", "../../models/plain.yaml")
    _study(tmp_path, "fit", fit.replace("A_to_B.k", "k"))
    own = _study(tmp_path, "own", REACTOR.replace("../../models/decay.yaml", "./own.yaml"))
    (own / "own.yaml").write_text(PLAIN.replace("./chain", "../../models/chain"))
    answer = _save(path, NO_B, dry_run=True)
    drops = [r["path"] for r in answer["result"]["references"] if r["action"] == "drop"]
    assert drops == [["units", "feed", "composition"]]
    assert _blocked(answer) == [
        "study 'fit': experiments.0.initial names B",
        "study 'fit': observed.1 names B",
        "study 'own': experiments.0.initial names B",
        "study 'own': observed.1 names B",
    ]


def test_a_derived_model_that_keeps_the_species_or_was_broken_blocks_nothing(tmp_path):
    """One that declares B itself keeps it; one that did not load before the edit
    is not broken by it, and a file whose base is missing extends nothing."""
    keeps = CHAIN2.replace("  - {name: C", "  - {name: B, units: g/m3, phase: soluble}\n  - {name: C")
    path = _chains(
        tmp_path, "keeps",
        keeps=keeps.replace("chain2", "keeps"),
        broken=CHAIN2.replace("[B]", "[Z]"),
        lost="model: {name: lost, extends: ./nothing.yaml}\n",
        unmerged="model: {name: unmerged, extends: ./chain.yaml}\nremove: {reactions: [none]}\n",
    )
    assert _save(path, NO_B, dry_run=True)["result"]["references"] == []
    assert _save(path, NO_B)["ok"]
    assert "B" in Plant.from_spec(path).units["tank"].model.species
