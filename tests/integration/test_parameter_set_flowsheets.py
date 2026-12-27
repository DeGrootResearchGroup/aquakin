"""A published parameter set in a flowsheet file and in a study: read, written,
frozen, and counted in what makes a result stale."""

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
from aquakin.plant.model_edit import ModelEditError, save_model_edits
from aquakin.plant.spec import (
    SpecError,
    load_spec_file,
    spec_changes,
    spec_fingerprint,
    spec_inputs,
    write_spec,
)
from aquakin.schema import loader
from aquakin.schema.parameter_sets import find_parameter_set
from aquakin.study import (
    StudyError,
    check_study,
    freeze_study,
    read_named_values,
    run_study,
)
from tests.helpers import write_study

FEED = {"SS": 60.0, "SNH4": 25.0, "XH": 30.0, "SALK": 0.005}


def _tank(model):
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 1000.0, ["in"], conditions={"T": 288.15}))
    plant.add_influent("feed", InfluentSeries.constant(model, Q=2000.0, **FEED), to="tank.in")
    return plant


@pytest.fixture
def flowsheet(asm3_koch, tmp_path):
    """A project whose flowsheet runs shipped ``asm3`` with Koch's set at 15 degC."""
    path = tmp_path / "project" / "flowsheet.yaml"
    _tank(asm3_koch).to_spec(path)
    return path


def _derivative(plant):
    return np.asarray(plant.derivative(plant.initial_state()))


def _without_the_set(spec):
    ref = {k: v for k, v in spec["models"]["asm3"].items() if k not in ("parameter_set", "sha256")}
    return {**spec, "models": {"asm3": ref}}


# --- the flowsheet file ------------------------------------------------------


def test_a_flowsheet_names_the_set_and_rebuilds_the_same_plant(asm3_koch, flowsheet):
    """The temperature factors come back too: the tank runs at 15 degC, where
    Koch's and the shipped ones differ."""
    written = yaml.safe_load(flowsheet.read_text())
    assert written["models"]["asm3"] == {
        "source": "shipped",
        "sha256": asm3_koch._aquakin_source.fingerprint,
        "parameter_set": "koch_2000",
    }
    rebuilt = Plant.from_spec(flowsheet)
    np.testing.assert_array_equal(_derivative(rebuilt), _derivative(_tank(asm3_koch)))
    assert rebuilt.to_spec()["models"] == _tank(asm3_koch).to_spec()["models"]


def test_two_flowsheets_that_differ_only_in_the_set_solve_differently(flowsheet):
    """Plants of one fingerprint share compiled solves, and a set's temperature
    factors are compiled in, so the set must change the fingerprint."""
    with_set = load_spec_file(flowsheet)
    without = _without_the_set(with_set)
    assert spec_fingerprint(with_set) != spec_fingerprint(without)
    # The same parameter vector for both: what is left to differ is the factors.
    params = Plant.from_spec(with_set).default_parameters()
    ends = []
    for spec in (with_set, without, with_set):
        plant = Plant.from_spec(spec)
        ends.append(np.asarray(plant.solve((0.0, 0.5), params=params).state[-1]))
    np.testing.assert_array_equal(ends[0], ends[2])
    assert np.max(np.abs(ends[0] - ends[1])) > 1e-3


def test_the_plant_s_own_parameters_go_on_top_of_the_set(flowsheet):
    spec = load_spec_file(flowsheet)
    spec["models"]["asm3"]["parameters"] = {"KS": 4.0}
    plant = Plant.from_spec(spec)
    params = plant.default_parameters()
    assert float(params[plant.parameter_index("asm3.KS")]) == 4.0
    assert float(params[plant.parameter_index("asm3.qSTO")]) == 12.0


def test_a_flowsheet_without_a_set_keeps_its_fingerprint(tmp_path):
    """The model's part of the fingerprint is the shipped model's content alone."""
    spec = _tank(aquakin.load_model("asm3")).to_spec()
    assert "parameter_set" not in spec["models"]["asm3"]
    assert spec_inputs(spec)["model:asm3"] == loader.model_fingerprint(
        loader.shipped_model_text("asm3"), "asm3"
    )


def test_an_edited_set_changes_only_the_flowsheets_that_use_it(
    flowsheet, monkeypatch, restored_model_cache
):
    plain = write_spec(_without_the_set(load_spec_file(flowsheet)), flowsheet.parent / "plain.yaml")
    spec = load_spec_file(flowsheet)
    assert spec_changes(spec) == spec_changes(plain) == []

    def edited(name, model, lineage):
        pset = find_parameter_set(name, model, lineage)
        pset.values["KS"] = type(pset.values["KS"])(9.0, 20.0, None, "a correction")
        return pset

    monkeypatch.setattr(loader, "find_parameter_set", edited)
    assert spec_changes(spec) == ["model 'asm3' (shipped) has changed"]
    assert spec_changes(plain) == []


def test_a_set_on_a_model_file_that_extends_the_model(tmp_path):
    """The file's own rate stays, the set gives the values, and both are written."""
    path = tmp_path / "models" / "mine.yaml"
    path.parent.mkdir()
    path.write_text("model:\n  name: mine\n  extends: asm3\nparameters:\n  fSI: {value: 1.0e-10}\n")
    model = aquakin.load_model_from_file(path, parameter_set="koch_2000")
    written = _tank(model).to_spec(tmp_path / "flowsheet.yaml")
    assert written["models"]["mine"]["source"] == "models/mine.yaml"
    assert written["models"]["mine"]["parameter_set"] == "koch_2000"
    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    np.testing.assert_array_equal(_derivative(rebuilt), _derivative(_tank(model)))


@pytest.mark.parametrize("read", [Plant.from_spec, spec_fingerprint])
def test_a_flowsheet_naming_no_such_set_is_refused(flowsheet, read):
    spec = load_spec_file(flowsheet)
    spec["models"]["asm3"]["parameter_set"] = "koch"
    with pytest.raises(SpecError, match=r"models.asm3: .*no parameter set 'koch'\. Did you mean: koch_2000"):
        read(spec)


def test_a_missing_model_file_is_named(flowsheet):
    spec = load_spec_file(flowsheet)
    spec["models"]["asm3"]["source"] = "models/gone.yaml"
    with pytest.raises(SpecError, match=r"model file .*gone\.yaml does not exist"):
        spec_fingerprint(spec, base_dir=flowsheet.parent)


# --- editing the model -------------------------------------------------------


def test_an_edited_value_the_set_gives_becomes_the_flowsheets_own(flowsheet):
    """The plant runs it on top of the set, which gives the other values still; a
    value the set does not give stays in the model's file alone."""
    edits = {"parameters": {"KS": {"value": "3.0"}, "fSI": {"value": "1.0e-10"}}}
    save = {"model": "asm3", "edits": edits, "name": "mine"}
    before = Plant.from_spec(flowsheet)
    out = save_model_edits(load_spec_file(flowsheet), flowsheet, **save)
    assert out["warning"] is None
    ref = out["spec"]["models"]["mine"]
    assert ref["parameter_set"] == "koch_2000" and ref["parameters"] == {"KS": 3.0}

    def value(plant, name):
        return float(plant.default_parameters()[plant.parameter_index(name)])

    plant = Plant.from_spec(flowsheet)
    assert (value(plant, "mine.KS"), value(plant, "mine.fSI")) == (3.0, 1e-10)
    asm3 = aquakin.load_model("asm3")
    assert value(plant, "mine.qSTO") == value(before, "asm3.qSTO")
    assert value(plant, "mine.qSTO") != float(asm3.default_parameters()[asm3.param_index["qSTO"]])

    # Editing the project's own file again: only its comments are lost.
    model_file = flowsheet.parent / "models" / "mine.yaml"
    model_file.write_text("# mine\n" + model_file.read_text())
    edits = {"parameters": {"KS": {"value": "2.5"}}}
    again = save_model_edits(load_spec_file(flowsheet), flowsheet, model="mine", edits=edits)
    assert again["warning"] == "Comments in models/mine.yaml will not be kept when it is saved."
    assert value(Plant.from_spec(flowsheet), "mine.KS") == 2.5


def test_an_edit_of_a_value_the_set_does_not_give_stays_in_the_model(flowsheet):
    edits = {"parameters": {"fSI": {"value": "1.0e-10"}}}
    out = save_model_edits(load_spec_file(flowsheet), flowsheet, model="asm3", edits=edits, name="mine")
    assert out["warning"] is None
    assert "parameters" not in out["spec"]["models"]["mine"]


@pytest.mark.parametrize("value", [{}, {"value": "15"}], ids=["unit", "unit and value"])
@pytest.mark.parametrize("own_file", [False, True], ids=["a shipped model", "the project's own"])
def test_a_unit_the_sets_value_does_not_fit_in_is_refused(flowsheet, own_file, value):
    """The set's value is converted to the new unit, and the bounds are not, so the
    saved flowsheet would not load (#2200). Nothing on disk changes."""
    model = "asm3"
    if own_file:
        save_model_edits(load_spec_file(flowsheet), flowsheet, model="asm3", name="mine",
                         edits={"parameters": {"fSI": {"value": "1.0e-10"}}})  # fmt: skip
        model = "mine"

    def on_disk():
        return {p: p.read_bytes() for p in flowsheet.parent.rglob("*") if p.is_file()}

    before = on_disk()
    edits = {"parameters": {"KS": {"units": "kg_COD/m3", **value}}}
    name = None if own_file else "mine"
    for dry_run in (True, False):
        with pytest.raises(ModelEditError) as refused:
            save_model_edits(load_spec_file(flowsheet), flowsheet, model=model, name=name,
                             edits=edits, dry_run=dry_run)  # fmt: skip
        [error] = refused.value.errors
        assert error["field"] == "parameters.KS"
        assert "parameter set 'koch_2000'" in error["error"]
        assert "KS is 0.01 kg_COD/m3" in error["error"]
    assert on_disk() == before
    Plant.from_spec(flowsheet)


def test_a_unit_of_the_same_size_is_saved_beside_a_set(flowsheet):
    edits = {"parameters": {"KS": {"units": "mg_COD/L"}}}
    save_model_edits(load_spec_file(flowsheet), flowsheet, model="asm3", edits=edits, name="mine")
    plant = Plant.from_spec(flowsheet)
    assert float(plant.default_parameters()[plant.parameter_index("mine.KS")]) == 10.0


# --- studies -------------------------------------------------------------------


def test_a_frozen_flowsheet_study_holds_the_set_s_numbers(flowsheet):
    """The snapshot's model file has them written in, with their source, so the
    study runs the same plant and is still fresh."""
    study = write_study(flowsheet.parent, "s", {
        "kind": "simulate", "time": {"t_span": [0, 0.2], "t_eval": [0, 0.2]}, "streams": ["tank"],
    })  # fmt: skip
    run_study(study)
    live = read_named_values(study / "results" / "parameters.yaml")
    assert live["asm3.KS"] == 10.0
    freeze_study(study)
    assert check_study(study).state == "fresh"
    ref = load_spec_file(study / "snapshot" / "flowsheet.yaml")["models"]["asm3"]
    assert ref["copy_of"] == "shipped" and "parameter_set" not in ref
    held = yaml.safe_load((study / "snapshot" / "models" / "asm3.yaml").read_text())["parameters"]["KS"]
    assert held["value"] == 10.0 and held["reference"].startswith("Koch et al. (2000)")
    np.testing.assert_array_equal(
        _derivative(Plant.from_spec(study / "snapshot" / "flowsheet.yaml")),
        _derivative(Plant.from_spec(flowsheet)),
    )


FISHER = {
    "kind": "fisher",
    "reactor": {"model": "asm3", "parameter_set": "koch_2000", "conditions": {"T": 288.15}},
    "experiments": [{"initial": {"SO2": 1000.0}, "t_obs": [0.02, 0.05]}],
    "observed": ["SS"],
    "free": ["qSTO"],
    "sigma": 1.0,
}


def test_a_reactor_study_runs_the_set_and_keeps_it_when_frozen(tmp_path):
    study = write_study(tmp_path, "s", {**FISHER, "parameters": {"KX": 2.0}})
    run_study(study)
    values = read_named_values(study / "results" / "parameters.yaml")
    assert (values["qSTO"], values["KS"], values["KX"]) == (12.0, 10.0, 2.0)
    before = (study / "results" / "fisher.csv").read_text()
    freeze_study(study)
    assert check_study(study).state == "fresh"
    run_study(study, replace=True)
    assert (study / "results" / "fisher.csv").read_text() == before


def test_a_reactor_study_without_the_set_gives_another_answer(tmp_path):
    reactor = {k: v for k, v in FISHER["reactor"].items() if k != "parameter_set"}
    plain = write_study(tmp_path, "plain", {**FISHER, "reactor": reactor})
    run_study(plain)
    assert read_named_values(plain / "results" / "parameters.yaml")["qSTO"] == 5.0
    # Naming a set makes its results out of date.
    (plain / "study.yaml").write_text(yaml.safe_dump({"study": FISHER}))
    assert check_study(plain).state == "stale"


def test_a_reactor_study_naming_no_such_set_says_so(tmp_path):
    reactor = {**FISHER["reactor"], "parameter_set": "koch"}
    study = write_study(tmp_path, "s", {**FISHER, "reactor": reactor})
    with pytest.raises(StudyError, match=r"reactor.parameter_set: Model 'asm3' has no parameter set 'koch'"):
        run_study(study)


def test_a_saved_fit_names_the_set_its_model_was_loaded_with(asm3_koch, tmp_path):
    """And keeps the name when it is loaded and saved again; a fit of the plain
    model says nothing of sets."""
    for model, name in ((asm3_koch, "koch"), (aquakin.load_model("asm3"), "plain")):
        reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=288.15))
        C0, t = model.concentrations({"SO2": 1000.0}), np.array([0.0, 0.01, 0.02])
        observed = reactor.solve(C0, (0.0, 0.02), t).C[:, [model.species_index["SS"]]]
        fit = aquakin.calibrate(
            reactor, C0, observed, t, ["qSTO"], observed_species=["SS"], priors=None
        )
        fit.save(tmp_path / name)
        aquakin.load_calibration(tmp_path / name).save(tmp_path / f"{name}_again")
    for folder in ("koch", "koch_again"):
        summary = yaml.safe_load((tmp_path / folder / "fit.yaml").read_text())
        assert summary["parameter_sets"] == {"asm3": "koch_2000"}
        assert summary["models"] == {"asm3": asm3_koch._aquakin_source.fingerprint}
    assert "parameter_sets" not in yaml.safe_load((tmp_path / "plain" / "fit.yaml").read_text())
