"""Setting up a study from plain settings: the form description, the plant's
choices, and creating, reading and updating a study."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from aquakin.study import (
    StudyError,
    check_study,
    create_study,
    plant_choices,
    read_results,
    read_study,
    run_study,
    simulation_study,
    study_form,
    study_results,
    update_study,
    write_trajectory,
)
from aquakin.study.study import _Study

BSM1 = Path(__file__).parents[2] / "aquakin" / "projects" / "bsm1"
#: Where a study with a results folder but no finished run stands, as
#: ``study_results`` reports it beside what it read.
NOT_RUN = {"state": "not run", "has_results": False, "reasons": [], "notes": [],
           "warnings": None}


def test_the_form_describes_every_setting_and_kind():
    form = study_form()
    json.dumps(form, allow_nan=False)
    kinds = {k["kind"]: k for k in form["kinds"]}
    assert set(kinds) == {
        "simulate",
        "fisher",
        "calibrate",
        "profile",
        "rank",
        "posterior",
        "design",
        "evaluate",
        "scenarios",
    }
    # Every setting of study.yaml (but where the flowsheet sits) is in the form,
    # and every field a kind shows is described.
    settings = set(_Study.model_fields) - {"kind", "flowsheet"}
    assert set(form["fields"]) == settings
    for kind in kinds.values():
        assert set(kind["fields"]) <= set(form["fields"])
        assert set(kind["required"]) <= set(kind["fields"]) or not kind["fields"]
        assert (kind["fields"] or kind["reactor_fields"])[0] == "description"
    assert form["fields"]["criterion"]["choices"] == ["D", "A", "E", "modified_E"]
    for name, field in form["fields"].items():
        assert field["help"].endswith("."), name
    # A kind that studies a batch reactor shows the reactor's fields instead.
    for kind in kinds.values():
        assert set(kind["reactor_fields"]) <= set(form["fields"])
        assert set(kind["reactor_required"]) <= set(kind["reactor_fields"])
    assert kinds["simulate"]["reactor_fields"] == kinds["rank"]["reactor_fields"] == []
    # A posterior study samples its calibrate study's plant or reactor: no target of its own.
    assert kinds["posterior"]["reactor_fields"] == []
    assert not kinds["posterior"]["flowsheet"]
    assert all(
        kinds[k]["flowsheet"] for k in kinds if k not in ("posterior", "evaluate", "design")
    )
    # An evaluation judges its simulation's plant: no target of its own either.
    assert not kinds["evaluate"]["flowsheet"] and kinds["evaluate"]["reactor_fields"] == []
    assert kinds["evaluate"]["required"] == ["simulation"]
    assert form["fields"]["limits"]["choices"] == [
        "mean", "max", "percentile", "time_above", "load"
    ]
    assert form["fields"]["costs"]["choices"] == [
        "currency",
        "energy_price",
        "carbon_price",
        "sludge_disposal_price",
        "biogas_value",
        "ghg_price",
        "capex_annual",
    ]
    # Each price says its unit and what it is when not given.
    hints = form["fields"]["costs"]["hints"]
    assert hints["energy_price"] == "per kWh; 0.12 if not given"
    assert hints["sludge_disposal_price"] == "per kg TSS; 0.35 if not given"
    assert ["currency", *hints] == form["fields"]["costs"]["choices"]
    # A design optimizes a batch reactor's experiments: it has only reactor fields.
    assert kinds["design"]["fields"] == [] and not kinds["design"]["flowsheet"]
    assert kinds["design"]["reactor_required"] == ["free", "experiments", "observed", "sigma"]
    assert kinds["fisher"]["reactor_required"] == ["free", "experiments", "observed", "sigma"]
    assert kinds["posterior"]["required"] == ["fit"]
    assert form["fields"]["prior_space"]["choices"] == ["transformed", "physical"]
    assert kinds["calibrate"]["reactor_required"] == ["free", "experiments", "observed"]
    for kind in ("calibrate", "profile", "fisher", "design"):
        shown = kinds[kind]["reactor_fields"]
        assert shown[:4] == ["description", "reactor", "experiments", "observed"]
        assert not {"observables", "data", "initial_state", "t_span"} & set(shown)


def test_the_plant_offers_its_streams_parameters_and_channels():
    choices = plant_choices(BSM1 / "flowsheet.yaml")
    json.dumps(choices, allow_nan=False)
    assert choices["streams"][:4] == ["effluent", "internal_recycle", "ras", "wastage"]
    assert "clarifier.overflow" in choices["streams"]
    assert "asm1.muH" in choices["parameters"]
    effluent = choices["channels"]["effluent"]
    assert effluent[:6] == ["Q", "COD", "TKN", "NOx", "TN", "TSS"]  # no T: no influent T
    assert "SNH" in effluent and "TP" not in effluent


def test_each_stream_is_offered_what_its_own_model_measures(monkeypatch):
    """Every stream's channels are the keywords its own model gives, then its
    species, though each model is read once (BSM2: ASM1 and ADM1 streams)."""
    from aquakin.plant import Plant, measures
    from aquakin.plant.saved.index import model_of

    flowsheet = BSM1.parent / "bsm2" / "flowsheet.yaml"
    plant = Plant.from_spec(flowsheet)
    calls = []
    real = measures.measure_map

    def counted(model, channels):
        calls.append(model)
        return real(model, channels)

    monkeypatch.setattr(measures, "measure_map", counted)
    choices = plant_choices(flowsheet)
    monkeypatch.setattr(measures, "measure_map", real)

    models = {s: model_of(plant, s) for s in choices["streams"]}
    assert {m.name for m in models.values()} == {"asm1_bsm2", "adm1"}
    for stream, model in models.items():
        given = []
        for keyword in measures.KEYWORDS:
            try:
                measures.measure_map(model, (keyword,))
            except (KeyError, ValueError):
                continue
            given.append(keyword)
        # The influent carries a temperature, so T is offered where Q is.
        assert "T" in given
        assert choices["channels"][stream] == [*given, *model.species], stream
    # Each of the two models is asked once per keyword, not once per stream
    # (33 streams would ask 264 times).
    assert len(choices["streams"]) == 33
    assert len(calls) == 2 * len(measures.KEYWORDS)


@pytest.fixture
def project(tmp_path):
    import shutil

    # The plant alone: these tests create their own studies, so the
    # template's own are left out.
    shutil.copytree(BSM1, tmp_path / "bsm1", ignore=shutil.ignore_patterns("studies"))
    return tmp_path / "bsm1"


def test_a_study_is_created_read_and_updated(project, tmp_path):
    data = tmp_path / "elsewhere" / "obs.csv"
    data.parent.mkdir()
    data.write_text("t,effluent.SNH\n0.5,1.0\n1.0,1.1\n")
    study = {
        "kind": "calibrate",
        "description": "Fit muH",
        "free": ["asm1.muH"],
        "observables": [{"stream": "effluent", "channels": ["SNH"]}],
        "data": str(data),
        "sigma": 0.1,
        "max_iter": 20,
    }
    folder = create_study(project, "fit", study)
    assert (folder / "obs.csv").read_text() == data.read_text()  # copied in
    written = yaml.safe_load((folder / "study.yaml").read_text())["study"]
    assert written["data"] == "obs.csv" and written["max_iter"] == 20
    assert read_study(folder) == {**study, "data": "obs.csv"}
    assert check_study(folder).state == "not run"

    update_study(folder, {**read_study(folder), "max_iter": 50, "description": "Fit it"})
    assert read_study(folder)["max_iter"] == 50
    assert (folder / "obs.csv").exists()  # the copy is kept, not needed again


def test_a_new_fit_study_writes_priors_off_and_an_older_one_keeps_them_on(project, tmp_path):
    """A calibrate study created without ``use_priors`` fits without the
    models' priors, and its file says so. A study run when priors were on by
    default, with no ``use_priors`` key, still fits with them, and its
    fingerprint is the one an explicit ``use_priors: true`` gives, so its saved
    results stay current. A simulation, which fits nothing, is left alone."""
    from aquakin.study.study import _study_fingerprint, load_study

    assert study_form()["fields"]["use_priors"]["default"] is False
    fit = {
        "kind": "calibrate",
        "free": ["asm1.muH"],
        "observables": [{"stream": "effluent", "channels": ["SNH"]}],
        "data": "obs.csv",
        "sigma": 0.1,
    }
    data = tmp_path / "obs.csv"
    data.write_text("t,effluent.SNH\n0.5,1.0\n")
    folder = create_study(project, "new", {**fit, "data": str(data)})
    assert yaml.safe_load((folder / "study.yaml").read_text())["study"]["use_priors"] is False
    assert load_study(folder).use_priors is False

    older = project / "studies" / "older"
    older.mkdir()
    (older / "study.yaml").write_text(yaml.safe_dump({"study": fit}))
    (older / "run.yaml").write_text("outcome: finished\n")  # run then: it records no use_priors
    assert load_study(older).use_priors is True
    explicit = project / "studies" / "explicit"
    explicit.mkdir()
    (explicit / "study.yaml").write_text(yaml.safe_dump({"study": {**fit, "use_priors": True}}))
    assert _study_fingerprint(older, load_study(older)) == _study_fingerprint(
        explicit, load_study(explicit)
    )

    simulation = project / "studies" / "simulation"
    simulation.mkdir()
    (simulation / "study.yaml").write_text(
        yaml.safe_dump({"study": {"kind": "simulate", "streams": ["effluent"]}})
    )
    assert load_study(simulation).use_priors is False


def test_bad_studies_are_refused_and_leave_nothing(project):
    simulate = {"kind": "simulate", "streams": ["effluent"]}
    with pytest.raises(StudyError, match="study name 'a b'"):
        create_study(project, "a b", simulate)
    create_study(project, "steady", simulate)
    with pytest.raises(StudyError, match="a study named steady already exists"):
        create_study(project, "steady", simulate)
    with pytest.raises(StudyError, match="max_iter"):
        create_study(project, "bad", {**simulate, "max_iter": "many"})
    with pytest.raises(StudyError, match="a fisher study needs"):
        create_study(project, "bad", {"kind": "fisher"})
    with pytest.raises(StudyError, match=r"data: missing\.csv does not exist"):
        create_study(
            project,
            "bad",
            {
                "kind": "calibrate",
                "free": ["asm1.muH"],
                "observables": [{"stream": "effluent", "channels": ["SNH"]}],
                "data": "missing.csv",
                "sigma": 0.1,
            },
        )
    assert not (project / "studies" / "bad").exists()


def test_an_absolute_flowsheet_is_stored_relative_to_the_study(project):
    """A front end names the spec file it has open; the study keeps the path from
    its own folder, and none at all for the project's flowsheet.yaml."""
    simulate = {"kind": "simulate", "streams": ["effluent"]}
    (project / "plant.yaml").write_text((project / "flowsheet.yaml").read_text())
    other = create_study(project, "other", {**simulate, "flowsheet": str(project / "plant.yaml")})
    assert yaml.safe_load((other / "study.yaml").read_text())["study"]["flowsheet"] == (
        "../../plant.yaml"
    )
    default = create_study(
        project, "default", {**simulate, "flowsheet": str(project / "flowsheet.yaml")}
    )
    assert "flowsheet" not in yaml.safe_load((default / "study.yaml").read_text())["study"]
    update_study(other, {**simulate, "flowsheet": str(project / "flowsheet.yaml")})
    assert read_study(other) == simulate
    # A relative path is the user's own and is kept as written.
    update_study(other, {**simulate, "flowsheet": "../../plant.yaml"})
    assert read_study(other)["flowsheet"] == "../../plant.yaml"


def test_a_flowsheet_on_another_drive_is_kept_absolute(project, monkeypatch):
    """Windows has no relative path between drives (``os.path.relpath`` raises
    ``ValueError``); the study then keeps the absolute path it was given."""
    import aquakin.study.form as form

    def across_drives(path, start):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(form.os.path, "relpath", across_drives)
    elsewhere = str(project / "plant.yaml")
    (project / "plant.yaml").write_text((project / "flowsheet.yaml").read_text())
    folder = create_study(
        project, "elsewhere", {"kind": "simulate", "streams": ["effluent"], "flowsheet": elsewhere}
    )
    assert read_study(folder)["flowsheet"] == elsewhere


def test_an_initial_state_from_another_study_is_copied_in(project):
    first = create_study(project, "first", {"kind": "simulate", "streams": ["effluent"]})
    run_study(first)
    second = create_study(
        project,
        "second",
        {
            "kind": "simulate",
            "streams": ["effluent"],
            "initial_state": "studies/first/results/final_state.yaml",
        },
    )
    assert read_study(second)["initial_state"] == "final_state.yaml"
    assert (second / "final_state.yaml").exists()
    # A file of the same name but other content is not overwritten.
    (first / "results" / "final_state.yaml").write_text("tank1: {SO: 1.0}\n")
    with pytest.raises(StudyError, match=r"already holds another final_state\.yaml"):
        update_study(
            second,
            {**read_study(second), "initial_state": "studies/first/results/final_state.yaml"},
        )


def test_the_worker_answers_the_form_commands(project):
    import io

    from aquakin.__main__ import serve

    requests = [
        {"id": 1, "command": "study_form"},
        {"id": 2, "command": "plant_choices", "spec": str(project / "flowsheet.yaml")},
        {
            "id": 3,
            "command": "create_study",
            "project": str(project),
            "name": "s",
            "study": {"kind": "simulate", "streams": ["effluent"]},
        },
        {"id": 4, "command": "read_study", "path": str(project / "studies" / "s")},
        {"id": 6, "command": "simulation_study", "spec": str(project / "flowsheet.yaml")},
        {"id": 7, "command": "study_results", "path": str(project / "studies" / "s")},
        {
            "id": 5,
            "command": "update_study",
            "path": str(project / "studies" / "s"),
            "study": {"kind": "simulate", "streams": ["ras"]},
        },
    ]
    out = io.StringIO()
    serve(io.StringIO("".join(json.dumps(r) + "\n" for r in requests)), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    by_id = {r["id"]: r for r in replies}
    assert all(r["ok"] for i, r in by_id.items() if i != 7), replies
    assert "has no results; run it first" in by_id[7]["error"]
    assert by_id[4]["result"] == {"kind": "simulate", "streams": ["effluent"]}
    assert by_id[6]["result"]["streams"] == ["effluent", "wastage"]
    assert read_study(project / "studies" / "s")["streams"] == ["ras"]


def test_a_plain_simulation_saves_what_leaves_the_plant():
    study = simulation_study(BSM1 / "flowsheet.yaml")
    # The effluent and the wasted sludge leave BSM1 (by their stream names);
    # the recycles do not.
    assert study["kind"] == "simulate" and study["streams"] == ["effluent", "wastage"]
    assert study["observables"][0] == {
        "stream": "effluent",
        "channels": ["Q", "COD", "TKN", "NOx", "TN", "TSS"],
    }
    _Study.model_validate(study)


def test_the_results_of_a_steady_simulation_read_with_units(project):
    folder = create_study(project, "simulation", simulation_study(project / "flowsheet.yaml"))
    with pytest.raises(StudyError, match="has no results; run it first"):
        study_results(folder)
    run_study(folder)
    results = study_results(folder)
    json.dumps(results, allow_nan=False)
    assert results["kind"] == "simulate" and results["steady"]
    assert "measured.yaml" in results["files"]
    effluent = results["measured"]["effluent"]
    assert set(effluent) == {"Q", "COD", "TKN", "NOx", "TN", "TSS"}
    assert effluent["TN"] == pytest.approx(
        results["streams"]["effluent"]["SNO"] + effluent["TKN"], rel=1e-9
    )
    units = results["units"]["effluent"]
    assert units["Q"] == "m³/d" and units["SNH"] == units["TN"] == "g_N/m³"
    assert units["COD"] == "g_COD/m³" and units["TSS"] == "g/m³"
    # A temperature on file (kelvin) is given in °C.
    streams = folder / "results" / "streams.yaml"
    values = yaml.safe_load(streams.read_text())
    values["effluent"]["T"] = 288.15
    streams.write_text(yaml.safe_dump(values))
    assert study_results(folder)["streams"]["effluent"]["T"] == pytest.approx(15.0)
    (folder / "results" / "measured.yaml").unlink()  # only the streams were saved
    assert "measured" not in study_results(folder)


def test_a_plant_nothing_leaves_simulates_its_named_streams(tmp_path, ozone_bromate):
    import aquakin
    from aquakin.plant import CSTRUnit, InfluentSeries, Plant
    from aquakin.plant.saved.index import measure_units

    m = aquakin.load_model("asm1")
    p = Plant("loop", time_unit="d")
    p.add_unit(CSTRUnit("a", m, 1000.0, ["in", "back"], conditions={"T": 293.15}))
    p.add_unit(CSTRUnit("b", m, 1000.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(m, Q=100.0, SS=60.0), to="a.in")
    p.connect("a.out", "b.in")
    p.connect("b.out", "a.back")
    p.to_spec(tmp_path / "flowsheet.yaml")
    with pytest.raises(StudyError, match="no stream leaves the plant"):
        simulation_study(tmp_path / "flowsheet.yaml")
    p.register_stream("loop", "b.out")
    p.to_spec(tmp_path / "named.yaml")
    assert simulation_study(tmp_path / "named.yaml")["streams"] == ["loop"]
    # A model without a COD (or N) measure has no COD (nor TSS) unit to give.
    assert measure_units(ozone_bromate) == {}


def test_the_results_of_a_run_in_time_read_by_stream(project):
    import math

    from aquakin.study import write_trajectory

    folder = create_study(
        project,
        "run",
        {
            "kind": "simulate",
            "time": {"t_span": [0.0, 1.0], "time_unit": "h"},
            "streams": ["clarifier.overflow"],
            "observables": [{"stream": "effluent", "channels": ["TN"]}],
        },
    )
    out = folder / "results"
    write_trajectory(
        out / "streams.csv",
        [0.0, 1.0],
        {
            "clarifier.overflow.Q": [1.0, 2.0],
            "clarifier.overflow.SNH": [3.0, math.nan],
            "clarifier.overflow.T": [293.15, 288.15],
        },
    )
    write_trajectory(
        out / "measured.csv", [0.0, 1.0], {"effluent.TN": [5.0, 6.0], "gone.Q": [1.0, 1.0]}
    )
    results = study_results(folder)
    json.dumps(results, allow_nan=False)
    # The reply carries no series: the index says what each table holds.
    assert not results["steady"] and "streams" not in results and "t" not in results
    index = results["index"]
    assert index["time_unit"] == "h"
    streams = index["tables"]["streams"]
    assert streams["layout"] == "trajectory" and streams["rows"] == 2 and streams["t"] == [0.0, 1.0]
    assert streams["groups"] == {"clarifier.overflow": ["Q", "SNH", "T"]}
    assert streams["units"]["clarifier.overflow"]["T"] == "°C"
    assert read_results(folder) == index
    # The series are read by column, non-finite values as None.
    found = read_results(folder, "streams")
    json.dumps(found, allow_nan=False)
    assert found["t"] == [0.0, 1.0] and found["time_unit"] == "h"
    overflow = found["columns"]
    assert overflow["clarifier.overflow.Q"] == [1.0, 2.0]
    assert overflow["clarifier.overflow.SNH"] == [3.0, None]
    assert overflow["clarifier.overflow.T"] == pytest.approx([20.0, 15.0])  # kelvin on file
    assert found["units"]["clarifier.overflow.T"] == "°C"
    # A column of a stream the study no longer names is still read by its name.
    assert index["tables"]["measured"]["groups"] == {"effluent": ["TN"], "gone": ["Q"]}
    measured = read_results(folder, "measured.csv", columns="*.Q")
    assert measured["columns"] == {"gone.Q": [1.0, 1.0]}
    (out / "measured.csv").unlink()
    assert "measured" not in study_results(folder)["index"]["tables"]
    # A plant that no longer builds: no units.
    (project / "flowsheet.yaml").write_text("not a flowsheet")
    assert "units" not in study_results(folder)["index"]["tables"]["streams"]
    assert read_results(folder, "streams")["units"] == {}
    fisher = folder.parent / "fisher"
    fisher.mkdir()
    (fisher / "study.yaml").write_text(
        "study: {kind: fisher, free: [asm1.muH], observables: [{stream: effluent}], "
        "t_obs: [1.0], sigma: 1.0}\n"
    )
    (fisher / "results").mkdir()
    found = study_results(fisher)
    assert found["index"] == {
        "kind": "fisher",
        "time_unit": None,
        "csv": None,  # no table written
        "tables": {},
        "files": [],
    }
    assert _no_index(found) == {
        "kind": "fisher",
        "files": [],
        "summary": None,
        **NOT_RUN,
    }


def _no_index(reply: dict) -> dict:
    """A ``study_results`` reply without its index (checked where it matters)."""
    return {k: v for k, v in reply.items() if k != "index"}


def test_the_results_of_each_analysis_read_as_plain_data(project):
    from aquakin.study import write_matrix, write_table

    common = {"free": ["asm1.muH"], "observables": [{"stream": "effluent", "channels": ["SNH"]}]}
    data = project / "obs.csv"
    write_trajectory(data, [0.5, 1.0], {"effluent.SNH": [1.0, 1.2], "effluent.TN": [9.0, 9.0]})

    fisher = create_study(project, "f", {"kind": "fisher", **common, "t_obs": [1.0], "sigma": 0.1})
    (fisher / "results").mkdir()
    assert _no_index(study_results(fisher)) == {"kind": "fisher", "files": [], "summary": None, **NOT_RUN}
    write_matrix(fisher / "results" / "fisher.csv", np.array([[4.0]]), ["asm1.muH"])
    (fisher / "results" / "summary.yaml").write_text("values: {asm1.muH: 6.0}\nstd: null\n")
    found = study_results(fisher)
    assert found["matrix"] == {"names": ["asm1.muH"], "rows": [[4.0]]}
    assert found["summary"] == {"values": {"asm1.muH": 6.0}, "std": None}

    fit = create_study(
        project, "c", {"kind": "calibrate", **common, "data": str(data), "sigma": 0.1}
    )
    (fit / "results").mkdir()
    found = study_results(fit)  # no results yet: the data alone
    assert _no_index(found) == {
        "kind": "calibrate",
        "files": [],
        "summary": None,
        **NOT_RUN,
    }
    assert list(found["index"]["tables"]) == ["data"]
    observed = read_results(fit, "data")
    assert observed["t"] == [0.5, 1.0]
    assert observed["columns"] == {"effluent.SNH": [1.0, 1.2]}  # TN not measured
    write_trajectory(fit / "results" / "fitted.csv", [0.5, 1.0], {"effluent.SNH": [1.05, math.inf]})
    (fit / "results" / "fit.yaml").write_text("fitted: {asm1.muH: 5.9}\nconverged: true\n")
    found = study_results(fit)
    assert "fitted" not in found and "data" not in found
    assert found["summary"]["converged"] is True
    fitted = read_results(fit, "fitted")
    assert fitted["t"] == [0.5, 1.0] and fitted["columns"] == {"effluent.SNH": [1.05, None]}
    assert read_results(fit, "data")["columns"] == {"effluent.SNH": [1.0, 1.2]}
    from aquakin.plant.saved.statistics import write_summaries
    from aquakin.study.study import _index_inputs, load_study

    write_summaries(fit / "results", _index_inputs(fit, load_study(fit)))  # as a run writes it
    (fit / "obs.csv").unlink()  # the data gone: the fit alone
    with pytest.raises(StudyError, match="study c no longer has its data table"):
        read_results(fit, "data")
    (fit / "results" / "index.yaml").unlink()
    assert "data" not in study_results(fit)["index"]["tables"]

    prof = create_study(
        project,
        "p",
        {"kind": "profile", **common, "data": str(data), "sigma": 0.1, "profile": "asm1.muH",
         "grid": [5.0, 6.0]},
    )  # fmt: skip
    (prof / "results").mkdir()
    assert _no_index(study_results(prof)) == {"kind": "profile", "files": [], "summary": None, **NOT_RUN}
    write_table(
        prof / "results" / "profile.csv", {"asm1.muH": [5.0, 6.0], "delta_loss": [2.0, 0.0]}
    )
    (prof / "results" / "profile.yaml").write_text("parameter: asm1.muH\nci: [5.5, .inf]\n")
    found = study_results(prof)
    assert found["table"]["delta_loss"] == [2.0, 0.0] and found["summary"]["ci"] == [5.5, None]

    rank = create_study(
        project,
        "r",
        {"kind": "rank", "free": ["asm1.muH"], "t_obs": [1.0], "criterion": "A",
         "candidates": [{"name": "a", "observables": common["observables"], "sigma": 0.1}]},
    )  # fmt: skip
    (rank / "results").mkdir()
    assert _no_index(study_results(rank)) == {"kind": "rank", "files": [], "criterion": "A", **NOT_RUN}
    write_table(
        rank / "results" / "ranking.csv",
        {"rank": [1, 2], "candidate": ["a", "b"], "A": [0.5, None]},
    )
    found = study_results(rank)
    assert found["criterion"] == "A" and found["table"]["candidate"] == ["a", "b"]
    # A table named by no stream: its columns as they are, text and empty cells kept.
    entry = found["index"]["tables"]["ranking"]
    assert entry["columns"] == ["rank", "candidate", "A"] and "groups" not in entry
    table = read_results(rank, "ranking")
    assert table["columns"] == {"rank": [1.0, 2.0], "candidate": ["a", "b"], "A": [0.5, None]}
    stats = read_results(rank, "ranking", columns=["candidate", "A"], stats=True)["stats"]
    assert stats["candidate"] == dict.fromkeys(["min", "max", "mean", "p05", "p50", "p95", "final"])
    assert stats["A"]["mean"] == 0.5 and stats["A"]["final"] == 0.5


def test_a_calibrations_temperature_is_fitted_in_kelvin_and_shown_in_celsius(project):
    """The fit reads a data column's temperature on the plant's kelvin (a
    ``[degC]`` header converted, 15 °C to 288.15 K), and the ``data`` and
    ``fitted`` tables show it in °C, as they label it, from the files' kelvin."""
    from aquakin.study.simulate import study_plant
    from aquakin.study.study import _observations, load_study

    observables = [{"stream": "effluent", "channels": ["T", "SNH"]}]
    data = project / "obs.csv"
    data.write_text("t,effluent.T [degC],effluent.SNH\n0.5,15.0,1.0\n1.0,16.0,1.2\n")
    fit = create_study(
        project, "c", {"kind": "calibrate", "free": ["asm1.muH"], "observables": observables,
                       "data": str(data), "sigma": 0.1}
    )
    study = load_study(fit)
    plant = study_plant(fit, study).build()
    _, observed, names = _observations(fit, study, plant)
    assert names == ["effluent.T", "effluent.SNH"]
    np.testing.assert_allclose(observed[:, 0], [288.15, 289.15], rtol=1e-12)
    data = fit / study.data  # the study's own copy, which a run reads
    # Without the unit, 15 can only be °C, and it is refused rather than read as 15 K.
    data.write_text("t,effluent.T,effluent.SNH\n0.5,15.0,1.0\n1.0,16.0,1.2\n")
    with pytest.raises(StudyError, match=r"column effluent\.T is in kelvin, but 15\.0 reads as "
                       r"Celsius; pass 288\.15 for 15 °C\. Or head the column 'effluent\.T \[°C\]'"):
        _observations(fit, study, plant)
    # A column without a unit is on the plant's kelvin, like the files.
    data.write_text("t,effluent.T,effluent.SNH\n0.5,288.15,1.0\n1.0,289.15,1.2\n")
    (fit / "results").mkdir()
    write_trajectory(fit / "results" / "fitted.csv", [0.5, 1.0], {"effluent.T": [288.65, 289.65]})
    shown = read_results(fit, "data")
    assert shown["units"]["effluent.T"] == "°C"
    assert shown["columns"]["effluent.T"] == pytest.approx([15.0, 16.0], rel=1e-12)
    fitted = read_results(fit, "fitted")
    assert fitted["units"]["effluent.T"] == "°C"
    assert fitted["columns"]["effluent.T"] == pytest.approx([15.5, 16.5], rel=1e-12)
    np.testing.assert_array_equal(_observations(fit, study, plant)[1][:, 0], [288.15, 289.15])


def test_a_reactor_study_is_created_with_its_data_and_model_where_a_run_reads_them(
    project, tmp_path
):
    """Each experiment's table is copied in; a model file named from the project
    or by an absolute path is stored relative to the study folder, one already
    relative to it is kept, and a shipped model keeps its name."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for run in ("run1", "run2"):
        (elsewhere / f"{run}.csv").write_text("t,SNH\n0.5,1.0\n1.0,0.9\n")
    (project / "models").mkdir()
    (project / "models" / "local.yaml").write_text("model:\n  name: local\n  extends: asm1\n")
    study = {
        "kind": "calibrate",
        "reactor": {"model": "models/local.yaml", "conditions": {"T": 288.15}},
        "experiments": [
            {"data": str(elsewhere / "run1.csv"), "initial": {"SNH": 20.0}},
            {"data": str(elsewhere / "run2.csv")},
        ],
        "observed": ["SNH"],
        "free": ["local.muA"],
        "sigma": 0.1,
    }
    folder = create_study(project, "reactor", study)
    stored = read_study(folder)
    assert stored["reactor"] == {"model": "../../models/local.yaml", "conditions": {"T": 288.15}}
    assert [e["data"] for e in stored["experiments"]] == ["run1.csv", "run2.csv"]
    assert (folder / "run2.csv").read_text() == (elsewhere / "run2.csv").read_text()
    assert check_study(folder).state == "not run"

    absolute = {**stored, "reactor": {"model": str(project / "models" / "local.yaml")}}
    update_study(folder, absolute)
    assert read_study(folder)["reactor"] == {"model": "../../models/local.yaml"}
    update_study(folder, stored)  # relative to the study folder already: kept
    assert read_study(folder) == stored
    shipped = {**stored, "reactor": {"model": "asm1"}, "free": ["asm1.muA"]}
    update_study(folder, shipped)
    assert read_study(folder)["reactor"] == {"model": "asm1"}

    fisher = {
        "kind": "fisher",
        "reactor": {"model": "asm1"},
        "experiments": [{"initial": {"SNH": 20.0}}],
        "observed": ["SNH"],
        "free": ["asm1.muA"],
        "t_obs": [0.5],
        "sigma": 0.1,
    }
    assert read_study(create_study(project, "design", fisher)) == fisher

    with pytest.raises(StudyError, match=r"reactor.model: models/gone.yaml does not exist"):
        create_study(project, "gone", {**study, "reactor": {"model": "models/gone.yaml"}})
    assert not (project / "studies" / "gone").exists()


def test_a_reactor_model_on_another_drive_is_kept_absolute(project, monkeypatch):
    import aquakin.study.form as form

    def across_drives(path, start):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(form.os.path, "relpath", across_drives)
    model = project / "models" / "local.yaml"
    model.parent.mkdir()
    model.write_text("model:\n  name: local\n  extends: asm1\n")
    study = {
        "kind": "fisher",
        "reactor": {"model": str(model)},
        "experiments": [{"initial": {}}],
        "observed": ["SNH"],
        "free": ["local.muA"],
        "t_obs": [0.5],
        "sigma": 0.1,
    }
    folder = create_study(project, "far", study)
    assert read_study(folder)["reactor"] == {"model": str(model)}


@pytest.fixture
def run_in_time(project):
    """A simulation in time with hand-written results: ``effluent.SNH`` is
    ``t**2`` on ``t = 0, 1, ..., 10``, temperature in kelvin, and ``waste.Q``
    with a value that is not finite."""
    folder = create_study(
        project,
        "week",
        {
            "kind": "simulate",
            "time": {"t_span": [0.0, 10.0]},
            "streams": ["effluent", "waste"],
        },
    )
    t = np.arange(11.0)
    write_trajectory(
        folder / "results" / "streams.csv",
        t,
        {
            "effluent.SNH": t**2,
            "effluent.Q": np.full(11, 100.0),
            "effluent.T": np.full(11, 293.15),
            "waste.Q": np.r_[np.nan, np.ones(10)],
        },
    )
    return folder


def test_read_results_selects_columns_a_time_window_and_a_stride(run_in_time):
    found = read_results(run_in_time, "streams", columns=["effluent.S*", "effluent.T"])
    assert list(found["columns"]) == ["effluent.SNH", "effluent.T"]  # in the table's order
    assert found["rows"] == 11 and found["layout"] == "trajectory"
    assert found["columns"]["effluent.T"] == pytest.approx([20.0] * 11)  # °C
    window = read_results(run_in_time, "streams", columns="effluent.SNH", t=(2, 5))
    assert window["t"] == [2.0, 3.0, 4.0, 5.0]
    assert window["columns"]["effluent.SNH"] == [4.0, 9.0, 16.0, 25.0]
    strided = read_results(run_in_time, "streams", columns="effluent.SNH", t=(2, 9), every=3)
    assert strided["t"] == [2.0, 5.0, 8.0] and strided["rows"] == 3
    assert read_results(run_in_time, "streams", columns="waste.Q")["columns"]["waste.Q"][:2] == [
        None,
        1.0,
    ]


def test_read_results_gives_statistics_of_the_rows_selected(run_in_time):
    found = read_results(run_in_time, "streams", columns=["effluent.SNH", "waste.Q"], stats=True)
    assert "columns" not in found and found["t_range"] == [0.0, 10.0]
    snh = found["stats"]["effluent.SNH"]  # 0, 1, 4, ..., 100
    assert snh["min"] == 0.0 and snh["max"] == 100.0 and snh["final"] == 100.0
    assert snh["mean"] == pytest.approx(385 / 11)  # the sum of squares to 10, over 11
    assert snh["p50"] == 25.0
    assert snh["p05"] == pytest.approx(0.5)  # halfway between 0 and 1
    assert snh["p95"] == pytest.approx(90.5)  # halfway between 81 and 100
    # Trapezoids on the unit grid: the sum of squares less half the ends, over 10.
    assert snh["time_mean"] == pytest.approx((385 - 100 / 2) / 10)
    waste = found["stats"]["waste.Q"]  # the first value is not finite: left out
    assert waste["mean"] == 1.0 and waste["time_mean"] == 1.0 and waste["min"] == 1.0
    late = read_results(run_in_time, "streams", columns="effluent.SNH", t=(9, 10), stats=True)
    assert late["stats"]["effluent.SNH"]["time_mean"] == pytest.approx((81 + 100) / 2)


def test_read_results_gives_a_streams_flow_weighted_means_and_loads(project):
    """A stream that carries its flow has its concentrations' flow-weighted
    means and mean loads, in the load's units; a channel that is not a
    concentration (flow, temperature) has none."""
    folder = create_study(
        project, "loads", {"kind": "simulate", "time": {"t_span": [0.0, 10.0]}, "streams": ["effluent"]}
    )
    write_trajectory(
        folder / "results" / "streams.csv",
        [0.0, 10.0],
        {
            "effluent.SNH": [10.0, 30.0],
            "effluent.Q": [100.0, 300.0],
            "effluent.T": [293.15, 293.15],
        },
    )
    found = read_results(folder, "streams", stats=True)
    # Trapezoids: ∫Q·C = 10 (1000 + 9000) / 2 = 50000, ∫Q = 10 (100 + 300) / 2 = 2000.
    assert found["stats"]["effluent.SNH"]["time_mean"] == 20.0
    assert found["streams"] == {
        "effluent": {
            "flow_weighted": {"SNH": 25.0},
            "load": {"SNH": 5000.0},
            "load_units": {"SNH": "g_N/d"},
        }
    }
    alone = read_results(folder, "streams", columns="effluent.SNH", stats=True)
    assert alone["streams"] == found["streams"]  # its flow read though not asked for
    assert "streams" not in read_results(folder, "streams", columns="effluent.Q", stats=True)
    short = read_results(folder, "streams", t=(0, 0), stats=True)  # one row: no span
    assert short["streams"]["effluent"]["flow_weighted"] == {"SNH": None}


def test_read_results_refuses_a_reply_too_large_and_says_how_to_narrow_it(run_in_time):
    with pytest.raises(StudyError, match=r"11 rows of 2 columns is 33 values, more than 10.*every=4"):
        read_results(run_in_time, "streams", columns="effluent.[SQ]*", max_values=10)
    narrowed = read_results(
        run_in_time, "streams", columns="effluent.[SQ]*", every=4, max_values=10
    )
    assert narrowed["t"] == [0.0, 4.0, 8.0]
    assert narrowed["columns"]["effluent.SNH"] == [0.0, 16.0, 64.0]
    big = read_results(run_in_time, "streams", stats=True, max_values=1)  # never refused
    assert set(big["stats"]) == {"effluent.SNH", "effluent.Q", "effluent.T", "waste.Q"}


def test_read_results_reads_a_table_without_times(run_in_time):
    from aquakin.study import write_table

    write_table(
        run_in_time / "results" / "draws.csv",
        {"chain": [0, 0, 1], "draw": [0, 1, 0], "asm1.muH": [6.0, 6.2, 5.8], "asm1.KS": [9, 10, 11]},
    )
    entry = read_results(run_in_time)["tables"]["draws"]
    assert entry["layout"] == "table" and entry["axis"] == "draw" and entry["rows"] == 3
    found = read_results(run_in_time, "draws.csv", columns="asm1.*")
    assert found["columns"] == {"asm1.muH": [6.0, 6.2, 5.8], "asm1.KS": [9.0, 10.0, 11.0]}
    assert "t" not in found and found["time_unit"] is None
    stats = read_results(run_in_time, "draws", columns="asm1.muH", stats=True)
    assert stats["stats"]["asm1.muH"]["mean"] == pytest.approx(6.0)
    assert "time_mean" not in stats["stats"]["asm1.muH"] and stats["t_range"] is None


def test_read_results_refuses_what_it_cannot_read(run_in_time, project):
    from aquakin.study import write_matrix

    write_matrix(run_in_time / "results" / "fisher.csv", np.eye(1), ["asm1.muH"])
    write_trajectory(run_in_time / "results" / "ranking.csv", [0.0], {"x": [1.0]})
    (run_in_time / "results" / "ranking.csv").write_text("rank,candidate\n1,a\n")
    with pytest.raises(StudyError, match=r"no table 'gone' in the results; the tables are"):
        read_results(run_in_time, "gone")
    with pytest.raises(StudyError, match="fisher is a matrix; study_results gives it whole"):
        read_results(run_in_time, "fisher")
    with pytest.raises(StudyError, match=r"no column of streams matches 'tank\.\*'.*'effluent'"):
        read_results(run_in_time, "streams", columns="tank.*")
    with pytest.raises(StudyError, match="ranking has no time axis to select a window of"):
        read_results(run_in_time, "ranking", t=(0, 1))
    with pytest.raises(StudyError, match="every must be 1 or more, not 0"):
        read_results(run_in_time, "streams", every=0)
    fresh = create_study(project, "fresh", {"kind": "simulate", "streams": ["effluent"]})
    with pytest.raises(StudyError, match="study fresh has no results; run it first"):
        read_results(fresh)


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ({"t": (5.0,)}, r"t must be a window \[start, end\] with start <= end, not \[5\.0\]"),
        ({"t": (0.0, 0.1, 2.0)}, r"t must be a window .*not \[0\.0, 0\.1, 2\.0\]"),
        ({"t": (1.0, 0.0)}, r"t must be a window .*with start <= end, not \[1\.0, 0\.0\]"),
        ({"max_values": 0}, "max_values must be 1 or more, not 0"),
    ],
)
def test_read_results_refuses_a_window_or_limit_it_cannot_honour(run_in_time, query, message):
    """A window is two times in order, and a limit of no values is not a limit:
    each is refused by name rather than read as something else."""
    with pytest.raises(StudyError, match=message):
        read_results(run_in_time, "streams", **query)
    assert read_results(run_in_time, "streams", t=(0.0, 0.0), max_values=100)["rows"] == 1


def test_a_projects_csv_style_is_set_kept_beside_other_settings_and_checked(tmp_path):
    from aquakin.study import project_settings, set_csv_style

    project = tmp_path / "project"
    project.mkdir()
    assert project_settings(project) == {
        "csv": "standard",
        "csv_styles": ["standard", "excel-comma-decimal"],
        "file": str(project / "aquakin.yaml"),
        "set": False,
    }
    (project / "aquakin.yaml").write_text("owner: lab\nresults: {other: 1}\n")
    assert set_csv_style(project, "excel-comma-decimal")["set"]
    assert yaml.safe_load((project / "aquakin.yaml").read_text()) == {
        "owner": "lab",
        "results": {"other": 1, "csv": "excel-comma-decimal"},
    }
    with pytest.raises(StudyError, match=r"'tab' is not a CSV style; the styles are \['standard'"):
        set_csv_style(project, "tab")
    with pytest.raises(StudyError, match="no project folder"):
        set_csv_style(tmp_path / "gone", "standard")
    (project / "aquakin.yaml").write_text("results: {csv: tab}\n")
    with pytest.raises(StudyError, match=r"results.csv 'tab' is not a style"):
        project_settings(project)
    (project / "aquakin.yaml").write_text("results: [csv]\n")
    with pytest.raises(StudyError, match="results is not a mapping"):
        project_settings(project)
    with pytest.raises(StudyError, match="results is not a mapping"):
        set_csv_style(project, "standard")
    (project / "aquakin.yaml").write_text("- a list\n")
    with pytest.raises(StudyError, match="is not a mapping of settings"):
        project_settings(project)
    (project / "aquakin.yaml").write_text("")
    assert project_settings(project)["csv"] == "standard"


def test_a_fisher_study_offers_transforms_on_either_target():
    """A fisher study reads ``transforms`` on both targets, so the form shows it
    there, as for a design study (#1423)."""
    kinds = {k["kind"]: k for k in study_form()["kinds"]}
    assert "transforms" in kinds["fisher"]["fields"]
    assert "transforms" in kinds["fisher"]["reactor_fields"]
    assert "transforms" in kinds["design"]["reactor_fields"]


def test_a_rank_study_offers_transforms():
    """A rank study reads ``transforms``, so the form shows it (#1423)."""
    kinds = {k["kind"]: k for k in study_form()["kinds"]}
    assert "transforms" in kinds["rank"]["fields"]
