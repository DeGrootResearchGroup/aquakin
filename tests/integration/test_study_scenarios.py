"""Scenario and sweep studies: one flowsheet run under several sets of
parameter overrides, each run saved as a simulation's results.

A one-tank aerated ASM1 plant keeps the runs fast; its open-loop ``tank.kla``
is the parameter the scenarios change. Each scenario is checked against a
simulate study given the same parameters, which is how a user would otherwise
answer the question.
"""

import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
from aquakin.plant.cstr import Aeration
from aquakin.study import (
    StudyError,
    check_study,
    freeze_study,
    read_named_values,
    read_results,
    read_table,
    run_study,
    study_mass_balance,
    study_results,
)
from aquakin.study.scenarios import scenario_overrides
from aquakin.study.size import estimate_results
from aquakin.study.study import load_study
from tests.helpers import write_study as _study

KLA = 120.0  # 1/d
HIGH_KLA = 240.0  # 1/d

SAVED = {
    "streams": ["effluent"],
    "observables": [{"stream": "effluent", "channels": ["TN", "SNH"]}],
}
TIME = {"t_span": [0, 0.5], "t_eval": {"start": 0, "stop": 0.5, "num": 6}}
# The baseline's effluent oxygen (about 7.1 g/m³) is below the limit and the
# aerated run's (about 7.6 g/m³) above it, so one run passes and one fails.
STEADY_LIMITS = [{"stream": "effluent", "channel": "SO", "max": 7.3, "basis": "mean"}]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project of one aerated ASM1 tank fed a constant influent."""
    project = tmp_path_factory.mktemp("scenarios") / "project"
    m = aquakin.load_model("asm1")
    p = Plant("tank", time_unit="d")
    p.add_unit(
        CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}, aeration=Aeration(kla=KLA))
    )
    feed = InfluentSeries.constant(m, Q=2000.0, SS=60.0, XS=100.0, SNH=30.0)
    p.add_influent("feed", feed, to="tank.in")
    p.register_stream("effluent", "tank.out")
    p.to_spec(project / "flowsheet.yaml")
    return project


@pytest.fixture(scope="module")
def steady(project):
    """A steady scenarios study (a baseline and a higher kLa) and the simulate
    study of each scenario's parameters, all run."""
    folder = _study(
        project,
        "steady",
        {
            "kind": "scenarios",
            "scenarios": {"base": {}, "aerated": {"tank.kla": HIGH_KLA}},
            "limits": STEADY_LIMITS,
            **SAVED,
        },
    )
    run_study(folder)
    base = _study(project, "steady-base", {"kind": "simulate", **SAVED})
    aerated = _study(
        project,
        "steady-aerated",
        {"kind": "simulate", "parameters": {"tank.kla": HIGH_KLA}, **SAVED},
    )
    run_study(base)
    run_study(aerated)
    for sim in ("steady-base", "steady-aerated"):
        evaluate = {"kind": "evaluate", "simulation": sim, "limits": STEADY_LIMITS}
        run_study(_study(project, f"{sim}-ev", evaluate))
    return folder, {"base": base, "aerated": aerated}


@pytest.fixture(scope="module")
def swept(project):
    """A sweep of ``tank.kla`` run in time, and the simulate study of one point."""
    folder = _study(
        project,
        "swept",
        {"kind": "scenarios", "sweep": {"tank.kla": [KLA, HIGH_KLA]}, "time": TIME, **SAVED},
    )
    run_study(folder)
    single = _study(
        project,
        "swept-high",
        {"kind": "simulate", "parameters": {"tank.kla": HIGH_KLA}, "time": TIME, **SAVED},
    )
    run_study(single)
    run_study(_study(project, "swept-high-ev", {"kind": "evaluate", "simulation": "swept-high"}))
    return folder, single


def test_each_steady_scenario_saves_what_a_simulation_of_its_parameters_saves(steady):
    """Every file of a scenario's folder holds the same values as the simulate
    study given its parameters, and the higher kLa gives more oxygen."""
    folder, simulations = steady
    assert check_study(folder).state == "fresh"
    out = folder / "results"
    for name, sim in simulations.items():
        for file in ("streams.yaml", "measured.yaml", "final_state.yaml", "parameters.yaml"):
            assert read_named_values(out / "scenarios" / name / file) == read_named_values(
                sim / "results" / file
            )
    so = {
        name: read_named_values(out / "scenarios" / name / "streams.yaml")["effluent"]["SO"]
        for name in simulations
    }
    assert so["aerated"] > so["base"]


def test_the_record_lists_each_scenario_its_overrides_and_outcome(steady):
    folder, _ = steady
    record = yaml.safe_load((folder / "results" / "scenarios.yaml").read_text())
    assert set(record) == {"scenarios", "units"}
    assert record["scenarios"] == {
        "base": {"parameters": {}, "outcome": "finished"},
        "aerated": {"parameters": {"tank.kla": HIGH_KLA}, "outcome": "finished"},
    }


def test_study_results_give_the_record_and_each_steady_run(steady):
    """A steady scenarios study reads back each run as a steady simulation reads
    (temperatures in °C)."""
    folder, simulations = steady
    results = study_results(folder)
    assert results["kind"] == "scenarios" and results["steady"] is True
    # In the study's order (the test helper writes study.yaml's keys sorted).
    assert list(results["scenarios"]) == list(load_study(folder).scenarios) == ["aerated", "base"]
    for name, sim in simulations.items():
        expected = study_results(sim)
        run = results["runs"][name]
        assert run["streams"] == expected["streams"]
        assert run["measured"] == expected["measured"]


def test_the_study_index_leaves_each_scenarios_own_results_out(steady):
    """Each scenario's folder carries its own index; the study's lists only
    its own files."""
    folder, _ = steady
    out = folder / "results"
    index = yaml.safe_load((out / "index.yaml").read_text())
    assert index["kind"] == "scenarios"
    assert index["files"] == ["comparison.csv", "scenarios.yaml"]
    assert index["tables"] == {
        "comparison": {
            "file": "comparison.csv",
            "layout": "table",
            "columns": list(read_table(out / "comparison.csv")),
            "rows": 2,
        }
    }
    run_index = yaml.safe_load((out / "scenarios" / "base" / "index.yaml").read_text())
    assert run_index["kind"] == "simulate"
    run = yaml.safe_load((folder / "run.yaml").read_text())
    assert "results/scenarios/base/streams.yaml" in run["results"]


def test_a_sweep_in_time_reads_each_point_as_a_simulation(swept):
    """A sweep point's tables read through read_results(scenario=) give what
    the simulate study of its value gives."""
    folder, single = swept
    name = repr(HIGH_KLA)
    index = read_results(folder, scenario=name)
    want_index = read_results(single)
    # The run's folder also holds its evaluation (a YAML file, not a table).
    assert index["tables"] == want_index["tables"]
    assert index["files"] == sorted([*want_index["files"], "evaluation.yaml"])
    got = read_results(folder, "streams", scenario=name)
    want = read_results(single, "streams")
    assert got["t"] == want["t"] and got["columns"] == want["columns"]
    stats = read_results(folder, "measured", scenario=name, stats=True)
    assert stats["stats"] == read_results(single, "measured", stats=True)["stats"]


def test_a_stream_of_a_scenario_is_rebuilt_from_its_states(swept):
    """``stream:<name>`` rebuilds the scenario's own run (its own kLa), as the
    simulate study of its parameters rebuilds it."""
    folder, single = swept
    got = read_results(folder, "stream:effluent", scenario=repr(HIGH_KLA), columns="effluent.SO")
    want = read_results(single, "stream:effluent", columns="effluent.SO")
    assert got["columns"] == want["columns"]
    low = read_results(folder, "stream:effluent", scenario=repr(KLA), columns="effluent.SO")
    assert low["columns"]["effluent.SO"][-1] < got["columns"]["effluent.SO"][-1]


def test_a_scenarios_mass_balance_is_its_runs(swept):
    folder, single = swept
    got = study_mass_balance(folder, scenario=repr(HIGH_KLA))
    assert got == study_mass_balance(single)
    with pytest.raises(StudyError, match=r"name the scenario whose run is read \(scenario=\)"):
        study_mass_balance(folder)


def test_a_steady_scenario_has_no_states_to_rebuild(steady):
    folder, _ = steady
    with pytest.raises(StudyError, match="or a scenario of a scenarios study run in time"):
        read_results(folder, "stream:effluent", scenario="base")


def test_reading_a_scenario_is_refused_when_there_is_none(steady, swept):
    steady_folder, simulations = steady
    with pytest.raises(StudyError, match="a simulate study has no scenarios"):
        read_results(simulations["base"], scenario="base")
    with pytest.raises(StudyError, match="no scenario 'winter': the scenarios are aerated, base"):
        read_results(steady_folder, scenario="winter")


def test_a_failed_scenario_is_recorded_and_the_others_still_run(project, monkeypatch):
    """A run that fails leaves no folder and is recorded with its error; the
    study is fresh, and reading the failed run says why it has no results."""
    import aquakin.study.scenarios as scenarios

    run = scenarios._run_simulate

    def failing(plant, folder, study, params, y0, out, progress):
        if out.name == "broken":
            raise StudyError("the steady state did not converge")
        return run(plant, folder, study, params, y0, out, progress)

    monkeypatch.setattr(scenarios, "_run_simulate", failing)
    folder = _study(
        project,
        "partly",
        {"kind": "scenarios", "scenarios": {"broken": {"tank.kla": 1.0}, "base": {}}, **SAVED},
    )
    status = run_study(folder)
    assert status.state == "fresh"
    record = study_results(folder)["scenarios"]
    assert record["broken"] == {
        "parameters": {"tank.kla": 1.0},
        "outcome": "failed",
        "error": "the steady state did not converge",
    }
    assert record["base"]["outcome"] == "finished"
    assert not (folder / "results" / "scenarios" / "broken").exists()
    comparison = study_results(folder)["comparison"]
    assert comparison["broken"]["tank.kla"] == 1.0
    assert comparison["broken"]["effluent.TN"] is None
    assert comparison["base"]["tank.kla"] == KLA
    assert comparison["base"]["effluent.TN"] > 0
    with pytest.raises(StudyError, match="scenario 'broken' failed, so it has no results"):
        read_results(folder, scenario="broken")


def test_a_study_whose_every_scenario_fails_fails(project, monkeypatch):
    import aquakin.study.scenarios as scenarios

    def failing(*args):
        raise RuntimeError("the solve stopped")

    monkeypatch.setattr(scenarios, "_run_simulate", failing)
    folder = _study(project, "none-ran", {"kind": "scenarios", "scenarios": {"a": {}}, **SAVED})
    with pytest.raises(StudyError, match="no scenario ran: a: the solve stopped"):
        run_study(folder)
    assert check_study(folder).state == "failed"


def test_an_override_of_no_parameter_is_refused_before_anything_runs(project):
    folder = _study(
        project,
        "misspelt",
        {"kind": "scenarios", "scenarios": {"a": {}, "b": {"tank.kal": 1.0}}, **SAVED},
    )
    with pytest.raises(StudyError, match=r"scenario 'b': .*tank\.kal.*tank\.kla"):
        run_study(folder)
    assert not (folder / "results").exists()


def test_a_frozen_scenarios_study_runs_its_snapshot(project):
    folder = _study(
        project, "frozen", {"kind": "scenarios", "sweep": {"tank.kla": [KLA]}, **SAVED}
    )
    freeze_study(folder)
    run_study(folder)
    assert check_study(folder).state == "fresh"
    assert (folder / "results" / "scenarios" / repr(KLA) / "streams.yaml").is_file()


def test_the_size_of_scenarios_in_time_is_a_simulations_per_run(project):
    sim = _study(project, "size-sim", {"kind": "simulate", "time": TIME, **SAVED})
    runs = _study(
        project,
        "size-runs",
        {"kind": "scenarios", "sweep": {"tank.kla": [1.0, 2.0, 3.0]}, "time": TIME, **SAVED},
    )
    one, three = estimate_results(sim), estimate_results(runs)
    assert three["rows"] == one["rows"]
    assert three["columns"] == 3 * one["columns"]
    assert three["bytes"] == 3 * one["bytes"]


def test_a_large_scenarios_run_says_to_run_fewer(project):
    big = {"start": 0, "stop": 0.5, "num": 200_000}
    runs = _study(
        project,
        "size-big",
        {
            "kind": "scenarios",
            "sweep": {"tank.kla": [1.0, 2.0, 3.0]},
            "time": {"t_span": [0, 0.5], "t_eval": big},
            **SAVED,
        },
    )
    assert "or run fewer scenarios" in estimate_results(runs)["warning"]


def _overrides(settings, tmp_path):
    folder = _study(tmp_path, "s", {"kind": "scenarios", **SAVED, **settings})
    return scenario_overrides(load_study(folder))


def test_a_two_parameter_sweep_runs_every_pair_named_by_their_values(tmp_path):
    runs = _overrides(
        {"sweep": {"tank.kla": [1, 2], "feed.T_offset": {"start": 0, "stop": 1, "num": 2}}},
        tmp_path,
    )
    # The parameters in the study's order (the test helper sorts study.yaml's
    # keys), the first varying slowest; each point named by its values.
    assert list(runs) == ["0.0,1.0", "0.0,2.0", "1.0,1.0", "1.0,2.0"]
    assert runs == {
        "0.0,1.0": {"feed.T_offset": 0.0, "tank.kla": 1.0},
        "0.0,2.0": {"feed.T_offset": 0.0, "tank.kla": 2.0},
        "1.0,1.0": {"feed.T_offset": 1.0, "tank.kla": 1.0},
        "1.0,2.0": {"feed.T_offset": 1.0, "tank.kla": 2.0},
    }


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "gives either scenarios .* or a sweep"),
        (
            {"scenarios": {"a": {}}, "sweep": {"tank.kla": [1.0]}},
            "gives either scenarios .* and not both",
        ),
        ({"scenarios": {"a/b": {}}}, "'a/b' is not a scenario name"),
        ({"scenarios": {"..": {}}}, r"'\.\.' is not a scenario name"),
        ({"sweep": {"a": [1.0], "b": [1.0], "c": [1.0]}}, "a sweep varies at most 2 parameters"),
        ({"sweep": {"tank.kla": []}}, "sweep: tank.kla has no values"),
    ],
)
def test_badly_formed_scenarios_are_refused_when_read(tmp_path, settings, message):
    folder = _study(tmp_path, "bad", {"kind": "scenarios", **SAVED, **settings})
    with pytest.raises(StudyError, match=message):
        load_study(folder)


def test_scenarios_that_save_nothing_are_refused(tmp_path):
    folder = _study(
        tmp_path, "empty", {"kind": "scenarios", "scenarios": {"a": {}}, "boundaries": False}
    )
    with pytest.raises(StudyError, match="a scenarios study saves at least one stream"):
        load_study(folder)


def test_a_scenarios_study_has_no_charts_yet(steady):
    from aquakin.study.charts import chart_specs

    folder, _ = steady
    assert chart_specs(folder) == []


def test_scenario_values_written_as_integers_are_read_as_numbers(tmp_path):
    runs = _overrides({"scenarios": {"a": {"tank.kla": 3}}}, tmp_path)
    assert runs == {"a": {"tank.kla": 3.0}} and isinstance(runs["a"]["tank.kla"], float)



def test_scenarios_in_time_read_back_their_record_and_no_steady_values(swept):
    """A run in time's values are tables (read_results), so study_results
    gives only the record."""
    folder, _ = swept
    results = study_results(folder)
    assert results["steady"] is False and "runs" not in results
    assert list(results["scenarios"]) == [repr(KLA), repr(HIGH_KLA)]
    assert results["scenarios"][repr(KLA)] == {
        "parameters": {"tank.kla": KLA},
        "outcome": "finished",
    }


def test_scenarios_in_time_give_a_runs_index_for_a_front_end_to_chart(swept, tmp_path):
    """study_results carries the index of the first finished run (every run
    saves the same tables); results whose record was deleted carry none."""
    import shutil

    folder, _ = swept
    results = study_results(folder)
    assert results["run_index"] == read_results(folder, scenario=repr(KLA))
    assert "effluent" in results["run_index"]["tables"]["streams"]["groups"]
    copy = tmp_path / "project" / "studies" / "copy"
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("run.yaml"))
    shutil.copy(folder.parents[1] / "flowsheet.yaml", tmp_path / "project" / "flowsheet.yaml")
    (copy / "results" / "scenarios.yaml").unlink()
    damaged = study_results(copy)
    assert damaged["scenarios"] == {} and "run_index" not in damaged


def test_results_whose_record_was_deleted_list_no_scenario(steady, tmp_path):
    """Damaged results (the record removed) read as no scenarios, and asking
    for one says there is none rather than failing to open the file."""
    import shutil

    folder, _ = steady
    copy = tmp_path / "project" / "studies" / "copy"
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("run.yaml"))
    shutil.copy(folder.parents[1] / "flowsheet.yaml", tmp_path / "project" / "flowsheet.yaml")
    (copy / "results" / "scenarios.yaml").unlink()
    from aquakin.study.scenarios import scenario_comparison, scenario_record, scenario_results

    assert scenario_record(copy / "results") == {}
    (copy / "results" / "comparison.csv").unlink()
    assert scenario_comparison(copy / "results") == ({}, {})
    with pytest.raises(StudyError, match=r"no scenario 'base': the scenarios are $"):
        scenario_results(copy / "results", "base")


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"scenarios": ["base"]}, "scenarios"),
        ({"sweep": 3}, "sweep"),
    ],
)
def test_scenarios_or_a_sweep_that_are_not_a_mapping_are_refused(tmp_path, settings, message):
    folder = _study(tmp_path, "bad", {"kind": "scenarios", **SAVED, **settings})
    with pytest.raises(StudyError, match=rf"{message}: Input should be a valid dictionary"):
        load_study(folder)


def _evaluated(project, name):
    """An evaluate study's results: its evaluation and its compliance table."""
    out = project / "studies" / name / "results"
    evaluation = yaml.safe_load((out / "evaluation.yaml").read_text())
    compliance = out / "compliance.csv"
    return evaluation, read_table(compliance) if compliance.is_file() else None


def test_each_steady_scenario_is_evaluated_as_an_evaluate_study_evaluates_it(steady):
    """A scenario's own evaluation files are those of an evaluate study of the
    simulate study of its parameters."""
    folder, _ = steady
    project = folder.parents[1]
    for name in ("base", "aerated"):
        run = folder / "results" / "scenarios" / name
        want, compliance = _evaluated(project, f"steady-{name}-ev")
        assert yaml.safe_load((run / "evaluation.yaml").read_text()) == want
        assert read_table(run / "compliance.csv") == compliance


def test_a_flow_and_a_temperature_have_no_load_to_compare():
    """``comparison.csv`` had a column ``effluent.T.load`` (#2034)."""
    from types import SimpleNamespace

    from aquakin.study.evaluation import evaluation_figures

    entry = {"mean": 2.0, "unit": "x", "load": 3.0, "load_unit": "y"}
    flow = {"mean": 2.0, "unit": "x", "load": None, "load_unit": None}
    effluent = {"Q": flow, "T": entry, "TN": entry}
    data = {"effluent": effluent, "units": {}, "compliance": [], "compliant": True}
    values, _ = evaluation_figures(SimpleNamespace(as_dict=lambda: data))
    assert list(values) == ["effluent.Q", "effluent.T", "effluent.TN", "effluent.TN.load"]


def test_the_comparison_gives_each_scenarios_figures_and_compliance(steady):
    """Each row holds the overridden value, the evaluation's effluent means and
    loads, the limit's value and verdict; the figures' units are recorded."""
    folder, _ = steady
    project = folder.parents[1]
    results = study_results(folder)
    comparison, units = results["comparison"], results["units"]
    assert list(comparison) == ["aerated", "base"]
    assert comparison["aerated"]["tank.kla"] == HIGH_KLA
    assert comparison["base"]["tank.kla"] == KLA
    verdicts = {}
    for name, row in comparison.items():
        evaluation, compliance = _evaluated(project, f"steady-{name}-ev")
        for channel, entry in evaluation["effluent"].items():
            assert row[f"effluent.{channel}"] == pytest.approx(entry["mean"], rel=1e-12)
            assert row[f"effluent.{channel}.load"] == pytest.approx(entry["load"], rel=1e-12)
            assert units[f"effluent.{channel}"] == entry["unit"]
        assert row["limit_1"] == pytest.approx(compliance["value"][0], rel=1e-12)
        assert row["limit_1.passed"] == compliance["passed"][0] == row["compliant"]
        verdicts[name] = row["limit_1.passed"]
    assert verdicts == {"base": "true", "aerated": "false"}
    assert units["limit_1"] == "g_O2/m³"
    table = read_table(folder / "results" / "comparison.csv")
    assert table["scenario"] == ["aerated", "base"]
    assert table["outcome"] == ["finished", "finished"]


def test_the_comparison_of_a_sweep_in_time_is_of_each_runs_evaluation(swept):
    """A point's row in time holds the flow-weighted means an evaluate study
    of the simulate study of its value gives."""
    folder, _ = swept
    comparison = study_results(folder)["comparison"]
    assert list(comparison) == [repr(KLA), repr(HIGH_KLA)]
    row = comparison[repr(HIGH_KLA)]
    evaluation, _ = _evaluated(folder.parents[1], "swept-high-ev")
    for channel, entry in evaluation["effluent"].items():
        assert row[f"effluent.{channel}"] == pytest.approx(entry["mean"], rel=1e-12)
    assert "limit_1" not in row and "compliant" not in row
    low = comparison[repr(KLA)]
    assert low["energy.aeration"] == pytest.approx(row["energy.aeration"] / 2, rel=1e-12)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"window": [0, 1]}, "window: each scenario is a steady state"),
        (
            {"limits": [{"stream": "effluent", "channel": "TN", "max": 10, "basis": "time_above"}]},
            "limits: each scenario is a steady state",
        ),
    ],
)
def test_steady_scenarios_refuse_an_evaluation_in_time_when_read(tmp_path, settings, message):
    folder = _study(tmp_path, "s", {"kind": "scenarios", "scenarios": {"a": {}}, **SAVED, **settings})
    with pytest.raises(StudyError, match=message):
        load_study(folder)


def test_scenarios_give_the_prices_their_costs_used_once(project):
    folder = _study(
        project,
        "priced",
        {
            "kind": "scenarios",
            "scenarios": {"base": {}, "aerated": {"tank.kla": HIGH_KLA}},
            "costs": {"energy_price": 0.12, "currency": "CAD"},
            **SAVED,
        },
    )
    run_study(folder)
    results = study_results(folder)
    prices = results["prices"]
    assert prices["energy_price"] == {"value": 0.12, "unit": "CAD/kWh", "default": False}
    assert prices["sludge_disposal_price"]["default"] is True
    # The comparison is of figures: a price is not one.
    assert not [c for c in results["comparison"]["base"] if "price" in c]


def test_an_evaluation_refused_for_the_runs_fails_the_study(project):
    """A limit on a stream the runs did not save fails the study, naming the
    scenario: the same settings would refuse every run."""
    limit = {"stream": "tank.out", "channel": "SNH", "max": 20, "basis": "max"}
    folder = _study(
        project,
        "unsaved",
        {
            "kind": "scenarios",
            "scenarios": {"a": {}},
            "time": TIME,
            "states": "none",
            "limits": [limit],
            **SAVED,
            "streams": [],
            "boundaries": False,
        },
    )
    with pytest.raises(
        StudyError, match=r"the evaluation of scenario 'a': limit on tank.out.SNH: .*'scenario a'"
    ):
        run_study(folder)
    assert check_study(folder).state == "failed"


def test_a_channel_in_time_is_charted_across_the_scenarios(swept):
    """A series per finished run, each the one a simulate study of its
    parameters charts."""
    from aquakin.study.charts import chart_specs, study_comparison

    folder, single = swept
    ((channel, spec),) = chart_specs(folder, "effluent", ["SNH"])
    assert channel == "SNH"
    assert [s.label for s in spec.series] == [repr(KLA), repr(HIGH_KLA)]
    (want,) = study_comparison([single], "effluent", "SNH").series
    assert spec.series[1].x == want.x and spec.series[1].y == want.y
    assert spec.series[0].y != want.y


def test_a_sweeps_figures_are_charted_against_the_swept_parameter(swept):
    """Without a stream, a chart per effluent mean of the sweep, its points
    those of the comparison and an evaluate study of one point."""
    from aquakin.study.charts import chart_specs

    folder, _ = swept
    charts = dict(chart_specs(folder))
    evaluation, _ = _evaluated(folder.parents[1], "swept-high-ev")
    assert list(charts) == [f"effluent.{c}" for c in evaluation["effluent"]]
    spec = charts["effluent.TN"]
    assert spec.kind == "xy" and spec.x.label == "tank.kla"
    ((label, series),) = [(s.label, s) for s in spec.series]
    assert label == "effluent.TN" and series.x == (KLA, HIGH_KLA)
    assert series.y[1] == pytest.approx(evaluation["effluent"]["TN"]["mean"], rel=1e-12)
    assert spec.y.unit == evaluation["effluent"]["TN"]["unit"]


def test_a_steady_sweep_charts_a_limit_with_its_value(project):
    """A limit's figure is charted with the limit drawn, its points each
    run's judged value."""
    from aquakin.study.charts import chart_specs

    folder = _study(
        project,
        "steady-sweep",
        {"kind": "scenarios", "sweep": {"tank.kla": [HIGH_KLA, KLA]}, "limits": STEADY_LIMITS, **SAVED},
    )
    run_study(folder)
    ((name, spec),) = chart_specs(folder, channels=["limit_1"])
    assert name == "limit_1"
    assert [(r.value, r.label) for r in spec.references] == [(7.3, "limit")]
    table = read_table(folder / "results" / "comparison.csv")
    by_kla = dict(zip(table["tank.kla"], table["limit_1"], strict=True))
    # Drawn in order of the swept value, whatever order the sweep gave.
    assert spec.series[0].x == (KLA, HIGH_KLA)
    assert spec.series[0].y == (by_kla[KLA], by_kla[HIGH_KLA])
    with pytest.raises(KeyError, match=r"the sweep has no figure 'effluent\.XX': its figures are"):
        chart_specs(folder, channels=["effluent.XX"])


def test_a_sweep_charts_a_time_above_limit_at_the_fraction_it_allows(project):
    """The figure is the fraction of the time over ``max``, so its line is
    ``allowed``: the COD is always above 1 g/m³, so both runs fail and both
    points lie above the line (drawn at ``max`` they lay under it)."""
    from aquakin.core.charts import summarize
    from aquakin.study.charts import chart_specs

    limit = {"stream": "effluent", "channel": "COD", "max": 1.0, "basis": "time_above", "allowed": 0.25}
    study = {"kind": "scenarios", "sweep": {"tank.kla": [KLA, HIGH_KLA]}, "time": TIME, **SAVED}
    folder = _study(project, "time-above-sweep", {**study, "limits": [limit]})
    run_study(folder)
    table = read_table(folder / "results" / "comparison.csv")
    assert table["limit_1"] == [1.0, 1.0] and table["limit_1.passed"] == ["false", "false"]
    ((_, spec),) = chart_specs(folder, channels=["limit_1"])
    assert [(r.value, r.label) for r in spec.references] == [(0.25, "limit")]
    assert spec.y.unit == "fraction"
    assert "limit 0.2500: limit_1 above it at 2 of 2 points" in summarize(spec)


def test_named_scenarios_chart_nothing_without_a_stream_and_refuse_half_a_request(steady, swept):
    from aquakin.study.charts import chart_specs

    steady_folder, _ = steady
    with pytest.raises(StudyError, match="these results hold no series in time"):
        chart_specs(steady_folder, "effluent", ["SNH"])
    with pytest.raises(StudyError, match="a chart of a stream across the scenarios needs its channels"):
        chart_specs(swept[0], "effluent")


def test_a_two_parameter_sweep_draws_a_series_per_value_of_the_second():
    """The points of each value of the second parameter, in order of the
    first; a failed run's point is not drawn."""
    from aquakin.study.charts import sweep_chart

    rows = {
        "2.0,0.0": {"a": 2.0, "b": 0.0, "f": 20.0},
        "1.0,0.0": {"a": 1.0, "b": 0.0, "f": 10.0},
        "1.0,5.0": {"a": 1.0, "b": 5.0, "f": None},
        "2.0,5.0": {"a": 2.0, "b": 5.0, "f": 25.0},
    }
    spec = sweep_chart(rows, ["a", "b"], "f", "g/m³")
    assert [(s.label, s.x, s.y, s.unit) for s in spec.series] == [
        ("b = 0", (1.0, 2.0), (10.0, 20.0), "g/m³"),
        ("b = 5", (1.0, 2.0), (None, 25.0), "g/m³"),
    ]
    assert spec.series[1].points == [(2.0, 25.0)]
    assert spec.title == "f (g/m³)" and spec.description == "f against a, by b"
    assert spec.references == ()


def test_a_window_of_a_channel_is_charted_across_the_scenarios(swept):
    """Each run's series over the window is the one a simulate study of its
    parameters charts over it; a study that is not a scenarios study, or no
    channel, is refused."""
    from aquakin.study.charts import scenarios_charts, study_comparison

    folder, single = swept
    ((channel, spec),) = scenarios_charts(folder, "effluent", ["SNH"], (0.1, 0.4))
    (want,) = study_comparison([single], "effluent", "SNH", (0.1, 0.4)).series
    assert channel == "SNH"
    assert spec.series[1].x == want.x and spec.series[1].y == want.y
    assert min(want.x) >= 0.1 and max(want.x) <= 0.4 and len(want.x) < 6
    with pytest.raises(StudyError, match="only a scenarios study has runs to chart across"):
        scenarios_charts(single, "effluent", ["SNH"])
    with pytest.raises(StudyError, match="a chart of a stream across the scenarios needs"):
        scenarios_charts(folder, "effluent", [])


def test_the_assistants_chart_draws_a_stream_across_the_runs_with_a_limit(swept):
    """The ``chart`` tool gives a chart per channel across the runs, each with
    the limit drawn and its numbers in words, at most six of them."""
    from dataclasses import replace

    from aquakin.core.charts import Reference, summarize
    from aquakin.mcp.charts import chart
    from aquakin.study.charts import scenarios_charts

    folder, _ = swept
    picture = chart(str(folder), ["effluent"], ["SNH", "TN"], t=[0.1, 0.4], limit=20.0)
    assert len(picture.png or picture.svg) == 2
    specs = scenarios_charts(folder, "effluent", ["SNH", "TN"], (0.1, 0.4))
    for _, spec in specs:
        drawn = replace(spec, references=[Reference(20.0, "limit")])
        assert summarize(drawn) != summarize(spec)
        assert summarize(drawn) in picture.summary
    seven = ["SS", "XS", "SNH", "SO", "SNO", "SALK", "XB_H"]
    many = chart(str(folder), ["effluent"], seven)
    assert len(many.png or many.svg) == 6
    assert many.summary.endswith("Not drawn (ask for them in another call): XB_H.")
    with pytest.raises(ValueError, match="a scenarios study charts one stream across its runs"):
        chart(str(folder), ["effluent", "feed"], ["SNH"])


def test_the_assistants_chart_draws_the_sweep_figures_it_names(swept, steady):
    """Without streams, a sweep's figures named by ``which`` (any of its
    comparison's), and named scenarios have only tables."""
    from aquakin.core.charts import summarize
    from aquakin.mcp.charts import chart
    from aquakin.study.charts import chart_specs

    folder, _ = swept
    picture = chart(str(folder), which=["effluent.TN.load"])
    ((_, spec),) = chart_specs(folder, channels=["effluent.TN.load"])
    assert len(picture.png or picture.svg) == 1 and summarize(spec) in picture.summary
    with pytest.raises(KeyError, match=r"the sweep has no figure 'effluent\.XX'"):
        chart(str(folder), which=["effluent.XX"])
    named = chart(str(steady[0]))
    assert named.summary.startswith("This study's results are tables") and not named.png


def test_the_assistant_reads_and_balances_one_scenarios_run(swept):
    """``query_results`` and ``mass_balance`` given a scenario read its run, as
    the study functions do."""
    from aquakin.mcp.projects import mass_balance, query_results

    folder, single = swept
    name = repr(HIGH_KLA)
    got = query_results(str(folder), "streams", columns=["effluent.SNH"], scenario=name)
    assert got["columns"] == read_results(single, "streams", columns=["effluent.SNH"])["columns"]
    assert mass_balance(str(folder), scenario=name) == study_mass_balance(single)
    assert mass_balance(str(folder), ["N"], scenario=name) == study_mass_balance(single, ["N"])
