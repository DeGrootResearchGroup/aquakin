"""The ``evaluate`` study: a simulate study's results judged as a plant is.

One aerated ASM1 tank fed a constant influent, with its effluent named. The
simulations an evaluation reads are run once per module (a dynamic one, a
steady state, and one that saves no unit state); a test that changes a study
works on a copy of the project.
"""

import shutil

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
from aquakin.plant.cstr import Aeration
from aquakin.study import (
    StudyError,
    check_study,
    freeze_study,
    list_studies,
    read_named_values,
    read_table,
    read_trajectory,
    run_study,
    study_charts,
    study_results,
)
from tests.helpers import write_study as _study

KLA = 120.0  # 1/d
VOLUME = 1000.0  # m³
Q = 2000.0  # m³/d

DYNAMIC = {
    "kind": "simulate",
    "time": {"t_span": [0, 1], "t_eval": {"start": 0, "stop": 1, "num": 11}},
    "streams": ["effluent"],
    "observables": [{"stream": "effluent", "channels": ["TN", "SNH"]}],
}
STEADY = {
    "kind": "simulate",
    "streams": ["effluent"],
    "observables": [{"stream": "effluent", "channels": ["TN", "SNH"]}],
}
LIMITS = [
    {"stream": "effluent", "channel": "SNH", "max": 20, "basis": "max"},
    {"stream": "effluent", "channel": "TN", "max": 25, "basis": "time_above"},
]


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """A project whose simulations have run: ``sim`` (in time, every unit's
    state saved), ``steady`` and ``bare`` (in time, no unit state saved)."""
    project = tmp_path_factory.mktemp("evaluate") / "project"
    m = aquakin.load_model("asm1")
    p = Plant("tank", time_unit="d")
    aeration = Aeration(kla=KLA)
    p.add_unit(CSTRUnit("tank", m, VOLUME, ["in"], conditions={"T": 293.15}, aeration=aeration))
    feed = InfluentSeries.constant(m, Q=Q, SS=60.0, XS=100.0, SNH=30.0)
    p.add_influent("feed", feed, to="tank.in")
    p.register_stream("effluent", "tank.out")
    p.to_spec(project / "flowsheet.yaml")
    run_study(_study(project, "sim", DYNAMIC))
    run_study(_study(project, "steady", STEADY))
    run_study(_study(project, "bare", {**DYNAMIC, "states": "none"}))
    return project


@pytest.fixture
def project(simulated, tmp_path):
    """A copy of the simulated project, for a test that changes a study."""
    return shutil.copytree(simulated, tmp_path / "project")


def _evaluation(folder):
    return yaml.safe_load((folder / "results" / "evaluation.yaml").read_text())


def test_an_evaluation_averages_the_simulations_effluent_and_checks_its_limits(project):
    """The effluent's flow-weighted means (a constant flow: the trapezoidal time
    average of the series the simulation measured), its loads, the aeration
    energy (``So_sat·V·kLa/1800``), its price and footprint, and each limit
    against the saved series."""
    folder = _study(
        project,
        "ev",
        {
            "kind": "evaluate",
            "simulation": "sim",
            "limits": LIMITS,
            "costs": {"energy_price": 0.1, "currency": "CAD"},
            "grid_factor": 0.4,
        },
    )
    assert run_study(folder).state == "fresh"
    t, measured = read_trajectory(project / "studies" / "sim" / "results" / "measured.csv")
    ev = _evaluation(folder)
    tn = np.trapezoid(measured["effluent.TN"], t) / (t[-1] - t[0])
    assert ev["effluent"]["TN"]["mean"] == pytest.approx(tn, rel=1e-10)
    assert ev["effluent"]["TN"]["load"] == pytest.approx(tn * Q * 1e-3, rel=1e-10)
    assert ev["effluent"]["TN"]["load_unit"] == "kg_N/d"
    assert ev["window"] == [0.0, 1.0] and ev["time_unit"] == "d"
    aeration = 8.0 * VOLUME * KLA / 1800.0
    assert ev["energy"]["aeration"] == pytest.approx(aeration, rel=1e-12)
    assert ev["cost"]["currency"] == "CAD"
    assert ev["cost"]["energy_cost"] == pytest.approx(0.1 * aeration, rel=1e-12)
    assert ev["carbon"]["energy_co2e"] == pytest.approx(0.4 * aeration, rel=1e-12)
    assert "effluent TP: the model 'asm1' does not give it" in ev["notes"]
    assert "indices" in ev and ev["indices"] == {}  # only when asked for
    # Every limit: its statistic against the saved series, and the verdict.
    rows = read_table(folder / "results" / "compliance.csv")
    assert rows["channel"] == ["SNH", "TN"]
    assert rows["value"][0] == pytest.approx(measured["effluent.SNH"].max(), rel=1e-10)
    assert rows["passed"] == ["true", "false"]  # TN is over 25 the whole day
    assert rows["value"][1] == 1.0 and rows["unit"] == ["g_N/m³", "fraction"]
    assert ev["compliant"] is False and "compliance" not in ev


def test_an_evaluation_reads_the_window_it_is_given(project):
    """Only the saved times in the window are averaged."""
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "sim", "window": [0.5, 1]})
    run_study(folder)
    t, measured = read_trajectory(project / "studies" / "sim" / "results" / "measured.csv")
    keep = t >= 0.5
    tn = np.trapezoid(measured["effluent.TN"][keep], t[keep]) / 0.5
    ev = _evaluation(folder)
    assert ev["window"] == [0.5, 1.0]
    assert ev["effluent"]["TN"]["mean"] == pytest.approx(tn, rel=1e-10)
    assert not (folder / "results" / "compliance.csv").exists()  # no limits
    assert ev["compliant"] is True
    read = study_results(folder)
    assert "table" not in read and read["evaluation"]["window"] == [0.5, 1.0]


def test_an_evaluation_of_a_steady_state_reports_its_values(project):
    """A steady state is one time: its figures are the saved values, its
    channels those asked for, and the benchmark indices when asked for."""
    folder = _study(
        project,
        "ev",
        {
            "kind": "evaluate",
            "simulation": "steady",
            "channels": ["TN", "SNH"],
            "indices": True,
            "limits": [{"stream": "effluent", "channel": "TN", "max": 100, "basis": "mean"}],
        },
    )
    run_study(folder)
    saved = read_named_values(project / "studies" / "steady" / "results" / "measured.yaml")
    ev = _evaluation(folder)
    assert list(ev["effluent"]) == ["TN", "SNH"]
    assert ev["effluent"]["TN"]["mean"] == pytest.approx(saved["effluent"]["TN"], rel=1e-10)
    assert ev["effluent"]["SNH"]["mean"] == pytest.approx(saved["effluent"]["SNH"], rel=1e-10)
    assert ev["window"] == [0.0, 0.0] and "EQI" in ev["indices"]
    rows = read_table(folder / "results" / "compliance.csv")
    assert rows["value"] == [pytest.approx(saved["effluent"]["TN"], rel=1e-10)]
    assert ev["compliant"] is True


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"window": [0, 1]}, "window: the simulation 'steady' is a steady state"),
        (
            {"limits": LIMITS},
            r"limits: .* states its mean or max or load, not \['TN \(time_above\)'\]",
        ),
    ],
)
def test_a_steady_state_refuses_what_only_a_series_has(project, settings, message):
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "steady", **settings})
    with pytest.raises(StudyError, match=message):
        run_study(folder)


def test_an_evaluation_goes_stale_with_its_settings_and_its_simulation(project):
    """Rerunning an unchanged simulation reproduces its results, which leaves the
    evaluation fresh; a simulation run otherwise, or a flowsheet changed under it,
    makes it stale."""
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "sim"})
    run_study(folder)
    assert check_study(folder).state == "fresh"
    sim = project / "studies" / "sim"
    run_study(sim, replace=True)
    assert check_study(folder).state == "fresh"
    (sim / "study.yaml").write_text((sim / "study.yaml").read_text().replace("num: 11", "num: 6"))
    run_study(sim, replace=True)
    status = check_study(folder)
    assert status.state == "stale"
    assert status.reasons == [
        "the run of the simulate study it evaluates has changed",
        "the setup of the simulate study it evaluates has changed",
    ]
    run_study(folder, replace=True)
    assert check_study(folder).state == "fresh"
    (folder / "study.yaml").write_text(
        yaml.safe_dump({"study": {"kind": "evaluate", "simulation": "sim", "limits": LIMITS}})
    )
    assert check_study(folder).reasons == ["the study's settings have changed"]
    (project / "flowsheet.yaml").write_text(
        (project / "flowsheet.yaml").read_text().replace("2000.0", "2100.0")
    )
    assert check_study(folder).reasons == [
        "the study's settings have changed",
        "the flowsheet of the simulate study it evaluates has changed",
    ]


def test_an_evaluation_of_a_simulation_that_is_not_fresh_is_refused(project):
    """Following the advice (run the simulation again) lets it run."""
    sim = project / "studies" / "sim"
    text = (sim / "study.yaml").read_text().replace("stop: 1", "stop: 1.0")
    (sim / "study.yaml").write_text(text.replace("num: 11", "num: 6"))
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "sim"})
    message = (
        r"simulation: the simulate study 'sim' is stale \(the study's settings have changed\); "
        r"run it, so its results are fresh, before evaluating them"
    )
    with pytest.raises(StudyError, match=message):
        run_study(folder)
    run_study(sim, replace=True)
    assert run_study(folder).state == "fresh"
    t, _ = read_trajectory(sim / "results" / "measured.csv")
    assert t.size == 6


def test_an_evaluation_of_a_simulation_without_its_states_says_how_to_save_them(project):
    """Without every unit's state only the saved streams are evaluated: the
    same effluent, limits and EQI as from the rebuilt plant, no energy or
    sludge, and a note saying to run the simulation with ``states: all``, which
    then gives the energy too."""
    settings = {"limits": LIMITS, "indices": True}
    whole = _study(project, "whole", {"kind": "evaluate", "simulation": "sim", **settings})
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "bare", **settings})
    run_study(whole)
    assert run_study(folder).state == "fresh"
    ev, reference = _evaluation(folder), _evaluation(whole)
    for name, figures in reference["effluent"].items():
        for key, value in figures.items():
            expected = pytest.approx(value, rel=1e-12) if isinstance(value, float) else value
            assert ev["effluent"][name][key] == expected
    assert ev["indices"]["EQI"] == pytest.approx(reference["indices"]["EQI"], rel=1e-12)
    rows = read_table(folder / "results" / "compliance.csv")
    expected = read_table(whole / "results" / "compliance.csv")
    assert rows["passed"] == expected["passed"] == ["true", "false"]
    np.testing.assert_allclose(rows["value"], expected["value"], rtol=1e-12)
    assert ev["energy"] == {} and ev["sludge"] == {} and ev["cost"] is None
    assert ev["notes"][-1] == (
        "the simulation 'bare' did not save every unit's state, so only its streams were "
        "evaluated; run it with states: all for the energy and sludge"
    )
    bare = project / "studies" / "bare"
    (bare / "study.yaml").write_text(yaml.safe_dump({"study": {**DYNAMIC, "states": "all"}}))
    run_study(bare, replace=True)
    run_study(folder, replace=True)
    assert _evaluation(folder)["energy"]["aeration"] == pytest.approx(
        8.0 * VOLUME * KLA / 1800.0, rel=1e-12
    )


def test_a_limit_on_a_stream_the_simulation_did_not_save_says_how_to_save_it(project):
    """Without the unit states a limit reads only a saved stream, found by its
    name or its ``unit.port``; one not saved is refused, and saving it in the
    simulation's ``streams`` lets the evaluation run."""
    quiet = {**DYNAMIC, "states": "none", "streams": [], "boundaries": False}
    sim = _study(project, "quiet", quiet)
    run_study(sim)
    limit = {"stream": "tank.out", "channel": "SNH", "max": 20, "basis": "max"}
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "quiet", "limits": [limit]})
    with pytest.raises(
        StudyError,
        match=r"limit on tank.out.SNH: the simulation 'quiet' did not save the stream "
        r"'tank.out' or every unit's state; add tank.out to its streams, or run it with "
        r"states: all",
    ):
        run_study(folder)
    (sim / "study.yaml").write_text(yaml.safe_dump({"study": {**quiet, "streams": ["effluent"]}}))
    run_study(sim, replace=True)
    assert run_study(folder).state == "fresh"
    t, measured = read_trajectory(sim / "results" / "measured.csv")
    value = read_table(folder / "results" / "compliance.csv")["value"][0]
    assert value == pytest.approx(measured["effluent.SNH"].max(), rel=1e-12)


def test_the_charts_of_an_evaluation_without_the_states_are_of_its_saved_streams(project):
    """A chart per limit from the streams saved, its series the saved channel
    in the window and its verdict that of ``compliance.csv``."""
    from aquakin.study.charts import chart_specs

    limit = {"stream": "effluent", "channel": "TN", "max": 25, "period": 0.25}
    folder = _study(
        project,
        "ev",
        {"kind": "evaluate", "simulation": "bare", "limits": [limit], "window": [0.5, 1]},
    )
    run_study(folder)
    ((name, spec),) = chart_specs(folder)
    assert name == "limit 1: effluent.TN"
    t, measured = read_trajectory(project / "studies" / "bare" / "results" / "measured.csv")
    keep = t >= 0.5
    np.testing.assert_allclose(spec.series[0].x, t[keep], rtol=1e-12)
    np.testing.assert_allclose(spec.series[0].y, measured["effluent.TN"][keep], rtol=1e-10)
    table = read_table(folder / "results" / "compliance.csv")
    assert max(spec.series[1].y) == pytest.approx(float(table["value"][0]), rel=1e-12)
    assert spec.description.endswith("exceeded") and table["passed"] == ["false"]


def test_an_evaluations_aeration_settings_set_its_energy(project):
    """``do_saturation`` scales the benchmark aeration energy
    (``So_sat·V·kLa/1800``); an ``aeration_system`` replaces it with the
    blowers' energy and reports their air flow, as ``blower_energy`` gives
    them for the tank's constant kLa."""
    from aquakin.plant.aeration_system import AerationSystem, blower_energy, required_airflow

    saturated = _study(project, "sat", {"kind": "evaluate", "simulation": "sim", "do_saturation": 9.5})
    run_study(saturated)
    assert _evaluation(saturated)["energy"]["aeration"] == pytest.approx(
        9.5 * VOLUME * KLA / 1800.0, rel=1e-12
    )
    design = {"depth": 4.5, "blower_efficiency": 0.7}
    blowers = _study(project, "blow", {"kind": "evaluate", "simulation": "sim", "aeration_system": design})
    run_study(blowers)
    energy = _evaluation(blowers)["energy"]
    system = AerationSystem(**design)
    t = np.linspace(0.0, 1.0, 11)
    kla = np.full((t.size, 1), KLA)
    assert energy["aeration"] == pytest.approx(
        blower_energy(t, kla, np.array([VOLUME]), system), rel=1e-12
    )
    airflow = float(required_airflow(KLA, VOLUME, system))
    assert energy["air_flow"] == pytest.approx(airflow, rel=1e-12)


def test_an_evaluate_studys_settings_reach_the_evaluation_and_unset_ones_keep_its_defaults():
    """Each setting of ``study.yaml`` is the ``EvaluationSettings`` field of its
    name; one left out keeps that field's default."""
    from aquakin.plant.aeration_system import AerationSystem
    from aquakin.plant.performance import EvaluationSettings
    from aquakin.study.evaluation import evaluation_settings
    from aquakin.study.study import _Study

    given = {
        "aeration_system": {"depth": 4, "sote": 0.3},  # a whole number, as YAML reads 4
        "do_saturation": 9.0,
        "digester_feed_T_C": 12,
        "digester_T_C": 37.0,
    }
    study = _Study(kind="evaluate", simulation="sim", **given)
    settings = evaluation_settings(study, steady=False)
    assert settings.aeration_system == AerationSystem(depth=4.0, sote=0.3)
    assert (settings.do_saturation, settings.digester_feed_T_C, settings.digester_T_C) == (
        9.0,
        12.0,
        37.0,
    )
    assert isinstance(settings.digester_feed_T_C, float)
    defaults = EvaluationSettings()
    bare = evaluation_settings(_Study(kind="evaluate", simulation="sim"), steady=False)
    assert bare.aeration_system is None
    assert (bare.do_saturation, bare.digester_feed_T_C, bare.digester_T_C) == (
        defaults.do_saturation,
        defaults.digester_feed_T_C,
        defaults.digester_T_C,
    )


def test_a_frozen_evaluation_keeps_the_simulation_it_read(project):
    """Its snapshot holds a frozen copy of the simulation, results included, so
    it stays fresh, and runs again, once the project's simulation is gone."""
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "sim"})
    run_study(folder)
    before = _evaluation(folder)
    record = freeze_study(folder)
    assert record["from"] == "sim"
    copy = folder / "snapshot" / "simulation"
    assert (copy / "frozen.yaml").is_file() and (copy / "results" / "states" / "tank.csv").is_file()
    shutil.rmtree(project / "studies" / "sim")
    assert check_study(folder).state == "fresh"
    run_study(folder, replace=True)
    assert _evaluation(folder) == before


@pytest.mark.parametrize(
    "study, message",
    [
        ({"kind": "evaluate"}, "an evaluate study needs simulation"),
        (
            {"kind": "evaluate", "simulation": "sim", "flowsheet": "other.yaml"},
            "an evaluate study evaluates the run of its simulate study, on that study's "
            "plant; it takes no flowsheet",
        ),
        (
            {"kind": "evaluate", "simulation": "../sim"},
            "simulation names a simulate study of this project by its name",
        ),
        (
            {"kind": "evaluate", "simulation": "sim", "window": [1, 0]},
            "window must run from an earlier time to a later one",
        ),
        (
            {
                "kind": "evaluate",
                "simulation": "sim",
                "limits": [{"stream": "effluent", "channel": "TSS", "max": 25, "basis": "percentile"}],
            },
            r"limits: a percentile limit needs q in \(0, 100\]",
        ),
        (
            {"kind": "evaluate", "simulation": "sim", "aeration_system": {"depth": -1}},
            "aeration_system: AerationSystem depth must be > 0, got -1.0",
        ),
        (
            {"kind": "evaluate", "simulation": "sim", "aeration_system": {"sote": 0.3}},
            "aeration_system.depth",
        ),
    ],
)
def test_an_evaluate_study_that_cannot_run_is_refused_when_read(project, study, message):
    folder = _study(project, "ev", study)
    with pytest.raises(StudyError, match=message):
        check_study(folder)


@pytest.mark.parametrize(
    "simulation, limits, message",
    [
        ("nothing", [], "simulation: this project has no study 'nothing'"),
        ("ev0", [], "simulation: 'ev0' is an evaluate study; an evaluate study evaluates"),
        (
            "sim",
            [{"stream": "nowhere", "channel": "TN", "max": 10}],
            "the evaluation of 'sim': .*nowhere",
        ),
    ],
)
def test_an_evaluation_of_what_it_cannot_evaluate_is_refused_when_run(
    project, simulation, limits, message
):
    _study(project, "ev0", {"kind": "evaluate", "simulation": "sim"})
    folder = _study(
        project, "ev", {"kind": "evaluate", "simulation": simulation, "limits": limits}
    )
    with pytest.raises(StudyError, match=message):
        run_study(folder)


def test_an_evaluations_results_read_back_with_every_figures_unit(project):
    """What a front end reads: the figures, each section's units (the cost's in
    its currency), the compliance table, a chart per limit, and no flowsheet of
    its own."""
    folder = _study(
        project,
        "ev",
        {
            "kind": "evaluate",
            "simulation": "sim",
            "limits": LIMITS[:1],
            "costs": {"energy_price": 0.1, "currency": "CAD"},
        },
    )
    run_study(folder)
    results = study_results(folder)
    assert results["kind"] == "evaluate" and results["state"] == "fresh"
    assert results["files"] == ["compliance.csv", "evaluation.yaml", "index.yaml"]
    units = results["evaluation"]["units"]
    assert units["energy"]["aeration"] == "kWh/d" and units["energy"]["per_m3"] == "kWh/m³"
    assert units["cost"]["total_per_day"] == "CAD/d" and units["cost"]["annual_total"] == "CAD/yr"
    # Every price used, by name, and whether the study gave it; no carbon charge without
    # a footprint.
    prices = results["evaluation"]["cost"]["prices"]
    assert prices["energy_price"] == {"value": 0.1, "unit": "CAD/kWh", "default": False}
    assert prices["sludge_disposal_price"] == {
        "value": 0.35, "unit": "CAD/kg_TSS", "default": True
    }
    assert list(prices) == [
        "energy_price", "carbon_price", "sludge_disposal_price", "biogas_value", "capex_annual"
    ]
    assert "sludge" not in units  # the plant names no wastage, so none is reported
    assert results["table"]["channel"] == ["SNH"] and results["table"]["passed"] == ["true"]
    assert results["index"]["tables"]["compliance"]["rows"] == 1
    assert [c["channel"] for c in study_charts(folder)] == ["limit 1: effluent.SNH"]
    listed = {s["name"]: s for s in list_studies(project)}
    assert listed["ev"]["flowsheet"] is None and listed["sim"]["flowsheet"] is not None


def test_an_evaluations_charts_show_each_limit_as_it_was_checked(project):
    """A chart per limit, on the simulation rebuilt as the run rebuilt it: a
    period limit's largest step is the value ``compliance.csv`` holds, its worst
    period starts where that table says, and the evaluation's window holds."""
    from aquakin.core.charts import to_svg
    from aquakin.study.charts import chart_specs

    limits = [*LIMITS, {"stream": "effluent", "channel": "TN", "max": 25, "period": 0.25}]
    folder = _study(project, "ev",
                    {"kind": "evaluate", "simulation": "sim", "limits": limits, "window": [0, 1]})
    run_study(folder)
    named = chart_specs(folder)
    assert [n for n, _ in named] == [
        "limit 1: effluent.SNH", "limit 2: effluent.TN", "limit 3: effluent.TN"]
    assert study_charts(folder) == [{"channel": n, "svg": to_svg(s)} for n, s in named]
    table = read_table(folder / "results" / "compliance.csv")
    monthly = named[2][1]
    steps = monthly.series[1]
    assert max(steps.y) == pytest.approx(float(table["value"][2]), rel=1e-12)
    assert monthly.spans[0].start == pytest.approx(float(table["worst_start"][2]), rel=1e-12)
    t, measured = read_trajectory(project / "studies" / "sim" / "results" / "measured.csv")
    np.testing.assert_allclose(monthly.series[0].y, measured["effluent.TN"], rtol=1e-10)
    assert [r.value for r in monthly.references] == [25.0]


def test_an_evaluation_has_no_charts_of_a_steady_state_a_stale_simulation_or_no_limit(project):
    """A steady state is one time; a simulation changed since may no longer be
    the plant evaluated; an evaluation without limits has none to draw."""
    steady = _study(project, "on_steady",
                    {"kind": "evaluate", "simulation": "steady", "limits": LIMITS[:1]})
    run_study(steady)
    assert study_charts(steady) == []
    plain = _study(project, "plain", {"kind": "evaluate", "simulation": "sim"})
    run_study(plain)
    assert study_charts(plain) == []
    folder = _study(project, "ev", {"kind": "evaluate", "simulation": "sim", "limits": LIMITS})
    run_study(folder)
    assert len(study_charts(folder)) == 2
    sim = project / "studies" / "sim"
    (sim / "study.yaml").write_text((sim / "study.yaml").read_text().replace("num: 11", "num: 6"))
    assert study_charts(folder) == []


@pytest.mark.parametrize("states", ["all", "none"])
def test_a_saved_simulations_streams_are_in_its_time_unit(project, states):
    """A simulation run in hours on a plant in days saves its times in hours;
    the stream an evaluation reads back says so (``time_unit``) and carries
    those times, whether it is rebuilt from the saved states or read from the
    saved streams."""
    from aquakin.study.evaluation import saved_simulation
    from aquakin.study.simulate import study_plant
    from aquakin.study.study import load_study

    time = {"t_span": [0, 6], "t_eval": {"start": 0, "stop": 6, "num": 7}, "time_unit": "h"}
    folder = _study(project, f"hourly_{states}", {**DYNAMIC, "time": time, "states": states})
    run_study(folder)
    study = load_study(folder)
    saved = saved_simulation(study_plant(folder, study), folder / "results", study, "h", "read")
    if states == "all":
        stream = saved.plant.stream(saved.solution, "effluent", saved.params)
    else:
        stream = saved.streams["effluent"]
    assert stream.time_unit == "h"
    np.testing.assert_allclose(np.asarray(stream.t), np.arange(7.0), rtol=1e-12)
    # The flow stays per the plant's day, which an exported file must say.
    assert stream.to_csv().startswith("t [h],Q [m3/d],")


def _on_clock(project, clock, per_day):
    """The evaluations of one steady plant written on ``clock``: an evaluate
    study's, and the row of a one-scenario study's comparison table."""
    m = aquakin.load_model("asm1")
    p = Plant("tank", time_unit=clock)
    aeration = Aeration(kla=KLA / per_day)
    p.add_unit(CSTRUnit("tank", m, VOLUME, ["in"], conditions={"T": 293.15}, aeration=aeration))
    feed = InfluentSeries.constant(m, Q=Q, SS=60.0, XS=100.0, SNH=30.0)  # per day, asm1's clock
    p.add_influent("feed", feed, to="tank.in")
    p.register_stream("effluent", "tank.out")
    p.to_spec(project / "flowsheet.yaml")
    limits = [{"stream": "effluent", "channel": "TN", "max": 20, "basis": "load"}]
    run_study(_study(project, "steady", STEADY))
    run_study(_study(project, "ev", {"kind": "evaluate", "simulation": "steady", "limits": limits}))
    scenarios = {**STEADY, "kind": "scenarios", "scenarios": {"base": {}}, "limits": limits}
    run_study(_study(project, "runs", scenarios))
    results = project / "studies" / "runs" / "results"
    return (
        _evaluation(project / "studies" / "ev"),
        read_table(results / "comparison.csv"),
        yaml.safe_load((results / "scenarios.yaml").read_text())["units"],
    )


def test_loads_and_limits_in_studies_are_per_day_on_any_clock(tmp_path):
    """On an hour clock the load was per hour, so a limit of 20 kg/d was met at a
    load near 60, and the comparison table gave no unit beside the number."""
    (day, row, units), (hour, hour_row, hour_units) = (
        _on_clock(tmp_path / clock, clock, per_day) for clock, per_day in (("d", 1.0), ("h", 24.0))
    )
    # No nitrogen leaves an aerated tank but in its effluent; a steady solve stops
    # within a few parts in a million of it.
    fed = pytest.approx(30.0 * Q * 1e-3, rel=1e-5)
    for ev, table, named in ((day, row, units), (hour, hour_row, hour_units)):
        assert ev["effluent"]["TN"]["load"] == fed
        assert ev["effluent"]["TN"]["load_unit"] == "kg_N/d"
        assert not ev["compliant"]
        (load,) = table["effluent.TN.load"]
        assert float(load) == fed
        assert named["effluent.TN.load"] == "kg_N/d"
    assert not any("load limit is read per day" in n for n in day["notes"])
    assert any("load limit is read per day" in n for n in hour["notes"])
