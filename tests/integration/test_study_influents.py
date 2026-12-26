"""A study that feeds an influent of its flowsheet from a table of its own
(``influents:``), and a scenario that feeds one from a table of its own.

A one-tank ASM1 plant is fed a constant influent of 2000 m³/d with ``SS = 60``;
the study's table gives 2500 m³/d with ``SS = 120``. Each check compares the
study against the same study of a second flowsheet whose influent is the table's,
which is how a user would otherwise answer the question: the two must give the
same numbers, and differ from the flowsheet's own feed.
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
    create_study,
    plant_choices,
    read_results,
    run_study,
    study_mass_balance,
    study_results,
)
from aquakin.study.influents import StudyPlant
from tests.helpers import write_study as _study

# g/m³; SALK in mol/m³. Without alkalinity the steady state would need a
# negative SALK, which the clamped PTC iteration cannot reach, and each
# steady study would fall back to a forward run several times as slow.
FEED = {"XS": 100.0, "SNH": 30.0, "SALK": 7.0}
# (Q m³/d, SS g/m³): the flowsheet's feed, and the study's table. The flows
# differ so that an evaluation's energy per m³ tells which feed it rebuilt.
FLOWSHEET, TABLED = (2000.0, 60.0), (2500.0, 120.0)
TABLE = "t,Q,SS,XS,SNH,SALK\n0,2500,120,100,30,7\n1,2500,120,100,30,7\n"
# The flowsheet's own feed as a table: a scenario that takes it undoes the
# study's table, so its run is the flowsheet's.
OWN = "t,Q,SS,XS,SNH,SALK\n0,2000,60,100,30,7\n1,2000,60,100,30,7\n"
SAVED = {"streams": ["effluent"], "observables": [{"stream": "effluent", "channels": ["SS"]}]}
TIME = {"t_span": [0, 0.5], "t_eval": {"start": 0, "stop": 0.5, "num": 6}}


def _project(root, feed):
    """A project of one aerated tank fed a constant influent ``(Q, SS)``."""
    q, ss = feed
    m = aquakin.load_model("asm1")
    p = Plant("tank", time_unit="d")
    p.add_unit(
        CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}, aeration=Aeration(kla=120.0))
    )
    p.add_influent("feed", InfluentSeries.constant(m, Q=q, SS=ss, **FEED), to="tank.in")
    p.register_stream("effluent", "tank.out")
    p.to_spec(root / "flowsheet.yaml")
    return root


@pytest.fixture(scope="module")
def projects(tmp_path_factory):
    """The project whose study reads the table, and the one whose flowsheet
    feeds what the table gives, each with a steady and a dynamic simulation.
    The steady ones are run here; the runs in time, in :func:`runs_in_time`,
    only for the tests that read them."""
    root = tmp_path_factory.mktemp("influents")
    table, reference = _project(root / "table", FLOWSHEET), _project(root / "reference", TABLED)
    (table / "feed.csv").write_text(TABLE)
    (table / "own.csv").write_text(OWN)
    for name, extra in (("steady", {}), ("dynamic", {"time": TIME})):
        create_study(table, name, {"kind": "simulate", "influents": {"feed": "feed.csv"}, **SAVED, **extra})
        create_study(reference, name, {"kind": "simulate", **SAVED, **extra})
        _study(table, f"{name}-plain", {"kind": "simulate", **SAVED, **extra})
    # Each scenario keeps the study's table or replaces it with its own.
    scenarios = {"wide": {}, "own": {"influents": {"feed": "own.csv"}}}
    create_study(
        table,
        "scenarios",
        {"kind": "scenarios", "influents": {"feed": "feed.csv"}, "scenarios": scenarios, "time": TIME, **SAVED},
    )
    for folder in ("steady", "steady-plain"):
        run_study(table / "studies" / folder)
    run_study(reference / "studies" / "steady")
    return table, reference


@pytest.fixture(scope="module")
def runs_in_time(projects):
    """:func:`projects` with its dynamic simulations and scenarios run too. A
    fixture of its own, so a test of the steady runs or of the projects alone
    does not wait for them."""
    table, reference = projects
    for folder in ("dynamic", "dynamic-plain", "scenarios"):
        run_study(table / "studies" / folder)
    run_study(reference / "studies" / "dynamic")
    return projects


def _effluent_ss(folder):
    return read_results(folder, "measured", columns=["effluent.SS"])["columns"]["effluent.SS"]


def test_create_copies_the_table_into_the_study(projects):
    table, _ = projects
    folder = table / "studies" / "steady"
    assert (folder / "feed.csv").read_text() == TABLE
    saved = yaml.safe_load((folder / "study.yaml").read_text())["study"]
    assert saved["influents"] == {"feed": "feed.csv"}


def test_a_table_replaces_every_setting_of_a_feed():
    """A new influent setting is one a table replaces, or is listed here as one
    it leaves: ``constants`` was in neither and stopped the run (#2034)."""
    from aquakin.plant.catalog import unit_kind
    from aquakin.study.influents import _FEED

    kept = {"model"}
    names = {s.name for s in unit_kind("influent").settings}
    assert set(_FEED) | kept == names and not kept & set(_FEED)


def test_a_table_replaces_a_feed_with_named_constants(projects, tmp_path):
    table, _ = projects
    spec = yaml.safe_load((table / "flowsheet.yaml").read_text())
    spec["units"]["feed"].update(Q="Q0 + 0*t", constants={"Q0": 2000.0})
    (tmp_path / "flowsheet.yaml").write_text(yaml.safe_dump(spec))
    (tmp_path / "feed.csv").write_text(TABLE)
    plant = StudyPlant(tmp_path / "flowsheet.yaml", {"feed": tmp_path / "feed.csv"}).build()
    assert float(plant.influents["feed"].Q[0]) == TABLED[0]


def test_a_scenario_may_vary_what_another_scenarios_table_does_not_have(tmp_path):
    """``feed.T_offset`` is a parameter only of a plant whose feed has a
    temperature: the scenario with a table without one has an empty cell."""
    project = _project(tmp_path, FLOWSHEET)
    warm = OWN.replace("Q,", "Q,T,").replace(",2000,", ",2000,293.15,")
    (project / "warm.csv").write_text(warm)
    (project / "own.csv").write_text(OWN)
    scenarios = {
        "warmer": {"influents": {"feed": "warm.csv"}, "feed.T_offset": 2.0},
        "plain": {"influents": {"feed": "own.csv"}},
    }
    folder = create_study(project, "s", {"kind": "scenarios", "scenarios": scenarios, **SAVED})
    run_study(folder)
    rows = study_results(folder)["comparison"]
    assert rows["warmer"]["feed.T_offset"] == 2.0
    assert rows["plain"].get("feed.T_offset") is None


def test_a_steady_state_is_fed_from_the_table(projects):
    table, reference = projects
    got = study_results(table / "studies" / "steady")["measured"]["effluent"]["SS"]
    want = study_results(reference / "studies" / "steady")["measured"]["effluent"]["SS"]
    plain = study_results(table / "studies" / "steady-plain")["measured"]["effluent"]["SS"]
    # One steady solve of the same plant either way: equal to the solver's tolerance.
    assert got == pytest.approx(want, rel=1e-8)
    assert got != pytest.approx(plain, rel=1e-3)


def test_a_run_in_time_is_fed_from_the_table(runs_in_time):
    table, reference = runs_in_time
    got = np.asarray(_effluent_ss(table / "studies" / "dynamic"))
    want = np.asarray(_effluent_ss(reference / "studies" / "dynamic"))
    plain = np.asarray(_effluent_ss(table / "studies" / "dynamic-plain"))
    # A constant table interpolates to the constant feed, so the right-hand
    # sides are equal and the two adaptive solves agree far inside their rtol.
    np.testing.assert_allclose(got, want, rtol=1e-8)
    assert abs(got[-1] - plain[-1]) > 1.0


def test_the_rebuilt_run_is_fed_from_the_table(runs_in_time):
    """The mass balance reads the influent of the rebuilt plant: with the
    flowsheet's feed it would differ from the reference's."""
    table, reference = runs_in_time
    got = study_mass_balance(table / "studies" / "dynamic")
    assert got == study_mass_balance(reference / "studies" / "dynamic")
    assert got != study_mass_balance(table / "studies" / "dynamic-plain")


@pytest.mark.parametrize("name", ["steady", "dynamic"])
def test_an_evaluation_rebuilds_the_plant_the_simulation_ran(runs_in_time, name):
    table, reference = runs_in_time
    evaluations = []
    for project in (table, reference):
        folder = _study(project, f"judge-{name}", {"kind": "evaluate", "simulation": name})
        run_study(folder)
        evaluations.append(yaml.safe_load((folder / "results" / "evaluation.yaml").read_text()))
    assert evaluations[0] == evaluations[1]


def test_a_changed_table_makes_the_study_stale(projects, tmp_path):
    table, _ = projects
    copy = tmp_path / "project"
    shutil.copytree(table, copy)
    folder = copy / "studies" / "steady"
    assert check_study(folder).state == "fresh"
    (folder / "feed.csv").write_text(TABLE.replace("120", "90"))
    status = check_study(folder)
    assert status.state == "stale"
    # The table is in the study's fingerprint, as a data table is.
    assert status.reasons == ["the study's settings have changed"]


def test_plant_choices_lists_the_influents(projects):
    table, _ = projects
    assert plant_choices(table / "flowsheet.yaml")["influents"] == ["feed"]


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("tank", "influents: 'tank' is not an influent; the flowsheet's influents are feed"),
        ("inflow", "influents: 'inflow' is not a unit of it; the flowsheet's influents are feed"),
    ],
)
def test_a_unit_that_is_not_an_influent_is_refused(projects, name, message):
    table, _ = projects
    target = StudyPlant(table / "flowsheet.yaml", {name: table / "feed.csv"})
    with pytest.raises(StudyError, match=message):
        target.build()


def test_a_run_naming_no_influent_records_the_refusal(projects):
    table, _ = projects
    folder = _study(table, "wrong", {"kind": "simulate", "influents": {"tank": "feed.csv"}, **SAVED})
    shutil.copyfile(table / "feed.csv", folder / "feed.csv")
    with pytest.raises(StudyError, match="'tank' is not an influent"):
        run_study(folder)


def test_a_study_of_another_study_takes_no_influents(projects):
    table, _ = projects
    with pytest.raises(StudyError, match="it takes no influents of its own"):
        create_study(
            table,
            "judge-fed",
            {"kind": "evaluate", "simulation": "steady", "influents": {"feed": "feed.csv"}},
        )


def test_a_reactor_study_takes_no_influents(projects):
    table, _ = projects
    study = {
        "kind": "calibrate",
        "reactor": {"model": "asm1"},
        "experiments": [{"data": "x.csv"}],
        "free": ["asm1.mu_H"],
        "observed": ["SS"],
        "sigma": [1.0],
        "influents": {"feed": "feed.csv"},
    }
    with pytest.raises(StudyError, match="influents"):
        create_study(table, "reactor-fed", study)


def _scenario_ss(folder, name):
    got = read_results(folder, "measured", scenario=name, columns=["effluent.SS"])
    return np.asarray(got["columns"]["effluent.SS"])


def test_each_scenario_is_fed_from_its_own_table_or_the_studys(runs_in_time):
    """The scenario that names no table runs as the study fed the study's table;
    the one with its own table runs as the flowsheet's own feed, which is what
    that table gives."""
    table, _ = runs_in_time
    folder = table / "studies" / "scenarios"
    fed = np.asarray(_effluent_ss(table / "studies" / "dynamic"))
    plain = np.asarray(_effluent_ss(table / "studies" / "dynamic-plain"))
    # The same right-hand sides either way: the solves agree far inside their rtol.
    np.testing.assert_allclose(_scenario_ss(folder, "wide"), fed, rtol=1e-8)
    np.testing.assert_allclose(_scenario_ss(folder, "own"), plain, rtol=1e-8)


def test_a_scenarios_rebuilt_run_is_fed_from_its_own_table(runs_in_time):
    table, _ = runs_in_time
    folder = table / "studies" / "scenarios"
    got = study_mass_balance(folder, scenario="own")
    assert got == study_mass_balance(table / "studies" / "dynamic-plain")
    assert study_mass_balance(folder, scenario="wide") == study_mass_balance(
        table / "studies" / "dynamic"
    )


def test_the_record_and_the_study_hold_a_scenarios_own_table(runs_in_time):
    table, _ = runs_in_time
    folder = table / "studies" / "scenarios"
    assert (folder / "own.csv").read_text() == OWN
    record = yaml.safe_load((folder / "results" / "scenarios.yaml").read_text())["scenarios"]
    assert record == {
        "wide": {"parameters": {}, "outcome": "finished"},
        "own": {"parameters": {}, "influents": {"feed": "own.csv"}, "outcome": "finished"},
    }


def test_a_changed_scenario_table_makes_the_study_stale(runs_in_time, tmp_path):
    table, _ = runs_in_time
    copy = tmp_path / "project"
    shutil.copytree(table, copy)
    folder = copy / "studies" / "scenarios"
    assert check_study(folder).state == "fresh"
    (folder / "own.csv").write_text(OWN.replace("60", "50"))
    status = check_study(folder)
    assert status.state == "stale"
    assert status.reasons == ["the study's settings have changed"]


def test_a_scenario_naming_no_influent_is_refused_before_anything_runs(projects):
    table, _ = projects
    scenarios = {"ok": {}, "wrong": {"influents": {"tank": "own.csv"}}}
    folder = _study(table, "wrong-scenario", {"kind": "scenarios", "scenarios": scenarios, **SAVED})
    shutil.copyfile(table / "own.csv", folder / "own.csv")
    with pytest.raises(StudyError, match="scenario 'wrong': influents: 'tank' is not an influent"):
        run_study(folder)
    assert not (folder / "results").exists()


def test_a_scenario_table_that_does_not_exist_is_refused_when_created(projects):
    table, _ = projects
    study = {"kind": "scenarios", "scenarios": {"a": {"influents": {"feed": "nope.csv"}}}, **SAVED}
    with pytest.raises(StudyError, match=r"scenarios\.a\.influents\.feed: nope\.csv does not exist"):
        create_study(table, "missing", study)


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        ({"influents": "own.csv"}, "scenario 'a': influents maps an influent unit to its table"),
        ({"tank.kla": {"x": 1}}, "scenario 'a': tank.kla takes a number"),
    ],
)
def test_a_badly_formed_scenario_table_is_refused(projects, scenario, message):
    table, _ = projects
    study = {"kind": "scenarios", "scenarios": {"a": scenario}, **SAVED}
    with pytest.raises(StudyError, match=message):
        create_study(table, "bad", study)


@pytest.mark.parametrize(
    "feed",
    [
        {"Q": 100.0, "composition": {"SS": 50.0}, "time_unit": "h"},
        {"Q": 100.0, "lab": {"total_cod": 400.0, "tkn": 40.0}},
    ],
    ids=["own clock", "lab measurements"],
)
def test_a_study_table_is_on_the_plants_clock_and_replaces_the_whole_feed(tmp_path, feed):
    """The table's ``t`` and ``Q`` are read on the plant's clock whatever clock
    the replaced feed was written on, and a feed given as lab measurements takes
    a table too (owner's decision on #1335)."""
    from aquakin.plant.spec import load_spec_file, write_spec

    root = _project(tmp_path / "p", FLOWSHEET)
    spec = load_spec_file(root / "flowsheet.yaml")
    spec["units"]["feed"] = {"kind": "influent", "model": "asm1", **feed}
    write_spec(spec, root / "flowsheet.yaml")
    table = tmp_path / "feed.csv"
    table.write_text("t,Q,SS\n0,100,1\n0.1,101,1\n0.2,102,1\n")
    plant = StudyPlant(root / "flowsheet.yaml", {"feed": table}).build()
    assert plant.time_unit == "d"
    f = plant.influents["feed"]
    np.testing.assert_allclose(np.asarray(f.t), [0.0, 0.1, 0.2], rtol=1e-15)
    np.testing.assert_allclose(np.asarray(f.Q), [100.0, 101.0, 102.0], rtol=1e-15)
