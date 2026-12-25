"""What a run warned about is kept in its record (`run.yaml`), whatever ran it,
and reported wherever the study is."""

import subprocess
import sys
import warnings

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from aquakin.__main__ import main, study_events
from aquakin.mcp.projects import study_status
from aquakin.plant import CSTRUnit, InfluentRangeWarning, InfluentSeries, Plant
from aquakin.schema.model_spec import ModelFileWarning
from aquakin.study import StudyError, check_study, list_studies, run_study, study_results
from tests.conftest import FIXTURES
from tests.helpers import write_study

TIME = {"t_span": [0, 0.5], "t_eval": {"start": 0, "stop": 0.5, "num": 6}}
CHANNELS = {"observables": [{"stream": "effluent", "channels": ["SNH"]}]}
WARNS = {"kind": "simulate", "time": TIME, **CHANNELS}  # past the record's last sample
QUIET = {**WARNS, "time": {"t_span": [0, 0.2], "t_eval": {"start": 0, "stop": 0.2, "num": 3}}}


@pytest.fixture
def project(tmp_path):
    """One tank fed a record that ends at 0.3 d."""
    m = aquakin.load_model("asm1")
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", m, 1000.0, ["in"], conditions={"T": 293.15}))
    C = np.zeros((2, m.n_species))
    C[:, m.species_index["SNH"]] = 30.0
    feed = InfluentSeries(
        t=jnp.array([0.0, 0.3]), Q=jnp.array([2000.0, 2200.0]), C=jnp.asarray(C), model=m
    )
    plant.add_influent("feed", feed, to="tank.in")
    plant.register_stream("effluent", "tank.out")
    plant.to_spec(tmp_path / "flowsheet.yaml")
    return tmp_path


def _record(folder, name="run.yaml"):
    return yaml.safe_load((folder / name).read_text(encoding="utf-8"))


def _is_range_warning(entries):
    (entry,) = entries
    assert entry["class"] == "InfluentRangeWarning"
    assert "'feed' is a record over t = 0 to 0.3 d" in entry["message"]
    return True


def test_a_run_keeps_its_warnings_and_every_reader_gives_them(project, capsys):
    folder = write_study(project, "past", WARNS)
    events = []
    with pytest.warns(InfluentRangeWarning) as shown:  # a script still sees it
        assert study_events(folder, replace=False, emit=events.append, cancel=_Never()) == 0
    kept = _record(folder)["warnings"]
    assert _is_range_warning(kept)
    assert kept[0]["message"] == str(shown.pop(InfluentRangeWarning).message)
    assert events[-1]["warnings"] == kept
    assert check_study(folder).warnings == kept and check_study(folder).state == "fresh"
    assert study_results(folder)["warnings"] == kept
    assert study_status(str(folder))["warnings"] == kept
    assert [s["warnings"] for s in list_studies(project)] == [kept]
    assert main(["study", "check", str(folder)]) == 0
    assert f"InfluentRangeWarning: {kept[0]['message']}" in capsys.readouterr().out


class _Never:
    def is_set(self):
        return False


def test_a_run_that_warns_about_nothing_says_so_and_an_unrun_study_does_not(project):
    folder = write_study(project, "within", QUIET)
    assert check_study(folder).warnings is None
    assert run_study(folder).warnings == []
    assert _record(folder)["warnings"] == []


def test_a_record_without_the_entry_is_not_recorded_and_stays_fresh():
    status = check_study(FIXTURES / "studies_0_6_0" / "studies" / "simulate_dynamic")
    assert (status.state, status.warnings) == ("fresh", None)


def test_a_warning_the_user_ignores_is_not_shown_but_kept(project):
    folder = write_study(project, "past", WARNS)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        warnings.simplefilter("ignore", InfluentRangeWarning)
        status = run_study(folder)
    assert not [w for w in shown if issubclass(w.category, InfluentRangeWarning)]
    assert _is_range_warning(status.warnings)


def test_a_run_that_fails_reports_what_it_warned_about_first(project):
    """Alone, and beside the results of an earlier run, which keep their own."""
    broken = {**WARNS, "observables": [{"stream": "effluent", "channels": ["nothing"]}]}
    first = write_study(project, "first", broken)
    with pytest.warns(InfluentRangeWarning), pytest.raises((StudyError, ValueError, KeyError)):
        run_study(first)
    status = check_study(first)
    assert status.state == "failed" and _is_range_warning(status.warnings)

    folder = write_study(project, "again", QUIET)
    run_study(folder)
    with (
        warnings.catch_warnings(),
        pytest.raises(InfluentRangeWarning),
    ):  # the user's own filter turns the warning into the failure
        warnings.simplefilter("error", InfluentRangeWarning)
        (folder / "study.yaml").write_text(yaml.safe_dump({"study": WARNS}))
        run_study(folder, replace=True)
    assert _is_range_warning(_record(folder, "last_attempt.yaml")["warnings"])
    status = check_study(folder)
    assert status.warnings == []  # those of the results that stand
    assert any(
        n.startswith("the last run warned before it ended: InfluentRangeWarning: Influent 'feed'")
        for n in status.notes
    )


def test_a_run_in_its_own_process_keeps_and_shows_its_warnings(project):
    """How an assistant runs a study, and a user at the command line."""
    folder = write_study(project, "past", WARNS)
    command = [sys.executable, "-m", "aquakin", "study", "run", str(folder)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, check=True)
    assert _is_range_warning(check_study(folder).warnings)
    assert "InfluentRangeWarning: Influent 'feed'" in done.stderr
    assert "Warning" not in done.stdout  # said once, not again with the status


def test_a_sweep_keeps_a_warning_every_run_raised_once(project):
    folder = write_study(
        project,
        "sweep",
        {**WARNS, "kind": "scenarios",
         "scenarios": {"base": {}, "fast": {"asm1.muH": 6.0}}},
    )  # fmt: skip
    with pytest.warns(InfluentRangeWarning):
        assert _is_range_warning(run_study(folder).warnings)


def test_a_reactor_study_keeps_its_warnings(tmp_path):
    (tmp_path / "models").mkdir()
    text = (FIXTURES / "simple_model.yaml").read_text(encoding="utf-8")
    # The limiter's default threshold is then above the reactant's usual level.
    throttled = text.replace("default_concentration: 1.0", "default_concentration: 1.0e-4")
    throttled += "\npositivity_limiter: {}\n"
    (tmp_path / "models" / "decay.yaml").write_text(throttled, encoding="utf-8")
    folder = write_study(
        tmp_path,
        "info",
        {
            "kind": "fisher",
            "reactor": {"model": "../../models/decay.yaml"},
            "experiments": [{"initial": {"A": 1.0}, "t_obs": [5.0, 10.0]}],
            "observed": ["A"],
            "free": ["A_to_B.k"],
            "sigma": 0.01,
        },
    )
    with pytest.warns(ModelFileWarning):
        (entry,) = run_study(folder).warnings
    assert entry["class"] == "ModelFileWarning"
    assert "the default threshold 0.001 is above" in entry["message"]
