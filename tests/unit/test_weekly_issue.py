"""``scripts/weekly_issue.py`` and the scheduled workflows whose checks it reports."""

from pathlib import Path

import pytest
import yaml

from tests.script_repo import load_script

ROOT = Path(__file__).resolve().parents[2]
weekly = load_script("weekly_issue")


class FakeGitHub:
    """Open issues, each with its labels; every write recorded in ``log``."""

    def __init__(self, **open_issues):
        # number -> label, as ``n5="weekly-scripts"``
        self.issues = {int(k[1:]): label for k, label in open_issues.items()}
        self.log = []

    def pages(self, path):
        label = path.removeprefix("issues?state=open&labels=")
        return [{"number": n} for n, lb in self.issues.items() if lb == label]

    def comment(self, number, body):
        self.log.append(("comment", number, body))

    def edit_issue(self, number, **fields):
        self.log.append(("edit", number, fields))

    def create_issue(self, title, body, labels):
        self.log.append(("create", title, body, labels))
        return 7


# ---- The issue ---------------------------------------------------------------


def test_a_clean_run_closes_its_own_checks_issue_only():
    """A clean examples run leaves the open scripts issue alone."""
    github = FakeGitHub(n5="weekly-scripts", n6="weekly-examples")
    said = weekly.write_issue(github, "examples", "REPORT", failed=False, run_url=None)
    assert said == "Closed #6."
    assert github.log == [
        ("comment", 6, "The check passes again.\n\nREPORT"),
        ("edit", 6, {"state": "closed"}),
    ]


# ---- A test job's outcome ------------------------------------------------------


LOG = """\
Collecting jax
tests/unit/test_a.py ....F.
=========================== short test summary info ============================
FAILED tests/unit/test_a.py::test_x - AssertionError: no
=================== 1 failed, 5 passed in 3.00s ===================
"""


def test_a_failed_test_job_reports_pytests_short_summary(tmp_path):
    (tmp_path / "check.log").write_text(LOG)
    github = FakeGitHub()
    argv = ["--repo", "o/r", "--check", "latest-deps", "--outcome", "failure"]
    weekly.main([*argv, "--log", str(tmp_path / "check.log")], github=github)
    ((_, title, body, labels),) = github.log
    assert (title, labels) == ("Weekly check failed: latest-deps", ["weekly-latest-deps"])
    assert body == (
        "```\nFAILED tests/unit/test_a.py::test_x - AssertionError: no\n"
        "=================== 1 failed, 5 passed in 3.00s ===================\n```"
    )


def test_a_job_that_failed_before_any_test_reports_its_last_lines():
    """An install that failed leaves no summary: its last lines say why."""
    lines = [f"line {i}" for i in range(100)]
    report = weekly.pytest_report("\n".join(lines))
    assert report == "```\n" + "\n".join(lines[-weekly.TAIL :]) + "\n```"


def test_a_passing_test_job_closes_the_issue():
    github = FakeGitHub(n3="weekly-lowest-deps")
    weekly.main(["--repo", "o/r", "--check", "lowest-deps", "--outcome", "success"], github=github)
    assert github.log[-1] == ("edit", 3, {"state": "closed"})


def test_a_sharded_check_quotes_every_failed_shard(tmp_path):
    """The nightly check reports one log per failed shard, so a failure in the
    second shard is not hidden behind the first's."""
    (tmp_path / "a.log").write_text(LOG)
    (tmp_path / "b.log").write_text(LOG.replace("test_x", "test_z"))
    github = FakeGitHub()
    argv = ["--repo", "o/r", "--check", "oldest-python", "--outcome", "failure", "--log"]
    weekly.main([*argv, str(tmp_path / "a.log"), str(tmp_path / "b.log")], github=github)
    ((_, title, body, labels),) = github.log
    assert (title, labels) == ("Nightly check failed: oldest-python", ["nightly-oldest-python"])
    assert "test_a.py::test_x" in body and "test_a.py::test_z" in body


@pytest.mark.parametrize("outcome", ["cancelled", "skipped"])
def test_a_job_that_did_not_finish_leaves_the_issue_alone(outcome, capsys):
    github = FakeGitHub(n3="weekly-lowest-deps")
    argv = ["--repo", "o/r", "--check", "lowest-deps", "--outcome", outcome]
    assert weekly.main(argv, github=github) == 0
    assert github.log == []
    assert "left as it is" in capsys.readouterr().out


# ---- The workflow --------------------------------------------------------------


def _workflow(name="weekly.yml"):
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def _commands(job):
    return [" ".join(step.get("run", "").split()) for step in job.get("steps", [])]


def _called_check(job):
    """The check a job runs and reports by calling script-runs.yml, if it does."""
    reports = job.get("with", {}).get("report") is True
    if job.get("uses") == "./.github/workflows/script-runs.yml" and reports:
        return job["with"]["check"]
    return None


def test_the_workflow_runs_weekly_and_on_demand_only():
    # PyYAML reads the bare key ``on`` as True.
    assert set(_workflow()[True]) == {"schedule", "workflow_dispatch"}


def test_every_check_has_a_job_that_reports_to_its_issue():
    reported = {}
    for workflow in ("weekly.yml", "nightly.yml", "ci.yml"):
        for name, job in _workflow(workflow)["jobs"].items():
            for command in _commands(job):
                if command.startswith("python scripts/weekly_issue.py"):
                    reported[name] = command.split("--check ")[1].split()[0]
            if _called_check(job):
                reported[name] = _called_check(job)
            if name in reported:
                assert job["permissions"]["issues"] == "write", name
    assert sorted(reported.values()) == sorted(weekly.CHECKS)


def test_a_test_jobs_issue_is_written_whatever_the_earlier_steps_did():
    """An install that fails is a finding too, so the issue step always runs
    and reads the job's status, not the test step's."""
    for name, job in _workflow()["jobs"].items():
        for step in job.get("steps", []):
            if "scripts/weekly_issue.py" in step.get("run", ""):
                assert step["if"] == "always()", name
                assert '--outcome "${{ job.status }}"' in step["run"], name
