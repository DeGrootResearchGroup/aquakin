"""``scripts/run_scripts.py``: the weekly run of the scripts nothing else runs, and the examples."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.script_repo import Repo, load_script

ROOT = Path(__file__).resolve().parents[2]
runner = load_script("run_scripts")


# ---- Every script is accounted for ---------------------------------------------


def _scripts():
    """The scripts under ``scripts/`` (helpers named ``_*`` are imported, not run)."""
    return {
        p.name
        for p in (ROOT / "scripts").iterdir()
        if p.suffix in (".py", ".sh") and not p.name.startswith("_")
    }


def test_every_script_is_run_here_run_elsewhere_or_skipped_with_a_reason():
    """A new script has to be placed, and a deleted one taken out."""
    run = [r.script for r in runner.RUNS]
    listed = run + list(runner.RUN_ELSEWHERE) + list(runner.SKIPPED)
    assert len(listed) == len(set(listed)), "a script is listed twice"
    assert set(listed) == _scripts()


def test_a_script_run_elsewhere_is_named_in_the_file_said_to_run_it():
    for script, path in runner.RUN_ELSEWHERE.items():
        assert f"scripts/{script}" in (ROOT / path).read_text(), (script, path)


def test_the_workflow_runs_every_entry_weekly_and_reports_to_the_issue():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "weekly.yml").read_text())
    # PyYAML reads the bare key ``on`` as True.
    assert set(workflow[True]) == {"schedule", "workflow_dispatch"}
    job = workflow["jobs"]["scripts"]
    assert job["permissions"]["issues"] == "write"
    commands = [s.get("run", "") for s in job["steps"]]
    assert any(
        c.startswith("python scripts/run_scripts.py --repo") and "--run-url" in c for c in commands
    )


# ---- A run, on a throwaway repository -------------------------------------------


@pytest.fixture
def repo(tmp_path):
    """A repository whose ``scripts/`` holds the scripts a test writes."""
    # Its own folder: the runs' scratch folder is ``tmp_path``, outside it.
    (tmp_path / "repo").mkdir()
    repo = Repo(tmp_path / "repo")
    repo.commit({"data.csv": "1,2\n", "scripts/.keep": ""})
    return repo


def _script(repo, name, code):
    repo.commit({f"scripts/{name}": code})


def test_a_run_that_exits_non_zero_fails_with_its_output(repo, tmp_path):
    _script(repo, "bad.py", "import sys\nprint('about to fail')\nsys.exit(3)\n")
    result = runner.run_one(runner.Run("bad.py"), tmp_path, repo.root)
    assert result.error == "exit status 3\nabout to fail"


def test_a_run_that_does_not_finish_in_time_fails(repo, tmp_path):
    _script(repo, "slow.py", "import time\ntime.sleep(10)\n")
    result = runner.run_one(runner.Run("slow.py"), tmp_path, repo.root, timeout=1)
    assert result.error == "did not finish in 1 s"


def test_out_is_filled_in_with_the_scratch_folder(repo, tmp_path):
    out = tmp_path / "scratch"
    out.mkdir()
    _script(repo, "write.py", "import sys, pathlib\npathlib.Path(sys.argv[1]).write_text('x')\n")
    result = runner.run_one(runner.Run("write.py", ("{out}/x.txt",)), out, repo.root)
    assert result.error is None and (out / "x.txt").read_text() == "x"


def test_what_a_run_rewrites_is_put_back(repo, tmp_path):
    """The icon and the golden numbers are regenerated, not compared."""
    _script(
        repo,
        "regen.py",
        "import pathlib\npathlib.Path('data.csv').write_text('9\\n')\n"
        "pathlib.Path('new/made.txt').parent.mkdir()\npathlib.Path('new/made.txt').write_text('')\n",
    )
    result = runner.run_one(runner.Run("regen.py"), tmp_path, repo.root)
    assert result.error is None
    assert (repo.root / "data.csv").read_text() == "1,2\n"
    assert not (repo.root / "new" / "made.txt").exists()
    assert runner.changed_files(repo.root) == []


@pytest.mark.parametrize(("written", "error"), [("1,2\n", None), ("9\n", "data.csv")])
def test_a_generator_must_reproduce_what_is_committed(repo, tmp_path, written, error):
    _script(repo, "gen.py", f"import pathlib\npathlib.Path('data.csv').write_text({written!r})\n")
    result = runner.run_one(runner.Run("gen.py", reproduces=True), tmp_path, repo.root)
    if error is None:
        assert result.error is None
    else:
        assert result.error.startswith("rewrote these files") and error in result.error
    assert (repo.root / "data.csv").read_text() == "1,2\n"


def test_the_runner_refuses_a_working_tree_with_changes(repo, monkeypatch, capsys):
    (repo.root / "data.csv").write_text("edited\n")
    monkeypatch.setattr(runner, "RUNS", (runner.Run("never.py"),))
    with pytest.raises(SystemExit) as info:
        runner.main([], root=repo.root)
    assert info.value.code == 2
    assert "the working tree has changes" in capsys.readouterr().err
    assert (repo.root / "data.csv").read_text() == "edited\n"


def test_a_partial_run_cannot_write_the_issue(repo, monkeypatch, capsys):
    """It would close the issue while a script it did not run still fails."""
    _script(repo, "ok.py", "")
    monkeypatch.setattr(runner, "RUNS", (runner.Run("ok.py"),))
    with pytest.raises(SystemExit) as info:
        runner.main(["ok.py", "--repo", "o/r"], github=object(), root=repo.root)
    assert info.value.code == 2
    assert "name no scripts with it" in capsys.readouterr().err


def test_main_runs_the_entries_and_exits_one_when_any_failed(repo, monkeypatch, capsys):
    _script(repo, "ok.py", "print('fine')\n")
    _script(repo, "bad.py", "raise SystemExit(1)\n")
    monkeypatch.setattr(runner, "RUNS", (runner.Run("ok.py"), runner.Run("bad.py")))
    assert runner.main(["ok.py"], root=repo.root) == 0
    assert runner.main([], root=repo.root) == 1
    out = capsys.readouterr().out
    assert "| `ok.py` | passed |" in out and "| `bad.py` | failed |" in out


def test_the_script_runs_from_the_command_line():
    """Its own imports resolve when run as ``python scripts/run_scripts.py``."""
    proc = subprocess.run(
        [sys.executable, "scripts/run_scripts.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "stale" in proc.stdout


class FakeGitHub:
    """Open issues of one check; every write recorded in ``log``."""

    def __init__(self, *numbers, check="scripts"):
        self.issues = {n: {"number": n} for n in numbers}
        self.check = check
        self.log = []

    def pages(self, path):
        assert path == f"issues?state=open&labels=weekly-{self.check}"
        return list(self.issues.values())

    def comment(self, number, body):
        self.log.append(("comment", number, body))

    def edit_issue(self, number, **fields):
        self.log.append(("edit", number, fields))

    def create_issue(self, title, body, labels):
        self.log.append(("create", title, body, labels))
        return 7


def test_a_failure_opens_the_issue_with_the_report_and_the_run():
    github = FakeGitHub()
    said = runner.write_issue(github, "scripts", "REPORT", failed=True, run_url="https://run")
    assert github.log == [
        ("create", "Weekly check failed: scripts", "REPORT\n\nRun: https://run", ["weekly-scripts"])
    ]
    assert said == "Opened #7."


def test_a_failure_while_the_issue_is_open_comments_on_it():
    github = FakeGitHub(5)
    runner.write_issue(github, "scripts", "REPORT", failed=True, run_url=None)
    assert github.log == [("comment", 5, "REPORT")]


def test_a_clean_run_closes_the_open_issue():
    github = FakeGitHub(5)
    said = runner.write_issue(github, "scripts", "REPORT", failed=False, run_url=None)
    assert said == "Closed #5."
    assert github.log == [
        ("comment", 5, "The check passes again.\n\nREPORT"),
        ("edit", 5, {"state": "closed"}),
    ]


def test_a_clean_run_with_no_open_issue_writes_nothing():
    github = FakeGitHub()
    runner.write_issue(github, "scripts", "REPORT", failed=False, run_url=None)
    assert github.log == []


def test_main_reports_a_failure_to_its_checks_issue(repo, monkeypatch, capsys):
    _script(repo, "bad.py", "raise SystemExit(1)\n")
    monkeypatch.setattr(runner, "RUNS", (runner.Run("bad.py"),))
    github = FakeGitHub()
    assert runner.main(["--repo", "o/r"], github=github, root=repo.root) == 1
    assert [entry[:2] for entry in github.log] == [("create", "Weekly check failed: scripts")]
    assert "Opened #7." in capsys.readouterr().out


# ---- The examples -------------------------------------------------------------


def _example(repo, name, code):
    repo.commit({f"examples/{name}": code})


def test_every_example_is_run_with_no_arguments(repo):
    _example(repo, "b.py", "")
    _example(repo, "a.py", "")
    _example(repo, "data.yaml", "")
    assert runner.examples(repo.root) == [
        runner.Run("a.py", folder="examples"),
        runner.Run("b.py", folder="examples"),
    ]


def test_an_example_runs_in_its_own_folder_with_the_checkout_importable(repo, tmp_path):
    """It writes its figures where it is run, and imports the checkout's package
    (here a stand-in ``aquakin`` at the repository root)."""
    repo.commit({"aquakin/__init__.py": "WHERE = 'checkout'\n"})
    _example(
        repo,
        "fig.py",
        "import os, pathlib, aquakin\n"
        "pathlib.Path('figure.png').write_text(aquakin.WHERE + os.environ['MPLBACKEND'])\n",
    )
    out = tmp_path / "scratch"
    out.mkdir()
    result = runner.run_one(runner.Run("fig.py", folder="examples"), out, repo.root)
    assert result.error is None
    assert (out / "fig" / "figure.png").read_text() == "checkoutAgg"
    assert runner.changed_files(repo.root) == []


def test_examples_run_side_by_side_and_one_writing_into_the_repository_fails(repo, tmp_path):
    _example(repo, "ok.py", "print('fine')\n")
    _example(repo, "bad.py", "raise SystemExit(4)\n")
    _example(
        repo,
        "writes.py",
        "import pathlib\n(pathlib.Path(__file__).parents[1] / 'data.csv').write_text('9')\n",
    )
    results = runner.run_side_by_side(runner.examples(repo.root), tmp_path, repo.root, jobs=3)
    errors = {r.run.script: r.error for r in results}
    assert errors["ok.py"] is None and errors["writes.py"] is None
    assert errors["bad.py"] == "exit status 4"
    assert errors["(an example)"] == "wrote into the repository: data.csv"
    assert (repo.root / "data.csv").read_text() == "1,2\n"


def test_main_runs_the_examples_and_reports_them_as_their_own_check(repo, capsys):
    _example(repo, "bad.py", "raise SystemExit(1)\n")
    github = FakeGitHub(check="examples")
    assert runner.main(["--examples", "--repo", "o/r"], github=github, root=repo.root) == 1
    ((_, title, _, labels),) = github.log
    assert (title, labels) == ("Weekly check failed: examples", ["weekly-examples"])
    assert "| `bad.py` | failed |" in capsys.readouterr().out


def test_only_examples_run_side_by_side(repo, capsys):
    """A script rewrites files in the repository, which is put back after each."""
    with pytest.raises(SystemExit) as info:
        runner.main(["--jobs", "2"], root=repo.root)
    assert info.value.code == 2
    assert "the scripts run one at a time" in capsys.readouterr().err
