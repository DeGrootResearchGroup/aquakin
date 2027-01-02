"""A convergence-sensitive change cannot reach the merge queue without ``full-ci``.

``scripts/check_full_ci.py`` is tested on path lists whose answer is known by
inspection; the ``fast gate`` step that runs it is run as GitHub runs it, with
``gh`` answering from a stub, so the label and the changed files are seen to
reach the script.
"""

import io
import itertools
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

from tests.github_expressions import WORKFLOW, evaluate, run_step, workflow_step
from tests.script_repo import Repo, load_script

ROOT = Path(__file__).resolve().parents[2]
check = load_script("check_full_ci")

STEP = ("fast-gate", "Require full-ci for convergence-sensitive changes")


@pytest.mark.parametrize(
    "path",
    [
        "aquakin/integrate/steady.py",
        "aquakin/integrate/steady_check.py",
        "aquakin/integrate/discrete_adjoint.py",
        "aquakin/integrate/finite_volume.py",
        "aquakin/integrate/biofilm.py",
        "aquakin/integrate/dispersed_flow.py",
        "aquakin/integrate/calibration/loss.py",
        "aquakin/integrate/experiment_design.py",
        "aquakin/plant/recycle.py",
        "aquakin/plant/sensitivity.py",
        "aquakin/plant/sensitivity_settings.py",
        "aquakin/plant/identifiability.py",
        "aquakin/plant/influent.py",
        "aquakin/plant/steady_solve.py",
        "aquakin/plant/steady_check.py",
        "aquakin/core/compiler.py",
        "aquakin/core/conditions.py",
        "aquakin/core/ph_solver.py",
        "aquakin/core/precipitation_equilibrium.py",
        "aquakin/plant/balance.py",
        "aquakin/models/asm1.yaml",
    ],
)
def test_a_convergence_sensitive_path_matches(path):
    assert check.sensitive([path]) == [path]


@pytest.mark.parametrize(
    "path",
    [
        "aquakin/plant/cstr.py",
        "aquakin/integrate/batch.py",
        "aquakin/core/parser.py",
        "tests/integration/test_calibrate.py",
        "docs/calibration.md",
        "aquakin_ui/app.py",
        "scripts/aquakin/models/asm1.yaml",
    ],
)
def test_another_path_does_not(path):
    assert check.sensitive([path]) == []


def test_every_entry_names_code_that_exists():
    """A renamed module must take its entry with it, or the check goes quiet."""
    files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "aquakin").rglob("*") if p.is_file()]
    missing = [g for g in check.CONVERGENCE_SENSITIVE if not any(fnmatchcase(f, g) for f in files)]
    assert missing == []


def _main(paths, *argv):
    return check.main(list(argv), stdin=io.StringIO("".join(f"{p}\n" for p in paths)))


def test_an_unlabelled_sensitive_change_fails_naming_the_paths(capsys):
    assert _main(["README.md", "aquakin/plant/recycle.py", "aquakin/models/adm1.yaml"]) == 1
    out = capsys.readouterr().out
    assert "  aquakin/models/adm1.yaml\n  aquakin/plant/recycle.py\n" in out
    assert "README.md" not in out
    assert "Apply the full-ci label" in out


def test_the_label_passes_a_sensitive_change(capsys):
    assert _main(["aquakin/plant/recycle.py"], "--labelled") == 0
    assert "full-ci is applied" in capsys.readouterr().out


def test_any_other_change_passes_without_the_label(capsys):
    assert _main(["aquakin/plant/cstr.py", "docs/ci.md", ""]) == 0
    assert "not required" in capsys.readouterr().out


# --- the fast gate step ------------------------------------------------------

CONTEXT = {
    "github.event_name": "pull_request",
    "github.token": "token",
    "github.repository": "owner/repo",
    "github.event.pull_request.number": "7",
}


def _lines(items):
    """``items`` as a ``printf`` format, one per line."""
    return "".join(f"{i}\\n" for i in items)


def _stubs(labels, files):
    """``gh api`` answering the step's two requests for PR 7; ``python`` printing
    its arguments, then what it reads."""
    return f"""
gh() {{
  [ "$GH_TOKEN" = token ] || {{ echo "no token" >&2; return 1; }}
  case "$2" in
    repos/owner/repo/pulls/7) printf '{_lines(labels)}' ;;
    repos/owner/repo/pulls/7/files) printf '{_lines(files)}' ;;
    *) echo "unexpected request $2" >&2; return 1 ;;
  esac
}}
python() {{ printf 'arg %s\\n' "$@"; cat; }}
"""


@pytest.mark.parametrize("count", [0, 1, 2])
def test_the_step_passes_the_label_and_the_files_to_the_check(count):
    files = ["aquakin/plant/recycle.py", "docs/ci.md"]
    for labels in itertools.combinations(["full-ci", "skip-heavy", "refresh-durations"], count):
        run = run_step(workflow_step(*STEP), CONTEXT, _stubs(labels, files))
        assert run.returncode == 0, run.stderr
        args = [line for line in run.stdout.splitlines() if line.startswith("arg ")]
        expected = ["arg scripts/check_full_ci.py"] + (["arg --labelled"] if "full-ci" in labels else [])
        assert args == expected, labels
        assert run.stdout.splitlines()[len(args) :] == files


def test_the_step_fails_when_the_label_request_does():
    """A failed label request must fail the step, not read as "no label" (the
    files request still answers, so only the label read can fail it)."""
    stubs = _stubs([], ["docs/ci.md"]).replace(
        "repos/owner/repo/pulls/7) printf ''", "repos/owner/repo/pulls/7) return 1"
    )
    assert "pulls/7) return 1" in stubs
    assert run_step(workflow_step(*STEP), CONTEXT, stubs).returncode != 0


def test_the_step_fails_when_the_file_listing_does():
    """A failed file listing must fail the step, not pass as an empty diff:
    GitHub runs the step without pipefail unless it sets it."""
    stubs = _stubs(["skip-heavy"], []).replace(
        "repos/owner/repo/pulls/7/files) printf ''", "repos/owner/repo/pulls/7/files) return 1"
    )
    assert "files) return 1" in stubs
    run = run_step(workflow_step(*STEP), CONTEXT, stubs)
    assert run.returncode != 0, run.stdout


@pytest.mark.parametrize("event", ["merge_group", "push"])
def test_the_check_runs_only_on_a_pull_request(event):
    """A queue or main run has no pull request and no labels: skipped, it
    leaves ``fast gate`` to the shards."""
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["fast-gate"]["steps"]
    # The label run's step has its own events (test_check_push_run.py).
    others = {"Require all fast shards to pass", "Require the push run's checks on a label run"}
    guarded = [s for s in steps if s.get("name") not in others]
    assert len(guarded) == 3
    for s in guarded:
        assert evaluate(s["if"], {"github.event_name": event}) is False
        assert evaluate(s["if"], {"github.event_name": "pull_request"}) is True


@pytest.mark.parametrize("stdin", ["", "\n  \n"])
def test_no_changed_path_is_an_error_not_a_pass(stdin, capsys):
    """An empty listing is one that failed or was never piped in; read as "no
    sensitive path" it would wrongly report full-ci as not required."""
    assert check.main([], stdin=io.StringIO(stdin)) == 2
    assert "--base origin/main" in capsys.readouterr().out


class _Terminal(io.StringIO):
    def isatty(self):
        return True

    def __iter__(self):
        raise AssertionError("read from the terminal")


def test_a_terminal_is_not_waited_on(capsys):
    """Run by hand with nothing piped in, the check says how to give it the
    paths rather than waiting for input."""
    assert check.main([], stdin=_Terminal()) == 2
    assert "Read no changed path" in capsys.readouterr().out


def test_base_reads_the_branch_changes_from_git(tmp_path, monkeypatch, capsys):
    """``--base`` lists what the branch changed since it left the base: its
    commits, its uncommitted edits and its untracked files, and not what the
    base gained since."""
    repo = Repo(tmp_path)
    repo.commit({"aquakin/plant/plant.py": "a\n", "aquakin/core/speciation.py": "a\n", "README.md": "a\n"})
    repo.git("branch", "base")
    repo.git("checkout", "-q", "-b", "work")
    repo.commit({"docs/ci.md": "b\n"})
    repo.git("checkout", "-q", "base")
    repo.commit({"aquakin/models/asm1.yaml": "base moved\n"})
    repo.git("checkout", "-q", "work")
    (tmp_path / "aquakin/plant/plant.py").write_text("uncommitted\n")
    (tmp_path / "aquakin/core/precipitation_plan.py").write_text("untracked\n")
    monkeypatch.chdir(tmp_path)

    assert check.main(["--base", "base"], stdin=_Terminal()) == 1
    out = capsys.readouterr().out
    assert "  aquakin/core/precipitation_plan.py\n  aquakin/plant/plant.py\n" in out
    assert "asm1.yaml" not in out and "speciation.py" not in out
    assert check.main(["--base", "base", "--labelled"], stdin=_Terminal()) == 0


def test_base_with_only_unrelated_changes_passes(tmp_path, monkeypatch):
    repo = Repo(tmp_path)
    repo.commit({"aquakin/plant/plant.py": "a\n"})
    repo.git("branch", "base")
    repo.commit({"docs/ci.md": "b\n"})
    monkeypatch.chdir(tmp_path)
    assert check.main(["--base", "base"], stdin=_Terminal()) == 0
