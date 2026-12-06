"""Run every script under ``scripts/`` that nothing else runs, to find the stale ones.

The probes, benchmarks and generators are run by hand, months apart, so a change
to the package can break one unnoticed: a renamed private attribute, a changed
call signature. A test of each on every pull request would cost minutes for a
check that cannot catch everything anyway, so this runs weekly
(``.github/workflows/scripts.yml``) and on demand.

Each entry of ``RUNS`` is one short real run. A run passes when it exits 0 within
``TIMEOUT``; a run marked ``reproduces`` must also leave the files it rewrites
exactly as committed (a generator that no longer reproduces its output fails).
The files other runs rewrite are put back afterwards, so the working tree must
be clean to start. Every script is in ``RUNS``, in ``RUN_ELSEWHERE`` (the file
that already runs it) or in ``SKIPPED`` (why it cannot run here), which
``tests/unit/test_run_scripts.py`` checks.

With ``--repo`` the result goes to the open issue labelled ``stale-scripts``: a
failure opens it (or comments on it), and a run with no failure closes it.

Usage::

    python scripts/run_scripts.py                       # every run, report printed
    python scripts/run_scripts.py benchmark_solve.py    # just these
    python scripts/run_scripts.py --repo owner/name     # and write the issue
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from _issue_refs import GitHub

ROOT = Path(__file__).resolve().parents[1]
#: Seconds one run may take before it counts as failed.
TIMEOUT = 20 * 60
LABEL = "stale-scripts"
TITLE = "A script under scripts/ no longer runs"
#: Lines of a failed run's output quoted in the report.
TAIL = 25


@dataclass(frozen=True)
class Run:
    """One run of a script: its arguments (``{out}`` is a scratch folder) and
    whether the files it rewrites must come out as committed."""

    script: str
    args: tuple[str, ...] = ()
    reproduces: bool = False

    def command(self, out: Path) -> list[str]:
        """The command line, with ``{out}`` filled in."""
        args = [a.replace("{out}", str(out)) for a in self.args]
        return [sys.executable, f"scripts/{self.script}", *args]


RUNS = (
    Run("benchmark_solve.py"),
    Run("generate_bsm1_influent.py", reproduces=True),
    Run("generate_bsm2_influent.py", reproduces=True),
    # Pillow's encoders differ between versions, so the icon is not compared.
    Run("make_app_icon.py"),
    Run("probe_a2o_clarifier.py"),
    Run("probe_newton_drift.py", ("--days", "0.02", "--out", "{out}/drift.txt")),
    Run("probe_settler_accuracy.py", ("run", "--solver", "lean", "--out", "{out}/settler")),
    Run("probe_step_rejections.py", ("--days", "0.02", "--out", "{out}/rejections.npz")),
    Run(
        "profile_plant_sensitivity.py",
        ("--days", "0.02", "--k", "0", "--calls", "1", "--out", "{out}/profile.txt"),
    ),
    # The recorded numbers move in their last digits between platforms, well
    # inside the tolerance the golden tests compare at, so they are not compared.
    Run("update_golden.py", ("--all",)),
)

#: Scripts another check already runs: script -> the file that runs it.
RUN_ELSEWHERE = {
    "audit_issues.py": ".github/workflows/issues.yml",
    "build_mcpb.py": ".github/workflows/release.yml",
    "check_constraints.py": ".githooks/pre-push",
    "check_fast_tier_budget.py": ".github/workflows/ci.yml",
    "check_fix_fails_on_base.py": ".github/workflows/ci.yml",
    "check_full_ci.py": ".github/workflows/ci.yml",
    "check_issue_link.py": ".github/workflows/issues.yml",
    "check_mutants.py": ".github/workflows/ci.yml",
    "check_session_links.sh": ".github/workflows/ci.yml",
    "check_test_integrity.py": ".github/workflows/ci.yml",
    "check_ui_package.py": ".github/workflows/ci.yml",
    "issue_progress.py": ".github/workflows/issues.yml",
    "label_issue_type.py": ".github/workflows/issues.yml",
    "session_start.py": ".claude/settings.json",
    "stamp_installers.py": ".github/workflows/release.yml",
}

#: Scripts this cannot run: script -> why.
SKIPPED = {
    "patch_coverage.py": "reads a coverage report of the branch's own test run",
    "verify_sumo_asm.py": "reads the SUMO spreadsheets, which are not redistributable",
    "run_scripts.py": "this script",
    "sync_labels.py": "writes the repository's labels; the issue audit prints its plan each week",
}


@dataclass
class Result:
    """How one run went."""

    run: Run
    seconds: float
    error: str | None  # None when it passed


def _git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def changed_files(root: Path = ROOT) -> list[str]:
    """Tracked files that differ from the commit, and untracked ones."""
    return sorted(
        line[3:]
        for line in _git("status", "--porcelain", "--untracked-files=all", root=root).splitlines()
    )


def restore(paths: list[str], root: Path = ROOT) -> None:
    """Put ``paths`` back as committed (and delete them if untracked)."""
    tracked = set(_git("ls-files", "--", *paths, root=root).splitlines()) if paths else set()
    if tracked:
        _git("checkout", "--", *sorted(tracked), root=root)
    for path in set(paths) - tracked:
        (root / path).unlink()


def run_one(run: Run, out: Path, root: Path = ROOT, timeout: float = TIMEOUT) -> Result:
    """Run ``run`` in ``root`` and put back what it rewrote."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            run.command(out), cwd=root, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        error = f"did not finish in {timeout:.0f} s"
    else:
        output = (proc.stdout + proc.stderr).strip().splitlines()
        tail = "\n".join([f"exit status {proc.returncode}", *output[-TAIL:]])
        error = None if proc.returncode == 0 else tail
    seconds = time.perf_counter() - start
    rewritten = changed_files(root)
    if rewritten:
        restore(rewritten, root)
        if run.reproduces and error is None:
            error = "rewrote these files differently from the commit: " + ", ".join(rewritten)
    return Result(run, seconds, error)


def report(results: list[Result]) -> str:
    """The results as Markdown: a table, then each failure's output."""
    lines = ["| Script | Result | Seconds |", "|---|---|---|"]
    for r in results:
        lines.append(
            f"| `{r.run.script}` | {'failed' if r.error else 'passed'} | {r.seconds:.0f} |"
        )
    for r in results:
        if r.error:
            command = " ".join(["python", f"scripts/{r.run.script}", *r.run.args])
            lines += ["", f"### `{r.run.script}`", "", f"`{command}`", "", "```", r.error, "```"]
    return "\n".join(lines)


def write_issue(github, text: str, failed: bool, run_url: str | None) -> str:
    """Open, comment on or close the ``stale-scripts`` issue; what was done."""
    body = text if run_url is None else f"{text}\n\nRun: {run_url}"
    open_issues = [
        i for i in github.pages(f"issues?state=open&labels={LABEL}") if "pull_request" not in i
    ]
    if failed and open_issues:
        github.comment(open_issues[0]["number"], body)
        return f"Commented on #{open_issues[0]['number']}."
    if failed:
        return f"Opened #{github.create_issue(TITLE, body, [LABEL])}."
    for issue in open_issues:
        github.comment(issue["number"], f"Every script runs again.\n\n{body}")
        github.edit_issue(issue["number"], state="closed")
    if not open_issues:
        return f"No open {LABEL} issue to close."
    return "Closed " + ", ".join(f"#{i['number']}" for i in open_issues) + "."


def main(argv: list[str] | None = None, github=None, root: Path = ROOT) -> int:
    """Run the scripts; 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scripts", nargs="*", help="run only these (default: every run)")
    parser.add_argument("--repo", help="owner/name: write the result to the stale-scripts issue")
    parser.add_argument("--run-url", help="the CI run, linked from the issue")
    args = parser.parse_args(argv)
    runs = [r for r in RUNS if not args.scripts or r.script in args.scripts]
    unknown = set(args.scripts) - {r.script for r in RUNS}
    if unknown:
        parser.error(f"not in RUNS: {', '.join(sorted(unknown))}")
    if args.repo and args.scripts:
        # A partial run would close the issue while an unrun script still fails.
        parser.error("--repo reports every run; name no scripts with it")
    if changed_files(root):
        parser.error("the working tree has changes; commit or stash them first")
    results = []
    with tempfile.TemporaryDirectory() as out:
        for run in runs:
            results.append(run_one(run, Path(out), root))
            print(f"{results[-1].run.script}: {'failed' if results[-1].error else 'passed'}")
    text = report(results)
    failed = any(r.error for r in results)
    print(text)
    if args.repo:
        print(write_issue(github or GitHub(args.repo), text, failed, args.run_url))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
