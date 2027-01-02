"""Run the scripts nothing else runs, and the examples, to find the stale ones.

The probes, benchmarks and generators under ``scripts/``, and the examples under
``examples/``, are run by hand, months apart, so a change to the package can
break one unnoticed: a renamed private attribute, a changed call signature. A
test of each on every pull request would cost minutes for a check that cannot
catch everything anyway, so this runs weekly (``.github/workflows/weekly.yml``),
before every release (``.github/workflows/release.yml``) and on demand; both
call ``.github/workflows/script-runs.yml``.

Each entry of ``RUNS`` is one short real run. A run passes when it exits 0 within
``TIMEOUT``; a run marked ``reproduces`` must also leave the files it rewrites
exactly as committed (a generator that no longer reproduces its output fails).
The files other runs rewrite are put back afterwards, so the working tree must
be clean to start. Every script is in ``RUNS``, in ``RUN_ELSEWHERE`` (the file
that already runs it) or in ``SKIPPED`` (why it cannot run here), which
``tests/unit/test_run_scripts.py`` checks.

``--examples`` runs every ``examples/*.py`` instead, with no arguments, each in a
scratch folder of its own (an example writes its figures and tables to the
folder it is run from), ``--jobs`` at a time. A new example is run without being
listed; one that writes into the repository fails.

Every run imports the checkout's aquakin: ``PYTHONPATH`` starts with the
repository root (an example, unlike a script, does not set its own path).

With ``--repo`` the result goes to the check's issue (``scripts/weekly_issue.py``):
a failure opens it (or comments on it), and a run with no failure closes it.

Usage::

    python scripts/run_scripts.py                       # every run, report printed
    python scripts/run_scripts.py benchmark_solve.py    # just these
    python scripts/run_scripts.py --examples --jobs 4   # the examples
    python scripts/run_scripts.py --repo owner/name     # and write the issue
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from _issue_refs import GitHub
from weekly_issue import write_issue

ROOT = Path(__file__).resolve().parents[1]
#: Seconds one run may take before it counts as failed.
TIMEOUT = 20 * 60
#: Lines of a failed run's output quoted in the report.
TAIL = 25


@dataclass(frozen=True)
class Run:
    """One run of a script: its arguments (``{out}`` is a scratch folder),
    whether the files it rewrites must come out as committed, and the folder
    it is in (an example runs from a scratch folder, a script from the root)."""

    script: str
    args: tuple[str, ...] = ()
    reproduces: bool = False
    folder: str = "scripts"

    def command(self, out: Path, root: Path = ROOT) -> list[str]:
        """The command line, with ``{out}`` filled in."""
        args = [a.replace("{out}", str(out)) for a in self.args]
        return [sys.executable, str(root / self.folder / self.script), *args]

    def cwd(self, out: Path, root: Path = ROOT) -> Path:
        """Where it runs: an example in a scratch folder of its own, a script
        in the root (its paths are relative to it)."""
        if self.folder != "examples":
            return root
        folder = out / Path(self.script).stem
        folder.mkdir(exist_ok=True)
        return folder


RUNS = (
    Run("benchmark_solve.py"),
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
    "check_changelog_fragments.py": ".github/workflows/ci.yml",
    "check_constraints.py": ".githooks/pre-push",
    "check_fast_tier_budget.py": ".github/workflows/ci.yml",
    "check_fix_fails_on_base.py": ".github/workflows/ci.yml",
    "check_full_ci.py": ".github/workflows/ci.yml",
    "check_issue_link.py": ".github/workflows/issues.yml",
    "check_mutants.py": ".github/workflows/ci.yml",
    "check_session_links.sh": ".github/workflows/ci.yml",
    "pr_labels.sh": ".github/workflows/ci.yml",
    "check_push_run.py": ".github/workflows/ci.yml",
    "check_test_integrity.py": ".github/workflows/ci.yml",
    "cpu_type.py": ".github/workflows/ci.yml",
    "check_ui_package.py": ".github/workflows/ci.yml",
    "issue_progress.py": ".github/workflows/issues.yml",
    "label_issue_type.py": ".github/workflows/issues.yml",
    "session_start.py": ".claude/settings.json",
    "smoke_shard.py": ".github/workflows/ci.yml",
    "stamp_installers.py": ".github/workflows/release.yml",
    "validation_figures.py": "tests/integration/test_validation_figures.py",
    "weekly_issue.py": ".github/workflows/weekly.yml",
}

#: Scripts this cannot run: script -> why.
SKIPPED = {
    "patch_coverage.py": "reads a coverage report of the branch's own test run",
    "verify_sumo_asm.py": "reads the SUMO spreadsheets, which are not redistributable",
    "record_qsdsan.py": "needs QSDsan, which is not a dependency; its record is a test's data",
    "run_scripts.py": "this script",
    "sbml_export.py": "needs libSBML, which is not a dependency; a unit test covers its equations",
    "sbml_compare.py": "needs libSBML, libRoadRunner and COPASI, which are not dependencies",
    "sync_labels.py": "writes the repository's labels; the issue audit prints its plan each week",
}


@dataclass
class Result:
    """How one run went."""

    run: Run
    seconds: float
    error: str | None  # None when it passed


def examples(root: Path = ROOT) -> list[Run]:
    """A run of each example, with no arguments."""
    return [Run(p.name, folder="examples") for p in sorted((root / "examples").glob("*.py"))]


def _env(root: Path) -> dict[str, str]:
    """The runs' environment: this checkout first on the import path, and a
    plotting backend that draws to files (no display on a CI runner)."""
    paths = [str(root), *filter(None, [os.environ.get("PYTHONPATH")])]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(paths), "MPLBACKEND": "Agg"}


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


def run_one(
    run: Run, out: Path, root: Path = ROOT, timeout: float = TIMEOUT, put_back: bool = True
) -> Result:
    """Run ``run`` and, with ``put_back``, put back what it rewrote in ``root``
    (runs made side by side leave that to their caller)."""
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            run.command(out, root),
            cwd=run.cwd(out, root),
            env=_env(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        error = f"did not finish in {timeout:.0f} s"
    else:
        output = (proc.stdout + proc.stderr).strip().splitlines()
        tail = "\n".join([f"exit status {proc.returncode}", *output[-TAIL:]])
        error = None if proc.returncode == 0 else tail
    seconds = time.perf_counter() - start
    rewritten = changed_files(root) if put_back else []
    if rewritten:
        restore(rewritten, root)
        if run.reproduces and error is None:
            error = "rewrote these files differently from the commit: " + ", ".join(rewritten)
    # Progress as each run finishes: a CI log is otherwise silent for minutes.
    print(f"{run.folder}/{run.script}: {'failed' if error else 'passed'}", flush=True)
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
            command = " ".join(["python", f"{r.run.folder}/{r.run.script}", *r.run.args])
            lines += ["", f"### `{r.run.script}`", "", f"`{command}`", "", "```", r.error, "```"]
    return "\n".join(lines)


def run_side_by_side(runs: list[Run], out: Path, root: Path, jobs: int) -> list[Result]:
    """Make ``runs``, which write nothing into ``root``, ``jobs`` at a time; a
    file one of them wrote there anyway is put back and reported as a failure."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda r: run_one(r, out, root, put_back=False), runs))
    rewritten = changed_files(root)
    if rewritten:
        restore(rewritten, root)
        wrote = "wrote into the repository: " + ", ".join(rewritten)
        results.append(Result(Run("(an example)", folder="examples"), 0.0, wrote))
    return results


def main(argv: list[str] | None = None, github=None, root: Path = ROOT) -> int:
    """Run the scripts or the examples; 1 if any failed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("scripts", nargs="*", help="run only these (default: every run)")
    parser.add_argument("--examples", action="store_true", help="run the examples instead")
    parser.add_argument("--jobs", type=int, default=1, help="examples run side by side")
    parser.add_argument("--repo", help="owner/name: write the result to the check's issue")
    parser.add_argument("--run-url", help="the CI run, linked from the issue")
    args = parser.parse_args(argv)
    available = examples(root) if args.examples else list(RUNS)
    runs = [r for r in available if not args.scripts or r.script in args.scripts]
    unknown = set(args.scripts) - {r.script for r in available}
    if unknown:
        parser.error(f"not found: {', '.join(sorted(unknown))}")
    if args.repo and args.scripts:
        # A partial run would close the issue while an unrun script still fails.
        parser.error("--repo reports every run; name no scripts with it")
    if args.jobs > 1 and not args.examples:
        # The scripts rewrite files in the repository, which is put back after each.
        parser.error("--jobs runs examples side by side; the scripts run one at a time")
    if changed_files(root):
        parser.error("the working tree has changes; commit or stash them first")
    with tempfile.TemporaryDirectory() as out:
        if args.examples:
            results = run_side_by_side(runs, Path(out), root, args.jobs)
        else:
            results = [run_one(run, Path(out), root) for run in runs]
    text = report(results)
    failed = any(r.error for r in results)
    print(text)
    if args.repo:
        check = "examples" if args.examples else "scripts"
        print(write_issue(github or GitHub(args.repo), check, text, failed, args.run_url))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
