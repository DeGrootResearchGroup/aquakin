"""Make a label run's ``fast gate`` wait for the tests of the commit's push run.

Adding a label to a pull request starts a CI run that skips the lint, type and
test jobs, because the run of the last push covers them. GitHub reads a required
check from the commit's newest check suite, which is then the label run's. So
the label run's ``fast gate`` runs this script: it finds the push run of the
same commit and waits until each job in :data:`JOBS` has finished there. It exits
0 when all of them passed, and 1 when one failed or was cancelled, or when there
is still no answer after ``--minutes``.

It waits rather than failing while the jobs run: a failure would stay the newest
result after the push run finished green, and the pull request would be blocked.

Usage::

    python scripts/check_push_run.py --repo owner/name --sha <head commit> \\
        --run-id "$GITHUB_RUN_ID"
"""

from __future__ import annotations

import argparse
import sys
import time

from _issue_refs import GitHub

#: The names of the jobs a label run skips and ``fast gate`` needs; a matrix
#: job's name goes on with `` (py...``.
JOBS = (
    "lint (ruff)",
    "typecheck (pyright)",
    "unit tests",
    "integration tests",
    "ui tests",
    "docs examples",
)
#: Seconds between looks. Each look is two requests, and the workflow's token
#: allows 1000 an hour for the whole repository.
INTERVAL = 60
#: Minutes to wait: longer than any of the jobs may queue and run. The job's own
#: ``timeout-minutes`` is longer still.
MINUTES = 150
#: Looks in a row that may fail: one lost request must not fail the gate.
MAX_ERRORS = 5


def push_run(github, sha, own_run, label_runs):
    """The jobs of the newest run on ``sha`` that is not a label run.

    Parameters
    ----------
    github : GitHub
        Answers ``workflow_runs`` and ``run_jobs``.
    sha : str
        The pull request's head commit.
    own_run : int
        The run asking, left out.
    label_runs : set of int
        Runs already known to be label runs; those found are added.

    Returns
    -------
    list of dict or None
        The run's jobs, or ``None`` while there is no such run or it is too new to
        tell. A label run is one that skipped ``lint (ruff)``.
    """
    runs = github.workflow_runs("ci.yml", sha, "pull_request")
    for run in sorted(runs, key=lambda r: r["id"], reverse=True):
        if run["id"] == own_run or run["id"] in label_runs:
            continue
        jobs = github.run_jobs(run["id"])
        lint = next((j["conclusion"] for j in jobs if j["name"] == JOBS[0]), None)
        if lint == "skipped":
            label_runs.add(run["id"])
        elif lint is not None:
            return jobs
        elif run["status"] != "completed" or run["conclusion"] == "action_required":
            return None  # too new to tell, or a fork's run waiting for approval
        # Otherwise it was cancelled before any job started: an older run counts.
    return None


def verdict(jobs):
    """Which of :data:`JOBS` failed and which are unfinished in a push run's ``jobs``.

    Parameters
    ----------
    jobs : list of dict
        The run's jobs, as GitHub lists them.

    Returns
    -------
    failed : list of str
        ``name: conclusion`` of each job that finished without passing.
    waiting : list of str
        The jobs still to finish, and the names in :data:`JOBS` not listed yet.
    """
    failed, waiting = [], []
    for name in JOBS:
        found = [j for j in jobs if j["name"] == name or j["name"].startswith(f"{name} (py")]
        if not found:
            waiting.append(name)
        for job in found:
            if job["conclusion"] is None:
                waiting.append(job["name"])
            elif job["conclusion"] != "success":
                failed.append(f"{job['name']}: {job['conclusion']}")
    return failed, waiting


def wait(github, sha, own_run, minutes, sleep=time.sleep):
    """Wait for the push run of ``sha``; the exit status and what to print."""
    label_runs, errors = set(), 0
    waiting = ["the push run"]
    for _ in range(max(1, minutes * 60 // INTERVAL)):
        try:
            jobs = push_run(github, sha, own_run, label_runs)
            errors = 0
        except RuntimeError as error:
            errors += 1
            if errors == MAX_ERRORS:
                raise
            print(f"{error}; trying again.", flush=True)
            jobs = None
        if jobs is not None:
            failed, waiting = verdict(jobs)
            if failed:
                return 1, "The push run of this commit did not pass:\n" + "\n".join(f"- {f}" for f in failed)
            if not waiting:
                return 0, "The push run of this commit passed every job this run skipped."
        print(f"Waiting for {', '.join(waiting)}.", flush=True)
        sleep(INTERVAL)
    return 1, (
        f"No result from the push run of {sha} after {minutes} minutes (waiting for {', '.join(waiting)}). "
        "Once it has passed, add a label to the pull request again to repeat this check."
    )


def main(argv=None, github=None, sleep=time.sleep):
    """Wait for the push run and report it; 0 when its jobs passed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--sha", required=True, help="the pull request's head commit")
    parser.add_argument("--run-id", required=True, type=int, help="this run, which is not the push run")
    parser.add_argument("--minutes", type=int, default=MINUTES, help="how long to wait")
    args = parser.parse_args(argv)
    status, message = wait(github or GitHub(args.repo), args.sha, args.run_id, args.minutes, sleep)
    print(message)
    return status


if __name__ == "__main__":
    sys.exit(main())
