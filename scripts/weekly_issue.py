"""Report a weekly check's result in the issue that tracks it.

``.github/workflows/weekly.yml`` runs checks that no pull request waits on: the
scripts and the examples still run, and the tests pass against the newest and
the oldest dependency releases aquakin allows. A scheduled run's failure is
otherwise seen only by whoever opens the Actions tab, so each check reports
here. A failure opens the issue labelled ``weekly-<check>`` (or comments on it
when it is open), and the next clean run closes it. Each check has its own
issue, so one check's clean run never closes another's.

``scripts/run_scripts.py`` calls :func:`write_issue` itself; a test job calls
this script after pytest, with the job's outcome and pytest's output.

Usage::

    python scripts/weekly_issue.py --repo owner/name --check latest-deps \\
        --outcome failure --log pytest.log --run-url URL
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _issue_refs import GitHub

#: The checks the weekly workflow runs, each with the issue that tracks it.
CHECKS = ("scripts", "examples", "latest-deps", "lowest-deps")
#: Lines of a pytest log quoted when it has no short summary.
TAIL = 40


def label(check: str) -> str:
    """The label of the issue tracking ``check``."""
    return f"weekly-{check}"


def title(check: str) -> str:
    """The title of the issue opened when ``check`` fails."""
    return f"Weekly check failed: {check}"


def write_issue(github, check: str, text: str, failed: bool, run_url: str | None) -> str:
    """Open, comment on or close ``check``'s issue; what was done."""
    body = text if run_url is None else f"{text}\n\nRun: {run_url}"
    found = github.pages(f"issues?state=open&labels={label(check)}")
    open_issues = [i for i in found if "pull_request" not in i]
    if failed and open_issues:
        github.comment(open_issues[0]["number"], body)
        return f"Commented on #{open_issues[0]['number']}."
    if failed:
        return f"Opened #{github.create_issue(title(check), body, [label(check)])}."
    for issue in open_issues:
        github.comment(issue["number"], f"The check passes again.\n\n{body}")
        github.edit_issue(issue["number"], state="closed")
    if not open_issues:
        return f"No open {label(check)} issue to close."
    return "Closed " + ", ".join(f"#{i['number']}" for i in open_issues) + "."


def pytest_report(log: str) -> str:
    """What a pytest run's output says went wrong: its short test summary (the
    ``-r`` lines) and its last line, or its last lines when it has no summary
    (an install or collection that failed before any test ran)."""
    lines = log.rstrip().splitlines()
    starts = [i for i, line in enumerate(lines) if "short test summary info" in line]
    kept = lines[starts[-1] + 1 :] if starts else lines[-TAIL:]
    return "```\n" + "\n".join(kept) + "\n```"


def main(argv: list[str] | None = None, github=None) -> int:
    """Write the issue for one test job's outcome; 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--check", required=True, choices=CHECKS)
    parser.add_argument(
        "--outcome", required=True, choices=("success", "failure", "cancelled", "skipped")
    )
    parser.add_argument("--log", type=Path, help="pytest's output")
    parser.add_argument("--run-url", help="the CI run, linked from the issue")
    args = parser.parse_args(argv)
    if args.outcome in ("cancelled", "skipped"):
        # Nothing was learned: neither a failure to report nor a pass to close on.
        print(f"The tests were {args.outcome}; the issue is left as it is.")
        return 0
    failed = args.outcome == "failure"
    log = args.log.read_text() if args.log and args.log.exists() else ""
    text = pytest_report(log) if failed else "Every test passed."
    print(write_issue(github or GitHub(args.repo), args.check, text, failed, args.run_url))
    return 0


if __name__ == "__main__":
    sys.exit(main())
