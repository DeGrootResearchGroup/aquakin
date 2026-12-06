"""Report the open issues whose state disagrees with the work merged for them.

Run weekly. It reads the open issues and the pull requests merged since the
oldest of them was opened, and lists:

- **every step ticked**: an issue whose checklist is all ticked but is still open;
- **merged work, no checklist**: an issue that merged pull requests say they
  are ``Part of`` (in the checked form or the free-form one written before the
  check), with no checklist to say what is left;
- **finished but unticked**: a step a merged pull request said it finished
  that is not ticked (a tick lost when two merges edited the issue at once, or
  one undone by hand);
- **quiet**: an issue with no activity for ``--days`` days;
- **type label**: an issue without exactly one ``type`` label of
  ``.github/labels.toml``;
- **labels**: what ``sync_labels.py --apply`` would change on GitHub to match
  ``.github/labels.toml`` (a label created by hand, or a file change not yet
  applied).

With ``--write`` the report becomes the description of the open issue labelled
``issue-hygiene`` (opened if there is none), rewritten each run; without it the
report is printed.

Usage::

    python scripts/audit_issues.py --repo owner/name [--days 30] [--write]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import _labels
from _issue_refs import LEGACY_PART, GitHub, checklist, parse_references

LABEL = "issue-hygiene"
TITLE = "Issue hygiene"
LABELS_SECTION = (
    "Labels that differ from .github/labels.toml: declare them, or run `scripts/sync_labels.py --apply`"
)


def _when(stamp):
    """A GitHub timestamp as an aware datetime."""
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def merged_claims(pulls):
    """What merged pull requests said about each issue.

    Parameters
    ----------
    pulls : iterable of dict
        Closed pull requests as the pulls endpoint lists them.

    Returns
    -------
    parts : dict
        Issue number -> the merged pull requests that say they are part of it.
    finished : dict
        Issue number -> {step: pull request} for the steps a merged pull
        request said it finished (not ``(in part)``).
    """
    parts = defaultdict(set)
    finished = defaultdict(dict)
    for pull in pulls:
        if not pull.get("merged_at"):
            continue
        body = pull.get("body") or ""
        for ref in parse_references(body).references:
            if ref.kind != "part":
                continue
            parts[ref.issue].add(pull["number"])
            if not ref.in_part:
                for step in ref.steps:
                    finished[ref.issue].setdefault(step, pull["number"])
        for match in LEGACY_PART.finditer(body):
            parts[int(match.group(1))].add(pull["number"])
    return parts, finished


def _refs(numbers):
    return ", ".join(f"#{n}" for n in sorted(numbers))


def findings(issues, pulls, now, days):
    """The report's sections.

    Parameters
    ----------
    issues : list of dict
        The open issues (pull requests left out).
    pulls : list of dict
        Closed pull requests.
    now : datetime
        The time to measure quiet from.
    days : int
        How long without activity counts as quiet.

    Returns
    -------
    dict
        Section title -> list of Markdown list lines, in report order.
    """
    parts, finished = merged_claims(pulls)
    sections = {
        "Every step ticked": [],
        "Merged work, no checklist": [],
        "Finished but unticked": [],
        f"Quiet for {days} days or more": [],
    }
    for issue in sorted(issues, key=lambda i: i["number"]):
        number, title = issue["number"], issue["title"]
        steps = checklist(issue.get("body"))
        if steps and all(s.ticked for s in steps):
            sections["Every step ticked"].append(f"- #{number} {title}: close it, or add the step that is left")
        if not steps and parts.get(number):
            sections["Merged work, no checklist"].append(
                f"- #{number} {title}: {_refs(parts[number])} merged as part of it; what is left?"
            )
        unticked = {s.number for s in steps if not s.ticked}
        for step, pr in sorted(finished.get(number, {}).items()):
            if step in unticked:
                sections["Finished but unticked"].append(f"- #{number} step {step}: #{pr} said it finished it")
        idle = (now - _when(issue["updated_at"])).days
        if idle >= days:
            sections[f"Quiet for {days} days or more"].append(f"- #{number} {title} ({idle} days)")
    return sections


def label_findings(issues, declared, existing):
    """The report's label sections.

    Parameters
    ----------
    issues : list of dict
        The open issues (pull requests and the hygiene issue left out).
    declared : list of _labels.Label
        The labels ``.github/labels.toml`` declares.
    existing : list of dict
        GitHub's labels.

    Returns
    -------
    dict
        Section title -> list of Markdown list lines, in report order.
    """
    return {
        "Not exactly one type label": _labels.type_problems(issues, declared),
        LABELS_SECTION: [change.describe() for change in _labels.plan(declared, existing)],
    }


def report(sections, now):
    """The Markdown report of ``sections``."""
    out = [
        f"Rewritten by the weekly issue audit (`scripts/audit_issues.py`) on {now:%Y-%m-%d}. "
        "Fix the issues it lists rather than this description, which the next run replaces.",
    ]
    for title, lines in sections.items():
        out += ["", f"## {title} ({len(lines)})", ""]
        out += lines or ["None."]
    return "\n".join(out) + "\n"


def main(argv=None, github=None, now=None):
    """Print or write the audit report; 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--days", type=int, default=30, help="days without activity that count as quiet")
    parser.add_argument("--write", action="store_true", help="write the report to the issue-hygiene issue")
    args = parser.parse_args(argv)
    github = github or GitHub(args.repo)
    now = now or datetime.now(UTC)
    listed = github.pages("issues?state=open")
    hygiene = [i for i in listed if "pull_request" not in i and LABEL in {lb["name"] for lb in i["labels"]}]
    issues = [i for i in listed if "pull_request" not in i and i not in hygiene]
    oldest = min((_when(i["created_at"]) for i in issues), default=now) - timedelta(days=1)
    pulls = github.pages(
        "pulls?state=closed&sort=updated&direction=desc",
        limit=lambda p: _when(p["updated_at"]) < oldest,
    )
    sections = findings(issues, pulls, now, args.days)
    sections |= label_findings(issues, _labels.load(), github.pages("labels"))
    text = report(sections, now)
    if not args.write:
        print(text)
    elif hygiene:
        github.edit_issue(hygiene[0]["number"], body=text)
        print(f"Updated #{hygiene[0]['number']}.")
    else:
        print(f"Opened #{github.create_issue(TITLE, text, [LABEL])}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
