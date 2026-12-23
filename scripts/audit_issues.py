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
- **worked on in part**: an unticked step that merged pull requests worked on
  ``(in part)`` and no open pull request names, so the last of them may have
  finished it without saying so;
- **epic items**: an unticked item that names an issue (``- [ ] #12``) which is
  closed;
- **reports**: a report issue with a newer open one of the same kind; its title
  ends in the day or month it covers, as ``CI health: week of 2026-12-15`` and
  ``Rule audit: November 2026`` do. One for a day is also listed when every issue
  it names is closed;
- **quiet**: an issue with no activity for ``--days`` days;
- **type label**: an issue without exactly one ``type`` label of
  ``.github/labels.toml``;
- **labels**: what ``sync_labels.py --apply`` would change on GitHub to match
  ``.github/labels.toml`` (a label created by hand, or a file change not yet
  applied).

With ``--write`` the report becomes the description of the issue labelled
``issue-hygiene``, rewritten each run: it is opened if there is none, reopened if
it is closed, and closed when there is nothing to report. Without ``--write`` the
report is printed.

Usage::

    python scripts/audit_issues.py --repo owner/name [--days 30] [--write]
"""

from __future__ import annotations

import argparse
import re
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
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
#: The title of a report issue: what it reports, then the day or month it covers.
_REPORT = re.compile(rf"(.*?)\s*\(?(?:(\d{{4}}-\d{{2}}-\d{{2}})|({'|'.join(MONTHS)}) (\d{{4}}))\)?")
#: An epic's item: a checkbox whose text starts with the issue that does it.
_ITEM = re.compile(r"(?:\d+[.)]\s+)?\**#(\d+)\b")
_MENTION = re.compile(r"(?<![\w/])#(\d+)\b")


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
    worked : dict
        Issue number -> {step: pull requests} for the steps merged pull
        requests worked on ``(in part)``.
    """
    parts = defaultdict(set)
    finished = defaultdict(dict)
    worked = defaultdict(lambda: defaultdict(set))
    for pull in pulls:
        if not pull.get("merged_at"):
            continue
        body = pull.get("body") or ""
        for ref in parse_references(body).references:
            if ref.kind != "part":
                continue
            parts[ref.issue].add(pull["number"])
            for step in ref.steps:
                if ref.in_part:
                    worked[ref.issue][step].add(pull["number"])
                else:
                    finished[ref.issue].setdefault(step, pull["number"])
        for match in LEGACY_PART.finditer(body):
            parts[int(match.group(1))].add(pull["number"])
    return parts, finished, worked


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
    parts, finished, _ = merged_claims(pulls)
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


def _steps_in_part(issue, finished, worked, open_refs):
    """The lines for ``issue``'s steps worked on ``(in part)`` that nothing open names."""
    number = issue["number"]
    named = [ref for ref in open_refs if ref.issue == number]
    if any(ref.kind == "closes" for ref in named):
        return []
    in_hand = {step for ref in named for step in ref.steps} | set(finished.get(number, ()))
    return [
        f"- #{number} step {step.number}: {_refs(worked[number][step.number])} worked on it in part, "
        "and no open pull request names it; tick it, or say what is left"
        for step in checklist(issue.get("body"))
        if not step.ticked and step.number not in in_hand and worked[number][step.number]
    ]


def _closed_items(issue, open_numbers, github):
    """The lines for ``issue``'s unticked items that name a closed issue."""
    lines = []
    for step in checklist(issue.get("body")):
        match = _ITEM.match(step.text)
        if step.ticked or not match or int(match.group(1)) in open_numbers:
            continue
        item = github.issue(int(match.group(1)))
        if item is not None and item["state"] == "closed":
            why = " as not planned" if item.get("state_reason") == "not_planned" else ""
            lines.append(
                f"- #{issue['number']} item {step.number}: #{item['number']} is closed{why}; "
                "tick the item, or take it off the list"
            )
    return lines


def _report(title):
    """What a report issue's ``title`` reports and the date it covers, or ``None``.

    The date is ``(year, month, day)``, the day 0 for a month, so dates sort in
    time order.
    """
    match = _REPORT.fullmatch(title.strip())
    if not match:
        return None
    kind, day, month, year = match.groups()
    if day:
        return kind, tuple(map(int, day.split("-")))
    return kind, (int(year), MONTHS.index(month) + 1, 0)


def _finished_reports(issues, open_numbers):
    """The lines for the report issues a newer one replaces, or whose issues are all closed.

    Only a report for a day is judged by the issues it names: a weekly one opens
    an issue for each problem it finds. A monthly audit holds its findings itself
    and names finished work as evidence. One with unticked steps is still being
    worked on, so a newer one does not replace it.
    """
    kinds = defaultdict(list)
    for issue in issues:
        if report := _report(issue["title"]):
            kinds[report[0]].append((report[1], issue["number"], issue))
    lines = []
    for reports in kinds.values():
        newest = max(reports, key=lambda r: r[:2])[1]
        for (_, _, day), number, issue in reports:
            body = issue.get("body")
            named = {int(n) for n in _MENTION.findall(body or "")} - {number}
            advice = "close it" if day else "close it, or say what is left of it"
            if number != newest and all(step.ticked for step in checklist(body)):
                why = f"#{newest} is a newer report of the same kind"
            elif number == newest and day and named and not named & open_numbers:
                why = "every issue it names is closed"
            else:
                continue
            lines.append((number, f"- #{number} {issue['title']}: {why}; {advice}"))
    return [line for _, line in sorted(lines)]


def finished_findings(listed, issues, pulls, github):
    """The report's sections on work that looks finished though nothing says so.

    Parameters
    ----------
    listed : list of dict
        Everything open: the issues and the pull requests, as the issues
        endpoint lists them.
    issues : list of dict
        The open issues to report on.
    pulls : list of dict
        Closed pull requests.
    github : GitHub
        Answers ``issue(number)``, for the issues epic items name.

    Returns
    -------
    dict
        Section title -> list of Markdown list lines, in report order.
    """
    _, finished, worked = merged_claims(pulls)
    open_numbers = {item["number"] for item in listed}
    open_refs = [
        ref for item in listed if "pull_request" in item for ref in parse_references(item.get("body")).references
    ]
    issues = sorted(issues, key=lambda i: i["number"])
    return {
        "Worked on in part, no open pull request": [
            line for issue in issues for line in _steps_in_part(issue, finished, worked, open_refs)
        ],
        "Epic items whose issue is closed": [
            line for issue in issues for line in _closed_items(issue, open_numbers, github)
        ],
        "Reports that are finished or replaced": _finished_reports(issues, open_numbers),
    }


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
        "Fix the issues it lists rather than this description, which the next run replaces. "
        "The audit closes this issue when it finds nothing, and reopens it when it does.",
    ]
    for title, lines in sections.items():
        out += ["", f"## {title} ({len(lines)})", ""]
        out += lines or ["None."]
    return "\n".join(out) + "\n"


def write(github, text, clean):
    """Make the hygiene issue say ``text``: open when there is something to report, else closed.

    Parameters
    ----------
    github : GitHub
        The API.
    text : str
        The report.
    clean : bool
        Whether the report lists nothing.

    Returns
    -------
    str
        What was done, for the job's log.
    """
    found = [i for i in github.labelled(LABEL) if "pull_request" not in i]
    if not found:
        return "Nothing to report." if clean else f"Opened #{github.create_issue(TITLE, text, [LABEL])}."
    # The open one, else the last one closed: one issue carries the whole history.
    issue = max(found, key=lambda i: (i["state"] == "open", i["number"]))
    number, is_open = issue["number"], issue["state"] == "open"
    if clean and not is_open:
        return f"Nothing to report; #{number} stays closed."
    if clean:
        github.edit_issue(number, body=text, state="closed")
        return f"Closed #{number}: nothing to report."
    if is_open:
        github.edit_issue(number, body=text)
        return f"Updated #{number}."
    github.edit_issue(number, body=text, state="open")
    return f"Reopened #{number}."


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
    issues = [
        i for i in listed if "pull_request" not in i and LABEL not in {lb["name"] for lb in i["labels"]}
    ]
    oldest = min((_when(i["created_at"]) for i in issues), default=now) - timedelta(days=1)
    pulls = github.pages(
        "pulls?state=closed&sort=updated&direction=desc",
        limit=lambda p: _when(p["updated_at"]) < oldest,
    )
    sections = findings(issues, pulls, now, args.days)
    sections |= finished_findings(listed, issues, pulls, github)
    sections |= label_findings(issues, _labels.load(), github.pages("labels"))
    text = report(sections, now)
    print(write(github, text, clean=not any(sections.values())) if args.write else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
