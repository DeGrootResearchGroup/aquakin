"""Record on each issue what a merged pull request finished.

Run when a pull request merges. For each ``Part of #N: step k`` reference in
its description (``scripts/_issue_refs.py``) it ticks step k in issue N, notes
the pull request on the step, and comments which steps it finished and which
remain. A reference marked ``(in part)`` ticks nothing and says so. When no step
is left unticked, it labels the issue ``ready-to-close`` rather than closing it:
closing an issue is the owner's decision. ``Closes #N`` needs nothing here
(GitHub closes the issue), nor does ``No issue:``.

Usage::

    python scripts/issue_progress.py --repo owner/name --event "$GITHUB_EVENT_PATH"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from _issue_refs import GitHub, checklist, parse_references, remaining, tick

READY_LABEL = "ready-to-close"


def record(ref, pr, github):
    """Tick and comment for one ``Part of`` reference of merged pull request ``pr``.

    Parameters
    ----------
    ref : Reference
        A ``"part"`` reference.
    pr : int
        The merged pull request.
    github : GitHub
        The API.

    Returns
    -------
    str
        What was done, for the job's log.
    """
    issue = github.issue(ref.issue)
    if issue is None or "pull_request" in issue or issue["state"] != "open":
        return f"#{ref.issue} is not an open issue: nothing recorded."
    body = issue.get("body") or ""
    known = {s.number for s in checklist(body)}
    named = [n for n in ref.steps if n in known]
    steps = ", ".join(map(str, ref.steps))
    if ref.in_part:
        message = f"#{pr} merged: worked on step(s) {steps}, left unticked."
    else:
        new_body = tick(body, named, pr)
        if new_body != body:
            github.edit_issue(ref.issue, body=new_body)
            body = new_body
        message = f"#{pr} merged: step(s) {steps} ticked."
    missing = sorted(set(ref.steps) - known)
    if missing:
        message += f" The issue has no step {', '.join(map(str, missing))}: check its checklist."
    left = remaining(checklist(body))
    message += f" Remaining: {left}."
    if left == "none":
        github.add_label(ref.issue, READY_LABEL)
        message += f" Every step is ticked, so this issue is labelled `{READY_LABEL}` for the owner to close."
    github.comment(ref.issue, message)
    return message


def main(argv=None, github=None):
    """Record a merged pull request's progress on its issues; always 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--event", required=True, type=Path, help="the pull_request event JSON")
    args = parser.parse_args(argv)
    pull = json.loads(args.event.read_text())["pull_request"]
    if not pull.get("merged"):
        print("Closed without merging: nothing to record.")
        return 0
    github = github or GitHub(args.repo)
    parts = [r for r in parse_references(pull.get("body")).references if r.kind == "part"]
    if not parts:
        print("No `Part of` reference: nothing to record.")
    for ref in parts:
        print(record(ref, pull["number"], github))
    return 0


if __name__ == "__main__":
    sys.exit(main())
