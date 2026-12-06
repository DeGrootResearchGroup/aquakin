"""Refuse a pull request whose description does not say which issue it finishes.

An issue that takes several pull requests stays open after the last one merges
unless that one says ``Closes #N``, and a ``Part of #N`` that names nothing
leaves no record of what is done. So the first lines of a description must be
references (``scripts/_issue_refs.py`` has their forms), and each is checked
against the issue as it is now:

- ``Closes #N``: N is an open issue, not a pull request.
- ``Part of #N: step k``: N is an open issue with a checklist, and step k
  exists and is not ticked. When the named steps are the last unticked ones,
  the pull request finishes the issue and must say ``Closes #N`` instead.
- ``No issue: <reason>``: nothing to look up.

A pull request Dependabot opened passes unchecked.

Exits 1, printing each problem, when one is found.

Usage::

    python scripts/check_issue_link.py --repo owner/name --pr 123
    python scripts/check_issue_link.py --repo owner/name --body-file description.md

The second form checks a description before the pull request is opened.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _issue_refs import GitHub, checklist, parse_references, remaining

#: Accounts whose pull requests need no references: Dependabot's version bumps
#: (``.github/dependabot.yml``), which no issue tracks and which it cannot write.
BOTS = frozenset({"dependabot[bot]"})


def _closes_problems(ref, issue):
    """What is wrong with ``Closes #N`` against issue N (``None`` if there is none)."""
    if issue is None:
        return [f"#{ref.issue} does not exist."]
    if "pull_request" in issue:
        return [f"#{ref.issue} is a pull request, not an issue."]
    if issue["state"] != "open":
        return [
            f"#{ref.issue} is already closed. For follow-up work, open an issue "
            f"or write `No issue: follow-up to #{ref.issue}`."
        ]
    return []


def _part_problems(ref, issue):
    """What is wrong with ``Part of #N: steps`` against issue N."""
    problems = _closes_problems(ref, issue)
    if problems:
        return problems
    steps = checklist(issue.get("body"))
    if not steps:
        return [
            f"#{ref.issue} has no checklist, so `Part of` cannot say what this PR "
            f"finishes. Add a `## Steps` list of `- [ ]` items to #{ref.issue} "
            "(one per PR-sized piece), then name the steps here."
        ]
    by_number = {s.number: s for s in steps}
    problems = []
    for number in ref.steps:
        step = by_number.get(number)
        if step is None:
            problems.append(f"#{ref.issue} has no step {number}: its steps are 1-{len(steps)}.")
        elif step.ticked:
            problems.append(f"Step {number} of #{ref.issue} is already ticked: {step.text}")
    if problems or ref.in_part:
        return problems
    if all(s.ticked or s.number in ref.steps for s in steps):
        return [
            f"This PR finishes the last unticked steps of #{ref.issue}: "
            f"write `Closes #{ref.issue}` instead of `Part of`."
        ]
    return []


def problems(body, github):
    """Every problem with the references at the top of ``body``.

    Parameters
    ----------
    body : str or None
        The pull request's description.
    github : GitHub
        Answers ``issue(number)``.

    Returns
    -------
    list of str
        Empty when the references are well formed and agree with the issues.
    """
    parsed = parse_references(body)
    found = list(parsed.errors)
    for ref in parsed.references:
        if ref.kind == "none":
            continue
        issue = github.issue(ref.issue)
        check = _closes_problems if ref.kind == "closes" else _part_problems
        found += check(ref, issue)
    return found


def _summary(body, github):
    """One line per reference, saying what it will do on merge."""
    lines = []
    for ref in parse_references(body).references:
        if ref.kind == "closes":
            lines.append(f"Closes #{ref.issue} when it merges.")
        elif ref.kind == "none":
            lines.append("Tracked by no issue.")
        else:
            steps = ", ".join(map(str, ref.steps))
            left = remaining(checklist(github.issue(ref.issue)["body"]))
            verb = "works on" if ref.in_part else "finishes"
            lines.append(f"{verb.capitalize()} step(s) {steps} of #{ref.issue} (unticked now: {left}).")
    return lines


def main(argv=None, github=None):
    """Check a pull request's references; 0 when they are right, 1 otherwise."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pr", type=int, help="the pull request whose description to check")
    source.add_argument("--body-file", type=Path, help="a description not yet on a pull request")
    args = parser.parse_args(argv)
    github = github or GitHub(args.repo)
    pull = None if args.body_file else github.pull(args.pr)
    if pull is not None and pull.get("user", {}).get("login") in BOTS:
        print("Opened by Dependabot, which writes no issue references.")
        return 0
    body = args.body_file.read_text() if pull is None else pull["body"]
    found = problems(body, github)
    if found:
        print("The description's issue references need fixing:\n")
        for problem in found:
            print(f"- {problem}")
        print("\nEdit the description: this check runs again on the edit.")
        return 1
    for line in _summary(body, github):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
