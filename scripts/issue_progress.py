"""Record on each issue what a merged pull request finished.

Run on each push to ``main``. It finds the pull request the pushed commit
merged (none for a direct push) and, for each ``Part of #N: step k`` reference in
its description (``scripts/_issue_refs.py``) it ticks step k in issue N, notes
the pull request on the step, and comments which steps it finished and which
remain. A reference marked ``(in part)`` ticks nothing and says so. ``Closes #N``
needs nothing here (GitHub closes the issue), nor does ``No issue:``.

A merge that ticks an issue's last step closes it: the owner accepted the work
by merging it, and can reopen the issue. Every checkbox of the description
counts as a step, so an unticked one keeps the issue open whatever it says. The
issue also stays open when the pull request names a step the checklist does not
have, since the two disagree about what the work was.

Usage::

    python scripts/issue_progress.py --repo owner/name --sha "$GITHUB_SHA"

It runs on the push rather than on the pull request's ``closed`` event:
``pull_request_target``, the only form of that event with a write token, is
blocked on a public repository unless an Actions policy allows it, and a push
to ``main`` happens only once the owner has merged.
"""

from __future__ import annotations

import argparse
import sys

from _issue_refs import GitHub, checklist, parse_references, remaining, tick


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
    missing = sorted(set(ref.steps) - known)
    if ref.in_part:
        message = f"#{pr} merged: worked on step(s) {steps}, left unticked."
    else:
        new_body = tick(body, named, pr)
        if new_body != body:
            github.edit_issue(ref.issue, body=new_body)
            # Read back, not assumed: someone may have added a step, or written
            # over these ticks, since the first read.
            body = github.issue(ref.issue).get("body") or ""
        message = f"#{pr} merged: step(s) {steps} ticked."
    if missing:
        message += f" The issue has no step {', '.join(map(str, missing))}: check its checklist."
    left = remaining(checklist(body))
    message += f" Remaining: {left}."
    if left == "none" and not missing and not ref.in_part:
        github.edit_issue(ref.issue, state="closed", state_reason="completed")
        message += " Every step is ticked, so this issue is closed. Reopen it if something is left, and add the step."
    github.comment(ref.issue, message)
    return message


def merged_pull(sha, github):
    """The pull request whose merge made commit ``sha``, or ``None``.

    Parameters
    ----------
    sha : str
        A commit on ``main``.
    github : GitHub
        Answers ``commit_pulls(sha)``.

    Returns
    -------
    dict or None
        The merged pull request whose merge commit is ``sha``. A commit is also
        associated with the open pull requests that contain it, which are not
        it; a direct push has none.
    """
    for pull in github.commit_pulls(sha):
        if pull.get("merged_at") and pull.get("merge_commit_sha") == sha:
            return pull
    return None


def main(argv=None, github=None):
    """Record a merged pull request's progress on its issues; always 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--sha", required=True, help="the commit pushed to main")
    args = parser.parse_args(argv)
    github = github or GitHub(args.repo)
    pull = merged_pull(args.sha, github)
    if pull is None:
        print(f"{args.sha} merged no pull request: nothing to record.")
        return 0
    parts = [r for r in parse_references(pull.get("body")).references if r.kind == "part"]
    if not parts:
        print("No `Part of` reference: nothing to record.")
    for ref in parts:
        print(record(ref, pull["number"], github))
    return 0


if __name__ == "__main__":
    sys.exit(main())
