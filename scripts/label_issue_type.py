"""Mark an open issue ``needs-type`` while it lacks exactly one ``type`` label.

Run by the ``issue type`` job (``.github/workflows/issues.yml``) when an issue
is opened, reopened, labelled or unlabelled. It adds ``needs-type`` to an open
issue that carries no ``type`` label of ``.github/labels.toml``, or more than
one, and takes it off once the issue has exactly one. The rule is the weekly
audit's (:func:`_labels.type_problems`), so an issue a script writes needs no
type here either. A closed issue is left alone.

Usage::

    python scripts/label_issue_type.py --repo owner/name --issue 12
"""

from __future__ import annotations

import argparse
import sys

import _labels
from _issue_refs import GitHub

LABEL = "needs-type"


def main(argv=None, github=None):
    """Add or remove ``needs-type`` on the issue; 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--issue", type=int, required=True, help="the issue's number")
    args = parser.parse_args(argv)
    github = github or GitHub(args.repo)
    issue = github.issue(args.issue)
    if issue is None or issue["state"] != "open" or "pull_request" in issue:
        print(f"#{args.issue} is not an open issue; nothing to do.")
        return 0
    wanted = bool(_labels.type_problems([issue], _labels.load()))
    carried = LABEL in {lb["name"] for lb in issue["labels"]}
    if wanted and not carried:
        github.add_label(args.issue, LABEL)
        print(f"Added `{LABEL}` to #{args.issue}.")
    elif carried and not wanted:
        github.remove_label(args.issue, LABEL)
        print(f"Removed `{LABEL}` from #{args.issue}.")
    else:
        print(f"#{args.issue} already {'carries' if carried else 'needs no'} `{LABEL}`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
