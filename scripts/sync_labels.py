"""Make the repository's GitHub labels match ``.github/labels.toml``.

Without ``--apply`` it prints the changes and writes nothing. With it, it
creates and updates labels, moves each label a declared one ``replaces`` onto
the declared one (on every issue and pull request, open or closed), then
deletes every label the file does not declare. Deleting a label takes it off
every issue and pull request, so read the printed plan before applying it.

Run by hand after a change to the file merges; the weekly issue audit
(``audit_issues.py``) lists any difference it finds.

Usage::

    python scripts/sync_labels.py --repo owner/name            # print the plan
    python scripts/sync_labels.py --repo owner/name --apply    # and carry it out
"""

from __future__ import annotations

import argparse
import sys

import _labels
from _issue_refs import GitHub


def apply(changes, github):
    """Carry out ``changes`` (from :func:`_labels.plan`) in order; one line per write."""
    for change in changes:
        if change.kind == "create":
            github.create_label(change.name, **dict(change.fields))
        elif change.kind == "update":
            github.edit_label(change.name, **dict(change.fields))
        elif change.kind == "move":
            items = github.labelled(change.name)
            for item in items:
                github.add_label(item["number"], change.target)
            print(f"Added `{change.target}` to {len(items)} carrying `{change.name}`.")
            continue
        else:
            github.delete_label(change.name)
        print(f"Done: {change.describe()[2:]}")


def main(argv=None, github=None):
    """Print the plan, and carry it out under ``--apply``; 0 unless the API fails."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--apply", action="store_true", help="make the changes, not only print them")
    parser.add_argument("--file", default=_labels.FILE, help="the label file (default: .github/labels.toml)")
    args = parser.parse_args(argv)
    github = github or GitHub(args.repo)
    changes = _labels.plan(_labels.load(args.file), github.pages("labels"))
    if not changes:
        print("GitHub's labels match the file.")
        return 0
    print("\n".join(change.describe() for change in changes))
    if args.apply:
        apply(changes, github)
    else:
        print("\nNothing written; run again with --apply to make these changes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
