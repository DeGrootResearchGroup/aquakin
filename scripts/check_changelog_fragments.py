"""Refuse a branch that rewrites a changelog fragment the merge base already has.

Each change records itself as a new file in ``changelog.d/`` (``changelog.d/README.md``).
A second change for the same issue and type that writes to ``<issue>.<type>.md``
instead of adding ``<issue>.<type>.<n>.md`` replaces the first change's entry:
the file is still well formed, so ``tests/unit/test_changelog_fragments.py``
passes, and the earlier entry drops out of the release notes without a trace
(#1382). This script compares the branch with its merge base and reports every
fragment that exists on both and differs.

Two changes pass:

- **a fragment deleted**, as ``towncrier build`` does at release when it moves
  the fragments into ``CHANGELOG.md``;
- **a deliberate edit of a fragment's text**, named in a commit message of the
  branch by a ``Changelog-Edit:`` trailer, one per fragment::

      Reword the #742 entry

      Changelog-Edit: changelog.d/742.fixed.md

  The trailer names the file, so an edit approves only the fragment it was
  meant for, and ``git log`` records why the text changed.

The CI job ``test integrity`` runs it on every pull request.

Usage::

    python scripts/check_changelog_fragments.py [--base origin/main] [--head HEAD]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import PurePosixPath

from _test_changes import changed_files, default_base, git, merge_base

#: The towncrier fragment directory (``[tool.towncrier] directory``).
FRAGMENTS = "changelog.d"
#: Files in it that are not fragments.
NOT_FRAGMENTS = {"README.md"}
#: The commit trailer that names a fragment whose edit is deliberate.
TRAILER = "Changelog-Edit"


def is_fragment(path: str) -> bool:
    """Whether ``path`` (repository-relative) is a changelog fragment."""
    p = PurePosixPath(path)
    return str(p.parent) == FRAGMENTS and p.name not in NOT_FRAGMENTS


def approved_edits(base_sha: str, head: str = "HEAD") -> set[str]:
    """The fragments the branch's commit messages name in a ``Changelog-Edit:`` trailer."""
    out = git("log", f"--format=%(trailers:key={TRAILER},valueonly)", f"{base_sha}..{head}")
    named = set()
    for value in out.split():
        name = PurePosixPath(value).name
        named.add(f"{FRAGMENTS}/{name}")
    return named


def rewritten_fragments(base: str, head: str = "HEAD") -> tuple[list[str], list[str]]:
    """
    The fragments of the merge base that the branch changed.

    Parameters
    ----------
    base : str
        The branch compared with; the merge base of it and ``head`` is read.
    head : str, default "HEAD"
        The commit checked.

    Returns
    -------
    refused : list of str
        Fragments modified without a ``Changelog-Edit:`` trailer naming them.
    approved : list of str
        Fragments modified with one. A deleted or added fragment is in neither.
    """
    base_sha = merge_base(base, head)
    changes = changed_files(base_sha, head, prefixes=(f"{FRAGMENTS}/",))
    modified = sorted(path for path, status in changes.items() if status == "M" and is_fragment(path))
    named = approved_edits(base_sha, head) if modified else set()
    refused = [path for path in modified if path not in named]
    approved = [path for path in modified if path in named]
    return refused, approved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", help="branch compared with (default: main of the upstream repository's remote)"
    )
    parser.add_argument("--head", default="HEAD", help="commit checked")
    args = parser.parse_args(argv)
    refused, approved = rewritten_fragments(args.base or default_base(), args.head)
    for path in approved:
        print(f"{path}: edited, named by a {TRAILER} trailer")
    for path in refused:
        print(f"{path}: changes a fragment the merge base already has")
    if not refused:
        print("No existing changelog fragment was rewritten.")
        return 0
    print(
        f"\n{len(refused)} fragment(s) rewritten. A second entry for the same issue and type "
        f"is a new file, <issue>.<type>.<n>.md (changelog.d/README.md); put the old text back. "
        f"If the edit is deliberate, add a '{TRAILER}: <path>' trailer for each fragment to a "
        "commit message of the branch."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
