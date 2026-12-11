"""Check that a bug fix's tests fail on the code before the fix.

``CLAUDE.md`` asks of every bug fix a "regression test, **seen to fail on the
unfixed code**". That used to be the author's word. This script checks it: on a
branch that adds a ``changelog.d/*.fixed.md`` fragment, or a numbered
``*.fixed.<n>.md`` one (the mark of a bug fix), it

1. lists the tests the branch adds or changes (test functions under ``tests/``
   that are new, or whose source differs from the merge base);
2. makes a copy of the branch in a temporary git worktree and puts the package
   source (``aquakin/``, ``aquakin_ui/``) back to the merge base there, keeping
   the branch's tests;
3. runs those tests in the copy, and passes only when at least one fails.

A test that fails to import on the old code (it uses a name the fix adds) counts
as failing: it cannot pass without the fix. The branch's own checkout is never
touched. A branch with no such fragment is not checked. ``--detect`` only prints
``is_fix=true`` or ``is_fix=false``: the CI job's first step uses it to decide
whether to install and run anything.

The CI job ``bug fix test`` runs it on every pull request. A fix that cannot
have a failing test (a fix to an error message, to the docs, to a race no test
can trigger) is approved by the owner with the ``untested-fix-approved`` label,
and the job then passes with ``--report-only``.

Usage::

    python scripts/check_fix_fails_on_base.py [--base origin/main] [--report-only]
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from _test_changes import (
    changed_files,
    default_base,
    git,
    is_test_file,
    merge_base,
    source_at,
    test_functions,
)

#: The package source put back to the merge base.
SOURCE = ("aquakin/", "aquakin_ui/")
#: pytest exit codes: some tests failed; the run was interrupted, which a
#: collection error (a test importing a name the fix adds) also gives; no
#: tests were collected.
FAILED, COLLECTION_ERROR, NO_TESTS = 1, 2, 5


#: A bug fix's changelog fragment: ``<issue or +slug>.fixed.md``, or numbered
#: ``.fixed.<n>.md`` for a further fix under the same issue (changelog.d/README.md).
FIX_FRAGMENT = re.compile(r"changelog\.d/[^/]+\.fixed(\.\d+)?\.md")


def is_bug_fix(changed: dict[str, str]) -> bool:
    """Whether the branch adds a ``changelog.d/*.fixed.md`` (or ``*.fixed.<n>.md``) fragment."""
    return any(
        FIX_FRAGMENT.fullmatch(path) and status == "A" for path, status in changed.items()
    )


def changed_tests(base_sha: str, changed: dict[str, str], head: str = "HEAD") -> list[str]:
    """
    The pytest ids of the tests the branch adds or changes.

    Parameters
    ----------
    base_sha : str
        The merge base.
    changed : dict of str to str
        The branch's changed files (:func:`_test_changes.changed_files`).
    head : str, default "HEAD"
        The branch's commit.

    Returns
    -------
    list of str
        ``"tests/x/test_y.py::test_z"`` ids, sorted: each test function whose
        source at ``head`` differs from the merge base, or is new.
    """
    ids = []
    for path, status in sorted(changed.items()):
        if status == "D" or not is_test_file(path):
            continue
        before = test_functions(source_at(base_sha, path))
        for name, node in test_functions(source_at(head, path)).items():
            old = before.get(name)
            if old is None or ast.dump(old) != ast.dump(node):
                ids.append(f"{path}::{name}")
    return ids


def restore_source(worktree: Path, base_sha: str, changed: dict[str, str]) -> list[str]:
    """
    Put the branch's package-source changes in ``worktree`` back to ``base_sha``.

    Returns
    -------
    list of str
        The paths restored (checked out at the merge base) or removed (added
        by the branch).
    """
    paths = sorted(p for p in changed if p.startswith(SOURCE))
    for path in paths:
        if changed[path] == "A":
            (worktree / path).unlink()
        else:
            git("checkout", base_sha, "--", path, cwd=worktree)
    return paths


def run_on_base(ids: list[str], base_sha: str, changed: dict[str, str]) -> int:
    """Run ``ids`` in a worktree of HEAD with the package source at ``base_sha``; the exit code."""
    with tempfile.TemporaryDirectory() as tmp:
        worktree = Path(tmp) / "unfixed"
        git("worktree", "add", "--detach", str(worktree), "HEAD")
        try:
            for path in restore_source(worktree, base_sha, changed):
                print(f"  {path}: as at the merge base")
            env = {**os.environ, "PYTHONPATH": str(worktree)}
            # Run from the worktree so its aquakin is the one imported (the
            # current folder comes first on sys.path, before an editable install).
            pytest = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            # A module that does not import on the old code is a collection
            # error; one that skips itself here (the editor's browser tests
            # without Playwright) collects nothing, and its ids are left out.
            files = sorted({i.split("::", 1)[0] for i in ids})
            listed = subprocess.run(
                [*pytest, "--collect-only", *files],
                cwd=worktree,
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            if listed.returncode == COLLECTION_ERROR:
                print(listed.stdout)
                return COLLECTION_ERROR
            collected = {line.split("[", 1)[0] for line in listed.stdout.splitlines()}
            runnable = [i for i in ids if i in collected]
            for i in ids:
                if i not in collected:
                    print(f"  not collected here, so not run: {i}")
            if not runnable:
                return NO_TESTS
            return subprocess.run([*pytest, "-x", *runnable], cwd=worktree, env=env, check=False).returncode
        finally:
            git("worktree", "remove", "--force", str(worktree))


def verdict(code: int) -> tuple[bool, str]:
    """Whether the pytest exit ``code`` on the unfixed code shows the fix is tested, and why."""
    if code == FAILED:
        return True, "A test of this fix fails on the code before it: the fix is tested."
    if code == COLLECTION_ERROR:
        return True, "A test of this fix cannot be collected on the code before it (it needs the fix)."
    if code == 0:
        return False, (
            "Every test this branch adds or changes passes on the code before the fix, so "
            "none of them would catch the bug coming back. Write a test that fails without "
            "the fix (CLAUDE.md, Post-Change Checklist: 'seen to fail on the unfixed code')."
        )
    return False, f"pytest could not run the tests (exit code {code}); see its output above."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base", help="branch compared with (default: main of the upstream repository's remote)"
    )
    parser.add_argument(
        "--report-only", action="store_true", help="report but exit 0 (owner approved)"
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="only print is_fix=true or is_fix=false (a GitHub step output) and exit 0",
    )
    args = parser.parse_args(argv)
    args.base = args.base or default_base()
    base_sha = merge_base(args.base)
    changed = changed_files(base_sha)
    if args.detect:
        print(f"is_fix={str(is_bug_fix(changed)).lower()}")
        return 0
    if not is_bug_fix(changed):
        print("No changelog.d/*.fixed.md fragment: not a bug fix, nothing to check.")
        return 0
    ids = changed_tests(base_sha, changed)
    if not ids:
        ok, message = False, (
            "This branch fixes a bug (it adds a .fixed.md fragment) but adds or changes "
            "no test. Add a regression test that fails without the fix."
        )
    else:
        print("Running the branch's new and changed tests on the code before the fix:")
        print("\n".join(f"  {i}" for i in ids))
        ok, message = verdict(run_on_base(ids, base_sha, changed))
    print(message)
    if ok:
        return 0
    if args.report_only:
        print("Approved with the untested-fix-approved label.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
