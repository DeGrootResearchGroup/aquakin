"""What a branch changed in the tests, read from git: shared by the CI checks.

``check_test_integrity.py`` (does the branch weaken a test?) and
``check_fix_fails_on_base.py`` (does a bug fix's test fail without the fix?)
both compare the files a branch changed with their versions at the merge base.
The git plumbing and the AST reading of test functions live here once.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

#: The repository pull requests merge into. A clone may call it ``origin`` (CI,
#: a direct clone) or something else, with ``origin`` a personal fork.
UPSTREAM = "DeGrootResearchGroup/aquakin"

_UPSTREAM_URL = re.compile(rf"github\.com[:/]{re.escape(UPSTREAM)}(\.git)?/?$", re.IGNORECASE)


def git(*args: str, cwd: Path | None = None) -> str:
    """The standard output of ``git <args>``, raising when git fails."""
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, cwd=cwd
    ).stdout


def default_base(cwd: Path | None = None) -> str:
    """The upstream ``main`` to compare a branch with when no ``--base`` is given.

    ``<remote>/main`` for the remote whose fetch URL is the upstream repository,
    ``origin`` first when several are; ``origin/main`` when none is. A clone whose
    ``origin`` is a fork usually has a stale ``origin/main``, and a merge base taken
    from it brings in files the branch never touched.
    """
    try:
        rows = git("remote", "-v", cwd=cwd).splitlines()
    except subprocess.CalledProcessError:
        return "origin/main"
    names = [
        name
        for name, url, kind in (row.split() for row in rows if len(row.split()) == 3)
        if kind == "(fetch)" and _UPSTREAM_URL.search(url)
    ]
    if not names:
        return "origin/main"
    return ("origin" if "origin" in names else names[0]) + "/main"


def merge_base(base: str, head: str = "HEAD", cwd: Path | None = None) -> str:
    """The commit ``head`` branched from ``base`` at."""
    return git("merge-base", base, head, cwd=cwd).strip()


def changed_files(
    base_sha: str, head: str = "HEAD", prefixes: tuple[str, ...] = (), cwd: Path | None = None
) -> dict[str, str]:
    """
    The files changed between ``base_sha`` and ``head``, with their status.

    Parameters
    ----------
    base_sha : str
        The commit to compare with (normally the merge base).
    head : str, default "HEAD"
        The commit whose changes are listed.
    prefixes : tuple of str, optional
        Keep only paths that start with one of these. Default: every path.
    cwd : pathlib.Path, optional
        The repository folder. Default: the current folder.

    Returns
    -------
    dict of str to str
        Repository-relative path -> ``"A"`` (added), ``"M"`` (modified) or
        ``"D"`` (deleted). A rename is reported as its old path deleted and its
        new path added, so each side can be read at its own revision.
    """
    out = git("diff", "--name-status", "--no-renames", base_sha, head, cwd=cwd)
    files = {}
    for row in out.splitlines():
        status, path = row.split("\t", 1)
        if not prefixes or path.startswith(prefixes):
            files[path] = status[0]
    return files


def source_at(rev: str, path: str, cwd: Path | None = None) -> str | None:
    """The text of ``path`` at ``rev``, or ``None`` when it does not exist there."""
    try:
        return git("show", f"{rev}:{path}", cwd=cwd)
    except subprocess.CalledProcessError:
        return None


def test_functions(source: str | None) -> dict[str, ast.AST]:
    """
    The test functions of a test module, by their pytest name.

    Parameters
    ----------
    source : str or None
        The module's text; ``None`` (the file does not exist) or text that does
        not parse gives no tests.

    Returns
    -------
    dict of str to ast.AST
        ``"test_x"`` or ``"TestClass::test_x"`` -> the function's node, for the
        module-level ``test_*`` functions and the ``test_*`` methods of the
        module-level ``Test*`` classes, as pytest collects them.
    """
    if source is None:
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    found: dict[str, ast.AST] = {}
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, functions) and node.name.startswith("test"):
            found[node.name] = node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(item, functions) and item.name.startswith("test"):
                    found[f"{node.name}::{item.name}"] = item
    return found


def is_test_file(path: str) -> bool:
    """Whether ``path`` is a pytest module under ``tests/``."""
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")
