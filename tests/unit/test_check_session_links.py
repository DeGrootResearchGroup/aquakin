"""The session-link check the pre-push hook and CI share refuses a linked commit.

``scripts/check_session_links.sh`` lists the commits in a ``git rev-list`` range
whose messages link to a Claude session and fails; the pre-push hook calls it
for each pushed ref (``test_pre_push_hook.py`` tests the hook), and the CI
``lint (ruff)`` job for a pull request's commits.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.helpers import git, git_commit

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "check_session_links.sh"
LINK = "https://claude.ai/code/session_0123456789abcdef"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("bash") is None,
    reason="needs git and bash",
)


@pytest.fixture
def repo(tmp_path):
    """A repository with a clean base commit and the shared script."""
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "t@example.com")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "scripts").mkdir()
    shutil.copy2(SCRIPT, tmp_path / "scripts" / SCRIPT.name)
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def _check(repo, *rev_args):
    return subprocess.run(
        ["bash", "scripts/check_session_links.sh", *rev_args],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_a_clean_range_passes(repo):
    base = git(repo, "rev-parse", "HEAD")
    git_commit(repo, "Fix a thing\n\nCo-Authored-By: Claude <noreply@anthropic.com>")
    done = _check(repo, f"{base}..HEAD")
    assert done.returncode == 0, done.stderr


def test_a_linked_commit_is_refused_and_named(repo):
    base = git(repo, "rev-parse", "HEAD")
    git_commit(repo, "Clean one")
    git_commit(repo, f"Linked one\n\nClaude-Session: {LINK}")
    done = _check(repo, f"{base}..HEAD")
    assert done.returncode == 1
    assert "link to a Claude session" in done.stderr
    assert "Linked one" in done.stderr and "Clean one" not in done.stderr
