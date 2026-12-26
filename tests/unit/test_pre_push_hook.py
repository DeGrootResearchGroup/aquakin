"""The pre-push hook refuses a commit whose message links to a Claude session.

CLAUDE.md ("Pushing and merging") forbids a session link in a commit message or
a PR description: it means nothing to a reader of the repository, and the
session can be private. ``.githooks/pre-push`` enforces it for the commits being
pushed. These tests run the real hook in a throwaway repository, with a ``PATH``
holding only the system tools, so ruff is not found and the lint gate after the
checks exits early; what they see is the session check and, for a push that
changes ``constraints.txt`` or ``pyproject.toml``, the check that the pins
resolve on every supported Python, run against a stub ``uv``, and the check that
no test was weakened.
"""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import git, git_commit

HOOK = Path(__file__).parents[2] / ".githooks" / "pre-push"
ZERO = "0" * 40
LINK = "https://claude.ai/code/session_0123456789abcdef"

pytestmark = pytest.mark.skipif(
    shutil.which("git", path="/usr/bin:/bin") is None or shutil.which("bash") is None,
    reason="needs git in /usr/bin or /bin and bash",
)


@pytest.fixture
def repo(tmp_path):
    """A repository with one clean commit, pushed to a bare remote as ``main``."""
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    git(work, "config", "user.email", "t@example.com")
    git(work, "config", "user.name", "T")
    git(work, "remote", "add", "origin", str(remote))
    git(work, "commit", "-q", "--allow-empty", "-m", "Base")
    git(work, "push", "-q", "origin", "main")
    return work


def _run_hook(repo, stdin, *, path="/usr/bin:/bin", fail_on="", **extra):
    env = {k: v for k, v in os.environ.items() if k != "AQUAKIN_ALLOW_TEST_FINDINGS"}
    env.update(PATH=path, FAIL_ON=fail_on, **extra)
    return subprocess.run(
        ["bash", str(HOOK), "origin", "url"],
        cwd=repo,
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
    )


def test_blocks_a_new_branch_whose_commit_links_a_session(repo):
    git_commit(repo, "Clean change")
    bad = git_commit(repo, f"Linked change\n\nClaude-Session: {LINK}")
    result = _run_hook(repo, f"refs/heads/b {bad} refs/heads/b {ZERO}\n")
    assert result.returncode == 1
    assert "link to a Claude session" in result.stderr
    assert "Linked change" in result.stderr
    assert "Clean change" not in result.stderr


def test_checks_only_the_commits_being_pushed(repo):
    old = git_commit(repo, f"Already pushed\n\nClaude-Session: {LINK}")
    git(repo, "push", "-q", "--no-verify", "origin", "HEAD:refs/heads/b")
    new = git_commit(repo, "New and clean")
    result = _run_hook(repo, f"refs/heads/b {new} refs/heads/b {old}\n")
    assert "link to a Claude session" not in result.stderr
    assert result.returncode == 0


def test_main_merged_into_a_pushed_branch_is_not_checked_again(repo):
    """A branch pushed before main gained a linked commit, then merged with
    main: the merge brings main's commits in after the branch's remote sha, but
    they are on the remote already (and cannot be rewritten), so only the
    branch's new commits are checked."""
    git(repo, "checkout", "-q", "-b", "b")
    branch_tip = git_commit(repo, "Branch work")
    git(repo, "push", "-q", "--no-verify", "origin", "b")
    git(repo, "checkout", "-q", "main")
    git_commit(repo, f"Merged elsewhere\n\nClaude-Session: {LINK}")
    git(repo, "push", "-q", "--no-verify", "origin", "main")
    git(repo, "checkout", "-q", "b")
    git(repo, "merge", "-q", "--no-edit", "main")
    merged = git(repo, "rev-parse", "HEAD")
    clean = _run_hook(repo, f"refs/heads/b {merged} refs/heads/b {branch_tip}\n")
    assert clean.returncode == 0, clean.stderr
    bad = git_commit(repo, f"New on the branch\n\nClaude-Session: {LINK}")
    blocked = _run_hook(repo, f"refs/heads/b {bad} refs/heads/b {branch_tip}\n")
    assert blocked.returncode == 1
    assert "New on the branch" in blocked.stderr
    assert "Merged elsewhere" not in blocked.stderr


def test_passes_clean_commits_and_deletions(repo):
    clean = git_commit(repo, "Clean\n\nCo-Authored-By: Someone <s@example.com>")
    assert _run_hook(repo, f"refs/heads/b {clean} refs/heads/b {ZERO}\n").returncode == 0
    assert _run_hook(repo, f"(delete) {ZERO} refs/heads/b {clean}\n").returncode == 0


# A stub uv that fails on the Python versions named in FAIL_ON, so the hook's
# constraints check can be driven without uv or the network
# (tests/unit/test_check_constraints.py tests the script itself).
STUB_UV = """\
#!/bin/sh
while [ $# -gt 0 ]; do
  [ "$1" = "--python-version" ] && version=$2
  shift
done
case " $FAIL_ON " in
  *" $version "*) echo "no solution on $version" >&2; exit 1 ;;
esac
"""

PYPROJECT = """\
[project]
name = "demo"
classifiers = ["Programming Language :: Python :: 3.11"]
"""


@pytest.fixture
def stub_path(tmp_path):
    """A PATH whose only uv is the stub, and whose ``python3`` is the one running
    the tests (``/usr/bin/python3`` can be older than the hook's script needs:
    3.9 on macOS, which has no ``tomllib``, #1288). The interpreter's own folder
    is not put on it, since it can hold ruff, which would run the lint gate."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(STUB_UV)
    (bin_dir / "uv").chmod(0o755)
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    (bin_dir / "python3").chmod(0o755)
    return f"{bin_dir}:/usr/bin:/bin"


def _commit_file(repo, name, text, message):
    (repo / name).write_text(text)
    git(repo, "add", name)
    return git_commit(repo, message)


def test_a_pin_change_that_does_not_resolve_blocks_the_push(repo, stub_path):
    _commit_file(repo, "pyproject.toml", PYPROJECT, "Add pyproject")
    sha = _commit_file(repo, "constraints.txt", "jax==0.12.1\n", "Bump jax")
    result = _run_hook(repo, f"refs/heads/b {sha} refs/heads/b {ZERO}\n",
                       path=stub_path, fail_on="3.11")
    assert result.returncode == 1
    assert "Python 3.11: does not resolve" in result.stderr
    assert "does not resolve on every supported Python" in result.stderr


def test_a_pin_change_that_resolves_passes(repo, stub_path):
    _commit_file(repo, "pyproject.toml", PYPROJECT, "Add pyproject")
    sha = _commit_file(repo, "constraints.txt", "jax==0.10.2\n", "Pin jax")
    result = _run_hook(repo, f"refs/heads/b {sha} refs/heads/b {ZERO}\n", path=stub_path)
    assert result.returncode == 0, result.stderr
    assert "Python 3.11: resolves" in result.stderr


def test_a_push_without_pin_changes_skips_the_resolve(repo, stub_path):
    base = _commit_file(repo, "pyproject.toml", PYPROJECT, "Add pyproject")
    git(repo, "push", "-q", "--no-verify", "origin", "HEAD:refs/heads/b")
    sha = _commit_file(repo, "README.md", "text\n", "Docs only")
    # The stub would fail, so a run of the check would block the push.
    result = _run_hook(repo, f"refs/heads/b {sha} refs/heads/b {base}\n",
                       path=stub_path, fail_on="3.11")
    assert result.returncode == 0, result.stderr
    assert "resolves on every supported Python" not in result.stderr


def test_a_pin_change_among_many_changed_files_is_still_noticed(repo, stub_path):
    # The pushed range lists more changed paths than a pipe buffer holds, with
    # constraints.txt first (newest commit). The check must still run: a reader
    # that stops at the first match must not turn the writer's SIGPIPE into
    # "no pin change" under `set -o pipefail`.
    _commit_file(repo, "pyproject.toml", PYPROJECT, "Add pyproject")
    many = repo / "many"
    many.mkdir()
    for i in range(3000):
        (many / f"a_file_with_a_long_enough_name_{i:05d}.txt").write_text("")
    git(repo, "add", "many")
    git_commit(repo, "Many files")
    sha = _commit_file(repo, "constraints.txt", "jax==0.12.1\n", "Bump jax")
    result = _run_hook(repo, f"refs/heads/b {sha} refs/heads/b {ZERO}\n",
                       path=stub_path, fail_on="3.11")
    assert result.returncode == 1, result.stderr
    assert "Python 3.11: does not resolve" in result.stderr


TEST_FILE = "def test_a():\n    assert f(1) == 2\n    assert f(2) == 3\n"
WEAKER = "def test_a():\n    assert f(1) == 2\n"


@pytest.fixture
def tested(repo):
    """``repo`` with a test and a recorded number on the pushed ``main``, on a new branch ``b``."""
    for folder, name, text in (("tests", "test_a.py", TEST_FILE), ("tests/golden", "m.json", '{"x": 1.0}')):
        (repo / folder).mkdir(exist_ok=True)
        _commit_file(repo, f"{folder}/{name}", text, f"Add {name}")
    git(repo, "push", "-q", "--no-verify", "origin", "main")
    git(repo, "checkout", "-q", "-b", "b")
    return repo


@pytest.mark.parametrize("path, text, label", [
    ("tests/test_a.py", WEAKER, "test-weakening-approved"),
    ("tests/golden/m.json", '{"x": 2.0}', "numbers-changed-approved"),
])
def test_a_change_only_the_owner_approves_blocks_the_push_until_allowed(tested, stub_path, path, text, label):
    """The message names the label and the way through, which must exist: the label
    is applied to a pull request, so the change is pushed before it is approved."""
    sha = _commit_file(tested, path, text, "Weaken")
    push = f"refs/heads/b {sha} refs/heads/b {ZERO}\n"
    blocked = _run_hook(tested, push, path=stub_path)
    assert blocked.returncode == 1
    assert path in blocked.stderr and label in blocked.stderr
    assert "AQUAKIN_ALLOW_TEST_FINDINGS=1 git push" in blocked.stderr
    allowed = _run_hook(tested, push, path=stub_path, AQUAKIN_ALLOW_TEST_FINDINGS="1")
    assert allowed.returncode == 0, allowed.stderr
    assert path in allowed.stderr and "CI refuses them" in allowed.stderr


def test_the_allowance_leaves_the_other_checks_on(tested, stub_path):
    (tested / "tests" / "test_a.py").write_text(WEAKER)
    git(tested, "add", "tests")
    sha = git_commit(tested, f"Weaken\n\nClaude-Session: {LINK}")
    result = _run_hook(tested, f"refs/heads/b {sha} refs/heads/b {ZERO}\n",
                       path=stub_path, AQUAKIN_ALLOW_TEST_FINDINGS="1")
    assert result.returncode == 1
    assert "link to a Claude session" in result.stderr


def test_the_pushed_commit_is_checked_not_the_one_checked_out(tested, stub_path):
    weak = _commit_file(tested, "tests/test_a.py", WEAKER, "Weaken")
    git(tested, "checkout", "-q", "main")
    assert _run_hook(tested, f"refs/heads/b {weak} refs/heads/b {ZERO}\n", path=stub_path).returncode == 1


def test_a_weakening_already_on_main_does_not_block_a_branch_that_merged_it(tested, stub_path):
    """The base is the merge base with main, as in CI, not the branch's last push."""
    pushed = _commit_file(tested, "README.md", "text\n", "Branch work")
    git(tested, "checkout", "-q", "main")
    _commit_file(tested, "tests/test_a.py", WEAKER, "Approved weakening")
    git(tested, "push", "-q", "--no-verify", "origin", "main")
    git(tested, "checkout", "-q", "b")
    git(tested, "merge", "-q", "--no-edit", "main")
    merged = git(tested, "rev-parse", "HEAD")
    result = _run_hook(tested, f"refs/heads/b {merged} refs/heads/b {pushed}\n", path=stub_path)
    assert result.returncode == 0, result.stderr
    assert "No test was weakened." in result.stderr


def test_a_clone_without_main_skips_the_test_check(tested, stub_path):
    sha = _commit_file(tested, "tests/test_a.py", WEAKER, "Weaken")
    git(tested, "update-ref", "-d", "refs/remotes/origin/main")
    result = _run_hook(tested, f"refs/heads/b {sha} refs/heads/b {ZERO}\n", path=stub_path)
    assert result.returncode == 0, result.stderr
    assert "no merge base with origin/main" in result.stderr
    assert "skipping the test integrity check" in result.stderr
