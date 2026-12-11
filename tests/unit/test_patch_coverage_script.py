"""The local patch-coverage helper (``scripts/patch_coverage.py``).

It is pure text processing, so it is tested on a hand-written diff and a
hand-written coverage report whose answer is known by inspection.
"""

import subprocess
import sys

import pytest

from tests.script_repo import Repo, load_script


@pytest.fixture(scope="module")
def pc():
    # load_script puts scripts/ on the path for the shared _test_changes helpers.
    module = load_script("patch_coverage")
    try:
        yield module
    finally:
        del sys.modules["patch_coverage"]


DIFF = """\
diff --git a/aquakin/a.py b/aquakin/a.py
--- a/aquakin/a.py
+++ b/aquakin/a.py
@@ -10,0 +11,3 @@ def f():
+x
+y
+z
@@ -20 +23 @@ def g():
-old
+new
@@ -30,2 +32,0 @@ def h():
-gone
-gone
diff --git a/aquakin/removed.py b/aquakin/removed.py
--- a/aquakin/removed.py
+++ /dev/null
@@ -1,2 +0,0 @@
-a
-b
diff --git a/tests/unit/test_x.py b/tests/unit/test_x.py
--- a/tests/unit/test_x.py
+++ b/tests/unit/test_x.py
@@ -1 +1 @@
-a
+b
diff --git a/aquakin_ui/new.py b/aquakin_ui/new.py
--- /dev/null
+++ b/aquakin_ui/new.py
@@ -0,0 +1,2 @@
+a
+b
"""

REPORT = """\
<coverage><sources><source>aquakin</source><source>aquakin_ui</source></sources>
<packages><package><classes>
<class filename="a.py"><lines>
  <line number="11" hits="3"/>
  <line number="12" hits="0"/>
  <line number="23" hits="1" branch="true" condition-coverage="50% (1/2)"/>
  <line number="40" hits="0"/>
</lines></class>
<class filename="new.py"><lines>
  <line number="1" hits="1" branch="true" condition-coverage="100% (2/2)"/>
  <line number="2" hits="2"/>
</lines></class>
</classes></package></packages></coverage>
"""


@pytest.fixture
def tree(tmp_path):
    """A stand-in repository holding the two files the report names. Both
    packages have an ``a.py``-free layout except the one file each, so the
    report's source-relative names resolve to exactly one path."""
    (tmp_path / "aquakin").mkdir()
    (tmp_path / "aquakin_ui").mkdir()
    (tmp_path / "aquakin" / "a.py").write_text("")
    (tmp_path / "aquakin_ui" / "new.py").write_text("")
    return tmp_path


def test_changed_lines_are_the_new_side_of_each_hunk(pc):
    """Added and replaced lines are listed by their new numbers; a pure deletion
    and a deleted file contribute nothing."""
    assert pc.changed_lines(DIFF) == {
        "aquakin/a.py": {11, 12, 13, 23},
        "tests/unit/test_x.py": {1},
        "aquakin_ui/new.py": {1, 2},
    }


def test_a_line_is_covered_partial_or_missed(pc, tree):
    """Zero hits is missed; a branch line short of 100% is partial; a branch
    line at 100% and a plain line with hits are covered. The report names files
    relative to their source folder; each comes back by its repository path."""
    assert pc.line_states(REPORT, tree) == {
        "aquakin/a.py": {11: "covered", 12: "missed", 23: "partial", 40: "missed"},
        "aquakin_ui/new.py": {1: "covered", 2: "covered"},
    }


def test_the_report_counts_only_changed_measured_lines(pc, tree):
    """Line 13 is changed but not executable (absent from the report), line 40
    is missed but not changed, and the test file is outside the packages: none
    of the three is counted. Of the five counted lines three are covered."""
    reports, unmeasured = pc.patch_report(pc.changed_lines(DIFF), pc.line_states(REPORT, tree))
    assert unmeasured == []
    assert set(reports) == {"aquakin/a.py", "aquakin_ui/new.py"}
    a = reports["aquakin/a.py"]
    assert (a.covered, a.partial, a.missed) == ([11], [23], [12])
    new = reports["aquakin_ui/new.py"]
    assert (new.covered, new.partial, new.missed) == ([1, 2], [], [])
    assert pc.percent(reports) == pytest.approx(60.0)


def test_a_changed_package_file_absent_from_the_report_is_flagged(pc, tree):
    """A changed file under a measured package that the report never mentions
    is reported as unmeasured rather than silently passing."""
    changed = {"aquakin/never_imported.py": {1, 2}}
    reports, unmeasured = pc.patch_report(changed, pc.line_states(REPORT, tree))
    assert reports == {}
    assert unmeasured == ["aquakin/never_imported.py"]


def test_files_outside_the_packages_and_non_python_files_are_not_measured(pc):
    """Files outside the two packages and non-Python files are never counted."""
    assert pc.measured("aquakin/plant/plant.py")
    assert pc.measured("aquakin_ui/app.py")
    assert not pc.measured("aquakin/models/asm1.yaml")
    assert not pc.measured("tests/unit/test_model.py")
    assert not pc.measured("scripts/patch_coverage.py")


def test_no_changed_lines_is_full_coverage(pc):
    """A branch that changes no measured line has nothing to cover."""
    assert pc.percent({}) == 100.0


def test_line_numbers_print_as_ranges(pc):
    assert pc._ranges([3, 4, 5, 9, 11, 12]) == "3-5, 9, 11-12"


def test_a_name_shared_by_both_packages_resolves_under_its_own_source(pc, tmp_path):
    """``units.py`` exists in one package only; the report's bare name resolves
    there and not under the other source."""
    (tmp_path / "aquakin_ui").mkdir()
    (tmp_path / "aquakin_ui" / "units.py").write_text("")
    report = (
        "<coverage><sources><source>aquakin</source><source>aquakin_ui</source></sources>"
        '<packages><package><classes><class filename="units.py"><lines>'
        '<line number="1" hits="1"/></lines></class></classes></package></packages></coverage>'
    )
    assert pc.line_states(report, tmp_path) == {"aquakin_ui/units.py": {1: "covered"}}


def _main_report(filename, sources=("aquakin", "aquakin_ui")):
    """A one-line report naming ``filename``, measured from ``sources``."""
    listed = "".join(f"<source>{s}</source>" for s in sources)
    return (
        f"<coverage><sources>{listed}</sources>"
        f'<packages><package><classes><class filename="{filename}"><lines>'
        '<line number="1" hits="1"/></lines></class></classes></package></packages></coverage>'
    )


@pytest.fixture
def two_mains(tmp_path):
    """A stand-in repository with a ``__main__.py`` in each package."""
    for package in ("aquakin", "aquakin_ui"):
        (tmp_path / package).mkdir()
        (tmp_path / package / "__main__.py").write_text("")
    return tmp_path


def test_a_name_that_is_a_file_in_both_packages_is_refused(pc, two_mains):
    """``__main__.py`` under both sources could be either file, so the report
    is refused rather than read as the first one found."""
    with pytest.raises(
        ValueError, match=r"'__main__.py', which is aquakin/__main__.py and aquakin_ui/__main__.py"
    ):
        pc.line_states(_main_report("__main__.py"), two_mains)


def test_a_report_named_by_repository_path_is_read_as_named(pc, two_mains):
    """A bare ``--cov`` report has no source folders and names files from the
    repository root, so the two ``__main__.py`` are kept apart."""
    report = _main_report("aquakin_ui/__main__.py", sources=())
    assert pc.line_states(report, two_mains) == {"aquakin_ui/__main__.py": {1: "covered"}}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A one-commit git repository holding a tracked ``aquakin/a.py`` and an
    empty coverage report, entered as the current folder."""

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "aquakin").mkdir()
    (tmp_path / "aquakin" / "a.py").write_text("x = 1\n")
    (tmp_path / ".gitignore").write_text("coverage.xml\n")
    (tmp_path / "coverage.xml").write_text("<coverage><sources/><packages/></coverage>")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_an_untracked_package_file_is_named_and_fails_the_check(pc, repo, capsys):
    """No ``git diff`` sees an untracked file, so without this it would pass as
    100% with its lines never counted. It is named, the check exits 1, and an
    untracked file outside the packages or not Python is ignored."""
    (repo / "aquakin" / "gases.py").write_text("y = 2\n")
    (repo / "aquakin" / "notes.yaml").write_text("")
    (repo / "scratch.py").write_text("")
    assert pc.untracked() == ["aquakin/gases.py"]
    assert pc.main(["--base", "HEAD"]) == 1
    out = capsys.readouterr().out
    assert "aquakin/gases.py: untracked, so its lines are not measured" in out
    assert "git add -N aquakin/gases.py" in out
    assert "notes.yaml" not in out
    assert "scratch.py" not in out


def test_an_intent_to_add_file_is_no_longer_untracked(pc, repo):
    """``git add -N`` puts the file in the diff, so it stops being flagged."""
    (repo / "aquakin" / "gases.py").write_text("y = 2\n")
    subprocess.run(["git", "add", "-N", "aquakin/gases.py"], cwd=repo, check=True)
    assert pc.untracked() == []
    assert "aquakin/gases.py" in pc._git("diff", "--name-only", "HEAD")


def test_nothing_untracked_gives_no_warning(pc, repo, capsys):
    """A clean tree with no changed lines passes with no untracked warning."""
    assert pc.untracked() == []
    assert pc.main(["--base", "HEAD"]) == 0
    assert "untracked" not in capsys.readouterr().out


def test_an_ambiguous_report_stops_the_check_with_the_advice(pc, repo, capsys):
    """The check exits 2 naming the file and the bare ``--cov`` to measure
    with; following it (a report named by repository path) passes."""
    for package in ("aquakin", "aquakin_ui"):
        (repo / package).mkdir(exist_ok=True)
        (repo / package / "__main__.py").write_text("")
    (repo / "coverage.xml").write_text(_main_report("__main__.py"))
    assert pc.main(["--base", "HEAD"]) == 2
    out = capsys.readouterr().out
    assert "coverage.xml: the report names '__main__.py'" in out
    assert "measure with a bare `--cov`" in out
    (repo / "coverage.xml").write_text(_main_report("aquakin/__main__.py", sources=()))
    subprocess.run(
        ["git", "add", "-N", "aquakin/__main__.py", "aquakin_ui/__main__.py"], cwd=repo, check=True
    )
    assert pc.main(["--base", "HEAD"]) == 0


UPSTREAM_URL = "https://github.com/DeGrootResearchGroup/aquakin.git"
FORK_URL = "https://github.com/someone/aquakin.git"


def _repo_with_remotes(root, remotes):
    """A one-commit repository with ``remotes`` (name -> URL), each with a
    ``<name>/main`` remote-tracking ref at that commit."""
    repo = Repo(root)
    repo.commit({"README": "x\n"})
    for name, url in remotes.items():
        repo.git("remote", "add", name, url)
        repo.git("update-ref", f"refs/remotes/{name}/main", "HEAD")
    return repo


@pytest.mark.parametrize(
    ("remotes", "expected"),
    [
        ({"origin": FORK_URL, "drg": UPSTREAM_URL}, "drg/main"),
        ({"origin": "git@github.com:DeGrootResearchGroup/aquakin.git"}, "origin/main"),
        ({"upstream": UPSTREAM_URL, "origin": UPSTREAM_URL}, "origin/main"),
        ({"origin": FORK_URL}, "origin/main"),
        ({}, "origin/main"),
    ],
)
def test_the_default_base_is_main_of_the_upstream_remote(tmp_path, remotes, expected):
    """Whatever the clone calls the upstream repository; ``origin`` when it is one
    of several, and ``origin/main`` when no remote is the upstream."""
    _repo_with_remotes(tmp_path, remotes)
    changes = sys.modules.get("_test_changes") or load_script("_test_changes")
    assert changes.default_base(cwd=tmp_path) == expected


def test_a_stale_fork_origin_does_not_bring_upstream_changes_into_the_patch(
    pc, tmp_path, monkeypatch, capsys
):
    """``origin`` is a fork left at an old commit; the upstream ``drg`` has since
    merged ``aquakin/b.py``, and the branch starts from it with no change of its
    own. Without ``--base`` the patch is empty: no line of ``b.py`` is reported."""
    repo = Repo(tmp_path)
    repo.commit({".gitignore": "coverage.xml\n", "aquakin/a.py": "x = 1\n"})
    repo.git("remote", "add", "origin", FORK_URL)
    repo.git("update-ref", "refs/remotes/origin/main", "HEAD")
    repo.commit({"aquakin/b.py": "y = 2\nz = 3\n"}, "merged upstream")
    repo.git("remote", "add", "drg", UPSTREAM_URL)
    repo.git("update-ref", "refs/remotes/drg/main", "HEAD")
    (tmp_path / "coverage.xml").write_text("<coverage><sources/><packages/></coverage>")
    monkeypatch.chdir(tmp_path)
    assert pc.main([]) == 0
    out = capsys.readouterr().out
    assert "aquakin/b.py" not in out
    assert "patch coverage 100.00% of 0 changed lines" in out
    # The stale fork, named explicitly, still gives the old answer.
    assert pc.main(["--base", "origin/main"]) == 1
    assert "aquakin/b.py" in capsys.readouterr().out
