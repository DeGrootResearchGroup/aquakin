"""The bug-fix check (``scripts/check_fix_fails_on_base.py``).

A throwaway repository holds a tiny ``aquakin`` package with a bug, and a
branch that fixes it with a ``.fixed.md`` fragment and a test. The check runs
that test on the unfixed package in a worktree, so it fails there and the check
passes; a branch whose test also passes without the fix is refused.
"""

import pytest

from tests.script_repo import Repo, load_script


@pytest.fixture(scope="module")
def cff():
    return load_script("check_fix_fails_on_base")


BUGGY = "def double(x):\n    return x + 2\n"
FIXED = "def double(x):\n    return 2 * x\n"
OLD_TEST = (
    "from aquakin.calc import double\n\n\ndef test_zero():\n    assert double(0) == 0 or True\n"
)
REGRESSION = "from aquakin.calc import double\n\n\ndef test_double():\n    assert double(5) == 10\n"
WEAK = "from aquakin.calc import double\n\n\ndef test_double_runs():\n    assert double(2) == 4\n"
NEEDS_FIX = "from aquakin.calc import triple\n\n\ndef test_triple():\n    assert triple(2) == 6\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo = Repo(tmp_path)
    repo.commit(
        {"aquakin/__init__.py": "", "aquakin/calc.py": BUGGY, "tests/test_calc.py": OLD_TEST}
    )
    repo.git("checkout", "-q", "-b", "branch")
    monkeypatch.chdir(tmp_path)
    return repo


def test_a_fix_whose_test_fails_without_it_passes(repo, cff, capsys):
    repo.commit(
        {
            "aquakin/calc.py": FIXED,
            "tests/test_calc.py": OLD_TEST + "\n\n" + REGRESSION.split("\n", 3)[3],
            "changelog.d/+double.fixed.md": "Fixed double.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "tests/test_calc.py::test_double" in out
    assert "tests/test_calc.py::test_zero" not in out  # unchanged, not rerun
    assert "fails on the code before it: the fix is tested" in out
    # The branch's own checkout still has the fix, and no worktree is left.
    assert (repo.root / "aquakin/calc.py").read_text() == FIXED
    assert repo.git("worktree", "list").count("\n") == 1


def test_a_fix_whose_test_passes_without_it_is_refused(repo, cff, capsys):
    repo.commit(
        {
            "aquakin/calc.py": FIXED,
            "tests/test_weak.py": WEAK,
            "changelog.d/+double.fixed.md": "Fixed double.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 1
    assert "passes on the code before the fix" in capsys.readouterr().out
    assert cff.main(["--base", "main", "--report-only"]) == 0
    assert "Approved with the untested-fix-approved label" in capsys.readouterr().out


def test_a_test_that_needs_a_name_the_fix_adds_counts_as_failing(repo, cff, capsys):
    repo.commit(
        {
            "aquakin/calc.py": FIXED + "\n\ndef triple(x):\n    return 3 * x\n",
            "aquakin/extra.py": "VALUE = 1\n",
            "tests/test_triple.py": NEEDS_FIX,
            "changelog.d/+triple.fixed.md": "Fixed triple.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "aquakin/extra.py: as at the merge base" in out
    assert "cannot be collected on the code before it" in out


def test_a_strengthened_existing_test_is_run(repo, cff, capsys):
    repo.commit(
        {
            "aquakin/calc.py": FIXED,
            "tests/test_calc.py": OLD_TEST.replace(
                "== 0 or True", "== 0\n    assert double(1) == 2"
            ),
            "changelog.d/+double.fixed.md": "Fixed double.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "tests/test_calc.py::test_zero" in out
    assert "fails on the code before it: the fix is tested" in out


#: A test module that skips itself where a dependency is missing, as the editor's
#: browser tests do without Playwright.
SKIPPED_HERE = (
    'import pytest\n\npytest.importorskip("no_such_module")\n\n\n'
    "def test_in_a_browser():\n    assert False\n"
)


def test_a_test_module_skipped_here_is_left_out_and_the_rest_run(repo, cff, capsys):
    """The tests of a module skipped in this environment cannot be run here:
    they are named, left out, and the branch's other tests still decide."""
    repo.commit(
        {
            "aquakin/calc.py": FIXED,
            "tests/test_browser.py": SKIPPED_HERE,
            "tests/test_regression.py": REGRESSION,
            "changelog.d/+double.fixed.md": "Fixed double.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "not collected here, so not run: tests/test_browser.py::test_in_a_browser" in out
    assert "fails on the code before it: the fix is tested" in out


def test_a_fix_whose_only_tests_are_skipped_here_is_refused(repo, cff, capsys):
    """With nothing left to run, the check cannot tell, and refuses."""
    repo.commit(
        {
            "aquakin/calc.py": FIXED,
            "tests/test_browser.py": SKIPPED_HERE,
            "changelog.d/+double.fixed.md": "Fixed double.\n",
        }
    )
    assert cff.main(["--base", "main"]) == 1
    out = capsys.readouterr().out
    assert "not collected here, so not run: tests/test_browser.py::test_in_a_browser" in out
    assert "could not run the tests (exit code 5)" in out


@pytest.mark.parametrize(
    "fragment", ["+double.fixed.md", "727.fixed.md", "727.fixed.1.md", "+double.fixed.12.md"]
)
def test_a_fix_with_no_test_is_refused(repo, cff, capsys, fragment):
    # A second fix under one issue is numbered (changelog.d/README.md), and is
    # as much a bug fix as the first.
    repo.commit({"aquakin/calc.py": FIXED, f"changelog.d/{fragment}": "Fixed double.\n"})
    assert cff.main(["--base", "main"]) == 1
    assert "adds or changes no test" in capsys.readouterr().out
    assert cff.main(["--base", "main", "--detect"]) == 0
    assert capsys.readouterr().out == "is_fix=true\n"


@pytest.mark.parametrize("fragment", ["+double.added.md", "727.added.1.md", "+fixed.added.md"])
def test_a_branch_that_is_not_a_fix_is_not_checked(repo, cff, capsys, fragment):
    repo.commit({"aquakin/calc.py": FIXED, f"changelog.d/{fragment}": "Added.\n"})
    assert cff.main(["--base", "main"]) == 0
    assert "not a bug fix" in capsys.readouterr().out
    assert cff.main(["--base", "main", "--detect"]) == 0
    assert capsys.readouterr().out == "is_fix=false\n"


def test_a_fix_fragment_changed_rather_than_added_is_not_a_new_fix(repo, cff, capsys):
    # Editing a fragment already on the base is not this branch's fix.
    repo.git("checkout", "-q", "main")
    repo.commit({"changelog.d/727.fixed.1.md": "Fixed.\n"})
    repo.git("checkout", "-q", "branch")
    repo.git("merge", "-q", "main")
    repo.commit({"aquakin/calc.py": FIXED, "changelog.d/727.fixed.1.md": "Fixed, reworded.\n"})
    assert cff.main(["--base", "main", "--detect"]) == 0
    assert capsys.readouterr().out == "is_fix=false\n"


def test_verdict_of_an_unusable_run(cff):
    assert cff.verdict(5) == (
        False,
        "pytest could not run the tests (exit code 5); see its output above.",
    )
