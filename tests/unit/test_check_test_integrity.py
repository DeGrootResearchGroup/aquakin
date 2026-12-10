"""The test-weakening check (``scripts/check_test_integrity.py``).

Each kind of weakening is committed to a throwaway repository on a branch, and
the findings are compared with the ones known by inspection; the line-level
tolerance comparison is tested on hand-written line pairs.
"""

import json

import pytest

from tests.script_repo import Repo, load_script


@pytest.fixture(scope="module")
def cti():
    return load_script("check_test_integrity")


BASE_TEST = """\
import pytest


def test_kept():
    assert f() == 1
    assert g() == 2
    with pytest.raises(ValueError, match="bad"):
        h()


def test_dropped():
    assert f() == 1


def test_renamed_later():
    value = compute_the_thing(1, 2, 3)
    assert value == pytest.approx(6.0, rel=1e-9)
    assert other_thing(value) > 0.99


class TestGroup:
    def test_method(self):
        assert f() == 1
"""

HEAD_TEST = """\
import pytest


def test_kept():
    assert f() == 1
    with pytest.raises(ValueError, match="bad"):
        h()


@pytest.mark.skip(reason="flaky")
def test_renamed_now():
    value = compute_the_thing(1, 2, 3)
    assert value == pytest.approx(6.0, rel=1e-3)
    assert other_thing(value) > 0.9


class TestGroup:
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
    def test_method(self):
        assert f() == 1
"""

BASE_RATCHET = 'RECORDED = {\n    "a.py": 2,\n    "b.py": 1,\n}\n'
HEAD_RATCHET = (
    'RECORDED = {\n    "a.py": 3,\n    "b.py": 1,\n    "c.py": 1,\n}\n'
    'RECORDED_NEW = {\n    "d.py": 4,\n}\n'
)


@pytest.fixture(scope="module")
def weakened(tmp_path_factory, cti):
    repo = Repo(tmp_path_factory.mktemp("integrity"))
    repo.commit(
        {
            "tests/unit/test_x.py": BASE_TEST,
            "tests/unit/test_ratchet.py": BASE_RATCHET,
            "tests/unit/test_moved_from.py": "def test_moving():\n    assert f()\n",
        }
    )
    repo.git("checkout", "-q", "-b", "branch")
    repo.commit(
        {
            "tests/unit/test_x.py": HEAD_TEST,
            "tests/unit/test_ratchet.py": HEAD_RATCHET,
            "tests/unit/test_moved_from.py": None,
            "tests/unit/test_moved_to.py": "def test_moving():\n    assert f()\n",
        }
    )
    return repo


def test_integrity_findings_names_each_weakening(weakened, cti, monkeypatch):
    monkeypatch.chdir(weakened.root)
    found = [str(f) for f in cti.integrity_findings("main", "branch")]
    assert found == [
        "tests/unit/test_x.py:11: removes the test test_dropped",
        "tests/unit/test_x.py:4: test_kept has 2 checks, 3 before",
        "tests/unit/test_x.py:10: adds a skip or xfail",
        "tests/unit/test_x.py:13: rel loosened from 1e-9 to 1e-3",
        "tests/unit/test_x.py:14: the bound '> 0.99' loosened to '> 0.9'",
        "tests/unit/test_ratchet.py:2: raises RECORDED['a.py'] from 2 to 3",
        "tests/unit/test_ratchet.py:4: adds 'c.py' to RECORDED",
    ]


def test_main_fails_on_a_weakening_unless_approved(weakened, cti, monkeypatch, capsys):
    monkeypatch.chdir(weakened.root)
    assert cti.main(["--base", "main", "--head", "branch"]) == 1
    assert "ask the owner to apply the test-weakening-approved label" in capsys.readouterr().out
    assert cti.main(["--base", "main", "--head", "branch", "--report-only"]) == 0
    assert "approved with the test-weakening-approved label" in capsys.readouterr().out


def test_main_passes_a_branch_that_weakens_nothing(weakened, cti, monkeypatch, capsys):
    monkeypatch.chdir(weakened.root)
    assert cti.main(["--base", "main", "--head", "main"]) == 0
    assert capsys.readouterr().out == "No test was weakened.\n"


@pytest.mark.parametrize(
    ("old", "new", "why"),
    [
        (
            "np.testing.assert_allclose(a, b, rtol=1e-8)",
            "np.testing.assert_allclose(a, b, rtol=1e-4)",
            "rtol loosened from 1e-8 to 1e-4",
        ),
        (
            "assert x == approx(y, abs=1e-12)",
            "assert x == approx(y, abs=1e-6)",
            "abs loosened from 1e-12 to 1e-6",
        ),
        ("TOL = 1e-6", "TOL = 1e-3", "TOL loosened from 1e-6 to 1e-3"),
        (
            "assert_almost_equal(a, b, decimal=8)",
            "assert_almost_equal(a, b, decimal=4)",
            "decimal loosened from 8 to 4",
        ),
        ("assert err < 1e-6", "assert err < 1e-4", "the bound '< 1e-6' loosened to '< 1e-4'"),
        ("assert x >= 0.95", "assert x >= 0.5", "the bound '>= 0.95' loosened to '>= 0.5'"),
        (
            "assert x == approx(y)",
            "assert x == approx(y, abs=1e-3)",
            "adds a tolerance (abs=1e-3) to an unchanged check",
        ),
        # Tightening, or a number that is no tolerance, is not a finding.
        (
            "np.testing.assert_allclose(a, b, rtol=1e-4)",
            "np.testing.assert_allclose(a, b, rtol=1e-8)",
            None,
        ),
        ("assert err < 1e-4", "assert err < 1e-6", None),
        ("x = solve(t_end=10.0)", "x = solve(t_end=20.0)", None),
        ("assert f(3) == 9", "assert f(4) == 16", None),
        ("assert x == approx(y, rel=1e-6)", "assert x == approx(z, rel=1e-3)", None),
    ],
)
def test_loosened(cti, old, new, why):
    assert cti.loosened(old, new) == why


def test_tolerance_findings_pairs_lines_within_a_hunk(cti):
    diff = (
        "diff --git a/tests/t.py b/tests/t.py\n"
        "--- a/tests/t.py\n"
        "+++ b/tests/t.py\n"
        "@@ -3 +3 @@ def test_a():\n"
        "-    assert e < 1e-8\n"
        "+    assert e < 1e-2\n"
        "@@ -9,2 +9 @@ def test_b():\n"
        "-    assert e < 1e-8\n"
        "-    assert d < 1e-8\n"
        "+    assert e < 1e-2\n"
        "diff --git a/tests/gone.py b/tests/gone.py\n"
        "--- a/tests/gone.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "--- a line of a deleted file that looks like a header\n"
    )
    assert [str(f) for f in cti.tolerance_findings(diff)] == [
        "tests/t.py:3: the bound '< 1e-8' loosened to '< 1e-2'"
    ]


def test_checks_in_counts_asserts_assert_calls_and_raises(cti):
    import ast

    node = ast.parse(
        "def test():\n"
        "    assert a\n"
        "    np.testing.assert_allclose(a, b)\n"
        "    _assert_close(a, b)\n"
        "    with pytest.raises(E, match='m'):\n"
        "        f()\n"
        "    with pytest.warns(W):\n"
        "        g()\n"
        "    h(a)\n"
    ).body[0]
    assert cti.checks_in(node) == 5


GOLDEN_SETTINGS = 'TOLERANCE = {"rates": 1e-6}\nFLOOR = 1e-9\nPLANTS = ("bsm1",)\n'


@pytest.fixture(scope="module")
def renumbered(tmp_path_factory):
    """A branch that changes two values of one record, deletes another, adds a
    third, widens a tolerance, and changes a setting that is not governing."""
    repo = Repo(tmp_path_factory.mktemp("golden"))
    repo.commit(
        {
            "tests/golden/m.json": '{"rates": {"r1": 1.0, "r2": 2.0, "r3": 3.0}}\n',
            "tests/golden/gone.json": '{"rates": {"r1": 1.0}}\n',
            "tests/golden_numbers.py": GOLDEN_SETTINGS,
        }
    )
    repo.git("checkout", "-q", "-b", "branch")
    repo.commit(
        {
            "tests/golden/m.json": '{"rates": {"r1": 1.0, "r2": 2.5, "r4": 3.0}}\n',
            "tests/golden/gone.json": None,
            "tests/golden/new.json": '{"rates": {"r1": 1.0}}\n',
            "tests/golden_numbers.py": GOLDEN_SETTINGS.replace("1e-6", "1e-3").replace(
                "bsm1", "a2o"
            ),
        }
    )
    return repo


def test_golden_findings_name_each_changed_number(renumbered, cti, monkeypatch):
    monkeypatch.chdir(renumbered.root)
    assert [str(f) for f in cti.golden_findings("main", "branch")] == [
        "tests/golden/gone.json:1: deletes the record",
        "tests/golden/m.json:1: changes 3 recorded numbers: rates.r2, rates.r3, rates.r4",
        "tests/golden_numbers.py:1: changes TOLERANCE from {'rates': 1e-06} to {'rates': 0.001}",
    ]
    # Recorded numbers are not test weakenings, and are approved separately.
    assert cti.integrity_findings("main", "branch") == []


def test_a_long_list_of_changed_numbers_is_cut_short(cti):
    old = {"tests/golden/m.json": json.dumps({"q": {f"k{i}": i for i in range(8)}})}
    new = {"tests/golden/m.json": json.dumps({"q": {f"k{i}": -i - 1 for i in range(8)}})}
    (finding,) = cti.number_findings(old, new)
    assert finding.message == "changes 8 recorded numbers: q.k0, q.k1, q.k2, q.k3, q.k4 and 3 more"


def test_main_fails_on_changed_numbers_unless_approved_by_their_own_label(
    renumbered, cti, monkeypatch, capsys
):
    monkeypatch.chdir(renumbered.root)
    assert cti.main(["--base", "main", "--head", "branch"]) == 1
    assert "ask the owner to apply the numbers-changed-approved label" in capsys.readouterr().out
    # The test-weakening label does not approve changed numbers ...
    assert cti.main(["--base", "main", "--head", "branch", "--report-only"]) == 1
    capsys.readouterr()
    assert cti.main(["--base", "main", "--head", "branch", "--numbers-approved"]) == 0
    assert "approved with the numbers-changed-approved label" in capsys.readouterr().out


def test_the_numbers_label_does_not_approve_a_weakened_test(weakened, cti, monkeypatch, capsys):
    monkeypatch.chdir(weakened.root)
    assert cti.main(["--base", "main", "--head", "branch", "--numbers-approved"]) == 1
    assert "test-weakening-approved" in capsys.readouterr().out


def test_records_and_settings_new_on_the_branch_are_not_changes(cti):
    new = {"tests/golden/m.json": '{"q": {"k": 1.0}}', "tests/golden_numbers.py": GOLDEN_SETTINGS}
    assert cti.number_findings(dict.fromkeys(new), new) == []


def test_a_rewritten_flowsheet_fingerprint_needs_the_numbers_label(cti):
    """The example projects' fingerprints sit under ``tests/golden/`` so that
    rewriting one, which turns those plants' saved studies stale, waits for
    the owner as a changed number does."""
    path = "tests/golden/fingerprints/projects.json"
    assert cti._is_numbers_file(path)
    old = {path: json.dumps({"bsm1": "a5b2", "bsm2": "e06d"})}
    new = {path: json.dumps({"bsm1": "3d58", "bsm2": "e06d"})}
    (finding,) = cti.number_findings(old, new)
    assert (finding.path, finding.message) == (path, "changes 1 recorded numbers: bsm1")
