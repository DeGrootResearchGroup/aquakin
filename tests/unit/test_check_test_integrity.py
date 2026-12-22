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


BASE_TEST = '''\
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
'''

HEAD_TEST = '''\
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
'''

BASE_RATCHET = 'RECORDED = {\n    "a.py": 2,\n    "b.py": 1,\n}\n'
BASE_FLOOR = 'RECORDED_FLOOR_COVERAGE = {\n    "asm1": 8,\n    "adm1": 25,\n}\n'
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
        ("np.testing.assert_allclose(a, b, rtol=1e-8)", "np.testing.assert_allclose(a, b, rtol=1e-4)",
         "rtol loosened from 1e-8 to 1e-4"),
        ("assert x == approx(y, abs=1e-12)", "assert x == approx(y, abs=1e-6)",
         "abs loosened from 1e-12 to 1e-6"),
        ("TOL = 1e-6", "TOL = 1e-3", "TOL loosened from 1e-6 to 1e-3"),
        ("assert_almost_equal(a, b, decimal=8)", "assert_almost_equal(a, b, decimal=4)",
         "decimal loosened from 8 to 4"),
        ("assert err < 1e-6", "assert err < 1e-4", "the bound '< 1e-6' loosened to '< 1e-4'"),
        ("assert x >= 0.95", "assert x >= 0.5", "the bound '>= 0.95' loosened to '>= 0.5'"),
        ("assert x == approx(y)", "assert x == approx(y, abs=1e-3)",
         "adds a tolerance (abs=1e-3) to an unchanged check"),
        # Tightening, or a number that is no tolerance, is not a finding.
        ("np.testing.assert_allclose(a, b, rtol=1e-4)", "np.testing.assert_allclose(a, b, rtol=1e-8)", None),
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
            "tests/golden_numbers.py": GOLDEN_SETTINGS.replace("1e-6", "1e-3").replace("bsm1", "a2o"),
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


# --- Weakenings that hide from a line-by-line reading (#1336) ---------------
#
# Each case is one file at the merge base and on the branch; the weakened
# branch must be found, and the honest change beside it must not.

DECAY = '''\
import numpy as np
import pytest


def test_decay():
    c = solve(k=0.5)
    np.testing.assert_allclose(c, expected(0.5), rtol=1e-6)
    assert c[-1] == pytest.approx(0.25, rel=1e-6)
'''


def _findings(tmp_path, cti, monkeypatch, base, head):
    repo = Repo(tmp_path)
    repo.commit(base)
    repo.git("checkout", "-q", "-b", "branch")
    repo.commit(head)
    monkeypatch.chdir(repo.root)
    return [str(f) for f in cti.integrity_findings("main", "branch")]


WEAKENED = {
    "comment line added above a loosened tolerance": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace(
            "    np.testing.assert_allclose(c, expected(0.5), rtol=1e-6)",
            "    # looser: the solver changed\n"
            "    np.testing.assert_allclose(c, expected(0.5), rtol=1e-2)")},
        ["tests/test_d.py:8: rtol loosened from 1e-6 to 1e-2"],
    ),
    "tolerance loosened beside another edit on its line": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace("pytest.approx(0.25, rel=1e-6)", "pytest.approx(0.25 * 1.0, rel=0.5)")},
        ["tests/test_d.py:8: rel loosened from 1e-6 to 0.5"],
    ),
    "loosened tolerance after a new check with its own tolerance": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace(
            "    np.testing.assert_allclose(c, expected(0.5), rtol=1e-6)",
            "    np.testing.assert_allclose(c[0], 1.0, rtol=1e-9)\n"
            "    np.testing.assert_allclose(c, expected(0.5), rtol=1e-3)")},
        ["tests/test_d.py:8: rtol loosened from 1e-6 to 1e-3"],
    ),
    "a check replaced by assert True": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace("    assert c[-1] == pytest.approx(0.25, rel=1e-6)", "    assert True")},
        ["tests/test_d.py:5: test_decay has 1 checks, 2 before"],
    ),
    "an early return before the checks": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace("    c = solve(k=0.5)", "    return\n    c = solve(k=0.5)")},
        ["tests/test_d.py:5: test_decay has 0 checks, 2 before"],
    ),
    "a skip mark through `from pytest import mark`": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": "from pytest import approx, mark\n" + DECAY.replace(
            "def test_decay", "@mark.skip\ndef test_decay")},
        ["tests/test_d.py:6: adds a skip or xfail"],
    ),
    "a skip call through `import pytest as pt`": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace(
            "    c = solve(k=0.5)", "    import pytest as pt\n    pt.skip('later')\n    c = solve(k=0.5)")},
        ["tests/test_d.py:7: adds a skip or xfail"],
    ),
    "an xfail call imported by name": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": "from pytest import xfail as later\n" + DECAY.replace(
            "    c = solve(k=0.5)", "    later('flaky')\n    c = solve(k=0.5)")},
        ["tests/test_d.py:7: adds a skip or xfail"],
    ),
    "the threshold constants of a ratchet test raised": (
        {"tests/unit/test_size.py": "MAX_BODY_LINES = 100\nPAGE_BUDGET = 600\nMIN_COVERED = 0.9\n"},
        {"tests/unit/test_size.py": "MAX_BODY_LINES = 1000\nPAGE_BUDGET = 600 + 300\nMIN_COVERED = 0.5\n"},
        [
            "tests/unit/test_size.py:1: MAX_BODY_LINES loosened from 100 to 1000",
            "tests/unit/test_size.py:2: writes PAGE_BUDGET as the expression 600 + 300",
            "tests/unit/test_size.py:3: MIN_COVERED loosened from 0.9 to 0.5",
        ],
    ),
    "an entry added to an ALLOWED table": (
        {"tests/unit/test_layers.py": "ALLOWED = {\n    ('core/a.py', 'aquakin.plant'),\n}\n"},
        {"tests/unit/test_layers.py":
            "ALLOWED = {\n    ('core/a.py', 'aquakin.plant'),\n    ('core/b.py', 'aquakin.plant'),\n}\n"},
        ["tests/unit/test_layers.py:1: adds ('core/b.py', 'aquakin.plant') to ALLOWED"],
    ),
    "a RECORDED entry raised as an expression": (
        {"tests/unit/test_r.py": BASE_RATCHET},
        {"tests/unit/test_r.py": BASE_RATCHET.replace('"a.py": 2', '"a.py": 2 + 40')},
        ["tests/unit/test_r.py:2: writes RECORDED['a.py'] as the expression 2 + 40"],
    ),
    "a RECORDED table rewritten as a call": (
        {"tests/unit/test_r.py": BASE_RATCHET},
        {"tests/unit/test_r.py": 'RECORDED = dict(**{"a.py": 2, "b.py": 1, "c.py": 9})\n'},
        ["tests/unit/test_r.py:1: writes RECORDED as an expression, so its entries cannot be compared"],
    ),
    "a floor entry lowered and one removed": (
        {"tests/unit/test_c.py": BASE_FLOOR},
        {"tests/unit/test_c.py": 'RECORDED_FLOOR_COVERAGE = {\n    "asm1": 6,\n}\n'},
        [
            "tests/unit/test_c.py:2: lowers the floor RECORDED_FLOOR_COVERAGE['asm1'] from 8 to 6",
            "tests/unit/test_c.py:3: removes 'adm1' from the floor table RECORDED_FLOOR_COVERAGE",
        ],
    ),
    "a floor table removed": (
        {"tests/unit/test_c.py": BASE_FLOOR + "X = 1\n"},
        {"tests/unit/test_c.py": "X = 1\n"},
        ["tests/unit/test_c.py:1: removes the floor table RECORDED_FLOOR_COVERAGE"],
    ),
    "a ceiling table renamed to a floor, the stem changed": (
        {"tests/unit/test_r.py": BASE_RATCHET},
        {"tests/unit/test_r.py": 'RECORDED_FLOOR_PROGRESS = {\n    "a.py": 9,\n    "b.py": 1,\n}\n'},
        [
            "tests/unit/test_r.py:1: adds the floor table RECORDED_FLOOR_PROGRESS where the "
            "ceiling table RECORDED (tests/unit/test_r.py) was removed, so its entries change "
            "direction",
        ],
    ),
    "a ceiling table moved to another file as a floor": (
        {"tests/unit/test_r.py": BASE_RATCHET + "X = 1\n"},
        {"tests/unit/test_r.py": "X = 1\n", "tests/unit/test_s.py": BASE_FLOOR},
        [
            "tests/unit/test_s.py:1: adds the floor table RECORDED_FLOOR_COVERAGE where the "
            "ceiling table RECORDED (tests/unit/test_r.py) was removed, so its entries change "
            "direction",
        ],
    ),
    "a floor table renamed to a ceiling": (
        {"tests/unit/test_c.py": BASE_FLOOR},
        {"tests/unit/test_c.py": BASE_FLOOR.replace("RECORDED_FLOOR_COVERAGE", "RECORDED_COVERAGE")},
        [
            "tests/unit/test_c.py:1: removes the floor table RECORDED_FLOOR_COVERAGE",
            "tests/unit/test_c.py:1: adds the ceiling table RECORDED_COVERAGE where the "
            "floor table RECORDED_FLOOR_COVERAGE (tests/unit/test_c.py) was removed, so its "
            "entries change direction",
        ],
    ),
    "the root conftest's hooks renamed away": (
        {"conftest.py": "def pytest_collection_modifyitems(items):\n    mark(items)\n"},
        {"conftest.py": "def _pytest_collection_modifyitems(items):\n    mark(items)\n"},
        ["conftest.py:1: removes the pytest hook pytest_collection_modifyitems"],
    ),
    "a new conftest that deselects every test": (
        {"tests/test_d.py": DECAY},
        {"tests/conftest.py": "def pytest_collection_modifyitems(items):\n    items[:] = []\n"},
        ["tests/conftest.py:1: adds the pytest hook pytest_collection_modifyitems"],
    ),
    "a conftest hook rewritten": (
        {"tests/conftest.py": "def pytest_runtest_setup(item):\n    check(item)\n"},
        {"tests/conftest.py": "def pytest_runtest_setup(item):\n    return\n"},
        ["tests/conftest.py:1: changes the pytest hook pytest_runtest_setup"],
    ),
}


@pytest.mark.parametrize("case", list(WEAKENED))
def test_a_hidden_weakening_is_found(case, tmp_path, cti, monkeypatch):
    base, head, expected = WEAKENED[case]
    assert _findings(tmp_path, cti, monkeypatch, base, head) == expected


HONEST = {
    "tolerance tightened beside a comment and another edit": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY.replace(
            "    np.testing.assert_allclose(c, expected(0.5), rtol=1e-6)",
            "    # tighter: the closed form is exact\n"
            "    np.testing.assert_allclose(c, expected(0.5) * 1.0, rtol=1e-9)")},
    ),
    "a new check added, with its own tolerance": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY + "    np.testing.assert_allclose(c[0], 1.0, rtol=1e-3)\n"},
    ),
    "a skipif on the environment through an alias": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": "from pytest import mark\n" + DECAY.replace(
            "def test_decay", "@mark.skipif(sys.platform == 'win32', reason='POSIX')\ndef test_decay")},
    ),
    "a return at the end of a test": (
        {"tests/test_d.py": DECAY},
        {"tests/test_d.py": DECAY + "    return\n"},
    ),
    "thresholds tightened and an ALLOWED entry removed": (
        {"tests/unit/test_size.py": "MAX_BODY_LINES = 100\nMIN_COVERED = 0.9\nALLOWED = {'a', 'b'}\n"},
        {"tests/unit/test_size.py": "MAX_BODY_LINES = 90\nMIN_COVERED = 0.95\nALLOWED = {'a'}\n"},
    ),
    "a RECORDED entry lowered and one removed": (
        {"tests/unit/test_r.py": BASE_RATCHET},
        {"tests/unit/test_r.py": 'RECORDED = {\n    "a.py": 1,\n}\n'},
    ),
    "a floor entry raised and one added": (
        {"tests/unit/test_c.py": BASE_FLOOR},
        {"tests/unit/test_c.py": BASE_FLOOR.replace('"asm1": 8', '"asm1": 12')
            .replace("}\n", '    "uv_h2o2": 9,\n}\n')},
    ),
    "a new floor table where no ceiling was removed": (
        {"tests/unit/test_r.py": BASE_RATCHET},
        {"tests/unit/test_r.py": BASE_RATCHET, "tests/unit/test_s.py": BASE_FLOOR},
    ),
    "a conftest fixture changed, its hooks untouched": (
        {"tests/conftest.py": "def pytest_runtest_setup(item):\n    check(item)\n\n\ndef helper():\n    return 1\n"},
        {"tests/conftest.py": "def pytest_runtest_setup(item):\n    check(item)\n\n\ndef helper():\n    return 2\n"},
    ),
}


@pytest.mark.parametrize("case", list(HONEST))
def test_an_honest_change_passes(case, tmp_path, cti, monkeypatch):
    base, head = HONEST[case]
    assert _findings(tmp_path, cti, monkeypatch, base, head) == []


def test_number_reads_signed_literals_only(cti):
    import ast

    def number(text):
        return cti._number(ast.parse(text, mode="eval").body)

    assert [number(t) for t in ("1e-3", "-2", "+0.5", "7")] == [1e-3, -2, 0.5, 7]
    assert [number(t) for t in ("'1'", "True", "2 + 40", "x")] == [None] * 4


def test_recorded_entries_read_values_sets_and_expressions(cti):
    source = (
        'RECORDED = {"a.py": 3, "b.py": "why", "c.py": 2 * 3}\n'
        'RECORDED_SET = {"x.py", "y.py"}\n'
        'RECORDED_CALL = dict(a=1)\n'
        'OTHER = {"a.py": 1}\n'
    )
    tables = cti.recorded_entries(source)
    assert tables["RECORDED"] == {"a.py": (3, 1), "b.py": ("why", 1), "c.py": ("2 * 3", 1)}
    assert isinstance(tables["RECORDED"]["c.py"][0], cti.Expression)
    assert tables["RECORDED_SET"] == {"x.py": (None, 2), "y.py": (None, 2)}
    assert tables["RECORDED_CALL"] is None
    assert set(tables) == {"RECORDED", "RECORDED_SET", "RECORDED_CALL"}


def test_an_unchanged_expression_or_call_already_at_the_base_is_not_reported_again(cti):
    path = "tests/unit/test_r.py"
    base = {path: 'RECORDED = {"a.py": 2 * 3}\nRECORDED_CALL = dict(a=1)\n'}
    head = {path: 'RECORDED = {"a.py": 2 * 3}\nRECORDED_CALL = dict(a=2)\n# a comment\n'}
    assert cti.ratchet_findings(base, head) == []
    head = {path: 'RECORDED = {"a.py": 2 * 4}\nRECORDED_CALL = dict(a=1)\n'}
    assert [f.message for f in cti.ratchet_findings(base, head)] == [
        "writes RECORDED['a.py'] as the expression 2 * 4"
    ]


def test_threshold_findings_read_allowed_dicts_and_a_table_turned_into_a_call(cti):
    path = "tests/unit/test_layers.py"
    base = {path: "ALLOWED = {'a': 1}\nALLOWED_SET = {'x'}\nMAX_N = 3\n"}
    head = {path: "ALLOWED = {'a': 1, **MORE}\nALLOWED_SET = make()\nMAX_N = -3\n"}
    assert [f.message for f in cti.threshold_findings(base, head)] == [
        "adds **MORE to ALLOWED",
        "adds <an expression> to ALLOWED_SET",
    ]


def test_hooks_of_a_conftest_that_does_not_parse_are_none(cti):
    assert cti._hooks("def pytest_x(:\n") == {}
    assert cti.hook_findings({"tests/conftest.py": "def pytest_x(:\n"}, {"tests/conftest.py": None}) == []
