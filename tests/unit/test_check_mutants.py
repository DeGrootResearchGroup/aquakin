"""The mutation-testing ratchet (``scripts/check_mutants.py``).

It reads ``mutmut results --all true``; the listing below is written by hand, so
each module's counts are known by inspection.
"""

import re
import resource
from pathlib import Path

import pytest

from tests.script_repo import Repo, load_script


@pytest.fixture(scope="module")
def cm():
    return load_script("check_mutants")


RESULTS = """\
    aquakin.core.lexer.x_spell__mutmut_1: killed
    aquakin.core.lexer.x_located__mutmut_3: survived
    aquakin.core.lexer.x_tokenize__mutmut_7: timeout
    aquakin.core.lexer.x_tokenize__mutmut_10: killed
    aquakin.core.lexer.x_tokenize__mutmut_11: killed
    aquakin.core.lexer.x_tokenize__mutmut_12: killed
    aquakin.core.lexer.x_tokenize__mutmut_13: killed
    aquakin.core.lexer.x_tokenize__mutmut_14: killed
    aquakin.core.lexer.x_tokenize__mutmut_15: killed
    aquakin.core.lexer.x_tokenize__mutmut_16: killed
    aquakin.core.parser.xǁParserǁ_eat__mutmut_2: no tests
    aquakin.core.parser.xǁParserǁ_eat__mutmut_3: suspicious
    aquakin.core.parser.x_parse__mutmut_1: segfault
    aquakin.core.parser.x_parse__mutmut_2: caught by type check
    aquakin.plant.measures.x_parse__mutmut_1: killed
    a header line mutmut might print
"""


def test_parse_results_groups_by_module(cm):
    by_module = cm.parse_results(RESULTS)
    assert {m: dict(c) for m, c in by_module.items()} == {
        "aquakin.core.lexer": {"killed": 8, "survived": 1, "timeout": 1},
        "aquakin.core.parser": {"no tests": 1, "suspicious": 1, "segfault": 1, "caught by type check": 1},
        "aquakin.plant.measures": {"killed": 1},
    }


def test_unkilled_counts_only_what_no_test_noticed(cm):
    counts = cm.unkilled_counts(cm.parse_results(RESULTS))
    assert counts == {"aquakin.core.lexer": 1, "aquakin.core.parser": 2}


def test_an_unfinished_run_is_named(cm):
    text = RESULTS + "    aquakin.core.lexer.x_spell__mutmut_9: not checked\n"
    assert cm.unfinished(cm.parse_results(text)) == ["aquakin.core.lexer"]
    assert cm.unfinished(cm.parse_results(RESULTS)) == []


def test_mutant_problems(cm):
    problems = cm.mutant_problems({"a": 3, "b": 1}, {"a": 2, "b": 2})
    assert problems[0].startswith("a has 3 mutants no test kills, 1 more than its recorded 2")
    assert problems[1].startswith("b now has 1, below its recorded 2: set its entry to 1")
    assert len(problems) == 2


def test_main_reports_and_fails_over_the_record(cm, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "results.txt"
    saved.write_text(RESULTS)
    monkeypatch.setattr(cm, "RECORDED", {"aquakin.core.lexer": 1, "aquakin.core.parser": 2})
    assert cm.main(["--results", str(saved)]) == 0
    out = capsys.readouterr().out
    assert "aquakin.core.parser: 4 mutants, 2 killed (0 timed out), 2 unkilled" in out
    monkeypatch.setattr(cm, "RECORDED", {"aquakin.core.parser": 2})
    assert cm.main(["--results", str(saved)]) == 1
    assert "aquakin.core.lexer has 1 mutants no test kills" in capsys.readouterr().out


def test_main_refuses_an_unfinished_or_missing_run(cm, tmp_path, capsys):
    saved = tmp_path / "results.txt"
    saved.write_text("    aquakin.core.lexer.x_spell__mutmut_9: not checked\n")
    assert cm.main(["--results", str(saved)]) == 1
    out = capsys.readouterr().out
    assert "aquakin.core.lexer: 1 mutants, 0 killed (0 timed out), 0 unkilled, 1 not checked" in out
    assert "were not checked: the run did not finish" in out
    saved.write_text("")
    assert cm.main(["--results", str(saved)]) == 1
    assert "No mutmut results" in capsys.readouterr().out


CONFIG = {
    "source_paths": ["aquakin/core/lexer.py", "aquakin/core/parser.py"],
    "pytest_add_cli_args_test_selection": ["tests/unit/test_lexer.py"],
}


@pytest.mark.parametrize(
    ("changed", "modules"),
    [
        (["aquakin/core/parser.py", "README.md"], ["aquakin.core.parser"]),
        (["tests/unit/test_lexer.py"], ["aquakin.core.lexer", "aquakin.core.parser"]),
        (["pyproject.toml"], ["aquakin.core.lexer", "aquakin.core.parser"]),
        (["scripts/check_mutants.py"], ["aquakin.core.lexer", "aquakin.core.parser"]),
        (["aquakin/core/model.py", "tests/unit/test_model.py"], []),
    ],
)
def test_selected_modules(cm, changed, modules):
    assert cm.selected_modules(changed, CONFIG) == modules


def test_the_repository_configures_modules_that_exist(cm):
    config = cm.configuration()
    root = cm.ROOT
    assert config["source_paths"]
    for path in [*config["source_paths"], *config["pytest_add_cli_args_test_selection"]]:
        assert (root / path).is_file(), path


def test_main_checks_only_the_modules_asked_for(cm, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "results.txt"
    saved.write_text(RESULTS + "    aquakin.plant.measures.x_parse__mutmut_2: not checked\n")
    monkeypatch.setattr(cm, "RECORDED", {"aquakin.core.lexer": 1, "aquakin.core.parser": 9})
    assert cm.main(["--results", str(saved), "--modules", "aquakin.core.lexer"]) == 0
    out = capsys.readouterr().out
    assert "aquakin.core.lexer: 10 mutants, 9 killed (1 timed out), 1 unkilled" in out
    assert "parser" not in out and "measures" not in out


def test_select_names_the_changed_modules(cm, tmp_path, monkeypatch, capsys):
    repo = Repo(tmp_path)
    repo.commit({"aquakin/core/lexer.py": "A = 1\n", "aquakin/core/parser.py": "B = 1\n"})
    repo.git("checkout", "-q", "-b", "branch")
    repo.commit({"aquakin/core/parser.py": "B = 2\n"})
    monkeypatch.setattr(cm, "ROOT", tmp_path)
    monkeypatch.setattr(cm, "configuration", lambda: CONFIG)
    assert cm.main(["--select", "main"]) == 0
    assert capsys.readouterr().out == "aquakin.core.parser\n"


def test_a_selected_module_without_results_fails(cm, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "results.txt"
    saved.write_text("    aquakin.core.lexer.x_tokenize__mutmut_1: killed\n")
    monkeypatch.setattr(cm, "RECORDED", {})
    assert cm.main(["--results", str(saved), "--modules", "aquakin.core.lexer", "aquakin.core.parser"]) == 1
    assert "aquakin.core.parser was selected but mutmut reported no mutants for it" in capsys.readouterr().out


@pytest.mark.parametrize(
    "changed",
    [["conftest.py"], ["tests/conftest.py"], ["tests/helpers.py"], ["aquakin/models/asm1.yaml"]],
)
def test_the_shared_setup_and_the_models_select_everything(cm, changed):
    assert cm.selected_modules(changed, CONFIG) == ["aquakin.core.lexer", "aquakin.core.parser"]


@pytest.mark.parametrize(
    ("changed", "modules"),
    [
        (["aquakin/utils/composition.py"], ["aquakin.plant.measures"]),
        (["aquakin/core/nodes.py"], ["aquakin.core.parser"]),
        (
            ["aquakin/core/lexer.py"],
            [
                "aquakin.core.lexer",
                "aquakin.core.parser",
                "aquakin.core.precedence",
                "aquakin.core.time_expr",
                "aquakin.plant.control_law",
                "aquakin.plant.measures",
            ],
        ),
        (["aquakin/plant/plant.py"], []),
    ],
)
def test_a_module_is_selected_when_a_module_it_imports_changes(cm, changed, modules):
    assert cm.selected_modules(changed, cm.configuration()) == modules


def test_imported_files_resolves_absolute_relative_and_function_level_imports(cm, tmp_path):
    for path in ("aquakin/__init__.py", "aquakin/core/__init__.py", "aquakin/core/a.py",
                 "aquakin/core/b.py", "aquakin/plant/__init__.py", "aquakin/plant/c.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("")
    (tmp_path / "aquakin/core/a.py").write_text(
        "import numpy\n"
        "from . import b\n"
        "from aquakin.plant import c\n"
        "def f():\n"
        "    from aquakin.core.b import g\n"
    )
    assert cm.imported_files("aquakin/core/a.py", tmp_path) == {
        "aquakin/core/__init__.py",
        "aquakin/core/b.py",
        "aquakin/plant/__init__.py",
        "aquakin/plant/c.py",
    }


def test_list_prints_every_configured_module(cm, capsys):
    assert cm.main(["--list"]) == 0
    printed = capsys.readouterr().out.split()
    assert printed == sorted(cm.module_name(p) for p in cm.configuration()["source_paths"])
    assert "aquakin.plant.measures" in printed


def test_a_flood_of_timeouts_is_refused_as_hung_workers(cm, tmp_path, monkeypatch, capsys):
    """A hung worker is stopped by the wall-clock limit and reported as a
    timeout, which counts as killed; so a module where many time out is an
    error, not a well-tested module."""
    from collections import Counter

    healthy = Counter(killed=97, timeout=2, survived=1)
    hung = Counter(killed=50, timeout=49, survived=1)
    assert cm.hung_modules({"a": healthy, "b": hung}) == ["b"]
    assert cm.hung_modules({"edge": Counter(killed=85, timeout=15)}) == []
    saved = tmp_path / "results.txt"
    saved.write_text("".join(
        f"    aquakin.core.lexer.x_tokenize__mutmut_{n}: {'timeout' if n < 5 else 'killed'}\n"
        for n in range(10)
    ))
    monkeypatch.setattr(cm, "RECORDED", {})
    assert cm.main(["--results", str(saved), "--modules", "aquakin.core.lexer"]) == 1
    assert "aquakin.core.lexer: more than 15% of its mutants timed out, which is workers hanging" in (
        capsys.readouterr().out
    )


def test_workers_start_jax_after_the_fork(cm):
    """Forked after JAX's backend started, a worker inherits none of its compiler
    threads and hangs on its first new compilation; the default isolation forks
    from mutmut's main process, which has run the whole selection, and limits
    workers by CPU time only, so a hung one is never stopped. So workers fork
    from a server that has only collected the configured tests (importing
    aquakin and the test modules), and collecting them, in a fresh process,
    must leave the backend unstarted: a module that computes a JAX array when
    it is imported breaks this."""
    import subprocess
    import sys

    config = cm.configuration()
    assert config["process_isolation"] == "forkserver"
    assert config["forkserver_warmup"] == "collect"
    started = "from jax._src import xla_bridge\nprint(bool(xla_bridge._backends))\n"
    collect = (
        "import sys, pytest\n"
        "assert pytest.main(['--collect-only', '-qqq', '-p', 'no:cacheprovider', *sys.argv[1:]]) == 0\n"
    )
    selection = config["pytest_add_cli_args_test_selection"] + config["pytest_add_cli_args"]
    imported = "print('aquakin' in sys.modules)\n"
    run = subprocess.run(
        [sys.executable, "-c", collect + imported + started, *selection],
        capture_output=True, text=True, check=True, cwd=cm.ROOT,
    )
    aquakin_imported, backend_started = run.stdout.strip().splitlines()[-2:]
    assert aquakin_imported == "True"  # the probe covers aquakin's own import
    assert backend_started == "False"
    # The probe can tell: computing one array starts the backend.
    run = subprocess.run(
        [sys.executable, "-c", "import jax.numpy as jnp\njnp.zeros(0)\n" + started],
        capture_output=True, text=True, check=True,
    )
    assert run.stdout.strip() == "True"


_DROPPED_CYCLE = '''
import gc
import weakref

REFS = []


class Node:
    pass


def test_drops_a_cycle():
    gc.disable()  # only an explicit collection may free it
    node = Node()
    node.self = node
    REFS.append(weakref.ref(node))


def test_the_cycle_is_gone():
    gc.enable()
    assert REFS[0]() is None
'''


@pytest.mark.parametrize("plugin, collected", [(True, True), (False, False)])
def test_the_mutation_run_collects_what_an_earlier_test_dropped(cm, tmp_path, plugin, collected):
    """A mutation run collects garbage before each test, so no test passes or
    fails on objects an earlier test left for the collector, whose timing
    varies between runs. The cycle the first test drops is gone by the second
    with the plugin the configuration loads, and only with it."""
    import subprocess
    import sys

    assert cm.configuration()["pytest_add_cli_args"][:2] == ["-p", "tests.mutation_gc"]
    (tmp_path / "test_cycle.py").write_text(_DROPPED_CYCLE)
    args = ["-p", "tests.mutation_gc"] if plugin else []
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args,
         str(tmp_path / "test_cycle.py")],
        cwd=cm.ROOT, capture_output=True, text=True,
    )
    assert (run.returncode == 0) is collected, run.stdout
    assert ("2 passed" if collected else "1 failed, 1 passed") in run.stdout


_ORDERED = """
ORDER = []


def test_c():
    ORDER.append("c")


def test_a():
    ORDER.append("a")


def test_b():
    ORDER.append("b")


def test_last():
    print("ORDER", ",".join(ORDER))
"""


@pytest.mark.parametrize(
    "plugin, order", [(True, "b,c,a"), (False, "c,a,b")], ids=["with plugin", "without"]
)
def test_a_mutants_tests_run_fastest_first(cm, tmp_path, plugin, order):
    """mutmut passes a mutant's tests in set order, which changes from run to
    run; the plugin the configuration loads runs them by the duration mutmut's
    stats run measured, ties by node id, and a test it has no time for first.
    mutmut runs the tests from the directory holding its stats file."""
    import json
    import os
    import subprocess
    import sys

    assert cm.configuration()["pytest_add_cli_args"][2:4] == ["-p", "tests.mutation_order"]
    (tmp_path / "test_ordered.py").write_text(_ORDERED)
    durations = {"test_ordered.py::test_c": 0.1, "test_ordered.py::test_a": 0.3,
                 "test_ordered.py::test_b": 0.1, "test_ordered.py::test_last": 9.0}
    (tmp_path / "mutmut-stats.json").write_text(json.dumps({"duration_by_test": durations}))
    args = ["-p", "tests.mutation_order"] if plugin else []
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", *args,
         "test_ordered.py"],
        cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(cm.ROOT)},
    )
    assert run.returncode == 0, run.stdout
    assert f"ORDER {order}" in run.stdout


def test_without_measurements_the_tests_run_as_collected(cm, tmp_path):
    """mutmut's stats run, which writes the measurements, finds none to sort by."""
    import os
    import subprocess
    import sys

    (tmp_path / "test_ordered.py").write_text(_ORDERED)
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
         "-p", "tests.mutation_order", "test_ordered.py"],
        cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(cm.ROOT)},
    )
    assert run.returncode == 0, run.stdout
    assert "ORDER c,a,b" in run.stdout



_ALLOCATES = '''
import resource

from tests.mutation_memory import BUDGET


def test_allocates_past_the_budget():
    print("LIMIT", resource.getrlimit(resource.RLIMIT_DATA)[0])
    # bytes(n) is calloc'd: the data segment grows by n, but no page is touched.
    assert len(bytes(BUDGET + 2**30)) == BUDGET + 2**30
'''

#: Where the plugin reads the data segment a worker starts with; elsewhere it
#: sets no limit.
LINUX = Path("/proc/self/status").is_file()


def _run_allocating(tmp_path, root, mutant, hard=None):
    """Run ``_ALLOCATES`` under the memory plugin as a worker testing ``mutant``,
    under a hard data-segment limit of ``hard`` bytes when given."""
    import os
    import resource
    import subprocess
    import sys

    (tmp_path / "test_allocates.py").write_text(_ALLOCATES)
    env = {**os.environ, "PYTHONPATH": str(root), "MUTANT_UNDER_TEST": mutant}

    def limit_hard():
        resource.setrlimit(resource.RLIMIT_DATA, (hard, hard))

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider",
         "-p", "tests.mutation_memory", "test_allocates.py"],
        cwd=tmp_path, capture_output=True, text=True, env=env,
        preexec_fn=None if hard is None else limit_hard,
    )
    return run, int(re.search(r"LIMIT (-?\d+)", run.stdout)[1])


@pytest.mark.parametrize(
    "mutant, limited",
    [("aquakin.core.lexer.x_tokenize__mutmut_7", True), ("stats", False), ("", False)],
    ids=["mutant", "stats run", "no mutant"],
)
def test_a_mutant_that_allocates_past_the_budget_fails_at_once(cm, tmp_path, mutant, limited):
    """A worker testing a mutant may grow its data segment by ``BUDGET`` past
    what it starts with, and a test that allocates more fails with MemoryError,
    so the mutant is killed rather than growing until the time limit. mutmut's
    own runs (the stats run, the forced failure) and plain pytest are not
    limited. A fresh pytest process starts with far less than 1 GiB of data.
    The configuration loads the plugin."""
    from tests.mutation_memory import BUDGET

    assert cm.configuration()["pytest_add_cli_args"][4:] == ["-p", "tests.mutation_memory"]
    killed = limited and LINUX
    run, limit = _run_allocating(tmp_path, cm.ROOT, mutant)
    assert (run.returncode == 1) == killed, run.stdout
    assert ("MemoryError" in run.stdout) == killed, run.stdout
    if killed:
        assert BUDGET < limit < BUDGET + 2**30
    else:
        assert limit == resource.RLIM_INFINITY


def test_a_lower_hard_limit_is_kept(cm, tmp_path):
    """A hard data-segment limit already below the worker's budget is kept as
    the limit, not raised past (which ``setrlimit`` refuses)."""
    hard = 2**30
    run, limit = _run_allocating(tmp_path, cm.ROOT, "m.x_f__mutmut_1", hard=hard)
    assert limit == hard
    assert "MemoryError" in run.stdout, run.stdout


def test_data_size_reads_the_vmdata_line():
    """The kernel reports the data segment in kB; a status without it is an error."""
    from tests.mutation_memory import data_size

    assert data_size("Name:\tpython\nVmData:\t  123456 kB\nVmStk:\t 132 kB\n") == 123456 * 1024
    with pytest.raises(ValueError, match="no VmData line"):
        data_size("Name:\tpython\n")


def test_slow_tests_are_those_over_the_limit_slowest_first(cm):
    durations = {"t.py::fast": 0.4, "t.py::b": 2.5, "t.py::a": 2.5, "t.py::at": 2.0, "t.py::slow": 3.1}
    assert cm.slow_tests(durations, limit=2.0) == [("t.py::slow", 3.1), ("t.py::a", 2.5), ("t.py::b", 2.5)]
    assert cm.slow_tests(durations, limit=5.0) == []


@pytest.mark.parametrize("actions, prefix", [("true", "::warning::"), ("", "warning: ")])
def test_main_warns_of_a_slow_selected_test(cm, tmp_path, monkeypatch, capsys, actions, prefix):
    """A slow selected test lengthens every looping mutant's run, so the check
    names it, as an annotation on GitHub Actions; it is a warning, not a
    failure, and a run without the stats file warns of nothing."""
    import json

    saved = tmp_path / "results.txt"
    saved.write_text("    aquakin.core.lexer.x_spell__mutmut_1: killed\n")
    stats = tmp_path / "mutmut-stats.json"
    stats.write_text(json.dumps({"duration_by_test": {"t.py::quick": 0.2, "t.py::compiles": 3.0}}))
    monkeypatch.setenv("GITHUB_ACTIONS", actions)
    assert cm.main(["--results", str(saved), "--modules", "aquakin.core.lexer", "--stats", str(stats)]) == 0
    out = capsys.readouterr().out
    assert f"{prefix}t.py::compiles takes 3.0 s, over 2 s" in out
    assert "quick" not in out
    assert cm.main(["--results", str(saved), "--modules", "aquakin.core.lexer", "--stats", str(tmp_path / "missing.json")]) == 0
    assert "warning" not in capsys.readouterr().out


_APPENDS = '''
def test_appends_without_end():
    chunks = []
    while len(chunks) < 64:  # 4 GiB, past the budget, so only an unlimited run ends
        chunks.append(bytes(2**26))  # calloc'd: counted in the data segment, never touched
'''


def test_a_test_that_runs_out_of_memory_fails_and_the_run_reports_it(tmp_path):
    """A mutant appending without end holds what it allocated in its frames
    when MemoryError is raised; the plugin clears them, so pytest can report
    the failure (exit 1, which mutmut counts as killed) and names the test and
    the budget, rather than its reporting running out of memory too and the
    error escaping the run (which mutmut counts as a timeout). Where the
    plugin sets no limit (no /proc), the test runs to its end and passes."""
    import os
    import subprocess
    import sys

    (tmp_path / "test_appends.py").write_text(_APPENDS)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2]),
           "MUTANT_UNDER_TEST": "aquakin.core.lexer.x_tokenize__mutmut_45"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=native",
         "-p", "tests.mutation_memory", "test_appends.py"],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120,
    )
    assert run.returncode == (1 if LINUX else 0), run.stdout + run.stderr
    assert ("test_appends.py::test_appends_without_end ran out of memory" in run.stdout) == LINUX
    assert ("1 failed" if LINUX else "1 passed") in run.stdout
