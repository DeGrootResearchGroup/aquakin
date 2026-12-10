"""Shared test setup lives in one place, as tests.md asks.

``.claude/rules/tests.md`` (*Reuse before writing*, *Keep the suite fast*):

- a fixture or helper needed by a second file moves to ``conftest.py`` or a
  ``tests/`` helper module; it is not copied;
- a test does not reload a model it could share: ``load_model_from_file``
  returns a new object on every call, and the solve caches key on model
  identity, so each reload recompiles every solve the test runs.

This module enforces both over ``tests/``:

- **No copies.** Two module-level functions (fixtures or helpers) in different
  test modules may not have the same body. Names, docstrings and decorators are
  ignored, and the module-level constants a body reads are part of it, so two
  ``load_model_from_file(FIXTURE)`` fixtures are copies only when ``FIXTURE`` is
  the same file in both.
- **No shadowing.** A test module may not define a fixture that a
  ``conftest.py`` in its directory or above already provides.
- **No reload of a fixed file inside a test.** A test, or a helper it calls,
  calling ``load_model_from_file`` on a path built only from module-level names
  and literals (``FIXTURES / "x.yaml"``, ``MODEL_FILES[name]``) counts against its
  file, as in ``test_raises_match.py``: a file's count may not exceed its
  ``RECORDED`` entry. A path the test builds itself (under ``tmp_path``, or a
  variable it assigned) is a file the test wrote, which is the point of a
  loader test. A test that needs a model object of its own lists the reason in
  ``EXEMPT``.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).parents[2]
TESTS = ROOT / "tests"

# Pre-existing debt: test file -> in-test loads of a fixed model file.
# Lower an entry when you fix some; delete it at 0. Never raise one.
RECORDED: dict[str, int] = {}

# Tests that load a fixed model file because they need an object of their own:
# node id -> the reason. Every entry needs one.
_REGISTERED = "the file only loads while the test has registered its rate function"
EXEMPT = {
    "tests/integration/test_compile_cache.py::test_each_compile_affecting_setting_keys_the_cache": (
        "it counts cache entries, so it needs a model no other test has compiled"
    ),
    "tests/integration/test_plant_assembly.py::test_distinct_models_sharing_a_name_rejected": (
        "it needs two distinct objects of one model"
    ),
    "tests/integration/test_plant_calibrate.py::test_plant_param_namespace_reads_model_bounds": (
        "it removes a bound from its model"
    ),
    "tests/integration/test_registered_rate_function.py::"
    "test_model_naming_an_unregistered_function_fails_clearly": _REGISTERED,
    "tests/integration/test_registered_rate_function.py::"
    "test_model_with_a_registered_function_loads_and_solves": _REGISTERED,
    "tests/integration/test_registered_rate_function.py::"
    "test_grad_flows_through_the_solve_to_the_functions_own_parameter": _REGISTERED,
    "tests/integration/test_registered_rate_function.py::"
    "test_the_model_uses_the_vectorized_kernel": _REGISTERED,
    "tests/unit/test_loader.py::test_missing_file": "the missing file is what it loads",
}


def _modules():
    for path in sorted(TESTS.rglob("*.py")):
        yield path, ast.parse(path.read_text())


def _is_fixture(fn):
    return any("fixture" in ast.unparse(d) for d in fn.decorator_list)


def _shares(fn):
    """Whether a fixture outlives one test (module, class, package or session
    scope), so a model it loads is shared rather than reloaded per test."""
    for d in fn.decorator_list:
        if isinstance(d, ast.Call):
            for k in d.keywords:
                if k.arg == "scope" and isinstance(k.value, ast.Constant):
                    return k.value.value != "function"
    return False


def _top_level_functions(tree):
    return [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _constants(tree):
    """Module-level name -> the source of the value it is assigned."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = ast.dump(node.value)
                elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                    for name, value in zip(target.elts, node.value.elts, strict=False):
                        if isinstance(name, ast.Name):
                            out[name.id] = ast.dump(value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            out[node.target.id] = ast.dump(node.value)
    return out


def body_key(fn, constants, local=None, seen=()):
    """
    What makes two functions copies: their arguments, their body without its
    docstring, the values of the module-level constants the body reads, and the
    keys of the same-module functions it calls or takes as fixtures.

    Parameters
    ----------
    fn : ast.FunctionDef
    constants : dict of str to str
        The module's constants (``_constants``).
    local : dict of str to ast.FunctionDef, optional
        The module's own functions, by name.
    seen : tuple of str
        The functions already being keyed (guards against recursion).

    Returns
    -------
    str
    """
    local = local or {}
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    module = ast.Module(body=body, type_ignores=[])
    read = sorted({n.id for n in ast.walk(module) if isinstance(n, ast.Name) and n.id in constants})
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    # A fixture's parameters are fixtures; a plain function's are its own names.
    used = {n.id for n in ast.walk(module) if isinstance(n, ast.Name)} - params
    if _is_fixture(fn):
        used |= params
    deps = sorted(n for n in used if n in local and n not in seen and n != fn.name)
    return "|".join(
        [
            ast.dump(fn.args),
            ast.dump(module),
            *(f"{n}={constants[n]}" for n in read),
            *(f"{n}=({body_key(local[n], constants, local, (*seen, fn.name))})" for n in deps),
        ]
    )


def copies(modules):
    """
    Groups of module-level functions with the same body in different files.

    Parameters
    ----------
    modules : iterable of (str, ast.Module)
        Repository-relative path and parsed source of each test module.

    Returns
    -------
    list of list of str
        Each group as ``path::name`` entries, for groups spanning two files.
    """
    groups = {}
    for path, tree in modules:
        if Path(path).name == "conftest.py":
            continue
        constants = _constants(tree)
        local = {fn.name: fn for fn in _top_level_functions(tree)}
        for fn in local.values():
            if fn.name.startswith("test"):
                continue
            groups.setdefault(body_key(fn, constants, local), []).append(f"{path}::{fn.name}")
    return [
        sorted(entries)
        for entries in groups.values()
        if len({e.split("::")[0] for e in entries}) > 1
    ]


def shadowed(modules):
    """``path::name`` of each fixture a test module redefines from a conftest."""
    provided = {}
    trees = dict(modules)
    for path, tree in trees.items():
        if Path(path).name == "conftest.py":
            names = {fn.name for fn in _top_level_functions(tree) if _is_fixture(fn)}
            provided[Path(path).parent.as_posix()] = names
    found = []
    for path, tree in trees.items():
        if Path(path).name == "conftest.py":
            continue
        above = set()
        for directory, names in provided.items():
            if Path(path).as_posix().startswith(directory + "/"):
                above |= names
        found += [
            f"{path}::{fn.name}"
            for fn in _top_level_functions(tree)
            if _is_fixture(fn) and fn.name in above
        ]
    return sorted(found)


def _is_fixed_path(arg, local):
    """Whether a path expression names no variable the test assigned."""
    return not any(isinstance(n, ast.Name) and n.id in local for n in ast.walk(arg))


def fixed_reloads(tree):
    """
    The tests, helpers and per-test fixtures that load a fixed model file:
    ``load_model_from_file`` on a path built only from module-level names and
    literals. A module- or session-scoped fixture is not counted: its scope is
    what shares the model.

    Parameters
    ----------
    tree : ast.Module

    Returns
    -------
    list of str
        The function names, once per call.
    """
    found = []
    for fn in _top_level_functions(tree):
        if _is_fixture(fn) and _shares(fn):
            continue
        local = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        local |= {
            n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for call in ast.walk(fn):
            if (
                isinstance(call, ast.Call)
                and getattr(call.func, "attr", getattr(call.func, "id", None))
                == "load_model_from_file"
                and call.args
                and _is_fixed_path(call.args[0], local)
            ):
                found.append(fn.name)
    return found


def reload_counts(modules, exempt):
    """Test file -> its in-test loads of a fixed file, leaving out ``exempt``."""
    counts = {}
    for path, tree in modules:
        n = sum(f"{path}::{name}" not in exempt for name in fixed_reloads(tree))
        if n:
            counts[path] = n
    return counts


def ratchet_problems(counts, recorded):
    """Messages for files over their recorded count, or with a stale entry."""
    problems = []
    for path in sorted(set(counts) | set(recorded)):
        now, allowed = counts.get(path, 0), recorded.get(path, 0)
        if now > allowed:
            problems.append(
                f"{path} loads a fixed model file inside a test {now} times, "
                f"{now - allowed} more than its recorded {allowed}. Use a session "
                "fixture (tests/conftest.py), or load_model(name), which is cached."
            )
        elif now < allowed:
            fix = f"set its RECORDED entry to {now}" if now else "delete its RECORDED entry"
            problems.append(
                f"{path} now has {now}, below its recorded {allowed}: {fix} in "
                f"{Path(__file__).name} so the debt cannot grow back."
            )
    return problems


# --- the checks on this repository -------------------------------------------


def _repo_modules():
    return [(p.relative_to(ROOT).as_posix(), tree) for p, tree in _modules()]


def test_no_fixture_or_helper_is_copied_between_test_modules():
    found = copies(_repo_modules())
    assert not found, (
        "move each to tests/conftest.py (a fixture) or a tests/ helper module "
        f"(a function), and import it: {found}"
    )


def test_no_test_module_redefines_a_conftest_fixture():
    found = shadowed(_repo_modules())
    assert not found, f"use the conftest fixture, or give this one its own name: {found}"


def test_no_test_reloads_a_fixed_model_file():
    problems = ratchet_problems(reload_counts(_repo_modules(), EXEMPT), RECORDED)
    assert not problems, "\n".join(problems)


def test_exempt_entries_name_tests_that_reload():
    trees = dict(_repo_modules())
    stale = [
        node
        for node, reason in EXEMPT.items()
        if not reason
        or node.split("::")[0] not in trees
        or node.split("::")[1] not in fixed_reloads(trees[node.split("::")[0]])
    ]
    assert not stale, f"delete these EXEMPT entries: {stale}"


# --- the checks themselves -----------------------------------------------------


def _parse(source):
    return ast.parse(source)


def test_copies_ignore_names_and_docstrings_but_read_constants():
    a = _parse(
        'FIXTURE = "a.yaml"\n'
        "@pytest.fixture\ndef model():\n    return load(FIXTURE)\n"
        "def asm1():\n    '''The model.'''\n    return load_model('asm1')\n"
    )
    b = _parse(
        'FIXTURE = "b.yaml"\n'
        "@pytest.fixture(scope='module')\ndef model():\n    return load(FIXTURE)\n"
        "def _net():\n    return load_model('asm1')\n"
    )
    c = _parse('FIXTURE = "a.yaml"\ndef other():\n    return load(FIXTURE)\n')
    groups = copies([("t/a.py", a), ("t/b.py", b), ("t/c.py", c)])
    assert sorted(groups) == [["t/a.py::asm1", "t/b.py::_net"], ["t/a.py::model", "t/c.py::other"]]
    # Two copies in one file are that file's business, and conftest is the home.
    assert copies([("t/a.py", a), ("t/conftest.py", b)]) == []


def test_shadowed_finds_a_redefined_conftest_fixture():
    conftest = _parse("@pytest.fixture\ndef asm1():\n    pass\n")
    below = _parse(
        "@pytest.fixture\ndef asm1():\n    pass\n@pytest.fixture\ndef net():\n    pass\n"
    )
    beside = _parse("@pytest.fixture\ndef asm1():\n    pass\n")
    modules = [("t/conftest.py", conftest), ("t/unit/x.py", below), ("u/y.py", beside)]
    assert shadowed(modules) == ["t/unit/x.py::asm1"]


def test_fixed_reloads_tells_a_fixed_file_from_one_the_test_wrote():
    tree = _parse(
        "def test_fixed():\n"
        "    load_model_from_file(FIXTURES / 'x.yaml')\n"
        "    aquakin.load_model_from_file(MODEL_FILES['a'])\n"
        "def test_written(tmp_path):\n"
        "    p = tmp_path / 'm.yaml'\n"
        "    load_model_from_file(p)\n"
        "    load_model_from_file(tmp_path / 'n.yaml')\n"
        "def _helper():\n"
        "    load_model_from_file(FIXTURES / 'x.yaml')\n"
        "@pytest.fixture(scope='module')\n"
        "def model():\n"
        "    return load_model_from_file(FIXTURES / 'x.yaml')\n"
        "@pytest.fixture\n"
        "def fresh():\n"
        "    return load_model_from_file(FIXTURES / 'x.yaml')\n"
    )
    assert fixed_reloads(tree) == ["test_fixed", "test_fixed", "_helper", "fresh"]


def test_ratchet_problems():
    counts = {"t/a.py": 3, "t/b.py": 1, "t/new.py": 1}
    recorded = {"t/a.py": 3, "t/b.py": 2, "t/gone.py": 4}
    problems = ratchet_problems(counts, recorded)
    assert problems[0].startswith("t/b.py now has 1, below its recorded 2: set its")
    assert problems[1].startswith("t/gone.py now has 0, below its recorded 4: delete")
    assert problems[2].startswith("t/new.py loads a fixed model file inside a test 1 times")
    assert len(problems) == 3
