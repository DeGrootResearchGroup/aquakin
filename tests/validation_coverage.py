"""What a validation test declares it validates, and the checks of that claim.

``CLAUDE.md`` asks every shipped model for a validation test against published
data. A search of the validation tests for a model's name misses a model a test
loads indirectly (``bsm2_asm1_model()``, a fixture chain) and counts a
calibration check or an expected failure as a validation. So a validation test
**declares** the shipped models it validates, against what, and with which
parameter values, with a marker on the test function::

    @pytest.mark.validates(
        "asm3", source="Koch et al. 2000, Table 3", against="source_data", parameters="published"
    )

Two checks hold the declaration to the truth:

- ``scan_validation_marks`` reads ``tests/validation/*.py`` without running it
  and refuses a declaration that names an unshipped model, gives no source,
  sits on a test that is not ``validation``-marked, is a calibration check
  (``test_calibration_check_*``) or has an ``xfail`` (``tests/unit/
  test_validation_coverage.py`` runs it in the fast tier, and ratchets the
  shipped models no accepted declaration names);
- ``LoadRecorder`` and ``unloaded_models`` confirm, where the validation tests
  run, that each model a test declares was really loaded by it
  (``tests/validation/conftest.py``).
"""

import ast
import inspect
from pathlib import Path

ROOT = Path(__file__).parents[1]
VALIDATION_DIR = ROOT / "tests" / "validation"
MODELS_DIR = ROOT / "aquakin" / "models"

# What a declaration compares the model against: the values ``against=`` takes,
# best first, in the terms of the Verification and validation pages
# (``docs/model_validation.md``). The first two are measurements, so a
# validation; a benchmark's reference simulation and a closed form are
# verification.
KINDS = {
    "independent_data": "measured data independent of the model's constants",
    "source_data": "the data the model's constants were taken or fitted from",
    "benchmark": "a published benchmark's reference simulation (verification)",
    "closed_form": "a closed form from published constants (verification, not counted)",
}
#: The kinds that are a validation: a comparison with measurements.
MEASURED = ("independent_data", "source_data")
# The kinds counted for a model's reported level and for the ratchet of models
# with no counted comparison, ranked as the pages rank them. A benchmark counts
# there as it always has, but it is verification: a model counted through a
# benchmark alone is reported as :data:`BENCHMARK_ONLY`, so its level says it has
# no counted measured comparison.
LEVELS = (*MEASURED, "benchmark")
ACCEPTED = set(LEVELS)
#: The level of a model whose only counted declaration is a benchmark.
BENCHMARK_ONLY = "benchmark only: verified, no counted measured comparison"
#: The level of a model with no counted declaration at all.
NO_COMPARISON = "no counted comparison, measured or benchmark"
# Which parameter values the test runs, the values ``parameters=`` takes: a test
# run on a paper's own set shows the model's structure, not its shipped
# defaults, and the record says so (#1630, owner decision on parameter misses).
PARAMETER_SETS = {
    "shipped": "the model's shipped defaults",
    "published": "the source's own published parameter set",
}

CALIBRATION_PREFIX = "test_calibration_check"


def shipped_models():
    """The shipped model names: the stems of ``aquakin/models/*.yaml``, sorted."""
    return sorted(p.stem for p in MODELS_DIR.glob("*.yaml"))


def _mark_name(node):
    """``"x"`` for ``pytest.mark.x`` or ``pytest.mark.x(...)``, else ``None``."""
    if isinstance(node, ast.Call):
        node = node.func
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id == "pytest"
    ):
        return node.attr
    return None


def _module_marks(tree):
    """The module's ``pytestmark`` names, and its module-level names bound to a mark.

    Returns
    -------
    tuple of (set of str, dict of str to str)
        The mark names ``pytestmark`` applies, and ``name -> mark name`` for a
        module-level ``NAME = pytest.mark.x(...)``.
    """
    applied, aliases = set(), {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "pytestmark":
            values = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            applied |= {name for v in values if (name := _mark_name(v))}
        elif name := _mark_name(node.value):
            aliases[target.id] = name
    return applied, aliases


def _module_values(tree):
    """``name -> value node`` of the module's top-level ``NAME = ...`` assignments,
    so a ``parametrize`` that takes a module-level list of cases can be read."""
    values = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
    return values


def _case_mark_nodes(decorator, values):
    """The mark expressions given to the cases of a ``parametrize`` decorator
    (``pytest.param(..., marks=...)``), its cases read through a module-level
    name where it takes one."""
    roots = [decorator]
    roots += [values[n.id] for n in ast.walk(decorator) if isinstance(n, ast.Name) and n.id in values]
    nodes = []
    for root in roots:
        for node in ast.walk(root):
            if isinstance(node, ast.keyword) and node.arg == "marks":
                nodes += node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
    return nodes


def _case_marks(decorator, aliases, values):
    """The mark names given to the cases of a ``parametrize`` decorator."""
    names = set()
    for value in _case_mark_nodes(decorator, values):
        if isinstance(value, ast.Name) and value.id in aliases:
            names.add(aliases[value.id])
        elif name := _mark_name(value):
            names.add(name)
    return names


def _validates_calls(decorators, values):
    """The ``validates`` marks of a test: on the test (or its class) and on its
    parametrized cases, where a case declares the model it loads (#1808)."""
    case_marks = [m for d in decorators for m in _case_mark_nodes(d, values)]
    return [d for d in [*decorators, *case_marks] if _mark_name(d) == "validates"]


def _declaration(call):
    """The models, ``source``, ``against`` and ``parameters`` of a ``validates``
    mark, or an error."""
    if not isinstance(call, ast.Call):
        return None, "is not called with the models it validates"
    models = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if len(models) != len(call.args) or not models:
        return None, "must name its models as string literals"
    keywords = {k.arg: k.value for k in call.keywords}
    if set(keywords) != {"source", "against", "parameters"}:
        return None, "takes exactly the keywords source=, against= and parameters="
    values = {}
    for key, node in keywords.items():
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            return None, f"must give {key}= as a string literal"
        values[key] = node.value.strip()
    if not values["source"]:
        return None, "has an empty source="
    if values["against"] not in KINDS:
        return None, f"has against={values['against']!r}, not one of {sorted(KINDS)}"
    if values["parameters"] not in PARAMETER_SETS:
        choices = sorted(PARAMETER_SETS)
        return None, f"has parameters={values['parameters']!r}, not one of {choices}"
    return (models, values["source"], values["against"], values["parameters"]), None


def _tests(tree):
    """The test functions of a module with the marks of their enclosing class."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            yield node, []
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("test"):
                    yield item, node.decorator_list


def scan_source(source, label, shipped):
    """
    The ``validates`` declarations of one test module, and the problems with them.

    Parameters
    ----------
    source : str
        The module's text.
    label : str
        How a message names the module (its repository path).
    shipped : collection of str
        The shipped model names.

    Returns
    -------
    tuple of (list, list of str)
        ``(declarations, problems)``: each declaration is
        ``(test, models, source, against, parameters)`` for a mark with no problem.
    """
    tree = ast.parse(source)
    module_marks, aliases = _module_marks(tree)
    values = _module_values(tree)
    declarations, problems = [], []
    if "validates" in module_marks:
        problems.append(f"{label}: put the validates mark on each test, not on the module")
    for test, class_decorators in _tests(tree):
        decorators = class_decorators + test.decorator_list
        names = {_mark_name(d) for d in decorators} | module_marks
        calls = _validates_calls(decorators, values)
        if not calls:
            continue
        where = f"{label}::{test.name}"
        case_marks = set().union(*(_case_marks(d, aliases, values) for d in decorators))
        refused = []
        if "validation" not in names:
            refused.append(f"{where}: a validates mark on a test without the validation mark")
        if test.name.startswith(CALIBRATION_PREFIX):
            refused.append(f"{where}: a calibration check is not a validation")
        if "xfail" in names or "xfail" in case_marks:
            refused.append(f"{where}: a test that may fail (xfail) is not a validation")
        if refused:
            problems += refused
            continue
        for call in calls:
            declared, error = _declaration(call)
            if error:
                problems.append(f"{where}: the validates mark {error}")
                continue
            models = declared[0]
            unknown = sorted(set(models) - set(shipped))
            if unknown:
                problems.append(f"{where}: validates {unknown}, which are not shipped models")
                continue
            declarations.append((where, *declared))
    return declarations, problems


def scan_validation_marks(directory=VALIDATION_DIR, shipped=None):
    """The declarations and problems of every ``test_*.py`` in ``directory``.

    Returns
    -------
    tuple of (list, list of str)
        As :func:`scan_source`, over the directory's test modules in name order.
    """
    shipped = shipped_models() if shipped is None else shipped
    declarations, problems = [], []
    for path in sorted(Path(directory).glob("test_*.py")):
        found, wrong = scan_source(path.read_text(), path.relative_to(ROOT).as_posix(), shipped)
        declarations += found
        problems += wrong
    return declarations, problems


def undeclared_modules(directory=VALIDATION_DIR, root=ROOT):
    """
    The validation modules that declare nothing and are not calibration checks
    alone.

    Every module in ``tests/validation`` either declares what it validates
    (a ``validates`` mark on one of its tests, ``closed_form`` included), holds
    only calibration checks (``test_calibration_check_*``), or is listed, with
    the reason, as validating no shipped model (a plant unit against a
    benchmark, a generated model). So a new validation module cannot be added
    without saying what it validates.

    Parameters
    ----------
    directory : path-like
        The validation directory.
    root : path-like
        What the returned paths are relative to (the repository).

    Returns
    -------
    list of str
        Paths of such modules relative to ``root``, sorted.
    """
    found = []
    for path in sorted(Path(directory).glob("test_*.py")):
        tree = ast.parse(path.read_text())
        tests = [test for test, _ in _tests(tree)]
        values = _module_values(tree)
        declares = any(
            _validates_calls(class_decorators + test.decorator_list, values)
            for test, class_decorators in _tests(tree)
        )
        calibration_only = bool(tests) and all(
            t.name.startswith(CALIBRATION_PREFIX) for t in tests
        )
        if not (declares or calibration_only):
            found.append(path.relative_to(root).as_posix())
    return found


def evidence_levels(declarations, shipped):
    """
    Each shipped model's evidence level: the best measured ``against=`` among
    its declarations (:data:`MEASURED`), else :data:`BENCHMARK_ONLY` for a model
    counted through a benchmark alone, else :data:`NO_COMPARISON`.

    Parameters
    ----------
    declarations : list of tuple
        As :func:`scan_validation_marks` returns them.
    shipped : iterable of str
        The shipped model names.

    Returns
    -------
    dict of str to str
        Model name -> level, for every shipped model.
    """
    rank = {level: i for i, level in enumerate(LEVELS)}
    best = {}
    for _, models, _, against, _ in declarations:
        if against not in rank:
            continue
        for model in models:
            if model not in best or rank[against] < rank[best[model]]:
                best[model] = against
    levels = {}
    for model in shipped:
        level = best.get(model, NO_COMPARISON)
        levels[model] = BENCHMARK_ONLY if level == "benchmark" else level
    return levels


def uncompared_counts(declarations, shipped):
    """``aquakin/models/<name>.yaml -> 1`` for each shipped model no accepted
    declaration names (neither measured nor benchmark): the counts
    ``ratchet_problems`` compares."""
    levels = evidence_levels(declarations, shipped)
    return {f"aquakin/models/{m}.yaml": 1 for m, level in levels.items() if level == NO_COMPARISON}


def credited_models(model):
    """
    The shipped models a loaded model stands for: its own name and, for a file
    a test wrote with ``extends:``, the nearest shipped model in that chain.

    A test that varies an experimental condition of a shipped model (the
    titration's ionic strength) writes a small ``extends:`` file, and the model
    it runs is that shipped model. A shipped variant loaded by name
    (``asm1_ammonia_limitation``) stands only for itself, not for its base.

    Parameters
    ----------
    model : CompiledModel
        What a loader returned.

    Returns
    -------
    set of str
    """
    names = {model.name}
    source = model._aquakin_source
    if source is not None and source.kind == "file":
        shipped = [location for kind, location in source.bases if kind == "shipped"]
        names.update(shipped[:1])
    return names


class LoadRecorder:
    """
    Records which test module loaded each model, through the public loaders.

    ``install`` wraps ``load_model`` and ``load_model_from_file`` where callers
    reach them (``aquakin``, ``aquakin.schema`` and ``aquakin.schema.loader``).
    Each call returns the loader's own result and records the loaded model's
    name against every file of ``directory`` on the call stack, so a load in a
    module fixture or a helper the test calls is credited to the test's module.
    A call answered from the model cache is recorded too.
    """

    _NAMES = ("load_model", "load_model_from_file")

    def __init__(self, directory=VALIDATION_DIR):
        self.directory = Path(directory).resolve()
        self.loaded = {}
        self._originals = []

    def _record(self, name):
        for frame in inspect.stack(context=0):
            path = Path(frame.filename).resolve()
            if path.parent == self.directory:
                self.loaded.setdefault(path, set()).add(name)

    def _wrap(self, loader):
        def recorded(*args, **kwargs):
            model = loader(*args, **kwargs)
            for name in credited_models(model):
                self._record(name)
            return model

        recorded.__wrapped__ = loader
        return recorded

    def install(self):
        """Wrap the loaders; :meth:`uninstall` puts the originals back."""
        import aquakin
        import aquakin.schema
        import aquakin.schema.loader

        for module in (aquakin, aquakin.schema, aquakin.schema.loader):
            for name in self._NAMES:
                original = getattr(module, name)
                self._originals.append((module, name, original))
                setattr(module, name, self._wrap(original))
        return self

    def uninstall(self):
        """Restore the loaders :meth:`install` wrapped."""
        for module, name, original in reversed(self._originals):
            setattr(module, name, original)
        self._originals.clear()

    def loaded_by(self, path):
        """The model names loaded with ``path`` on the call stack."""
        return self.loaded.get(Path(path).resolve(), set())


def models_in(values):
    """The shipped models the compiled models among ``values`` stand for
    (:func:`credited_models`); other values are ignored."""
    from aquakin.core.model import CompiledModel

    names = set()
    for value in values:
        if isinstance(value, CompiledModel):
            names |= credited_models(value)
    return names


def unloaded_models(declared, used):
    """
    The declared models a test never used.

    Parameters
    ----------
    declared : iterable of str
        The models the test's ``validates`` mark names.
    used : collection of str
        The models its fixture values stand for (:func:`models_in`) and those a
        loader returned with its module on the call stack.

    Returns
    -------
    list of str
        The declared names not in ``used``, sorted.
    """
    return sorted(set(declared) - set(used))
