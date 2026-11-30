"""Capabilities are dispatched on a declared interface, not probed by name.

``CLAUDE.md``'s Engineering Standards: "A new per-unit capability is a
``runtime_checkable`` Protocol in ``plant/units.py``, detected with
``isinstance``; not a ``hasattr`` / ``getattr(unit, "x", None)`` probe, and
never a check for a private attribute of one unit class." A probe by name
breaks silently when the attribute is renamed: the probe answers "absent" and
the capability is skipped, where an ``isinstance`` against a Protocol fails
loudly in the tests that cover it.

This module counts the probes in the package, ``hasattr(obj, "name")`` and the
three-argument ``getattr(obj, "name", default)``, per file, as a ratchet like
``test_raises_match.py``: the recorded debt may only shrink. Not every probe
is a capability check (some read an optional attribute of a third-party
object), which is why existing ones are recorded rather than refused; a new
one is refused, and the fix is a Protocol (``plant/units.py``), a declared
attribute with a default, or, for a third-party object, ``isinstance`` against
its class. The two-argument ``getattr(obj, name)`` is a lookup, not a probe,
and is not counted.
"""

import ast
from pathlib import Path

from tests.ratchet import ratchet_problems

ROOT = Path(__file__).parents[2]

# Pre-existing debt: package file -> number of hasattr / getattr-with-default
# probes. Lower an entry when you fix some; delete it at 0. Never raise one.
RECORDED = {
    "aquakin/core/gases.py": 1,
    "aquakin/core/model.py": 11,
    "aquakin/core/registry.py": 1,
    "aquakin/core/stoich_resolve.py": 1,
    "aquakin/integrate/_cache.py": 3,
    "aquakin/integrate/_config.py": 1,
    "aquakin/integrate/_solution.py": 1,
    "aquakin/integrate/calibrate.py": 1,
    "aquakin/integrate/calibration/problem.py": 4,
    "aquakin/integrate/calibration/saved.py": 1,
    "aquakin/integrate/design.py": 1,
    "aquakin/integrate/discrimination.py": 2,
    "aquakin/integrate/experiment_design.py": 2,
    "aquakin/integrate/fisher.py": 2,
    "aquakin/integrate/identifiability.py": 1,
    "aquakin/integrate/scenarios.py": 1,
    "aquakin/plant/_flow_split.py": 1,
    "aquakin/plant/balance.py": 4,
    "aquakin/plant/bsm/bsm2.py": 3,
    "aquakin/plant/bsm/evaluation.py": 2,
    "aquakin/plant/calibrate.py": 1,
    "aquakin/plant/catalog.py": 4,
    "aquakin/plant/colored.py": 6,
    "aquakin/plant/control.py": 2,
    "aquakin/plant/design.py": 2,
    "aquakin/plant/disinfection.py": 1,
    "aquakin/plant/flow_setpoint.py": 1,
    "aquakin/plant/metrics.py": 4,
    "aquakin/plant/plant.py": 32,
    "aquakin/plant/primary_clarifier.py": 1,
    "aquakin/plant/results.py": 1,
    "aquakin/plant/signal_bus.py": 5,
    "aquakin/plant/spec.py": 3,
    "aquakin/plant/takacs.py": 2,
    "aquakin/plant/temperature.py": 4,
    "aquakin/plant/translators.py": 1,
    "aquakin/plant/units.py": 1,
    "aquakin/plant/units_check.py": 1,
    "aquakin/study/form.py": 1,
    "aquakin/utils/composition.py": 1,
    "aquakin/utils/latex.py": 1,
    "aquakin/utils/units.py": 2,
}


def probes(source):
    """
    The attribute probes in ``source``.

    Returns
    -------
    list of tuple of (int, str)
        ``(line number, attribute name)`` for each ``hasattr(obj, "name")`` and
        ``getattr(obj, "name", default)`` with a literal name, in line order.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        arity = {"hasattr": 2, "getattr": 3}.get(node.func.id)
        if arity is None or len(node.args) != arity:
            continue
        name = node.args[1]
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            found.append((node.lineno, name.value))
    return sorted(found)


def probe_counts(root=ROOT):
    """Package file (repository-relative) -> number of probes, nonzero only."""
    counts = {}
    for file in sorted((root / "aquakin").rglob("*.py")):
        n = len(probes(file.read_text()))
        if n:
            counts[file.relative_to(root).as_posix()] = n
    return counts


def _too_many(path, now, allowed):
    return (
        f"{path} has {now} hasattr / getattr-with-default probes, {now - allowed} "
        f"more than its recorded {allowed}. Dispatch on a runtime_checkable "
        "Protocol in plant/units.py with isinstance, or declare the attribute with "
        "a default (CLAUDE.md, 'Dispatch on a declared interface')."
    )


def probe_problems(counts, recorded):
    """Messages for files over their recorded count, or with a stale entry."""
    return ratchet_problems(
        counts, recorded, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )


# --- the check on this repository ---------------------------------------------


def test_attribute_probes_do_not_grow():
    problems = probe_problems(probe_counts(), RECORDED)
    assert not problems, "\n".join(problems)


# --- the check itself ---------------------------------------------------------

SAMPLE = """
if hasattr(unit, "signal_names"):
    pass
kla = getattr(unit, "_kla", None)
value = getattr(unit, name)
other = getattr(unit, "x")
dynamic = hasattr(unit, name)
"""


def test_probes_finds_hasattr_and_getattr_with_a_default():
    assert probes(SAMPLE) == [(2, "signal_names"), (4, "_kla")]


def test_probe_problems():
    counts = {"a.py": 2, "new.py": 1}
    recorded = {"a.py": 3}
    problems = probe_problems(counts, recorded)
    assert problems[0].startswith("a.py now has 2, below its recorded 3: set its entry to 2")
    assert problems[1].startswith("new.py has 1 hasattr / getattr-with-default probes")
    assert len(problems) == 2
