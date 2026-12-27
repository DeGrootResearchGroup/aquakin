"""Reported quantities are read in fixed units, not from raw concentrations.

A stream's ``C`` is in the units its model declares, so code that sums it, or labels
it, must know that model's units; two of seven callers did not convert (#1988). Code
that reports a stream uses ``stream.reading(name)`` (g/m3) or ``.load(name)`` (kg/d),
and one species ``stream.C_named(name, units=...)``.

This module counts the raw reads, an attribute ``.C`` that is read, per file of
``aquakin/plant`` and ``aquakin/study``, as a ratchet like
``test_capability_probes.py``: a recorded count may only go down. A file that defines
a unit (a ``compute_outputs``) is left out: the solve works on the model's own numbers.
The check finds ``.C`` and nothing else. A function handed an array of concentrations
sums it unseen (``plant/balance.py`` has no ``.C``), so such a function takes the
weights that belong to the array's model.
"""

import ast
from pathlib import Path

from tests.ratchet import ratchet_problems

ROOT = Path(__file__).parents[2]

# File -> reads of a raw ``.C``: those that hand the array on with its model, carry it
# through the solve or write every species out. Lower an entry when you remove some;
# delete it at 0. Never raise one.
RECORDED = {
    "aquakin/plant/boundary_flux.py": 2,
    "aquakin/plant/bsm/evaluation.py": 2,
    "aquakin/plant/calibrate.py": 1,
    "aquakin/plant/colored.py": 2,
    "aquakin/plant/control_law.py": 1,
    "aquakin/plant/engine.py": 1,
    "aquakin/plant/flow_setpoint.py": 2,
    "aquakin/plant/identifiability.py": 1,
    "aquakin/plant/influent.py": 10,
    "aquakin/plant/metrics.py": 2,
    "aquakin/plant/performance.py": 1,
    "aquakin/plant/recycle.py": 5,
    "aquakin/plant/saved/writer.py": 2,
    "aquakin/plant/solids_check.py": 1,
    "aquakin/plant/spec.py": 2,
    "aquakin/plant/stream_reading.py": 1,
    "aquakin/plant/streams.py": 4,
    "aquakin/plant/wiring_pattern.py": 1,
    "aquakin/study/query.py": 1,
    "aquakin/study/reactor.py": 1,
    "aquakin/study/simulate.py": 2,
}


def raw_reads(source):
    """
    The lines of ``source`` that read an attribute ``.C``, in order.

    Returns
    -------
    list of int
        Empty for a module that defines a unit (a ``compute_outputs``).
    """
    nodes = list(ast.walk(ast.parse(source)))
    if any(isinstance(n, ast.FunctionDef) and n.name == "compute_outputs" for n in nodes):
        return []
    return sorted(
        n.lineno
        for n in nodes
        if isinstance(n, ast.Attribute) and n.attr == "C" and isinstance(n.ctx, ast.Load)
    )


def raw_read_counts(root=ROOT):
    """Package file (repository-relative) -> number of raw reads, nonzero only."""
    counts = {}
    for package in ("plant", "study"):
        for file in sorted((root / "aquakin" / package).rglob("*.py")):
            n = len(raw_reads(file.read_text()))
            if n:
                counts[file.relative_to(root).as_posix()] = n
    return counts


def _too_many(path, now, allowed):
    return (
        f"{path} reads a stream's raw concentrations (.C) {now} times, {now - allowed} more "
        f"than its recorded {allowed}. They are in the model's own units: read a reported "
        "quantity with stream.reading(name) or .load(name) (plant/readings.py), or one "
        "species with C_named(name, units=...)."
    )


def test_raw_concentration_reads_do_not_grow():
    problems = ratchet_problems(
        raw_read_counts(), RECORDED, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )
    assert not problems, "\n".join(problems)


# --- the check itself ---------------------------------------------------------

REPORT = """
total = stream.C @ weights
stream.C = total
named = stream.C_named("SNH")
C = solution.C[-1]
"""


def test_raw_reads_finds_reads_and_not_writes_or_named_reads():
    assert raw_reads(REPORT) == [2, 5]


def test_a_module_that_defines_a_unit_is_left_out():
    assert raw_reads(REPORT + "class Tank:\n    def compute_outputs(self): ...\n") == []


def test_a_new_read_is_refused_with_what_to_use():
    (problem,) = ratchet_problems(
        {"aquakin/plant/new.py": 1}, {}, table="RECORDED", too_many=_too_many
    )
    assert "stream.reading(name)" in problem
