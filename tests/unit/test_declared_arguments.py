"""The numbers the public functions take and give declare what they are in.

:mod:`aquakin.utils.quantity` has the declarations. This module counts, per file, the
numbers a public function, method or result class annotates (``float``, ``int``, an
array) without one, as a ratchet like ``test_capability_probes.py``: a recorded count
may only go down.
"""

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

import aquakin
from aquakin.utils.quantity import InUnit, declarations
from aquakin.utils.unit_parse import parse_units
from tests.ratchet import ratchet_problems
from tests.unit_cases import CLASSES, public_calculations

ROOT = Path(__file__).parents[2]
PACKAGES = (aquakin, aquakin.plant, aquakin.study)
NUMBER = re.compile(r"\b(float|int|ArrayLike|ndarray)\b")

# File -> numbers of its public functions and classes that declare no unit. Lower an
# entry when you declare some; delete it at 0. Never raise one.
RECORDED = {
    "aquakin/core/conditions.py": 2,
    "aquakin/core/introspect.py": 6,
    "aquakin/core/model.py": 39,
    "aquakin/core/parameter_set.py": 1,
    "aquakin/core/petersen.py": 1,
    "aquakin/core/time_expr.py": 2,
    "aquakin/integrate/_config.py": 7,
    "aquakin/integrate/_solution.py": 6,
    "aquakin/integrate/batch.py": 11,
    "aquakin/integrate/biofilm.py": 22,
    "aquakin/integrate/calibrate.py": 4,
    "aquakin/integrate/calibration/config.py": 14,
    "aquakin/integrate/calibration/criteria.py": 9,
    "aquakin/integrate/calibration/result.py": 39,
    "aquakin/integrate/candidate_design.py": 17,
    "aquakin/integrate/cfd.py": 5,
    "aquakin/integrate/design.py": 11,
    "aquakin/integrate/discrete_adjoint.py": 30,
    "aquakin/integrate/discrimination.py": 4,
    "aquakin/integrate/dispersed_flow.py": 29,
    "aquakin/integrate/events.py": 16,
    "aquakin/integrate/experiment_design.py": 16,
    "aquakin/integrate/fisher.py": 12,
    "aquakin/integrate/fit.py": 8,
    "aquakin/integrate/forward_sensitivity.py": 4,
    "aquakin/integrate/global_sensitivity.py": 12,
    "aquakin/integrate/identifiability.py": 14,
    "aquakin/integrate/monte_carlo.py": 7,
    "aquakin/integrate/particle.py": 10,
    "aquakin/integrate/pfr.py": 7,
    "aquakin/integrate/profile.py": 14,
    "aquakin/integrate/scenarios.py": 3,
    "aquakin/integrate/sensitivity.py": 9,
    "aquakin/integrate/steady.py": 20,
    "aquakin/integrate/variance_sensitivity.py": 18,
    "aquakin/plant/a2o.py": 11,
    "aquakin/plant/activated_sludge.py": 1,
    "aquakin/plant/adjoint_trajectory.py": 9,
    "aquakin/plant/balance.py": 1,
    "aquakin/plant/calibrate.py": 4,
    "aquakin/plant/charts.py": 2,
    "aquakin/plant/cstr.py": 1,
    "aquakin/plant/delay.py": 1,
    "aquakin/plant/digester.py": 1,
    "aquakin/plant/dosing.py": 1,
    "aquakin/plant/dynamic_solve.py": 6,
    "aquakin/plant/flow_setpoint.py": 2,
    "aquakin/plant/headspace.py": 1,
    "aquakin/plant/identifiability.py": 11,
    "aquakin/plant/ifas.py": 6,
    "aquakin/plant/influent.py": 13,
    "aquakin/plant/interfaces.py": 32,
    "aquakin/plant/layout.py": 3,
    "aquakin/plant/mbr.py": 1,
    "aquakin/plant/measures.py": 4,
    "aquakin/plant/noise.py": 2,
    "aquakin/plant/performance.py": 13,
    "aquakin/plant/plant.py": 25,
    "aquakin/plant/plant_check.py": 1,
    "aquakin/plant/recorded_signal.py": 2,
    "aquakin/plant/results.py": 13,
    "aquakin/plant/saved/folder.py": 2,
    "aquakin/plant/sbr.py": 11,
    "aquakin/plant/schedule.py": 2,
    "aquakin/plant/sensitivity.py": 18,
    "aquakin/plant/sensitivity_settings.py": 5,
    "aquakin/plant/settling.py": 2,
    "aquakin/plant/steady_solve.py": 20,
    "aquakin/plant/storage.py": 1,
    "aquakin/plant/streams.py": 10,
    "aquakin/plant/units.py": 2,
    "aquakin/progress.py": 2,
    "aquakin/study/query.py": 2,
    "aquakin/utils/balance.py": 8,
    "aquakin/utils/composition.py": 1,
    "aquakin/utils/result_files.py": 1,
    "aquakin/utils/rtd.py": 2,
    "aquakin/utils/unit_convert.py": 2,
}


def _public():
    """Every public calculation and every public dataclass, by name."""
    methods = {cls.__name__: cls for cls in CLASSES}
    for name in public_calculations():
        owner, _, method = name.rpartition(".")
        if owner:
            yield name, getattr(methods[owner], method)
        else:
            yield name, next(getattr(p, name) for p in PACKAGES if hasattr(p, name))
    for package in PACKAGES:
        for name in package.__all__:
            thing = getattr(package, name)
            if inspect.isclass(thing) and dataclasses.is_dataclass(thing):
                yield name, thing


#: name -> (the file it is written in, the declaration of each of its annotated numbers).
PUBLIC = {
    name: (
        Path(inspect.getsourcefile(inspect.unwrap(thing))).relative_to(ROOT).as_posix(),
        {
            argument: unit
            for argument, (base, unit) in declarations(thing).items()
            if unit is not None or NUMBER.search(base)
        },
    )
    for name, thing in _public()
}


def _undeclared():
    counts = {}
    for file, units in PUBLIC.values():
        counts[file] = counts.get(file, 0) + sum(unit is None for unit in units.values())
    return {file: n for file, n in counts.items() if n}


def _too_many(path, now, allowed):
    names = [
        f"{name}({argument})"
        for name, (file, units) in PUBLIC.items()
        if file == path
        for argument, unit in units.items()
        if unit is None
    ]
    return (
        f"{path} has {now} public numbers without a declared unit, {now - allowed} more than "
        f"its recorded {allowed}: annotate the new one from aquakin.utils.quantity. All of "
        f"them: {', '.join(names)}"
    )


def test_public_numbers_without_a_unit_do_not_grow():
    problems = ratchet_problems(
        _undeclared(), RECORDED, table=f"RECORDED in {Path(__file__).name}", too_many=_too_many
    )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "name, argument, text",
    [
        (name, argument, unit.text)
        for name, (_, units) in PUBLIC.items()
        for argument, unit in units.items()
        if isinstance(unit, InUnit)
    ],
)
def test_a_declared_unit_can_be_read(name, argument, text):
    """Braces hold the clock, an argument beside it, or the currency of a cost."""
    for placeholder in re.findall(r"\{(\w+)\}", text):
        thing = dict(_public())[name]
        beside = set(inspect.signature(thing).parameters) | {"clock", "currency"}
        assert placeholder in beside, f"{name}: {{{placeholder}}} is no argument beside it"
    kinds = {"clock": "d", "time_unit": "d", "currency": "1"}
    plain = re.sub(r"\{(\w+)\}", lambda m: kinds.get(m[1], "g/m3"), text)
    # Methane and CO2 equivalents name what is weighed, and a cost is per year: the unit
    # reader has no symbol for them.
    plain = re.sub(r"_(CH4|CO2e)\b", "", plain).replace("/yr", "/d")
    assert parse_units(plain) is not None, f"{name}({argument}): {text!r}"
