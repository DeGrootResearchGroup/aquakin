"""Every public result that says whether it succeeded carries a check of its own.

A search's ``converged`` says that it stopped, and several wrong answers came back with it
(#2136). So a result class with such a flag has a ``check`` field
(:class:`aquakin.CheckReport`), set by a check apart from the search.

``RECORDED`` lists the classes that do not have one yet, as a ratchet: it may only shrink. A
new result that reports success gets a check instead of a row here.
"""

import dataclasses
import importlib
import pkgutil

import aquakin
from tests.ratchet import ratchet_problems

#: The names under which a result says that it succeeded.
FLAGS = {"converged", "success", "succeeded"}

# Result class -> 1: a success flag without a check. Delete a row when its class gets one; never
# add one.
RECORDED = {
    "aquakin.integrate.calibration.result.CalibrationResult": 1,
    "aquakin.integrate.design.OptimizeResult": 1,
    "aquakin.integrate.experiment_design.ExperimentDesignResult": 1,
    "aquakin.integrate.fit.FitResult": 1,
    # The kernels' own results: Plant.steady_state and the reactors check what they return.
    "aquakin.integrate.steady.ArclengthResult": 1,
    "aquakin.integrate.steady.ContinuationResult": 1,
    "aquakin.integrate.steady.PTCResult": 1,
    "aquakin.plant.sensitivity.SteadyStateDGSMResult": 1,
}


def _public_classes():
    """Every dataclass of the package whose name is public, by its full name."""
    found = {}
    for module in pkgutil.walk_packages(aquakin.__path__, "aquakin."):
        if module.name.endswith("__main__") or module.name.startswith("aquakin.mcp"):
            continue  # a program, and a server that needs an extra
        for name, value in vars(importlib.import_module(module.name)).items():
            if isinstance(value, type) and dataclasses.is_dataclass(value) and not name.startswith("_"):
                found[f"{value.__module__}.{value.__qualname__}"] = value
    return {name: cls for name, cls in found.items() if name.startswith("aquakin.")}


def _unchecked(classes):
    """Which of ``classes`` have a success flag, a field or a property, and no ``check`` field."""
    out = {}
    for name, cls in classes.items():
        fields = {f.name for f in dataclasses.fields(cls)}
        properties = {k for c in cls.__mro__ for k, v in vars(c).items() if isinstance(v, property)}
        if FLAGS & (fields | properties) and "check" not in fields:
            out[name] = 1
    return out


def test_a_result_that_reports_success_has_a_check():
    problems = ratchet_problems(
        _unchecked(_public_classes()), RECORDED, table="RECORDED in test_checked_results.py",
        too_many=lambda name, now, allowed: (
            f"{name} says whether it succeeded and has no `check`: give it a CheckReport from a "
            "check of the answer apart from the search (aquakin/integrate/checks.py)."
        ),
    )
    assert not problems, "\n".join(problems)


def test_the_list_sees_a_flag_and_a_check():
    """The walk finds the results it is about, and tells a checked one from one that is not."""
    classes = _public_classes()
    for name in ("plant.results.SteadyStateResult", "integrate.biofilm.BiofilmSolution",
                 "integrate.dispersed_flow.AxialFlowSolution"):
        assert f"aquakin.{name}" in classes

    @dataclasses.dataclass
    class Field:
        success: bool

    @dataclasses.dataclass
    class Property:
        status: str

        @property
        def converged(self):
            return self.status == "done"

    @dataclasses.dataclass
    class Checked(Field):
        check: object = None

    assert set(_unchecked({"field": Field, "property": Property, "checked": Checked})) == {"field", "property"}
