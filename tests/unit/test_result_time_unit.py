"""A result built from a solution keeps that solution's time unit.

Every result class with a time axis ``t`` reports its ``time_unit`` from a
``_requested_time_unit`` override, falling back to the model's (or the plant's)
unit when it is ``None``. A result built from another solution (a
:class:`~aquakin.plant.streams.StreamSeries` from :meth:`Plant.stream`, a
:class:`~aquakin.plant.results.PlantSolution` restored from saved results) has
to be given the override at construction: a class that does not declare it as
a field silently inherits the ``None`` default and reports the model's unit
instead (``Plant.stream`` and ``study/restore.py`` both did, #1426).

A reactor solve's own result is the exception: the solver sets the override on
the solution it just built, so the class need not declare the field, only stay
mutable.
"""

import dataclasses
import importlib
import inspect
import pkgutil

import pytest

#: The packages whose result classes are checked.
PACKAGES = ("aquakin.integrate", "aquakin.plant", "aquakin.study")

#: Reactor solves' own results, whose solver sets ``_requested_time_unit``
#: after constructing them.
SET_BY_SOLVER = {
    "aquakin.integrate.batch.BatchSolution",
    "aquakin.integrate.biofilm.BiofilmSolution",
    "aquakin.integrate.dispersed_flow.AxialFlowSolution",
    "aquakin.integrate.particle.TrackSolution",
}


def _time_axis_results() -> dict[str, type]:
    """Every dataclass in :data:`PACKAGES` with a ``t`` field and a ``time_unit``
    property, by qualified name."""
    found: dict[str, type] = {}
    for package in PACKAGES:
        root = importlib.import_module(package)
        for info in pkgutil.walk_packages(root.__path__, f"{package}."):
            module = importlib.import_module(info.name)
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if not dataclasses.is_dataclass(cls):
                    continue
                if "t" not in {f.name for f in dataclasses.fields(cls)}:
                    continue
                if isinstance(inspect.getattr_static(cls, "time_unit", None), property):
                    found[f"{cls.__module__}.{cls.__qualname__}"] = cls
    return found


RESULTS = _time_axis_results()


def test_the_scan_finds_the_known_results():
    """The discovery sees the classes the rule is about, so an empty scan
    cannot pass the checks below vacuously."""
    assert {
        "aquakin.plant.streams.StreamSeries",
        "aquakin.plant.results.PlantSolution",
    } | SET_BY_SOLVER <= set(RESULTS)


@pytest.mark.parametrize("name", sorted(set(RESULTS) - SET_BY_SOLVER))
def test_result_built_from_a_solution_declares_the_time_unit_field(name):
    fields = {f.name for f in dataclasses.fields(RESULTS[name])}
    assert "_requested_time_unit" in fields, (
        f"{name} has a time axis but no `_requested_time_unit` field, so a result "
        "built from a solution reports the model's time unit rather than the solution's."
    )


@pytest.mark.parametrize("name", sorted(SET_BY_SOLVER))
def test_solver_result_can_take_the_time_unit_after_construction(name):
    assert not RESULTS[name].__dataclass_params__.frozen
