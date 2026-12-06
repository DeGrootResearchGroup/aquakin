"""The mass balance of a simulation study's run, from its saved results.

:func:`study_mass_balance` rebuilds the run from the unit states it saved
(:func:`~aquakin.study.rebuild.rebuild_run`) and closes it with
:meth:`Plant.mass_balance`, so no solve runs; the editor and the assistant's
``mass_balance`` tool both read it.
"""

from __future__ import annotations

from aquakin.study.common import RESULTS, StudyError
from aquakin.study.rebuild import rebuild_run
from aquakin.study.study import _folder, load_study

__all__ = ["BALANCE_RTOL", "study_mass_balance"]

#: The relative imbalance within which a component counts as closed (the
#: default of :meth:`~aquakin.plant.balance.MassBalance.closed`).
BALANCE_RTOL = 1.0e-2


def study_mass_balance(path, components=("COD", "N", "P"), *, scenario: str | None = None) -> dict:
    """The closure of each conserved component over a simulation study's run.

    The run is rebuilt from the unit states it saved, so no solve runs. The
    flows in and out are integrated over the saved times (trapezoids), so a
    coarse save grid leaves an imbalance of its own: save more often to tell it
    from a model that does not conserve mass.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder: a simulation in time that saved every unit's state
        (``states: all``), and is fresh.
    components : sequence of str, optional
        The components to balance (default ``("COD", "N", "P")``); a model that
        does not carry one contributes nothing to it.
    scenario : str, optional
        For a scenarios study, the scenario whose run is balanced.

    Returns
    -------
    dict
        ``window`` (the first and last saved times), ``time_unit``,
        ``rtol`` (:data:`BALANCE_RTOL`), ``closed`` (every component within
        it), ``influents`` and ``outlets`` (the boundary streams),
        ``gas_detail`` (``{term: g}``, the gas terms' parts), and
        ``components``: per component, in canonical grams over the window,
        ``inflow``, ``outflow``, ``gas``, ``accumulation``, ``imbalance``
        (``inflow - outflow - gas - accumulation``), ``relative_imbalance``
        (as a fraction of the largest flow), ``closed``, ``notes`` (why
        a unit's inventory is an estimate), and the three totals by where
        they happen: ``inflow_by_source`` (``{influent or dosing unit: g}``),
        ``outflow_by_outlet`` (``{"unit.port": g}``) and
        ``accumulation_by_unit`` (``{unit: g}``), each summing to its total.

    Raises
    ------
    StudyError
        If the study has no results, or its run cannot be rebuilt: it is not
        a simulation in time, did not save every unit's state, or is not fresh.

    Examples
    --------
    >>> study_mass_balance("project/studies/week")["closed"]  # doctest: +SKIP
    True
    """
    folder = _folder(path)
    study = load_study(folder)
    if not (folder / RESULTS).is_dir():
        raise StudyError(f"study {folder.name} has no results; run it first")
    run = rebuild_run(folder, study, "mass balance", "it is computed", "balance it", scenario)
    mb = run.plant.mass_balance(run.solution, components=tuple(components), params=run.params)
    return {
        "window": list(mb.window),
        "time_unit": run.time_unit,
        "rtol": BALANCE_RTOL,
        "closed": mb.closed(BALANCE_RTOL),
        "influents": list(mb.influent_ports),
        "outlets": list(mb.effluent_ports),
        "gas_detail": _grams(mb.gas_detail),
        "components": {
            name: {
                "inflow": c.inflow,
                "outflow": c.outflow,
                "gas": c.gas,
                "accumulation": c.accumulation,
                "imbalance": c.imbalance,
                "relative_imbalance": c.relative_imbalance,
                "closed": abs(c.relative_imbalance) <= BALANCE_RTOL,
                "notes": list(c.notes),
                "inflow_by_source": _grams(c.inflow_by_source),
                "outflow_by_outlet": _grams(c.outflow_by_outlet),
                "accumulation_by_unit": _grams(c.accumulation_by_unit),
            }
            for name, c in mb.components.items()
        },
    }


def _grams(by_name: dict) -> dict[str, float]:
    """``{name: g}`` with plain floats, for a JSON reply."""
    return {name: float(g) for name, g in by_name.items()}
