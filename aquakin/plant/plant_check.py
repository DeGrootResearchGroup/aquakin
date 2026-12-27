"""The pre-solve check of a :class:`~aquakin.plant.plant.Plant`.

:func:`check` is bound onto :class:`Plant` as its ``check`` method (see
``plant.py``), so ``plant.check(...)`` is unchanged; its first argument keeps
the name ``self`` because it is the plant's method.
"""

from __future__ import annotations

from aquakin.plant.dynamic_solve import check_inlet_schedules, check_volume_budget
from aquakin.plant.errors import UnitsError
from aquakin.plant.results import PlantCheck
from aquakin.plant.solids_check import solids_warnings
from aquakin.plant.unlocated_switches import unlocated_switch_warnings
from aquakin.plant.wiring import is_tap, wiring_errors


def check(
    self, *, raise_on_error: bool = False, t_span: tuple[float, float] | None = None
) -> PlantCheck:
    """Validate the plant before solving: wiring, declared units and schedules.

    Every unit input port must be fed by exactly one stream (an influent or
    another unit's output; an outlet feeds one, :mod:`aquakin.plant.wiring`); an **unfed** input port has no source, so the RHS
    sweep cannot resolve it and the solve fails. Output ports no unit takes
    the stream of (a sensor or controller that reads one does not take it) are
    reported too, but as information -- a terminal stream that
    leaves the plant (final effluent, wasted sludge, disposal cake, biogas)
    is legitimately unconsumed. The findings of :meth:`check_units` are
    included as well: its errors count as errors here, its warnings do not.
    So are the schedules :meth:`solve` refuses: the volume budget (an SBR
    schedule that overfills or empties its tank, from the default parameters
    and initial state) and the inlet flows (a batch-fed SBR whose influent
    does not follow its fill phases). A clarifier or separator that leaves out
    a particulate of its model, or counts its solids twice, is a warning.

    Parameters
    ----------
    raise_on_error : bool, optional
        If True, raise ``ValueError`` when any input port is unfed, an inlet
        does not follow its unit's flow schedule or a schedule leaves its tank, or :class:`UnitsError` (a ``ValueError``)
        when the unit audit finds an error, instead of only reporting it.
        Default False.
    t_span : (float, float), optional
        The span to check the volume budget and the inlet flows over, on the
        plant's clock: give the ``t_span`` you will solve, since a schedule
        that gains volume each cycle overfills only after some cycles, and an
        influent can leave the fill schedule only later in the run. Default
        one cycle of the longest schedule, from ``t = 0``.

    Returns
    -------
    PlantCheck
        ``unfed_ports`` (errors), ``dangling_outputs`` (info), ``recycles``
        (the detected back-edges), ``unit_issues`` (the unit audit),
        ``schedule_errors`` (the volume budget), ``inlet_flow_errors`` (the
        scheduled inlets), ``warnings`` (advice), with ``.ok`` (no error of any
        kind) and ``.summary()``.
    """
    self._finalize_topology()
    fed = {(c.to_unit, c.to_port) for c in self.connections}
    # A sensor or controller only reads the stream, which still leaves the plant there.
    consumed = {
        (c.from_unit, c.from_port)
        for c in self.connections
        if c.from_unit is not None and not is_tap(self, c.to_unit)
    }
    unfed, dangling = [], []
    for name in self._insertion_order:
        unit = self.units[name]
        for port in unit.input_ports:
            if (name, port) not in fed:
                unfed.append(f"{name}.{port}")
        for port in unit.output_ports:
            if (name, port) not in consumed:
                dangling.append(f"{name}.{port}")
    result = PlantCheck(
        unfed_ports=unfed,
        dangling_outputs=dangling,
        recycles=[f"{u}.{p}" for (u, p) in self._recycle_keys],
        unit_issues=self.check_units().issues,
        wiring_errors=wiring_errors(self),
        schedule_errors=check_volume_budget(self, t_span),
        inlet_flow_errors=check_inlet_schedules(self, t_span),
        warnings=[*solids_warnings(self), *unlocated_switch_warnings(self)],
    )
    if raise_on_error and unfed:
        raise ValueError(
            f"Plant '{self.name}' has unfed input ports (no stream wired "
            f"in): {unfed}. Wire them with connect()/add_influent() before "
            f"solving."
        )
    if raise_on_error and result.inlet_flow_errors:  # solve checks the inlets first
        raise ValueError(result.inlet_flow_errors[0])
    if raise_on_error and result.schedule_errors:
        raise ValueError(result.schedule_errors[0])
    if raise_on_error and result.unit_errors:
        raise UnitsError(
            f"Plant '{self.name}' has inconsistent units:\n"
            + "\n".join(f"  {i}" for i in result.unit_errors)
        )
    return result
