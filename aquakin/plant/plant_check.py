"""The pre-solve check of a :class:`~aquakin.plant.plant.Plant`.

:func:`check` is bound onto :class:`Plant` as its ``check`` method (see
``plant.py``), so ``plant.check(...)`` is unchanged; its first argument keeps
the name ``self`` because it is the plant's method.
"""

from __future__ import annotations

from aquakin.plant import unlocated_switches
from aquakin.plant.dynamic_solve import check_inlet_schedules, check_volume_budget
from aquakin.plant.errors import UnitsError, WiringError
from aquakin.plant.layout import on_structure
from aquakin.plant.results import PlantCheck
from aquakin.plant.solids_check import solids_warnings
from aquakin.plant.state_checks import plant_warnings
from aquakin.plant.units_check import PlantUnitsReport, check_plant_units
from aquakin.plant.wiring import connection_model_errors, is_tap, wiring_errors


@on_structure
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
        when the unit audit finds an error, or :class:`WiringError` (one too)
        when a port is fed twice, an outlet feeds two units or a unit's model was
        replaced by one a connection cannot read, instead of only reporting it.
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
        wiring_errors=wiring_errors(self) + connection_model_errors(self),
        schedule_errors=check_volume_budget(self, t_span),
        inlet_flow_errors=check_inlet_schedules(self, t_span),
        warnings=[
            *plant_warnings(self),
            *solids_warnings(self),
            *unlocated_switches.unlocated_switch_warnings(self),
        ],
    )
    if raise_on_error and unfed:
        raise ValueError(
            f"Plant '{self.name}' has unfed input ports (no stream wired "
            f"in): {unfed}. Wire them with connect()/add_influent() before "
            f"solving."
        )
    if raise_on_error and result.wiring_errors:
        raise WiringError(result.wiring_errors[0])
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


def check_units(self, *, include_models: bool = True) -> PlantUnitsReport:
    """Audit the plant's declared units for consistency, before solving.

    The plant integrates every unit against one clock (:attr:`time_unit`),
    converting each model's rates, each influent's times and flows and the
    unit operations' built-in time constants to it, but it passes stream
    concentrations between units unconverted, so a concentration mismatch
    is silent. This compares the units the plant's parts *declare*:

    - on a plant created without ``time_unit`` (deprecated), every kinetic
      model's time unit (:attr:`CompiledModel.time_unit`), which must
      agree, and a warning for a model whose time unit cannot be inferred;
    - species whose concentration basis a unit's constants fix (e.g. a
      settler's ``g/m3`` settling parameters) against the model's units;
    - each model's rate-expression check (:meth:`CompiledModel.check_units`)
      and a ``T`` condition with no temperature unit, as warnings.

    Comparisons are scale-aware (``mg/L`` matches ``g/m3``; ``kg/m3`` does
    not). Blank or unparseable units are skipped. Models that disagree on a
    plant without ``time_unit`` also make :meth:`solve` raise
    :class:`UnitsError`; everything else here is reported, not raised.
    :meth:`check` includes this report.

    Parameters
    ----------
    include_models : bool, default True
        Also report each model's rate-expression findings as warnings.
        Each model gets the full check, at the defaults of
        :meth:`CompiledModel.check_units` (root and stoichiometry checks
        on, acknowledged findings left out): a plant audit runs every
        check, and a model's ``units_acknowledged:`` entries are how to
        silence a finding. For its other options, call
        ``model.check_units(...)`` on the model itself.

    Returns
    -------
    PlantUnitsReport
        ``errors`` / ``warnings`` lists of :class:`PlantUnitIssue`, ``ok``,
        the plant ``time_unit`` and a ``summary()``.

    Examples
    --------
    >>> plant = build_bsm2()
    >>> print(plant.check_units().summary())
    Plant units: OK (time unit: d)
    """
    return check_plant_units(self, include_models=include_models)
