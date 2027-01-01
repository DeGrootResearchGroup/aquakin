"""Plant result objects.

The records :class:`~aquakin.plant.plant.Plant` *returns*, split out of
``plant.py`` so the plant module is behaviour and these are the plain data it
hands back:

- :class:`PlantCheck` -- a pre-solve wiring report (:meth:`Plant.check`).
- :class:`PlantSolution` -- the result of :meth:`Plant.solve` (carries the plant
  for its accessor methods).
- :class:`SteadyStateResult` -- the result of :meth:`Plant.steady_state` /
  :meth:`Plant.run_to_steady_state`.

They are re-exported from ``aquakin.plant.plant`` for backward compatibility, so
``from aquakin.plant.plant import PlantSolution`` keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.charts import Axis, draw
from aquakin.core.hints import did_you_mean
from aquakin.integrate._solution import (
    name_list,
    requested_units,
    species_chart,
    species_columns,
    species_in_unit,
)
from aquakin.integrate.checks import CheckReport
from aquakin.plant.errors import UnknownUnitError
from aquakin.plant.saved.folder import save_solution
from aquakin.plant.units import stream_model, unit_model

if TYPE_CHECKING:
    from aquakin.integrate.events import SegmentEnds
    from aquakin.plant.boundary_flux import BoundaryFlux
    from aquakin.plant.compiled import CompiledPlant
    from aquakin.plant.plant import Plant


@dataclass
class PlantCheck:
    """Result of :meth:`Plant.check` -- a pre-solve wiring report.

    Attributes
    ----------
    unfed_ports : list[str]
        ``"unit.port"`` input ports with no stream wired into them. These are
        **errors**: the RHS sweep has no source for them, so the solve fails.
    dangling_outputs : list[str]
        ``"unit.port"`` output ports whose stream no unit takes (a sensor or
        controller only reads it). Usually benign
        -- a terminal stream that leaves the plant (final effluent, wasted
        sludge, disposal cake, biogas) -- so they are reported for information,
        not flagged as errors.
    recycles : list[str]
        ``"unit.port"`` recycle (back-edge) source ports the topological sort
        detected, for visibility into how the graph was cut.
    unit_issues : list[PlantUnitIssue]
        The findings of :meth:`Plant.check_units`. Its ``"error"`` entries
        (:attr:`unit_errors`) are errors here too; its warnings are advisory.
    wiring_errors : list[str]
        Input ports fed by more than one stream and outlets feeding more than
        one material inlet (:mod:`aquakin.plant.wiring`). **Errors**: one
        stream would replace the other, or an outlet's flow would be counted
        twice. :meth:`Plant.connect` refuses both, so only connections made
        another way reach this list.
    schedule_errors : list[str]
        Units whose flow schedule takes the volume outside the tank (an SBR
        that overfills or runs dry), one message each. **Errors**:
        :meth:`Plant.solve` refuses the same schedule over the same span.
    inlet_flow_errors : list[str]
        Units whose inlet does not follow the flow schedule they declare (a
        batch-fed SBR given flow outside its fill phases, or the wrong flow in
        them), one message each. **Errors**: :meth:`Plant.solve` refuses the
        same inlets over the same span.
    warnings : list[str]
        What a solve would warn about that can be told without solving (rate
        constants read at another temperature than they hold at, a digester far from
        the temperature its kinetics hold at, a feed far from the design
        flow, a concentration that is too high to be real, a stream passed between two
        models that give its species different contents), and findings that make a
        figure wrong without stopping a solve: suspended solids missing from the
        plant's TSS, a clarifier or separator that leaves out a particulate of its
        model, or counts the model's solids state together with its parts
        (:mod:`aquakin.plant.solids_check`). Not errors:
        they leave :attr:`ok` as it is.
    """

    unfed_ports: list = field(default_factory=list)
    dangling_outputs: list = field(default_factory=list)
    recycles: list = field(default_factory=list)
    unit_issues: list = field(default_factory=list)
    wiring_errors: list = field(default_factory=list)
    schedule_errors: list = field(default_factory=list)
    inlet_flow_errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def unit_errors(self) -> list:
        """The ``"error"`` findings of the unit audit."""
        return [i for i in self.unit_issues if i.severity == "error"]

    @property
    def ok(self) -> bool:
        """True when no input port is unfed, the wiring has no port fed twice
        or outlet consumed twice, the unit audit found no error, no schedule
        leaves its tank and every scheduled inlet follows its schedule (a
        dangling output or a unit warning is not an error)."""
        return not (
            self.unfed_ports
            or self.wiring_errors
            or self.unit_errors
            or self.schedule_errors
            or self.inlet_flow_errors
        )

    def summary(self) -> str:
        """A short human-readable report."""
        lines = [f"Plant check: {'OK' if self.ok else 'PROBLEMS'}"]
        if self.unfed_ports:
            lines.append(f"  unfed input ports (errors): {self.unfed_ports}")
        for problem in self.wiring_errors:
            lines.append(f"  wiring (error): {problem}")
        if self.dangling_outputs:
            lines.append(f"  unconsumed outputs (info): {self.dangling_outputs}")
        if self.recycles:
            lines.append(f"  recycle edges: {self.recycles}")
        for issue in self.unit_errors:
            lines.append(f"  units (error): [{issue.where}] {issue.detail}")
        for problem in self.schedule_errors:
            lines.append(f"  volume budget (error): {problem}")
        for problem in self.inlet_flow_errors:
            lines.append(f"  inlet flow (error): {problem}")
        for issue in self.unit_issues:
            if issue.severity != "error":
                lines.append(f"  units ({issue.severity}): [{issue.where}] {issue.detail}")
        for message in self.warnings:
            lines.append(f"  warning: {message}")
        return "\n".join(lines)


@runtime_checkable
class _Editable(Protocol):
    """A plant that can still change, and is compiled for a solution to hold."""

    def compile(self) -> Any: ...


def _state_columns(plant, name: str, sub, units):
    """The columns of a table of one unit's state ``sub`` and their units.

    Its species when the state is their concentrations; otherwise the entries
    of the unit's declared layout, since a layer's solids or a delay's load is
    not a concentration of the species at the same position.
    """
    unit = plant.units[name]
    model = unit_model(unit)
    if model is not None and plant._is_concentration_unit(unit):
        return species_columns(model, sub, units)
    if sub.shape[1] == 0 and unit.output_ports:
        raise KeyError(
            f"Unit '{name}' holds no state to tabulate; read it as a stream with "
            f"plant.stream(sol, '{name}.{unit.output_ports[0]}')."
        )
    if units is not None:
        why = "has no model" if model is None else "holds no species concentrations"
        raise ValueError(
            f"Unit '{name}' {why}, so its state columns have no "
            f"species units to convert; leave units=None."
        )
    layout = unit.state_layout()
    columns = [(entry, sub[:, j]) for j, entry in enumerate(layout.names)]
    return columns, dict(zip(layout.names, layout.units(plant.time_unit), strict=True))


@dataclass
class PlantSolution:
    """Result of :meth:`Plant.solve`.

    Holds the integrated unit **states** (:attr:`state`), not the inter-unit
    streams: the plant integrates states only, so an effluent / recycle stream is
    *reconstructed on demand* from the saved states via :meth:`stream` (the whole
    sweep is reconstructed once and cached on the solution). Per-unit
    concentrations are read directly with :meth:`C_named` / :meth:`unit_state`.

    Attributes
    ----------
    t : jnp.ndarray
        Save times, shape ``(n_t,)``.
    state : jnp.ndarray
        Full plant state, shape ``(n_t, total_state_size)``. This is the raw
        integrated state. Where a unit's model sets ``clip_negative_states``
        (on by default for ASM1, so the activated-sludge reactors in BSM1/BSM2),
        entries may be **small transient negatives** -- the ``max(x, 0)`` clamp
        is applied only when evaluating that unit's reaction rates, not to the
        saved state. A normal numerical transient, not a solver/model error;
        clip with ``jnp.maximum(state, 0.0)`` for display if needed.
    plant : CompiledPlant
        The plant this solution is read with: the compiled plant that was
        solved, so an edit of the plant it came from changes nothing read from
        here (:mod:`aquakin.plant.solved_plant`). A ``Plant`` given instead is
        compiled as it stands.
    events_log : list of (float, str), optional
        When the solve used ``events=``, the fired events in order as
        ``(time, name)``. ``None`` for a plain solve.
    _requested_time_unit : str, optional
        The unit :attr:`t` was rescaled into when :meth:`Plant.solve` was called
        with an explicit ``time_unit=``, or ``None`` for the plant's native unit.
        Backs the :attr:`time_unit` property; a declared field (rather than an
        attribute set after construction) so it participates in ``repr``/``eq``.
    params : jnp.ndarray, optional
        The full parameter vector the solve ran with, ``(n_params,)``. What is
        read from the solution (its streams, an evaluation, a save) is read at
        it: an omitted ``params`` takes it and another one is refused
        (:func:`~aquakin.plant.solution_parameters.solution_parameters`).
        ``None`` for a solution built by hand, which then needs ``params``.
    boundary_flux : BoundaryFlux, optional
        With ``Plant.solve(balance=True)``, what crossed the plant's boundary
        from the solve's start to each saved time, integrated on the solver's
        own steps (:class:`~aquakin.plant.boundary_flux.BoundaryFlux`);
        :meth:`Plant.mass_balance` reads it. ``None`` otherwise.
    switch_states : SegmentEnds, optional
        The state at each time the solve stopped at for an event or an SBR's
        phase switch (:class:`~aquakin.integrate.events.SegmentEnds`, in native
        time), whatever ``t_eval`` holds. What averages the solution over time
        reads it there (:mod:`aquakin.plant.phase_switches`). ``None`` for a
        solve without either, and for a solution not made by a solve.
    _design : dict, optional
        The influent override the states were solved under
        (:func:`~aquakin.plant.sensitivity.operating_design`), which the stream reconstruction applies
        too. Set by the forward sensitivity to operating scales and by
        ``steady_state(design=...)``; ``None``, the influents as recorded, on every
        other solution.
    """

    t: jnp.ndarray
    state: jnp.ndarray
    plant: Plant | CompiledPlant
    events_log: list | None = None
    _requested_time_unit: str | None = None
    params: jnp.ndarray | None = None
    boundary_flux: BoundaryFlux | None = None
    switch_states: SegmentEnds | None = None
    _design: dict | None = None

    def __post_init__(self) -> None:
        if isinstance(self.plant, _Editable):
            self.plant = self.plant.compile()

    @property
    def time_unit(self) -> str | None:
        """The time unit of :attr:`t` (``"s"``, ``"d"``, ... or ``None``).

        The plant's native unit (:attr:`Plant.time_unit`), or the ``time_unit=``
        passed to :meth:`Plant.solve` when the times were reported in that unit.
        """
        override = self._requested_time_unit
        return override if override is not None else self.plant.time_unit

    @property
    def t_native(self) -> jnp.ndarray:
        """The save times in the plant's native time unit, shape ``(n_t,)``.

        Equal to :attr:`t` unless :meth:`Plant.solve` was called with a
        ``time_unit=`` override, in which case :attr:`t` is reported in that unit
        while this gives the times the solver actually used. Influent series,
        control signals and stream flows (``m³`` per native time unit) are all
        defined against native time, so anything that samples the influent or
        integrates a flow over the window must use these times.
        """
        from aquakin.integrate._common import native_time_factor

        factor = native_time_factor(self.plant.time_unit, self._requested_time_unit)
        if factor == 1.0:
            return self.t
        return jnp.asarray(self.t) * factor

    @property
    def final_state(self) -> jnp.ndarray:
        """The full plant state at the last save time, shape ``(total_state_size,)``.

        The last row of :attr:`state`. Pass it to :meth:`Plant.states_by_unit`
        to read per-unit pieces without a trailing ``[-1]`` index on a 2-D
        trajectory.
        """
        return self.state[-1]

    def unit_state(self, unit_name: str) -> jnp.ndarray:
        """Return the trajectory of one unit's state, shape
        ``(n_t, unit.state_size)``. See ``plant.list_units()`` for the names."""
        layout = self.plant._state_layout
        if unit_name not in layout:
            suffix = did_you_mean(unit_name, list(layout))
            raise UnknownUnitError(
                f"Unknown unit '{unit_name}'. Units (see plant.list_units()): "
                f"{list(layout)}.{suffix}"
            )
        start, size = layout[unit_name]
        return self.state[:, start : start + size]

    def available_streams(self) -> list[str]:
        """The ``"unit.port"`` output endpoints :meth:`Plant.stream` accepts
        (a convenience alias for ``plant.list_ports()``)."""
        return self.plant.list_ports()

    def stream(self, endpoint: str, params: jnp.ndarray | None = None):
        """Reconstruct one output stream's trajectory -- ``sol.stream("effluent")``.

        A convenience for ``plant.stream(sol, endpoint, params)`` (the plant is
        carried on the solution), read at the parameters the solution was
        solved with when ``params`` is omitted. **Inter-unit streams are not stored** -- the
        plant integrates unit states, so the effluent/recycle streams are
        recomputed from the saved states; the whole sweep is reconstructed once
        and cached on this solution, so repeated calls for different ports are
        cheap. ``endpoint`` is a semantic name (``"effluent"``, ``"ras"``, ...) or
        a ``"unit.port"`` (see :meth:`available_streams` / ``plant.list_streams``).

        A digester's headspace gas (``S_gas_*``) is 0 in its effluent, which is the
        liquid: read it with ``sol.C_named("digester", "S_gas_ch4")``.
        """
        return self.plant.stream(self, endpoint, params)

    def C_named(self, unit_name: str, species: str, *, units: str | None = None) -> jnp.ndarray:
        """Return a single species' trajectory in a single unit.

        Only valid for units whose state leads with a concentration vector in
        the unit's model (CSTRs, the digesters, well-mixed tanks such as the
        primary clarifier, storage, MBR and SBR, and an IFAS tank's bulk liquid). See ``plant.list_units()`` /
        ``plant.list_species(unit)`` for the valid names. ``units`` (e.g.
        ``"mg/L"``) returns it in that unit instead of the one the unit's model
        declares; only the scale changes, so a unit of another quantity raises
        ``ValueError``.
        """
        unit = self.plant._unit_or_raise(unit_name)
        if not self.plant._is_concentration_unit(unit):
            indexable = [
                n
                for n in self.plant.list_units()
                if self.plant._is_concentration_unit(self.plant.units[n])
            ]
            raise KeyError(
                f"Unit '{unit_name}' state is not a concentration vector, so it "
                f"cannot be indexed by species (read it as a stream with "
                f"plant.stream(sol, '{unit_name}.<port>') instead). "
                f"Concentration units: {indexable}."
            )
        model = stream_model(unit, unit_name, "be read by species")
        if species not in model.species_index:
            suffix = did_you_mean(species, model.species)
            raise KeyError(
                f"Unknown species '{species}' in unit '{unit_name}'. Species "
                f"(see plant.list_species('{unit_name}')): "
                f"{list(model.species)}.{suffix}"
            )
        idx = model.species_index[species]
        return species_in_unit(model, species, self.unit_state(unit_name)[:, idx], units)

    def C_named_many(self, unit_name: str, species, *, units=None) -> dict[str, jnp.ndarray]:
        """Trajectories of several species in one unit, as ``{name: array}``.

        The multi-species companion to :meth:`C_named` -- read a handful of a
        unit's species in one call (``sol.C_named_many("tank5", ["SNH", "SNO"])``)
        instead of a slice each. ``species`` may be a single name (a bare string
        is one name, giving the same one-entry dict as a one-element list). An
        unknown unit/species raises the same hinted ``KeyError`` :meth:`C_named`
        gives. ``units`` is one unit for every species read, or ``{species:
        unit}`` for some of them (the rest stay in the model's units).
        """
        names = name_list(species)
        want = requested_units(names, units)
        return {sp: self.C_named(unit_name, sp, units=want.get(sp)) for sp in names}

    def final_named(self, unit_name: str, species=None, *, units=None) -> dict[str, float]:
        """Values at the **last** save time for one unit, as ``{name: float}``.

        The reporting shortcut for a steady-state value: instead of
        ``float(sol.C_named("tank5", "SNH")[-1])`` per species,
        ``sol.final_named("tank5", ["SNH", "SNO"])`` returns them in one dict.
        A single string is one name (``final_named("tank5", "SNH")`` equals
        ``final_named("tank5", ["SNH"])``). With ``species=None`` (default)
        every species of the unit's model is returned (see
        :meth:`Plant.list_species`). Values are plain Python floats
        (a post-processing read on an already-solved solution -- use
        ``C_named(unit, sp)[-1]`` if you need a differentiable last value).
        ``units`` is as for :meth:`C_named_many`.
        """
        names = self.plant.list_species(unit_name) if species is None else name_list(species)
        want = requested_units(names, units)
        return {sp: float(self.C_named(unit_name, sp, units=want.get(sp))[-1]) for sp in names}

    def plot(self, unit_name: str, species=None, *, ax=None, **kwargs):
        """Plot one unit's species trajectories over time.

        The plant analogue of ``BatchSolution.plot``: a thin matplotlib wrapper
        so ``sol.plot("tank5", "SNH")`` needs no manual ``C_named`` / unit /
        axis-label boilerplate. The x-axis is labelled with the plant's time
        unit; a single-species plot labels the y-axis with that species' units.

        Parameters
        ----------
        unit_name : str
            A concentration-vector unit (see :meth:`Plant.list_species`).
        species : str or iterable of str, optional
            Species to plot; a single name, an iterable (legended), or ``None``
            for every species of the unit's model.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on; a new one is created if omitted.
        **kwargs
            Forwarded to ``ax.plot``.

        Returns
        -------
        matplotlib.axes.Axes

        Raises
        ------
        ImportError
            If matplotlib is not installed (``pip install aquakin[plot]``).
        KeyError
            For an unknown unit / species, or a non-concentration unit (hinted).
        """
        unit = self.plant._unit_or_raise(unit_name)
        names = self.plant.list_species(unit_name) if species is None else name_list(species)
        series = {sp: self.C_named(unit_name, sp) for sp in names}
        spec = species_chart(
            self.t,
            series,
            x_axis=Axis("time", self.time_unit or "", "t"),
            units_of=stream_model(unit, unit_name, "be charted").units_of,
            ylabel=f"{unit_name} concentration",
        )
        return draw(spec, ax, **kwargs)

    def to_dataframe(self, unit: str, *, units_in_columns: bool = False, units=None):
        """Return one unit's state trajectory as a pandas ``DataFrame``.

        The plant integrates a heterogeneous flat state across many units, so a
        single whole-plant table is not meaningful; pick one unit. For a unit
        whose state is its concentrations (see :meth:`Plant.list_species`) the
        columns are its species; what the state holds after them (a storage tank's
        volume, a film's layers, a headspace's gas) is left out, and is read with
        :meth:`unit_state` and ``plant.state_names()``. For any other
        (a layered clarifier, a hydraulic delay, a chlorine contact tank, a
        controller) they are the entries ``plant.state_names()`` lists, each in
        its own unit.

        Parameters
        ----------
        unit : str
            Name of the unit whose trajectory to tabulate.
        units_in_columns : bool, optional
            If ``True``, append ``" [unit]"`` to each column label; otherwise
            units are stored in ``df.attrs["units"]``.
        units : str or dict[str, str], optional
            Units to tabulate the species in, for a unit whose state is its
            concentrations: one for every species, or ``{species: unit}`` for
            some of them (the rest stay in the model's units). Converted
            as by :meth:`C_named`.

        Returns
        -------
        pandas.DataFrame
            Time-indexed (``t``), one row per save time.

        Raises
        ------
        KeyError
            If ``unit`` is not a unit of this plant, or has outlets and no state
            (a mixer, a splitter): read those as streams. A controller without a
            state gives a table without columns.
        ValueError
            If ``units`` is given for a unit whose state is not its
            concentrations.
        ImportError
            If pandas (an optional dependency) is not installed.
        """
        from aquakin.integrate._common import build_dataframe

        if unit not in self.plant.units:
            raise UnknownUnitError(f"Unknown unit '{unit}'. Available: {list(self.plant.units)}")
        columns, units = _state_columns(self.plant, unit, self.unit_state(unit), units)
        return build_dataframe(
            self.t,
            columns,
            index_name="t",
            units=units,
            units_in_columns=units_in_columns,
            index_units={"t": self.time_unit},
        )

    def to_csv(
        self, path_or_buf=None, *, unit: str, units_in_columns: bool = True, units=None, **kwargs
    ):
        """Write one unit's trajectory to CSV (delegates to :meth:`to_dataframe`).

        ``unit`` is required (the plant state is per-unit). ``units_in_columns``
        defaults to ``True`` so the file is self-describing; ``units`` picks the
        units to write the species in. Extra keyword arguments are forwarded to
        ``pandas.DataFrame.to_csv``.
        """
        df = self.to_dataframe(unit, units_in_columns=units_in_columns, units=units)
        return df.to_csv(path_or_buf, **kwargs)

    def save(
        self,
        folder,
        *,
        params=None,
        streams=(),
        observables=(),
        states: str | list[str] = "all",
        boundaries: bool = True,
    ):
        """Save the solution to a folder, as a ``simulate`` study's run saves
        its results, to read back with :func:`aquakin.load_results`.

        The folder holds ``streams.csv`` (each stream saved whole,
        ``<stream>.<Q|T|species>``), ``measured.csv`` (the measured channels),
        ``states/<unit>.csv`` (each unit's state over time),
        ``final_state.yaml``, ``parameters.yaml``, and ``index.yaml`` and
        ``statistics.yaml`` (what each table holds, with units, and each
        series' statistics). Floats are written with ``repr``, so every number
        reads back exactly; the tables are CSV in the standard style.

        Parameters
        ----------
        folder : str or pathlib.Path
            The folder to write (created if needed). It must not hold saved
            results already.
        params : array-like, optional
            The parameter vector the solution was solved with: by default the
            one it holds (:attr:`params`). Streams and measured channels are
            computed with it, and ``parameters.yaml`` records it.
        streams : sequence of str, optional
            Streams to save whole, by name or ``"unit.port"``.
        observables : sequence of PlantObservable, optional
            Measured channels to save.
        states : "all", "none" or list of str, optional
            The units whose state over time is saved (default every unit).
        boundaries : bool, optional
            Also save the streams that leave the plant and the influents that
            enter it (default ``True``).

        Returns
        -------
        pathlib.Path
            The folder.

        Raises
        ------
        ResultsError
            If the folder already holds saved results, or ``states`` names a
            unit without a state.
        ValueError
            If ``params`` is not the vector the solution was solved with, or is
            omitted for a solution that holds none.

        Examples
        --------
        >>> sol = plant.solve((0.0, 14.0), t_eval=jnp.linspace(0, 14, 1345))  # doctest: +SKIP
        >>> sol.save("runs/week", streams=["effluent"])  # doctest: +SKIP
        >>> aquakin.load_results("runs/week").read("streams", stats=True)  # doctest: +SKIP
        """
        return save_solution(
            self,
            folder,
            params=params,
            streams=streams,
            observables=observables,
            states=states,
            boundaries=boundaries,
        )


class SteadyPoint:
    """What the solution of an algebraic steady state is made of, until it is read.

    Parameters
    ----------
    plant : CompiledPlant
        The plant that was solved.
    state : jnp.ndarray
        The state found, shape ``(total_state_size,)``.
    params : jnp.ndarray
        The full parameter vector it was found at, shape ``(n_params,)``.
    influent_time : float
        The time the influents were read at, in the plant's time unit.
    design : dict, optional
        The influent override it was found under (``steady_state(design=...)``).
    """

    def __init__(self, plant, state, params, influent_time: float, design: dict | None) -> None:
        self._made_of = (plant, state, params, influent_time)
        # A copy, so that a caller who changes the override for the next solve does
        # not change this one.
        self._design = jax.tree.map(
            lambda v: v.copy() if isinstance(v, np.ndarray) else v,
            design,
        )
        self._solution: PlantSolution | None = None

    def solution(self) -> PlantSolution:
        """The state as a solution of one saved time, made once."""
        if self._solution is None:
            plant, state, params, influent_time = self._made_of
            self._solution = PlantSolution(
                t=jnp.asarray([influent_time], dtype=float),
                state=state[None, :],
                plant=plant,
                params=params,
                _design=self._design,
            )
        return self._solution

    def __deepcopy__(self, memo: dict) -> SteadyPoint:
        """Itself: nothing it holds changes, and its plant is large."""
        return self

    def __reduce__(self):
        """Pickled as no solution: a plant's compiled functions cannot be pickled, and
        the result's numbers can."""
        return type(None), ()


class _SolutionWhenRead:
    """The :attr:`SteadyStateResult.solution` field: a :class:`SteadyPoint` set as its
    value is made into the solution when the field is read."""

    def __get__(self, result, owner=None):
        if result is None:  # read on the class, for the field's default
            return None
        held = result.__dict__["solution"]
        return held.solution() if isinstance(held, SteadyPoint) else held

    def __set__(self, result, value) -> None:
        result.__dict__["solution"] = value


#: Typed as the value it gives, not as the descriptor.
_SOLUTION_WHEN_READ: Any = _SolutionWhenRead()


@dataclass
class SteadyStateResult:
    """Result of :meth:`Plant.run_to_steady_state` or :meth:`Plant.steady_state`.

    Attributes
    ----------
    state : jnp.ndarray
        The steady-state (operating-point) state vector, shape
        ``(total_state_size,)``. Pass it to :meth:`Plant.states_by_unit` to read
        per-unit values, or as ``solve(y0=...)`` to start a dynamic run. From
        :meth:`steady_state` it carries the implicit-function-theorem parameter
        gradient (``jax.grad`` of a loss on it flows to the plant parameters).
    converged : bool or jnp.ndarray
        ``True`` if steady state was reached -- the dynamics died out before the
        ``max_time`` cap (forward) or the residual fell below ``tol`` within
        ``max_iter`` (algebraic PTC) -- and the state did not fail its ``check``.
        Under an outer ``jit`` / ``grad`` trace
        this and the other diagnostics are traced arrays.
    check : CheckReport or None
        What a check of ``state``, apart from the search, found: ``print`` it to read it.
        Its ``status`` is ``"ok"``, ``"suspect"`` (a steady state, but one the plant may
        not reach from its start; see :class:`~aquakin.plant.WashedOutWarning`) or
        ``"failed"``. ``None`` where nothing was checked: with ``check=False``, under a
        ``jit``, ``grad`` or ``vmap`` trace, and where the search itself did not converge.
    time : float or None
        The time (plant units) at which a *forward* solve settled, or
        ``max_time`` if it did not; ``None`` for the algebraic solve.
    solution : PlantSolution or None
        ``state`` as a solution of one saved time, to read with
        :meth:`Plant.stream` or :meth:`Plant.evaluate` at the parameters it was found
        at. From :meth:`Plant.run_to_steady_state` it is that run at its last time. From
        :meth:`Plant.steady_state`, however it found the state, its time is
        ``influent_time``, when the influents were read (with any ``design``
        override), and it is made when first read. ``None`` for a result made by
        hand, and after pickling one of :meth:`Plant.steady_state`.
    method : str
        How the steady state was found: ``"forward"`` (integrate-to-steady),
        ``"ptc"`` (pseudo-transient continuation), or ``"ptc->forward"`` (PTC did
        not converge and the forward fallback was used).
    iterations : int, jnp.ndarray or None
        PTC iteration count (``None`` for the forward method).
    residual : float, jnp.ndarray or None
        The scaled steady-state residual ``max_i |dy_i/dt| /
        max(|y_i|, scale_floor)`` of ``state``: the final PTC residual for the
        algebraic solve, and the residual of the returned state for the forward
        solve (with the ``scale_floor`` given to :meth:`Plant.run_to_steady_state`,
        default ``max(|y0|, 1e-6)``).
    """

    state: jnp.ndarray
    converged: bool | jnp.ndarray
    time: float | None = None
    solution: PlantSolution | None = _SOLUTION_WHEN_READ
    method: str = "forward"
    iterations: int | jnp.ndarray | None = None
    residual: float | jnp.ndarray | None = None
    # Whether an *operating-branch* steady state exists at these parameters.
    # ``True`` for a converged solve; ``False`` when pseudo-arclength continuation
    # found the operating branch folds before the target (a saddle-node
    # bifurcation -- the operating point is past the survival limit, e.g. digester
    # washout, so only a different branch exists). ``None`` when not determined
    # (the arclength layer was not invoked). A screen should *exclude* a sample
    # whose operating point does not exist (``method == "past_fold"``).
    operating_point_exists: bool | None = None
    check: CheckReport | None = None
