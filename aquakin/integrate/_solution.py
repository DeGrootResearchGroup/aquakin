"""The solution-object mixins (species by name, plotting, tabular export) and
the optional pandas / matplotlib imports they need.

Not part of the public API. ``aquakin.integrate._common`` re-exports the names
defined before the module split; import later additions (``name_list``) from
here.
"""

from __future__ import annotations

import warnings
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.charts import Axis, ChartSpec, Series, draw
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.utils.result_files import unit_header

# --- Tabular export helpers (optional pandas) --------------------------------


def require_pandas():
    """Import and return pandas, with a helpful message if it is missing.

    pandas is an optional dependency, used only by the ``to_dataframe()`` /
    ``to_csv()`` result exporters.
    """
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover - exercised only without pandas
        raise ImportError(
            "to_dataframe() / to_csv() require pandas, an optional dependency. "
            "Install it with `pip install pandas` or `pip install "
            "aquakin[dataframe]`."
        ) from e
    return pd


def species_chart(x, series, *, x_axis, units_of, ylabel="concentration", kind="time"):
    """A chart of species trajectories on one axis, labelled as every ``plot()`` is.

    The one chart behind the reactor and plant ``plot`` methods. The caller
    reads (and so validates) every series first, so an unknown name raises
    before anything is drawn.

    Parameters
    ----------
    x : array-like, shape ``(n_points,)``
        The independent axis (time, or position for a PFR).
    series : dict[str, array-like]
        ``{species: values}`` in display order, each of shape ``(n_points,)``.
    x_axis : Axis
        The x-axis's title and unit.
    units_of : callable
        ``units_of(species) -> str``, each species' unit; a one-species chart
        titles its y-axis with the species and its unit.
    ylabel : str, optional
        The y-axis title when several species are drawn (with a legend).
    kind : {"time", "xy"}, optional
        Whether ``x`` is time.

    Returns
    -------
    ChartSpec
    """
    x = np.asarray(x)
    names = list(series)
    lines = [Series(sp, x, np.asarray(values), unit=units_of(sp)) for sp, values in series.items()]
    y_axis = Axis(names[0], units_of(names[0])) if len(names) == 1 else Axis(ylabel)
    return ChartSpec(lines, x=x_axis, y=y_axis, kind=kind)


def build_dataframe(
    index,
    columns,
    *,
    index_name=None,
    units=None,
    units_in_columns=False,
    extra=None,
    index_units=None,
):
    """Assemble a pandas ``DataFrame`` from an index and named value columns.

    Shared by every result exporter so the column/units conventions stay
    consistent.

    Parameters
    ----------
    index : array-like or pandas.Index
        The row index. A plain array is wrapped in a ``pd.Index`` named
        ``index_name``; a pre-built ``Index``/``MultiIndex`` is used as-is.
    columns : list of (str, array)
        ``(species_name, 1-D values)`` pairs, in display order.
    index_name : str, optional
        Name for the index when ``index`` is a plain array.
    units : dict, optional
        ``{species_name: unit_string}``; stored in ``df.attrs["units"]`` and,
        when ``units_in_columns`` is set, appended to the column labels.
    units_in_columns : bool, optional
        Append ``" [unit]"`` to each column label.
    extra : list of (str, array), optional
        Additional non-species columns to place before the value columns (e.g.
        a flow ``Q`` or a ``depth`` column). Never relabelled with units.
    index_units : dict, optional
        ``{index_name: unit}`` for the index (a level of a ``MultiIndex``):
        the time unit of ``t``, the length unit of ``x``. Stored in
        ``df.attrs["index_units"]`` and, when ``units_in_columns`` is set,
        appended to the index's name, so a written CSV heads its time column
        ``t [d]``. A blank unit is left out.

    Returns
    -------
    pandas.DataFrame
    """
    pd = require_pandas()
    units = units or {}
    if isinstance(index, (pd.Index, pd.MultiIndex)):
        idx = index
    else:
        idx = pd.Index(np.asarray(index), name=index_name)
    data = {}
    for name, arr in extra or []:
        data[name] = np.asarray(arr)
    for name, arr in columns:
        unit = units.get(name, "")
        data[unit_header(name, unit) if units_in_columns else name] = np.asarray(arr)
    index_units = {name: unit for name, unit in (index_units or {}).items() if unit}
    if units_in_columns and index_units:
        idx = idx.set_names([unit_header(n, index_units.get(n)) for n in idx.names])
    df = pd.DataFrame(data, index=idx)
    df.attrs["units"] = dict(units)
    df.attrs["index_units"] = index_units
    return df


def name_list(names) -> list[str]:
    """Normalize a by-name selection to a list of names.

    A bare ``str`` is one name, not an iterable of one-character names, so
    ``name_list("SNH")`` is ``["SNH"]``; any other iterable of names is listed
    as given. Every accessor that takes "a name or several" reads its argument
    through this, so they all treat a single string the same way.

    Parameters
    ----------
    names : str or iterable of str
        One name, or several.

    Returns
    -------
    list of str
    """
    return [names] if isinstance(names, str) else list(names)


def requested_units(names, units) -> dict[str, str]:
    """``{species: unit}`` for the species a reader should convert.

    Parameters
    ----------
    names : list of str
        The species being read.
    units : str, dict[str, str] or None
        One unit for every species read, a ``{species: unit}`` dict naming
        some of them (the rest stay in the model's units), or ``None``.

    Raises
    ------
    ValueError
        If the dict names a species that is not being read.
    """
    if units is None:
        return {}
    if isinstance(units, str):
        return dict.fromkeys(names, units)
    extra = sorted(set(units) - set(names))
    if extra:
        raise ValueError(
            f"units names {extra}, which are not among the species read ({list(names)})."
        )
    return dict(units)


def species_in_unit(model: CompiledModel, species: str, values, unit: str | None):
    """``values`` of ``species`` (in ``model``'s declared unit) expressed in ``unit``.

    Only the scale changes: ``g/m3`` to ``mg/L`` is 1, ``g_COD/m3`` to
    ``kgCOD/m3`` is 0.001. ``values`` is returned untouched when ``unit`` is
    ``None`` or the factor is exactly 1, and multiplied otherwise, so the
    result stays differentiable.

    Raises
    ------
    ValueError
        If ``unit`` measures another quantity than the model's unit (moles
        against grams, g N against g COD), or either cannot be read.
    """
    from aquakin.utils.unit_parse import refusal_hint
    from aquakin.utils.units import conversion_factor

    if unit is None:
        return values
    native = model.units_of(species)
    try:
        factor = conversion_factor(native, unit)
    except ValueError as exc:
        raise ValueError(f"Cannot give '{species}' in '{unit}': {exc}") from None
    if factor is None:
        raise ValueError(
            f"Cannot give '{species}' in '{unit}': model '{model.name}' declares it in "
            f"'{native}', and one of the two cannot be read.{refusal_hint(f'{unit} {native}')}"
        )
    return values if factor == 1.0 else values * factor


def species_columns(model: CompiledModel, C, units=None):
    """The ``(name, values)`` columns and ``{name: unit}`` labels of a table of
    every species of ``model``, with ``C`` shape ``(n, n_species)``, in the
    requested ``units`` (see :func:`requested_units`)."""
    want = requested_units(list(model.species), units)
    columns = [
        (sp, species_in_unit(model, sp, C[:, j], want.get(sp)))
        for j, sp in enumerate(model.species)
    ]
    labels = {sp: want.get(sp, model.units_of(sp)) for sp in model.species}
    return columns, labels


class _HasNamedSpecies:
    """Mixin: the pure species-by-name accessor over a ``.C`` array and ``.model``.

    Solution dataclasses inherit from this to share the species-by-name accessor
    (``C_named`` / ``C_named_many`` / ``final_named`` / ``final`` / ``units_named``
    / ``time_unit``) plus the independent-axis description (``_table_index`` /
    ``_independent_axis``) that the presentation mixins build on. The two
    presentation concerns are **separate mixins** -- :class:`PlottableSolutionMixin`
    (matplotlib) and :class:`ExportableSolutionMixin` (pandas / CSV) -- composed
    alongside this one, so a change to the plotting API or the CSV schema (and
    their optional dependencies) never touches the core numeric accessor every
    reactor depends on.
    """

    C: jnp.ndarray  # set by the dataclass subclass
    model: CompiledModel  # set by the dataclass subclass
    # The sample times of a time-indexed solution; a space-indexed one (PFR)
    # overrides ``_table_index`` instead.
    t: jnp.ndarray
    # The unit a solve called with ``time_unit=`` reports its times in.
    _requested_time_unit: str | None = None

    def C_named(self, species: str, *, units: str | None = None) -> jnp.ndarray:
        """Return the trajectory of a single species by name.

        Parameters
        ----------
        species : str
            The species name.
        units : str, optional
            Unit to return it in, e.g. ``"mg/L"`` or ``"kgCOD/m3"``. Converted
            from the unit the model declares for the species (see
            :meth:`units_named`); only the scale changes, so a unit of another
            quantity raises ``ValueError``. ``None`` (default) returns the
            model's unit.

        Returns
        -------
        jnp.ndarray
            The trajectory, shape ``(n_points,)``.
        """
        if species not in self.model.species_index:
            suffix = did_you_mean(species, self.model.species)
            raise KeyError(f"Unknown species '{species}'. Available: {self.model.species}.{suffix}")
        values = self.C[:, self.model.species_index[species]]
        return species_in_unit(self.model, species, values, units)

    def C_named_many(self, species, *, units=None) -> dict[str, jnp.ndarray]:
        """Trajectories of several species by name, as ``{name: array}``.

        The multi-species companion to :meth:`C_named` -- read a handful of
        species in one call (``sol.C_named_many(["SNH", "SNO", "SO"])``) instead
        of a separate slice each. Each value has the same shape ``C_named``
        returns. An unknown name raises the same hinted ``KeyError``.

        Parameters
        ----------
        species : str or iterable of str
            The species names. A single string is one name, giving the same
            one-entry dict as a one-element list.
        units : str or dict[str, str], optional
            One unit for every species read, or ``{species: unit}`` for some of
            them (the rest stay in the model's units); see :meth:`C_named`.

        Returns
        -------
        dict[str, jnp.ndarray]
            ``{name: trajectory}`` in the order given.
        """
        names = name_list(species)
        want = requested_units(names, units)
        return {sp: self.C_named(sp, units=want.get(sp)) for sp in names}

    def final_named(self, species=None, *, units=None) -> dict[str, float]:
        """Values at the **last** recorded point, as ``{name: float}``.

        The reporting shortcut for a steady-state / end-of-run value: instead of
        ``float(sol.C_named("SNH")[-1])`` per species, ``sol.final_named(["SNH",
        "SNO"])`` returns them in one dict. Values are plain Python floats (this
        is a post-processing read on an already-solved solution -- use
        ``C_named(sp)[-1]`` if you need a differentiable last value).

        Parameters
        ----------
        species : str or iterable of str, optional
            The species names. A single string is one name
            (``final_named("SNH")`` equals ``final_named(["SNH"])``). ``None``
            (default) returns every model species.
        units : str or dict[str, str], optional
            One unit for every species read, or ``{species: unit}`` for some of
            them; see :meth:`C_named`.

        Returns
        -------
        dict[str, float]
            ``{name: last value}`` in the order given.
        """
        names = list(self.model.species) if species is None else name_list(species)
        want = requested_units(names, units)
        return {sp: float(self.C_named(sp, units=want.get(sp))[-1]) for sp in names}

    @property
    def final(self) -> dict[str, float]:
        """Every species' value at the last recorded point (``{name: float}``).

        The no-argument attribute form of :meth:`final_named` -- ``sol.final``."""
        return self.final_named()

    def units_named(self, species: str) -> str:
        """Return the declared units of a species (for axis/column labels).

        Convenience for plotting and tabulating results without re-deriving
        units by string-matching species names. Equivalent to
        ``self.model.units_of(species)``.
        """
        return self.model.units_of(species)

    @property
    def time_unit(self) -> str | None:
        """The time unit of ``self.t`` (``"s"``, ``"d"``, ... or ``None``).

        Defaults to the model's native unit (:attr:`CompiledModel.time_unit`),
        surfaced here so a plot or table can label the time axis unambiguously.
        When the solve was called with an explicit ``time_unit=`` the result times
        are reported in *that* unit, and this returns it; a plant stream
        (:meth:`Plant.stream`) carries its solution's :attr:`PlantSolution.time_unit`,
        the plant's clock when no ``time_unit=`` was asked for."""
        override = self._requested_time_unit
        return override if override is not None else self.model.time_unit

    def _table_index(self) -> tuple[str, jnp.ndarray]:
        """Return ``(name, array)`` for the dataframe index. Time by default;
        space-indexed solutions (PFR) override this."""
        return "t", self.t

    def _independent_axis(self) -> tuple[str, Axis]:
        """The chart kind and the axis of the plot's independent variable: time
        (in the solution's time unit) by default; a space-indexed PFR overrides
        this."""
        return "time", Axis("time", self.time_unit or "", "t")


class _NamedSpeciesSolution(Protocol):
    """What the presentation mixins read from the solution they are composed
    onto: the :class:`_HasNamedSpecies` members a solution dataclass provides."""

    C: jnp.ndarray
    model: CompiledModel

    def C_named(self, species: str, *, units: str | None = None) -> jnp.ndarray: ...

    def units_named(self, species: str) -> str: ...

    def _table_index(self) -> tuple[str, jnp.ndarray]: ...

    def _independent_axis(self) -> tuple[str, Axis]: ...


class _ExportableSolution(_NamedSpeciesSolution, Protocol):
    """A solution composed with :class:`ExportableSolutionMixin`, as ``to_csv``
    reads it."""

    def to_dataframe(self, *, units_in_columns: bool = False, units=None) -> Any: ...


class PlottableSolutionMixin:
    """Mixin: matplotlib rendering of a solution's species trajectories.

    Composed onto a solution dataclass **alongside** :class:`_HasNamedSpecies`,
    whose ``C_named`` / ``units_named`` accessors and ``_table_index`` /
    ``_independent_axis`` it reads. Kept separate from the pure accessor so
    a change to the plotting API does not touch the numeric ``C_named`` every
    reactor depends on, and so the optional matplotlib dependency stays isolated.
    """

    def plot(self: _NamedSpeciesSolution, species=None, *, ax=None, **kwargs):
        """Plot one or more species against the independent axis (time, or axial
        position for a PFR).

        A thin wrapper over matplotlib so "plot SNH over time" needs no manual
        ``C_named`` / unit / axis-label boilerplate. The x-axis is labelled with
        the model's time unit (or position for a PFR), and a single-species
        plot labels the y-axis with that species' units.

        Parameters
        ----------
        species : str or iterable of str, optional
            Species to plot. A single name plots one line; an iterable plots
            several with a legend; ``None`` (default) plots every species.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. If ``None``, a new figure/axes is created.
        **kwargs
            Forwarded to ``ax.plot`` (e.g. ``lw``, ``ls``, ``color``).

        Returns
        -------
        matplotlib.axes.Axes
            The axes drawn on (for further customisation / saving).

        Raises
        ------
        ImportError
            If matplotlib is not installed (optional dependency; install with
            ``pip install aquakin[plot]``).
        KeyError
            If a species name is unknown (with a "did you mean?" hint).
        """
        names = list(self.model.species) if species is None else name_list(species)
        series = {sp: self.C_named(sp) for sp in names}
        _, x = self._table_index()
        kind, x_axis = self._independent_axis()
        spec = species_chart(x, series, x_axis=x_axis, units_of=self.units_named, kind=kind)
        return draw(spec, ax, **kwargs)


class ExportableSolutionMixin:
    """Mixin: pandas / CSV export of a solution's species trajectories.

    Composed onto a solution dataclass **alongside** :class:`_HasNamedSpecies`,
    whose ``C`` / ``model`` / ``_table_index`` it reads. Kept separate from the
    pure accessor so a change to the CSV schema or the optional pandas dependency
    does not touch the core ``C_named`` accessor.
    """

    def to_dataframe(self: _NamedSpeciesSolution, *, units_in_columns: bool = False, units=None):
        """Return the solution as a pandas ``DataFrame``.

        One row per recorded point, one column per species (in model
        ordering), indexed by the independent axis (time ``t`` for batch /
        track / biofilm solutions, axial position ``x`` for a PFR).

        Parameters
        ----------
        units_in_columns : bool, optional
            If ``True``, append ``" [unit]"`` to each species column label
            (e.g. ``"SNH [g_N/m³]"``). If ``False`` (default), columns are bare
            species names and the per-species units are stored in
            ``df.attrs["units"]`` instead, which keeps columns selectable by
            species name. The index's unit (the time unit of ``t``, or ``m``
            for a PFR's ``x``) is in ``df.attrs["index_units"]``, and is
            appended to the index's name with ``units_in_columns``.
        units : str or dict[str, str], optional
            Units to tabulate in: one for every species, or ``{species: unit}``
            for some of them (the rest stay in the model's units). The values
            are converted as by :meth:`C_named`, and the column labels and
            ``df.attrs["units"]`` give the units used.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            If pandas is not installed (it is an optional dependency; install
            with ``pip install aquakin[dataframe]``).
        """
        model = self.model
        columns, units = species_columns(model, self.C, units)
        name, index = self._table_index()
        return build_dataframe(
            index,
            columns,
            index_name=name,
            units=units,
            units_in_columns=units_in_columns,
            index_units={name: self._independent_axis()[1].unit},
        )

    def to_csv(
        self: _ExportableSolution,
        path_or_buf=None,
        *,
        units_in_columns: bool = True,
        units=None,
        **kwargs,
    ):
        """Write the solution to CSV (delegates to :meth:`to_dataframe`).

        Parameters
        ----------
        path_or_buf : str or path or file-like, optional
            Destination passed to ``DataFrame.to_csv``. If ``None``, the CSV is
            returned as a string.
        units_in_columns : bool, optional
            Defaults to ``True`` here (unlike :meth:`to_dataframe`): a CSV
            cannot carry ``df.attrs``, so the units are embedded in the column
            headers by default so the written file is self-describing: the
            time column is headed ``t [d]`` (in the solution's
            :attr:`time_unit`), and a species ``SNH [g_N/m³]``. Such a file
            reads back as study data, its columns converted by their units.
        units : str or dict[str, str], optional
            Units to write the species in (see :meth:`to_dataframe`).
        **kwargs
            Forwarded to ``pandas.DataFrame.to_csv``.
        """
        df = self.to_dataframe(units_in_columns=units_in_columns, units=units)
        return df.to_csv(path_or_buf, **kwargs)


# --- Steady-state convergence report -----------------------------------------


def report_steady_convergence(converged, iterations, residual, *, solver, tolerance, remedy):
    """Read a steady-state iteration's diagnostics and warn if it did not converge.

    The one report every reactor ``steady_state`` gives: the result carries
    ``converged``, ``iterations`` and ``residual``, and a run that stopped short
    of its tolerance warns (it does not raise), because the last iterate is
    still a useful start for another attempt.

    Parameters
    ----------
    converged, iterations, residual : jax.typing.ArrayLike
        The scalars of the iteration (:class:`aquakin.integrate.steady.PTCResult`).
    solver : str
        Who ran it, as the warning names it (``"BiofilmReactor.steady_state"``).
    tolerance : str
        The tolerance as the caller spells it (``"rtol=1e-08"``).
    remedy : str
        What to do about it, a clause ending in a full stop.

    Returns
    -------
    tuple
        ``(converged, iterations, residual)`` as ``bool``, ``int`` and
        ``float``. Under an outer ``jit`` trace they cannot be read, so they come
        back as the traced values and nothing is warned. Under ``jax.grad`` alone
        they are concrete (read through ``stop_gradient``: they carry no
        derivative), so a differentiated run reports as an eager one does.

    Warns
    -----
    RuntimeWarning
        If the iteration did not converge.
    """
    try:
        converged, iterations, residual = (
            bool(jax.lax.stop_gradient(converged)),
            int(jax.lax.stop_gradient(iterations)),
            float(jax.lax.stop_gradient(residual)),
        )
    except jax.errors.ConcretizationTypeError:
        return converged, iterations, residual  # under an outer jit: stay traced
    if not converged:
        warnings.warn(
            f"{solver} did not converge: {iterations} iterations left the scaled "
            f"residual at {residual:.3g} ({tolerance}). The result is the last "
            f"iterate, not a steady profile; {remedy}",
            RuntimeWarning,
            stacklevel=3,
        )
    return converged, iterations, residual
