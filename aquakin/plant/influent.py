"""Time-varying influent streams.

:class:`InfluentSeries` reads a CSV of time-series influent data (one
row per timestep, columns for flow rate and each species concentration)
and exposes an AD-clean piecewise-linear interpolant ``.at(t)`` that
the plant's RHS calls to get the inlet stream at the current integration
time.

:func:`load_bsm1_influent` reads the benchmark's BSM1 dry / rain / storm
influent series shipped under ``aquakin/plant/bsm/data/``.

:func:`warn_if_outside_records` is the check every plant solve runs on its span:
a record that varies in time is defined only between its first and last samples,
so a solve reaching outside them gets an :class:`InfluentRangeWarning`.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.provenance import Source
from aquakin.core.temperature import ZERO_CELSIUS, refuse_temperature_on_other_scale
from aquakin.core.time_expr import (
    compile_time_expression,
    is_time_expression,
    time_expression_reads,
)
from aquakin.core.tracing import is_traced
from aquakin.integrate._common import default_atol
from aquakin.plant.streams import Stream, make_scalars
from aquakin.utils.result_files import CSV_ENCODING, refuse_repeated, split_unit, standard_row
from aquakin.utils.unit_convert import temperature_scale, units_match
from aquakin.utils.unit_parse import refusal_hint
from aquakin.utils.units import (
    check_time_unit,
    conversion_factor,
    parse_units,
)

if TYPE_CHECKING:  # pragma: no cover
    from jax.typing import ArrayLike

    from aquakin.core.model import CompiledModel
    from aquakin.plant.characterize import LabRecord


#: The plant parameter ``"<influent>.T_offset"`` of an influent carrying a
#: temperature, which no named constant may share.
TEMPERATURE_OFFSET = "T_offset"


class InfluentRangeWarning(UserWarning):
    """A solve runs outside the sampled range of a time-varying influent record.

    :meth:`InfluentSeries.at` holds the nearest sample outside the record, so the
    feed there is an extrapolation the data do not support.
    """


# Roles a ``column_map`` may target besides ``"t"`` / ``"Q"`` / ``"T"`` and
# direct ASM-species names: aggregate lab/SCADA measurements, fractionated into
# ASM1 states per row (see aquakin.plant.characterize.fractionate).
_AGGREGATE_ROLES = (
    "total_cod",
    "tkn",
    "ammonia",
    "nox",
    "alkalinity",
    "filtered_cod",
    "flocculated_filtered_cod",
    "soluble_inert_cod",
)


# BSM1 influent CSVs use this exact column order. ``t`` is days since
# the start of the simulation; ``Q`` is in m³/d; all concentrations are
# in g_COD/m³ or g_N/m³ per ASM1 conventions.
_BSM1_COLUMN_ORDER = [
    "t",
    "SI",
    "SS",
    "XI",
    "XS",
    "XB_H",
    "XB_A",
    "XP",
    "SO",
    "SNO",
    "SNH",
    "SND",
    "XND",
    "SALK",
    "Q",
]

# BSM2 files add a time-varying influent temperature ``T`` (degC) as the last
# column, which the series converts to kelvin from the declared units below.
_BSM2_COLUMN_ORDER = _BSM1_COLUMN_ORDER + ["T"]

# Units of the shipped BSM influent files (days, m3/d, ASM1 concentrations).
_BSM1_INFLUENT_UNITS = {
    "t": "d",
    "Q": "m3/d",
    **dict.fromkeys(("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"), "g_COD/m3"),
    "SO": "g_O2/m3",
    **dict.fromkeys(("SNO", "SNH", "SND", "XND"), "g_N/m3"),
    "SALK": "mol/m3",
}
_BSM2_INFLUENT_UNITS = {**_BSM1_INFLUENT_UNITS, "T": "degC"}


def _declared_for(model: CompiledModel, units: dict) -> dict:
    """The entries of a file's ``units`` that apply to ``model``: ``t``, ``Q``,
    ``T`` and the species the model declares (a model may use a subset of the
    file's columns)."""
    keep = {"t", "Q", "T", *model.species}
    return {k: v for k, v in units.items() if k in keep}


#: How far below zero, over its largest value, a value may be by round-off alone.
_NEGATIVE_ROUND_OFF = 1e-6

#: How far below zero a concentration in a table may be, as a fraction of the larger of
#: its species' peak there and its model's reference value: a solve to the default
#: tolerance leaves such dips in a stream, which is then fed to another plant.
_SOLVE_DIP = 0.01

#: The same for a species whose reference value is 0 and that is absent from the table,
#: in the absolute tolerances a solve gives it (:func:`~aquakin.integrate._solver.default_atol`,
#: a millionth of a millionth of the model's largest reference value).
_TRACE_DIP = 100.0


#: The charge balances the shipped models hold, whose composition is empty.
_CHARGE_BALANCES = frozenset({"SALK", "SHCO", "S_cat", "S_an"})


def charge_only_species(model: CompiledModel) -> set[str]:
    """The species of ``model`` that are a balance of charge and no material, so that an
    acid stream has them below zero: the shipped models' alkalinities and strong ions,
    and any species declared with ``composition: {charge: ...}`` alone. A species that
    declares nothing is taken for a material."""
    declared = {s for s, held in model.species_composition.items() if set(held) == {"charge"}}
    return declared | (_CHARGE_BALANCES & set(model.species))


def _check_concentrations(t, C, model: CompiledModel) -> None:
    """Refuse a concentration that is not finite, or is below zero by more than an
    earlier solve leaves in a stream (:data:`_SOLVE_DIP`). Traced values are not
    known here and are not checked."""
    if is_traced(t) or is_traced(C):
        return
    values = np.asarray(C, dtype=float)
    if np.all(np.isfinite(values)) and np.all(values >= 0.0):
        return
    with np.errstate(invalid="ignore"):
        peak = np.nanmax(np.where(np.isfinite(values), values, 0.0), axis=0, initial=0.0)
        with jax.ensure_compile_time_eval():  # concrete in a caller's trace too
            usual = np.abs(np.asarray(model.default_concentrations()))  # each in its own unit
            trace = np.where(usual > 0.0, 0.0, _TRACE_DIP * np.asarray(default_atol(usual)))
        least = -np.maximum(_SOLVE_DIP * np.maximum(peak, usual), trace)
        below = ~(values >= least) & np.isfinite(values)
    if below.any():
        with jax.ensure_compile_time_eval():
            signed = charge_only_species(model)
        below &= [s not in signed for s in model.species]
    bad = np.argwhere(below | ~np.isfinite(values))
    if bad.size:
        i, j = bad[0]
        advice = (
            " A fraction found by difference (asm1's XND, from the TKN) can fall below zero where "
            "the measurements nearly cancel, and so can a stream of an earlier solve whose model "
            "takes a nutrient up without a limit by it (asm1's ammonia). If this is one, clip it "
            "first (jnp.maximum(C, 0.0))."
        )
        raise ValueError(
            f"the concentration of {model.species[j]} must be finite and non-negative; sample "
            f"{i} (t={np.asarray(t, dtype=float)[i]:.6g}) is {values[i, j]:g}."
            f"{advice if np.isfinite(values[i, j]) else ''}"
        )


def _sampled(influent, t) -> tuple[jnp.ndarray, jnp.ndarray]:
    """An influent's flow and concentrations at the times ``t``."""
    return jax.vmap(lambda at: (lambda s: (s.Q, s.C))(influent.at(at)))(t)


def pattern_errors(name: str, influent, t0: float, t1: float) -> list[ValueError]:
    """What an influent written as expressions of time gives below zero in ``(t0, t1)``.

    A table with a negative flow is refused when it is read; a pattern's values are
    known only once a span is, so they are sampled here, before the solve.

    Parameters
    ----------
    name : str
        The influent.
    influent : InfluentExpression
        On the plant's clock, its constants at the solve's parameters.
    t0, t1 : float
        The span (plant clock).

    Returns
    -------
    list of ValueError
        One for the flow and one for the first species, where negative.
    """
    # Concrete also when the solve is traced.
    with jax.ensure_compile_time_eval():
        t = jnp.linspace(t0, t1, _PATTERN_SAMPLES)
        Q, C = _sampled(influent, t)
        times, Q, C = np.asarray(t), np.asarray(Q), np.asarray(C)
        signed = charge_only_species(influent.model)
    columns = [("flow Q", Q)]
    columns += [
        (f"concentration of {sp}", C[:, i])
        for i, sp in enumerate(influent.model.species)
        if sp not in signed
    ]
    for what, values in columns:
        if values.min() < -_NEGATIVE_ROUND_OFF * max(np.abs(values).max(), 1.0):
            worst = int(np.argmin(values))
            return [
                ValueError(
                    f"influent '{name}': its {what} falls below zero, to {values[worst]:.4g} at "
                    f"t = {times[worst]:.4g}. Make the swing smaller than the mean, or cut it off "
                    "at zero with max(0, ...)."
                )
            ]
    return []


#: Points a pattern is read at over a solve's span, whatever its length.
_PATTERN_SAMPLES = 2001


def _refuse_T_on_other_scale(T, units: dict | None, owner: str) -> None:
    """Refuse an influent temperature on the other scale from the one it is
    declared in: Celsius when ``units["T"]`` says so, else kelvin, the scale the
    plant holds temperatures in. A declared unit on neither scale is refused by
    name, before its number is judged. A traced value is not checked."""
    declared = (units or {}).get("T", "K")
    if temperature_scale(declared) is None:
        raise ValueError(
            f"{owner} units give T in {declared!r}, which is not a temperature unit aquakin "
            "reads; give T in 'K' or 'degC'."
        )
    celsius = temperature_scale(declared) == "celsius"
    what = f"{owner} T" if celsius else f"{owner} T, without units={{'T': 'degC'}},"
    refuse_temperature_on_other_scale(T, "celsius" if celsius else "kelvin", what=what)


def _check_declared_units(units: dict, model: CompiledModel) -> None:
    """Refuse an influent's ``units`` that name something other than ``t``,
    ``Q``, ``T`` or a species of ``model``, give a non-string, or cannot be
    read (and so could not be converted).

    Shared by :class:`InfluentSeries` and :class:`InfluentExpression`, which
    read ``units`` the same way.

    Raises
    ------
    ValueError
        Naming the offending entries.
    """
    allowed = {"t", "Q", "T", *model.species}
    unknown = sorted(k for k in units if k not in allowed)
    if unknown:
        raise ValueError(
            f"units declares {unknown}, which are not 't', 'Q', 'T' or a "
            f"species of model '{model.name}'."
        )
    bad = sorted(k for k, v in units.items() if not isinstance(v, str))
    if bad:
        raise ValueError(f"units values must be strings; got non-strings for {bad}.")
    # A Celsius temperature is recognized by name (``C`` alone parses as the
    # carbon currency).
    unreadable = sorted(
        k
        for k, v in units.items()
        if parse_units(v) is None and not (k == "T" and temperature_scale(v) == "celsius")
    )
    if unreadable:
        raise ValueError(
            f"units declares {unreadable} in units that cannot be read: "
            + ", ".join(f"{k}={units[k]!r}" for k in unreadable)
            + ". Use e.g. 'd', 'm3/d', 'K', 'g_N/m3' or 'mg/L'."
            + refusal_hint(" ".join(units[k] for k in unreadable))
        )


def _declared_factor(units: dict, key: str, target: str, model: CompiledModel) -> float | None:
    """Factor from the unit ``units`` declares for ``key`` to ``target``.

    ``None`` when ``key`` declares nothing, or when the factor is unknown (a
    ``target`` that cannot be read).

    Raises
    ------
    ValueError
        When the declared unit measures another quantity than ``target``.
    """
    unit = units.get(key)
    if unit is None:
        return None
    try:
        return conversion_factor(unit, target)
    except ValueError as exc:
        raise ValueError(
            f"units declares '{key}' in '{unit}', which cannot be converted to "
            f"'{target}' as model '{model.name}' requires: {exc}"
        ) from None


def _refuse_clockless_units(units: dict, keys, model: CompiledModel) -> None:
    """Refuse a declared time or flow unit an expression has no clock for.

    An :class:`InfluentExpression` on a model whose rate constants fix no time
    unit, given no ``time_unit`` of its own, has nothing to convert a declared
    ``Q`` to, and keeps no record a later conversion could read (unlike
    :class:`InfluentSeries`, whose ``units`` :meth:`InfluentSeries.in_time_unit`
    converts from), so the unit would be silently ignored.

    Raises
    ------
    ValueError
        Naming the declared entries.
    """
    declared = [k for k in keys if k in units]
    if declared:
        raise ValueError(
            f"units declares {declared}, but model '{model.name}' has no time unit "
            "to convert them to (its rate constants do not fix one). Give the "
            "values in the model's own time unit and drop them from units."
        )


def _check_samples(t, Q) -> None:
    """Refuse sample times that are not finite or that go back in time, and
    flows that are not finite and non-negative.

    Interpolation reads the samples in order, so an unsorted series gives wrong
    flows without an error, and a negative flow carries mass the wrong way. A
    time given twice is a step: the series jumps there to the later sample. Traced values (a series rebuilt inside a transformed function)
    are not known here and are not checked.

    Raises
    ------
    ValueError
        Naming the first offending sample.
    """
    if is_traced(t) or is_traced(Q):
        return
    t_np, Q_np = np.asarray(t, dtype=float), np.asarray(Q, dtype=float)
    bad = np.flatnonzero(~np.isfinite(t_np))
    if bad.size:
        raise ValueError(f"t must be finite; sample {bad[0]} is {t_np[bad[0]]}.")
    back = np.flatnonzero(np.diff(t_np) < 0.0)
    if back.size:
        i = back[0]
        raise ValueError(
            "t must be ascending; sample "
            f"{i + 1} (t={t_np[i + 1]:.6g}) does not follow sample {i} (t={t_np[i]:.6g})."
        )
    bad = np.flatnonzero(~(Q_np >= 0.0))
    if bad.size:
        raise ValueError(
            f"Q must be finite and non-negative; sample {bad[0]} "
            f"(t={t_np[bad[0]]:.6g}) is {Q_np[bad[0]]}."
        )


def _read_only(array):
    """``array``, or a read-only copy of a numpy array that could be written to
    (through it, or through the array it is a view of)."""
    if not isinstance(array, np.ndarray):
        return array
    if not array.flags.writeable and array.base is None:
        return array
    held = array.copy()
    held.flags.writeable = False
    return held


@dataclass
class InfluentSeries:
    """A time-series of influent data.

    Attributes
    ----------
    t : jnp.ndarray
        Sample times, shape ``(n_t,)``, ascending. A time given twice is a
        step: the series jumps there from the first sample's values to the
        second's.
    Q : jnp.ndarray
        Volumetric flow rate at each sample, shape ``(n_t,)``, finite and
        non-negative.
    C : jnp.ndarray
        Concentration at each sample, shape ``(n_t, n_species)`` where
        columns follow ``model.species`` ordering.
    model : CompiledModel
    T : jnp.ndarray, optional
        Influent temperature at each sample (Kelvin), shape ``(n_t,)``. When
        given, ``at(t)`` returns a stream carrying the interpolated temperature,
        which the plant propagates to temperature-dependent kinetics. ``None``
        (default) leaves the influent temperature-agnostic.
    units : dict[str, str], optional
        The units the data are given in, keyed by ``"t"``, ``"Q"``, ``"T"`` or a
        species name, e.g. ``{"t": "h", "Q": "m3/h", "T": "degC", "SNH":
        "mg/L"}``. The data are converted on construction to the units the plant
        works in: ``t`` to the model's time unit, ``Q`` to m3 per that unit,
        ``T`` to Kelvin (``degC`` is offset by ``ZERO_CELSIUS``), and each species to the
        model's declared unit. Only the scale changes; a unit measuring another
        quantity (moles where the model has grams, or another chemical currency)
        raises. Afterwards ``units`` holds the converted units (an entry whose
        model unit is blank or cannot be read keeps its declared unit, and its
        data are left as given). Any subset may be given; undeclared data are
        taken to be in the model's units already.
        ``None`` (default) declares nothing.
    """

    t: jnp.ndarray
    Q: jnp.ndarray
    C: jnp.ndarray
    model: CompiledModel
    T: jnp.ndarray | None = None
    units: dict[str, str] | None = None
    # The table file it was read from, set by read_influent_table (see Source).
    _aquakin_source: Source | None = field(default=None, init=False, repr=False, compare=False)
    # The measurements it was characterized from (characterize.LabRecord), so a
    # spec stores them rather than the states derived from them.
    _aquakin_lab: LabRecord | None = field(default=None, init=False, repr=False, compare=False)
    # The time_unit a flowsheet spec's entry declared, even the plant's own
    # clock, so a save writes it back as the file had it.
    _aquakin_clock: str | None = field(default=None, init=False, repr=False, compare=False)
    # What the source above gave it (_influent_values), so an influent edited since
    # is not taken for its source (made_as_recorded).
    _aquakin_made: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.recheck()
        if self.units is not None:
            _check_declared_units(self.units, self.model)
            self._convert_to_model_units(self.units)
            self._hold_read_only()

    def recheck(self) -> None:
        """Check the samples and hold them as read-only arrays of the series' own.

        Done when the series is built, and again by a plant whose series had a
        field assigned (``series.Q = ...``), which must be valid as a new one's
        would be. An array edited in place would reach neither, so numpy arrays
        are copied and made read-only: an edit in place raises.
        """
        if self.t.ndim != 1:
            raise ValueError(f"t must be 1-D, got shape {self.t.shape}")
        if self.Q.shape != self.t.shape:
            raise ValueError(f"Q shape {self.Q.shape} does not match t shape {self.t.shape}")
        C = self.C
        if C.ndim != 2 or C.shape[0] != self.t.shape[0]:
            raise ValueError(f"C shape {C.shape} expected ({self.t.shape[0]}, n_species)")
        if C.shape[1] != self.model.n_species:
            raise ValueError(
                f"C has {C.shape[1]} species columns but model has {self.model.n_species}"
            )
        if self.T is not None and self.T.shape != self.t.shape:
            raise ValueError(f"T shape {self.T.shape} does not match t shape {self.t.shape}")
        _check_samples(self.t, self.Q)
        _check_concentrations(self.t, C, self.model)
        if self.T is not None:
            _refuse_T_on_other_scale(self.T, self.units, "the influent's")
        self._hold_read_only()

    def _hold_read_only(self) -> None:
        for name in ("t", "Q", "C", "T"):
            setattr(self, name, _read_only(getattr(self, name)))

    def _convert_to_model_units(self, declared: dict[str, str]) -> None:
        """Convert the declared data to the units the plant works in.

        ``declared`` is ``self.units``, the units the data are given in.

        ``t`` goes to the model's time unit, ``Q`` to m3 per that unit, ``T`` to
        Kelvin, and each species to the unit the model declares for it. Only
        the scale changes (a Celsius ``T`` is also offset): a declared unit that
        measures a different quantity -- a mass where the model has moles, or
        g NH4 where it has g N -- raises, since converting it would need a molar
        mass. Where the model's own unit is unknown (a blank or unreadable
        species unit, or no inferable time unit) there is nothing to convert to,
        and that entry is kept as declared. ``units`` then records the units the
        data are in, which :meth:`in_time_unit` converts from. A factor of
        exactly 1 leaves the data untouched.
        """
        units = dict(declared)
        time_unit = self.model.time_unit
        if time_unit is not None:
            for key, target in (("t", time_unit), ("Q", f"m3/{time_unit}")):
                factor = self._factor(units, key, target)
                if factor is not None and factor != 1.0:
                    setattr(self, key, getattr(self, key) * factor)
        if "T" in units:
            if temperature_scale(units["T"]) == "celsius":
                if self.T is not None:
                    self.T = self.T + ZERO_CELSIUS
                units["T"] = "K"
            else:
                # Kelvin is the only other temperature unit that parses, so this
                # validates and records the unit; there is no scale to apply.
                self._factor(units, "T", "K")
        scale = np.ones(self.model.n_species)
        for species in self.model.species:
            factor = self._factor(units, species, self.model.species_units.get(species, ""))
            if factor is not None:
                scale[self.model.species_index[species]] = factor
        if np.any(scale != 1.0):
            self.C = self.C * jnp.asarray(scale)[None, :]
        self.units = units

    def _factor(self, units: dict, key: str, target: str) -> float | None:
        """Factor from the declared unit of ``key`` to ``target``, recording
        ``target`` in ``units``; ``None`` when nothing is declared or ``target``
        is unknown."""
        factor = _declared_factor(units, key, target, self.model)
        if factor is not None:
            units[key] = target
        return factor

    @classmethod
    def constant(
        cls, model, overrides=None, /, *, Q, base: str = "zero", T=None, units=None, **species
    ) -> InfluentSeries:
        """Build a constant-in-time influent from a feed composition.

        The composition is built with ``model.concentrations(overrides,
        base=base, **species)`` -- ``base="zero"`` by default, so an unspecified
        species is absent from the feed rather than at its YAML reference value.
        The series carries two identical samples, so ``at(t)`` returns the same
        constant stream at every time.

        Parameters
        ----------
        model : CompiledModel
            Kinetic model whose species ordering ``C`` follows.
        overrides : dict[str, float], optional
            Species name -> feed concentration. Positional-only.
        Q : float
            Constant volumetric flow rate.
        base : {"zero", "defaults"}, optional
            Composition base; defaults to ``"zero"``.
        T : float, optional
            Constant feed temperature (Kelvin); ``None`` leaves it agnostic.
        units : dict[str, str], optional
            The units ``Q``, ``T`` and the concentrations are given in, converted
            to the model's units on construction (see :class:`InfluentSeries`).
        **species : float
            Convenience overrides for identifier-safe species names.

        Returns
        -------
        InfluentSeries

        Examples
        --------
        >>> InfluentSeries.constant(net, {"SS": 60.0, "SNH": 25.0}, Q=18446.0)
        >>> InfluentSeries.constant(net, SS=400.0, Q=2.0)
        """
        C = model._concentrations(overrides, base, species)  # checked by add_influent
        # Two identical samples -> a genuine constant: jnp.interp clamps outside
        # the range and interpolates a flat line within it, so any solve horizon
        # sees the same value.
        t = jnp.asarray([0.0, 1.0e9])
        Q_arr = jnp.full((2,), float(Q))
        C_arr = jnp.tile(C, (2, 1))
        T_arr = None if T is None else jnp.full((2,), float(T))
        return cls(t=t, Q=Q_arr, C=C_arr, model=model, T=T_arr, units=units)

    def flow_varies(self) -> bool:
        """Whether the flow differs between samples. A traced flow cannot be
        read, so it counts as varying."""
        return _differs(self.Q)

    def in_time_unit(self, time_unit: str | None) -> InfluentSeries:
        """This series with ``t`` and ``Q`` expressed in ``time_unit``.

        A plant whose time unit differs from the model's uses this to put the
        sample times and flows on its own clock. The series' current time unit
        is the declared ``units["t"]`` (``units["Q"]`` for the flow), else the
        model's. Returns ``self`` unchanged when ``time_unit`` is ``None``, when
        the current unit is unknown, or when nothing needs converting.

        Parameters
        ----------
        time_unit : str or None
            The time unit to express the series in, e.g. ``"h"``.

        Returns
        -------
        InfluentSeries
            A new series (same model, concentrations and temperature), or
            ``self``.

        Raises
        ------
        ValueError
            If ``time_unit`` is not a unit of time.
        """
        if time_unit is None:
            return self
        check_time_unit(time_unit)
        units = dict(self.units or {})
        native = self.model.time_unit
        t_unit = units.get("t", native)
        q_unit = units.get("Q", None if native is None else f"m3/{native}")
        t_factor = None if t_unit is None else conversion_factor(t_unit, time_unit)
        q_factor = None if q_unit is None else conversion_factor(q_unit, f"m3/{time_unit}")
        if t_factor in (None, 1.0) and q_factor in (None, 1.0):
            return self
        t, Q = self.t, self.Q
        if t_factor is not None:
            t = t * t_factor
            units["t"] = time_unit
        if q_factor is not None:
            Q = Q * q_factor
            units["Q"] = f"m3/{time_unit}"
        # Built without ``units`` so construction does not convert back to the
        # model's time unit; the record of what the data are in is set after.
        series = dataclasses.replace(self, t=t, Q=Q, units=None)
        series.units = units
        return series

    def at(self, t: jnp.ndarray) -> Stream:
        """Return the influent :class:`Stream` at time ``t``.

        Linearly interpolates between samples. Outside the range, clamps
        to the endpoint values (``jnp.interp`` semantics).
        """
        Q_t = jnp.interp(t, self.t, self.Q)
        # Interpolate every species column in one vmapped op (over the species
        # axis) rather than a Python loop of n_species separate interp calls.
        C_t = jax.vmap(lambda col: jnp.interp(t, self.t, col), in_axes=1)(self.C)
        T_t = None if self.T is None else jnp.interp(t, self.t, self.T)
        return Stream(Q=Q_t, C=C_t, model=self.model, scalars=make_scalars(T=T_t))


def read_influent_csv(
    path: str | Path,
    model: CompiledModel,
    *,
    column_order: list[str] | None = None,
    column_map: dict | None = None,
    fractions=None,
    delimiter: str | None = None,
    units: dict[str, str] | None = None,
) -> InfluentSeries:
    """Read a CSV influent file.

    Parameters
    ----------
    path : str | Path
        Path to the CSV file.
    model : CompiledModel
        Kinetic model whose species ordering ``C`` is built against.
    column_order : list[str], optional
        Positional column layout, used when ``column_map`` is not given. The
        first column is time ``t``, the column named ``"Q"`` is the flow, and
        the others are the species the model declares. Defaults to the
        standard BSM1 ordering. A header row that names ``t``, ``Q`` and
        otherwise only ``T`` and the model's species (as
        :func:`write_influent_table` writes it, or with units, as
        :meth:`~aquakin.plant.StreamSeries.to_csv` writes ``SI [g_COD/m3]``)
        gives the layout itself: its columns are read by name, in the units
        it states (a flow stating none beside a time that does is in m3 per
        that time unit), and a ``column_order`` that disagrees with it is
        refused. A header with none of the model's species names no column:
        they are read by position, in the units it states. One that mixes them
        with other names, or names them but no ``t`` or no ``Q``, is refused
        unless ``column_order`` (or ``column_map``) says what the columns are; a ``column_order`` name that is no species is not read.
    column_map : dict, optional
        Map of role -> CSV header name, for an arbitrary-header file (a lab /
        SCADA export) -- no renaming the file. Roles are ``"t"``, ``"Q"``,
        optional ``"T"``, any ASM species name (mapped directly), and the
        aggregate measurements ``total_cod`` / ``tkn`` / ``ammonia`` / ``nox`` /
        ``alkalinity`` / ``filtered_cod`` / ``flocculated_filtered_cod`` /
        ``soluble_inert_cod``. When aggregates are mapped, each row is
        fractionated into ASM1 states (see
        :func:`aquakin.plant.characterize.fractionate`); a directly-mapped
        species overrides its fractionated value, and any species neither mapped
        nor produced is zero. Requires a header row in the file. A unit a mapped
        header states (``"TCOD [kg COD/m3]"``) is converted from, aggregates included.
    fractions : InfluentFractions, optional
        Fractionation parameters for the aggregate columns (defaults to the SUMO
        Sumo1 raw-influent values); a nitrogen content left at its default is
        the model's own (:func:`aquakin.plant.characterize.model_fractions`).
    delimiter : str, optional
        Field delimiter. Defaults to auto-sniffing: whitespace, commas, or
        semicolons with a decimal comma (``0,5;18446``, as a spreadsheet saves
        a CSV where the decimal mark is a comma) all work.
    units : dict[str, str], optional
        The units the file's data are in, keyed by ``"t"``, ``"Q"``, ``"T"``, a
        species name or a measurement ``column_map`` maps (``"total_cod"``). The
        data are converted to the model's units on
        construction (see :class:`InfluentSeries`). A unit the file's header
        states (``SNH [kg_N/m3]``) needs no entry here, whether the columns are
        read by name, by ``column_order`` or by ``column_map``; an entry that
        contradicts it is refused. So is a header whose unit cannot be read
        (``Q [MGD]``, ``COD [mg/L as COD]``), unless the column's unit is given
        here.

    Returns
    -------
    InfluentSeries

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a file.
    ValueError
        If a row has more or fewer fields than there are columns (a blank cell
        counts as a field), a column read holds a blank or non-numeric field,
        ``column_order`` disagrees with a header naming the columns, the header
        mixes the model's species with unknown names or lacks ``t`` or ``Q``
        beside them and neither ``column_order`` nor ``column_map`` is given, or ``units`` gives a
        column another unit than the header states. If a column that is read
        (``t``, ``Q``, ``T``, a species, or one ``column_map`` points at) is
        named twice, in the header or in ``column_order``: which of the two is
        meant cannot be known.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Influent file not found: {p}")
    series = _influent_from_text(
        p.read_text(encoding=CSV_ENCODING),
        model,
        column_order=column_order,
        column_map=column_map,
        fractions=fractions,
        delimiter=delimiter,
        source=str(p),
        units=None if units is None else dict(units),
    )
    return series


def write_influent_table(series: InfluentSeries, path: str | Path) -> Path:
    """Write an influent as a table :func:`read_influent_table` reads back exactly.

    The table is comma-separated with a header row: ``t``, ``Q``, ``T`` (when the
    series carries a temperature), then every species of the series' model.
    Numbers are written with full precision, so reading the file back gives the
    same series bit for bit.

    Parameters
    ----------
    series : InfluentSeries
        The influent.
    path : str | Path
        The file to write (its directory is created if needed).

    Returns
    -------
    Path
        The file written.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    columns = ["t", "Q"] + (["T"] if series.T is not None else []) + list(series.model.species)
    data = [np.asarray(series.t), np.asarray(series.Q)]
    if series.T is not None:
        data.append(np.asarray(series.T))
    data = np.column_stack(data + [np.asarray(series.C)])
    lines = [",".join(columns)] + [",".join(repr(float(v)) for v in row) for row in data]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def influent_table_header(path: str | Path) -> list[str]:
    """The column names of an influent table, as :func:`read_influent_table` reads them.

    Parameters
    ----------
    path : str | Path
        The table.

    Returns
    -------
    list of str

    Raises
    ------
    ValueError
        If the file is no table of named columns.
    """
    header, _ = _parse_named_table(Path(path).read_text(encoding=CSV_ENCODING), None)
    return header


def read_influent_table(path: str | Path, model: CompiledModel) -> InfluentSeries:
    """Read an influent table written by :func:`write_influent_table` (or by hand).

    The file has a header row naming its columns: ``t`` (time, in the model's
    time unit), ``Q`` (flow), optionally ``T`` (temperature, K), and any of the
    model's species; species not given are zero. Fields are separated by
    commas (or whitespace), or by semicolons with a decimal comma, as a
    spreadsheet saves a CSV where the decimal mark is a comma. The series
    records the file it was read from, so a flowsheet spec can refer to it.

    Parameters
    ----------
    path : str | Path
        The table.
    model : CompiledModel
        The model whose species the columns name.

    Returns
    -------
    InfluentSeries

    Raises
    ------
    ValueError
        If ``t`` or ``Q`` is missing, a column is neither ``T`` nor a species,
        or a column is there twice.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Influent table not found: {p}")
    header, data = _parse_named_table(p.read_text(encoding=CSV_ENCODING), None)
    for required in ("t", "Q"):
        if required not in header:
            raise ValueError(f"influent table {p} has no '{required}' column")
    refuse_repeated(f"influent table {p}", header)
    pos = {name: i for i, name in enumerate(header)}
    unknown = [h for h in header if h not in ("t", "Q", "T") and h not in model.species_index]
    if unknown:
        raise ValueError(
            f"influent table {p}: column(s) {unknown} are not species of model '{model.name}'"
        )
    C = np.zeros((data.shape[0], model.n_species))
    for name, i in pos.items():
        if name in model.species_index:
            C[:, model.species_index[name]] = data[:, i]
    series = InfluentSeries(
        t=jnp.asarray(data[:, pos["t"]]),
        Q=jnp.asarray(data[:, pos["Q"]]),
        C=jnp.asarray(C),
        model=model,
        T=jnp.asarray(data[:, pos["T"]]) if "T" in pos else None,
    )
    # The file it was read from and the sha256 of the bytes it was built from.
    import hashlib

    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    series._aquakin_source = Source("file", str(p.resolve()), digest)
    series._aquakin_made = _influent_values(series)
    return series


def _influent_values(feed: InfluentSeries | InfluentExpression) -> dict:
    """An influent's own values by name. A record's arrays are immutable, so they
    are kept as they are; a pattern's composition is copied."""
    if isinstance(feed, InfluentExpression):
        return {"composition": dict(feed.composition or {})}
    return {"t": feed.t, "Q": feed.Q, "C": feed.C, "T": feed.T}


def record_lab(feed: InfluentSeries | InfluentExpression, record: LabRecord):
    """Record on ``feed`` the measurements its composition was characterized from.

    Parameters
    ----------
    feed : InfluentSeries or InfluentExpression
        The influent, as just built from them.
    record : LabRecord

    Returns
    -------
    InfluentSeries or InfluentExpression
        ``feed``.
    """
    feed._aquakin_lab = record
    feed._aquakin_made = _influent_values(feed)
    return feed


def made_as_recorded(feed: InfluentSeries | InfluentExpression, *names: str) -> bool:
    """Whether ``feed`` still holds what its recorded source gave it.

    An influent is an ordinary object, so one read from a table or characterized
    from measurements can be edited (``feed.Q = 2 * feed.Q``) and is then no
    longer what its source describes.

    Parameters
    ----------
    feed : InfluentSeries or InfluentExpression
        An influent with a recorded source.
    *names : str
        The values to compare: ``"t"``, ``"Q"``, ``"C"``, ``"T"`` of a record,
        ``"composition"`` of a pattern. Default: all.

    Returns
    -------
    bool
    """
    made, now = feed._aquakin_made, _influent_values(feed)
    return made is not None and all(_same_values(made[k], now[k]) for k in names or made)


def _same_values(a, b) -> bool:
    if a is b:
        return True
    if a is None or b is None or isinstance(a, dict):
        return a == b
    return np.array_equal(np.asarray(a), np.asarray(b))


def _influent_from_text(
    text: str,
    model: CompiledModel,
    *,
    column_order: list[str] | None = None,
    column_map: dict | None = None,
    fractions=None,
    delimiter: str | None = None,
    source: str = "<text>",
    units: dict[str, str] | None = None,
) -> InfluentSeries:
    """Parse influent CSV / whitespace text into an :class:`InfluentSeries`.

    Shared by :func:`read_influent_csv` (file path) and
    :func:`load_bsm1_influent` (in-package data), so neither round-trips the
    data through a temporary file. ``source`` only labels error messages;
    ``units`` are the units the data are in, so the series is built in them.
    """
    if column_map is not None:
        return _influent_from_column_map(
            text, model, column_map, fractions, delimiter, source, units
        )
    if column_order is not None:
        read = {"t", "Q", "T", *model.species}
        refuse_repeated(f"column_order for influent source {source}", column_order, read)
    rows = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # A leading column-name header (only checked before any data row) says
        # which column is which when it names them all.
        if not rows and _looks_like_header(stripped):
            header = _header_fields(stripped, delimiter)
            column_order, stated = _order_from_header(header, column_order, model, source, units)
            units = _with_header_units(units, stated, source)
            continue
        if column_order is None:
            column_order = _BSM1_COLUMN_ORDER
        line, row_delimiter = _comma_decimal_as_standard(stripped, delimiter)
        tokens = _tokenize(line, row_delimiter, expected_n=len(column_order))
        if len(tokens) != len(column_order):
            raise ValueError(
                f"Influent row '{raw_line}' has {len(tokens)} fields but "
                f"{len(column_order)} columns are named ({column_order})."
            )
        try:
            rows.append([float(tok) for tok in tokens])
        except ValueError as exc:
            raise ValueError(f"Influent row '{raw_line}' has non-numeric field: {exc}") from exc

    if not rows or column_order is None:
        raise ValueError(f"Influent source {source} contained no data rows.")

    data = jnp.asarray(rows)  # shape (n_t, n_cols)

    # Find indices for t and Q within column_order.
    t_idx = column_order.index("t")
    if "Q" not in column_order:
        raise ValueError("column_order must contain 'Q'")
    Q_idx = column_order.index("Q")

    # Build the (n_t, n_species) C matrix, gathering each declared species
    # from its column.
    species_idx_in_file: list[int] = []
    for sp in model.species:
        if sp not in column_order:
            raise ValueError(
                f"Influent file is missing species column '{sp}' "
                f"(declared by model '{model.name}')."
            )
        species_idx_in_file.append(column_order.index(sp))
    species_idx_arr = jnp.asarray(species_idx_in_file)

    t = data[:, t_idx]
    Q = data[:, Q_idx]
    C = data[:, species_idx_arr]
    # An optional 'T' column carries the influent temperature, in the file's own
    # units (the caller converts if needed -- e.g. load_bsm2_influent's degC).
    T = data[:, column_order.index("T")] if "T" in column_order else None

    return InfluentSeries(t=t, Q=Q, C=C, model=model, T=T, units=units)


def _comma_decimal_as_standard(line: str, delimiter: str | None) -> tuple[str, str | None]:
    """A row with ``;`` between fields (sniffed, or the ``delimiter`` given) read
    as a spreadsheet writes it where the decimal mark is a comma
    (``"0,5;18446"``), as the standard row ``"0.5,18446"`` and its delimiter
    ``","``; any other row and delimiter as they are."""
    if delimiter == ";" or (delimiter is None and ";" in line):
        return standard_row(line), ","
    return line, delimiter


def _tokenize(line: str, delimiter: str | None, expected_n: int | None = None) -> list[str]:
    """Split one line into trimmed tokens.

    With an explicit ``delimiter``, split on it. Otherwise prefer comma-splitting
    when it yields ``expected_n`` fields (or, when no count is required, whenever
    the line contains a comma), falling back to whitespace. A field left empty
    between two delimiters is kept as ``""``, so a blank cell holds its column's
    place instead of shifting every later column onto the wrong name. This is
    the single tokenizer for both the positional and headered influent parsers.
    """
    if delimiter == " ":
        return line.split()
    if delimiter is not None:
        return [tok.strip() for tok in line.split(delimiter)]
    comma = [tok.strip() for tok in line.split(",")]
    if expected_n is not None:
        return comma if len(comma) == expected_n else line.split()
    return comma if "," in line else line.split()


def _header_fields(line: str, delimiter: str | None) -> list[str]:
    """The column names of a header row: split on ``;`` when the header uses it
    and no ``delimiter`` is given (a spreadsheet's comma-decimal CSV), otherwise
    as :func:`_tokenize` splits a row."""
    separator = ";" if delimiter is None and ";" in line else delimiter
    return _tokenize(line, separator)


def _order_from_header(
    header: list[str],
    column_order: list[str] | None,
    model: CompiledModel,
    source: str,
    given: dict[str, str] | None = None,
) -> tuple[list[str] | None, dict[str, str]]:
    """The column layout a headed positional influent file is read with, and
    the units its header states.

    A header that names ``t``, ``Q`` and otherwise only ``T`` and the model's
    species is the layout: its columns are read by name. A name may state its
    unit as :func:`~aquakin.utils.result_files.unit_header` writes it
    (``SI [g_COD/m3]``, as ``StreamSeries.to_csv`` heads its columns), and
    :func:`write_influent_table` writes bare names. A header with none of the
    model's species is only skipped, and the columns are read by position, in
    ``column_order``. One that mixes species with unknown names is most likely
    a mistake (a renamed column, another model's species), and one that names
    species but no ``t`` or ``Q`` cannot be read by name, so either is refused
    unless ``column_order`` says what each column is.

    The units are those the header states (:func:`_stated_units`, given the
    caller's ``units``): by name, or by position where the header names no
    species and has as many columns as the order they are read in. One with
    another number is a title line, whose words state no unit.

    Returns
    -------
    (list of str or None, dict of str to str)
        The column names, or ``column_order`` when the header does not name
        the columns; the units the header states.

    Raises
    ------
    ValueError
        If ``column_order`` is given and disagrees with a header that names
        the columns, or is not given and the header repeats a column, or names
        some of the model's species but mixes them with names it does not know
        or lacks ``t`` or ``Q``.
    """
    names = [split_unit(h)[0] for h in header]
    known = {"t", "Q", "T", *model.species}
    unknown = [n for n in names if n not in known]
    missing = [n for n in ("t", "Q") if n not in names]
    names_species = not set(model.species).isdisjoint(names)
    if missing and not unknown and column_order is None and names_species:
        raise ValueError(
            f"Influent source {source} has a header that names species of model "
            f"'{model.name}' but no {' or '.join(map(repr, missing))} column. Add what is "
            f"missing, or pass column_order= with a name for every column in the file's "
            f"order if the header is wrong."
        )
    if unknown and column_order is None and names_species:
        raise ValueError(
            f"Influent source {source} has a header that mixes species of model "
            f"'{model.name}' with names it does not know: {unknown}. Rename those "
            f"columns to 't', 'Q', 'T' or a species, or remove them, to read the file "
            f"by its names; or pass column_order= with a name for every column in the "
            f"file's order, or column_map= with the header name of 't', 'Q' and each "
            f"species to read."
        )
    by_position = _by_position(column_order or _BSM1_COLUMN_ORDER, header)
    if unknown or missing:
        return column_order, _stated_units(by_position, model, source, given)
    if column_order is None:
        refuse_repeated(f"Influent source {source}", names)
    elif len(set(names)) < len(names):
        # The header cannot say which of its repeated columns is meant.
        return column_order, _stated_units(by_position, model, source, given)
    if column_order is not None and list(column_order) != names:
        raise ValueError(
            f"Influent source {source} has the header {header}, which disagrees "
            f"with column_order {list(column_order)}; leave column_order out to "
            f"read the columns by their names."
        )
    return names, _stated_units(dict(zip(names, header, strict=True)), model, source, given)


def _by_position(column_order: list[str], header: list[str]) -> dict[str, str]:
    """``{column: its header}`` for a header read by position, empty when it has
    another number of columns than ``column_order`` names (the rows are then
    refused, or it is a title line).

    A row with text in one cell alone is a title a spreadsheet padded to the
    data's width, so what it holds in brackets is no unit unless it reads as one
    (``time [h]`` over unnamed columns)."""
    if len(header) != len(column_order):
        return {}
    named = [h for h in header if h.strip()]
    if len(named) == 1 and not _readable(split_unit(named[0])[1]):
        return {}
    return dict(zip(column_order, header, strict=True))


def _stated_units(
    columns: dict[str, str],
    model: CompiledModel,
    source: str,
    given: dict[str, str] | None = None,
) -> dict[str, str]:
    """The units a file's header states for the columns read: those other than
    the column's own (the model's, or a laboratory measurement's), which the data
    are converted from.

    Parameters
    ----------
    columns : dict of str to str
        What each column read is (``"t"``, ``"Q"``, ``"T"``, a species, a
        measurement) -> its header as written. Other names are passed over.
    model : CompiledModel
    source : str
        The file, for the message.
    given : dict of str to str, optional
        The caller's ``units``. A flow stating no unit, beside a time that states
        one, is in m3 per that time unit, as ``StreamSeries.to_dataframe`` writes
        it, unless this says what it is in; and this wins over a stated unit
        that cannot be read.

    Raises
    ------
    ValueError
        If a unit cannot be read and ``given`` does not name its column. The
        message gives the column, the unit and the ``units=`` entry that
        settles it.
    """
    from aquakin.plant.characterize import LAB_MEASUREMENTS

    given = given or {}
    clock = model.time_unit
    own = {"t": clock, "Q": clock and f"m3/{clock}", "T": "K", **LAB_MEASUREMENTS}
    own |= model.species_units
    stated = {n: split_unit(h)[1] for n, h in columns.items() if n in own}
    units, unread = {}, []
    for name, unit in stated.items():
        target = own[name]
        if not unit or _spelled_alike(unit, target or ""):
            continue
        if not _readable(unit):
            # With no unit of its own the column has nothing to be converted to.
            if target and name not in given:
                unread.append(name)
        elif name in ("Q", "T") or not units_match(unit, target or ""):
            units[name] = unit
    if unread:
        entry = {n: own[n] for n in unread}
        listed = ", ".join(f"{stated[n]!r} of the column {columns[n]!r}" for n in unread)
        raise ValueError(
            f"Influent source {source} states units aquakin cannot read: {listed}. If the "
            f"values are in the units they are read in, pass units={entry}; "
            f"if they are in others, name those there, or convert the column where the "
            f"quantity differs (mg NH4/L is not mg N/L)."
            f"{refusal_hint(' '.join(str(stated[n]) for n in unread))}"
        )
    if "t" in units and not stated.get("Q") and "Q" not in given:
        units["Q"] = f"m3/{units['t']}"
    return units


def _readable(unit: str | None) -> bool:
    """Whether ``unit`` is one the data can be converted from."""
    return bool(unit) and (parse_units(unit) is not None or temperature_scale(unit) is not None)


def _spelled_alike(a: str, b: str) -> bool:
    """Whether two units are the same text, spaces aside."""
    return a.replace(" ", "") == b.replace(" ", "")


def _same_unit(a: str, b: str) -> bool:
    """Whether two units are one unit, however each is written."""
    if a == b or units_match(a, b):
        return True
    scale = temperature_scale(a)
    return scale is not None and scale == temperature_scale(b)


def _with_header_units(
    units: dict[str, str] | None, stated: dict[str, str], source: str
) -> dict[str, str] | None:
    """The units an influent's data are in: ``units`` as the caller gave them,
    with the units the file's header states.

    Raises
    ------
    ValueError
        If the caller's ``units`` give a column another unit than its header.
    """
    if not stated:
        return units
    given = dict(units or {})
    clash = sorted(k for k in stated if k in given and not _same_unit(given[k], stated[k]))
    if clash:
        raise ValueError(
            f"Influent source {source} states "
            + ", ".join(f"{k} in {stated[k]!r}" for k in clash)
            + " in its header, but units gives "
            + ", ".join(f"{k} in {given[k]!r}" for k in clash)
            + "; leave those units out to read the columns in the header's."
        )
    return {**stated, **given}


def _looks_like_header(line: str) -> bool:
    """True if a line is a column-name header rather than a numeric data row: it
    contains a letter and at least one token that does not parse as a number."""
    if not any(c.isalpha() for c in line):
        return False
    tokens = line.replace(",", " ").split()
    try:
        [float(tok) for tok in tokens]
    except ValueError:
        return True  # a non-numeric token -> header
    return False  # all numeric (e.g. scientific notation) -> data


def _parse_named_table(
    text: str, delimiter: str | None, what: str = "Influent", columns=None
) -> tuple[list[str], np.ndarray]:
    """Parse a headered table: the first non-comment line is the column-name
    header, the rest are numeric rows. Returns ``(header, data (n_t, n_cols))``.
    ``what`` names the table in an error (``"Influent"``, ``"Noise record"``).

    Every row has as many fields as the header, a blank cell counting as one.
    The columns named in ``columns`` (every column when it is ``None``) must be
    numeric in every row; any other column is not parsed and reads as NaN, so a
    blank or text column the caller does not use is passed over."""
    header: list[str] | None = None
    parsed: list[int] = []
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if header is None:
            header = _header_fields(line, delimiter)
            parsed = [i for i, name in enumerate(header) if columns is None or name in columns]
            continue
        toks = _tokenize(*_comma_decimal_as_standard(line, delimiter))
        if len(toks) != len(header):
            raise ValueError(
                f"{what} row '{raw}' has {len(toks)} fields but the header {header} "
                f"names {len(header)}."
            )
        row = np.full(len(header), np.nan)
        for i in parsed:
            try:
                row[i] = float(toks[i])
            except ValueError as exc:
                raise ValueError(
                    f"{what} row '{raw}' has a non-numeric field in column "
                    f"'{header[i]}': {toks[i]!r}"
                ) from exc
        rows.append(row)
    if header is None or not rows:
        raise ValueError(f"{what} table needs a header row and at least one data row.")
    return header, np.asarray(rows)


def _influent_from_column_map(
    text: str,
    model,
    column_map: dict,
    fractions,
    delimiter,
    source: str,
    units: dict[str, str] | None = None,
) -> InfluentSeries:
    """Build an :class:`InfluentSeries` from an arbitrary-header CSV via a
    role -> header ``column_map``, fractionating any mapped aggregate columns
    into ASM1 states per row. See :func:`read_influent_csv`."""
    from aquakin.plant.characterize import (
        fraction_overrides,
        fractionate,
        in_model_units,
        model_fractions,
    )

    header, data = _parse_named_table(text, delimiter, columns=set(column_map.values()))
    refuse_repeated(f"Influent source {source}", header, set(column_map.values()))
    pos = {name: i for i, name in enumerate(header)}

    def col(role: str):
        name = column_map[role]
        if name not in pos:
            raise ValueError(
                f"column_map role '{role}' -> column '{name}' is not in the "
                f"file header {header} (source {source})."
            )
        return data[:, pos[name]]

    for required in ("t", "Q"):
        if required not in column_map:
            raise ValueError(f"column_map must map the '{required}' role.")
    t = col("t")
    Q = col("Q")
    T = col("T") if "T" in column_map else None

    # Aggregate measurement columns -> per-row fractionation into ASM1 states.
    stated = _stated_units(column_map, model, source, units)
    units = _with_header_units(units, stated, source) or {}
    mapped = [r for r in _AGGREGATE_ROLES if r in column_map]
    aggregates = {r: _in_lab_unit(r, col(r), units.get(r), source) for r in mapped}
    units = {k: v for k, v in units.items() if k not in mapped} or None
    produced: dict = {}
    if aggregates:
        for need in ("total_cod", "tkn"):
            if need not in aggregates:
                raise ValueError(
                    f"column_map maps aggregate measurements but not '{need}', "
                    f"which the influent fractionation requires."
                )
        kw: dict[str, Any] = dict(aggregates)
        overrides = None if fractions is None else fraction_overrides(fractions)
        kw["fractions"] = model_fractions(model, overrides)
        produced = in_model_units(model, fractionate(**kw))

    n_t = data.shape[0]
    C = np.zeros((n_t, model.n_species))
    for sp in model.species:
        if sp in column_map:  # a directly-mapped species
            C[:, model.species_index[sp]] = col(sp)
        elif sp in produced:  # a fractionated state
            C[:, model.species_index[sp]] = np.asarray(produced[sp])
        # otherwise left at zero (zero-based influent)

    return InfluentSeries(
        t=jnp.asarray(t),
        Q=jnp.asarray(Q),
        C=jnp.asarray(C),
        model=model,
        T=None if T is None else jnp.asarray(T),
        units=units,
    )


def _in_lab_unit(role: str, values, unit: str | None, source: str):
    """A measurement column in the unit :func:`~aquakin.plant.characterize.fractionate`
    takes it in, from the unit it is in (``None``: that one).

    Raises
    ------
    ValueError
        If the unit is of another quantity (an alkalinity in moles, where it is
        read as mg CaCO3/L), or cannot be read.
    """
    from aquakin.plant.characterize import LAB_MEASUREMENTS

    working = LAB_MEASUREMENTS[role]
    if unit is None or _spelled_alike(unit, working):
        return values
    # mg CaCO3/L is a mass per volume whose currency no unit string states, and
    # laboratories write a COD as the oxygen it demands.
    targets = ("g/m3",) if role == "alkalinity" else (working, working.replace("COD", "O2"))
    for target in targets if parse_units(unit) is not None else ():
        try:
            factor = conversion_factor(unit, target)
        except ValueError:
            continue
        return values if factor in (None, 1.0) else values * factor
    raise ValueError(
        f"Influent source {source} has {role} in {unit!r}, which is not a unit it can be "
        f"read in (its own is {working}); convert the column.{refusal_hint(unit)}"
    )


def load_bsm1_influent(profile: str, model: CompiledModel) -> InfluentSeries:
    """Load one of the BSM1 influent series.

    Parameters
    ----------
    profile : {"dry", "rain", "storm"}
        Which BSM1 influent to load.
    model : CompiledModel
        ASM1 model (the influent species map to ASM1 state ordering).

    Returns
    -------
    InfluentSeries

    Notes
    -----
    These are the benchmark's own dry-weather, rain and storm series (Alex et
    al. 2008): 15-minute samples over 14 days, mapped to the ASM1 species as
    the benchmark does (alkalinity 7 mol/m³; no autotrophs, inert products,
    oxygen or nitrate in the feed), so dynamic results compare directly with
    the published EQI / OCI. The last sample is repeated at day 14, since the
    benchmark holds its final value. Times are in days, flow in m³/d, concentrations
    in g_COD/m³ or g_N/m³ following ASM1 conventions.
    """
    if profile not in ("dry", "rain", "storm"):
        raise ValueError(f"profile must be 'dry', 'rain', or 'storm'; got {profile!r}")
    resource = files("aquakin.plant.bsm.data") / f"BSM1_{profile}.csv"
    if not resource.is_file():
        raise FileNotFoundError(
            f"BSM1 influent file 'BSM1_{profile}.csv' not found in package data."
        )
    # Parse the package data directly from text -- no temporary-file round-trip.
    # The layout is given, so a model with only some of the ASM1 species reads it.
    return _influent_from_text(
        resource.read_text(encoding="utf-8"),
        model,
        column_order=_BSM1_COLUMN_ORDER,
        source=f"BSM1_{profile}.csv",
        units=_declared_for(model, _BSM1_INFLUENT_UNITS),
    )


def load_bsm2_influent(profile: str, model: CompiledModel) -> InfluentSeries:
    """Load one of the BSM2 influent files.

    Parameters
    ----------
    profile : {"dry", "rain", "storm"}
        Which BSM2 influent to load.
    model : CompiledModel
        ASM1 model (the water-line influent species map to ASM1 ordering).

    Returns
    -------
    InfluentSeries

    Notes
    -----
    These files are **synthesised** (``scripts/generate_bsm2_influent.py``): they
    follow the BSM2 constant-influent composition (Gernaey et al. 2014) plus a
    diurnal flow / load pattern, but are not the canonical 609-day IWA series.
    The layout is the BSM1 columns plus a time-varying influent temperature
    ``T`` (stored in degC; returned as ``InfluentSeries.T`` in Kelvin), which
    drives the ASM1 temperature corrections seasonally -- pair the model with
    :func:`aquakin.plant.bsm.bsm2_asm1_model` so the kinetics reference the
    BSM2 15 degC base. TSS is omitted (it is derived, not a state).
    """
    if profile not in ("dry", "rain", "storm"):
        raise ValueError(f"profile must be 'dry', 'rain', or 'storm'; got {profile!r}")
    resource = files("aquakin.plant.bsm.data") / f"BSM2_{profile}.csv"
    if not resource.is_file():
        raise FileNotFoundError(
            f"BSM2 influent file 'BSM2_{profile}.csv' not found in package data."
        )
    # The file stores temperature in degC, which the series converts to kelvin.
    return _influent_from_text(
        resource.read_text(encoding="utf-8"),
        model,
        column_order=_BSM2_COLUMN_ORDER,
        source=f"BSM2_{profile}.csv",
        units=_declared_for(model, _BSM2_INFLUENT_UNITS),
    )


@dataclass
class InfluentExpression:
    """An influent whose flow, temperature and composition are expressions of time.

    The counterpart of :class:`InfluentSeries` for a feed that follows a
    *pattern* rather than a measured record: a diurnal flow, a weekly load, a
    step test. Each value is read by :mod:`aquakin.core.time_expr`, so it is a
    plain string in a flowsheet spec -- it fingerprints, diffs and round-trips,
    and needs no table file beside it::

        InfluentExpression(
            model,
            Q="18446 + 4000*sin(2*pi*t)",
            composition={"SNH": "31.6 + 8*sin(2*pi*t - 0.5)", "SS": 69.5},
        )

    A value may equally be a plain number, which costs nothing extra, so a
    partly-patterned feed needs no ceremony for the parts that are constant.

    ``t`` is the plant's clock. The expressions are written on
    ``time_unit`` (the model's when not given) and :meth:`in_time_unit` puts
    them on the plant's, so an expression written in days still means days on a
    plant running on hours.

    Attributes
    ----------
    model : CompiledModel
        Kinetic model whose species the composition names.
    Q : str or float
        Volumetric flow, as an expression of ``t`` or a constant.
    composition : dict[str, str or float], optional
        Species name -> expression or constant. A species not named is absent
        from the feed (zero), as with ``InfluentSeries.constant(base="zero")``.
    T : str or float, optional
        Feed temperature; ``None`` (default) leaves the influent
        temperature-agnostic, as in :class:`InfluentSeries`.
    units : dict[str, str], optional
        The units the values are given in, keyed by ``"t"``, ``"Q"``, ``"T"``
        or a species name -- read exactly as :class:`InfluentSeries` reads them,
        except that the conversion is applied as the expression is evaluated
        rather than to stored data (a string cannot be scaled in place). A
        ``Q`` unit needs a clock to convert to: on a model with no inferable
        time unit, give ``time_unit`` (or ``units["t"]``), or it raises
        ``ValueError``.
    time_unit : str, optional
        The clock the expressions are written on; the model's when ``None``.
        ``units["t"]`` sets it too, and wins when both are given. A value that
        is not a unit of time raises ``ValueError``.
    constants : dict[str, float], optional
        Named numbers the expressions may read beside ``t``
        (``Q="Q0 * (1 + A*sin(2*pi*t))"`` with ``constants={"Q0": 20600.0,
        "A": 0.3}``). On a plant each is the parameter ``"<influent>.<name>"``,
        so a sensitivity, a calibration or a sweep reaches the numbers of the
        pattern; the values given are the defaults. Every constant must be read
        by one of the expressions, and none may be named ``T_offset`` (the
        plant parameter of an influent's temperature offset).

    See Also
    --------
    InfluentSeries : the same feed as a measured record of samples.
    aquakin.core.time_expr : the expression language, and what it can call.
    """

    model: CompiledModel
    Q: str | float = 0.0
    composition: dict[str, str | float] | None = None
    T: str | float | None = None
    units: dict[str, str] | None = None
    time_unit: str | None = None
    #: The clock ``at()`` is called on; set by :meth:`in_time_unit`, else the
    #: expressions' own, so a standalone influent needs no plant to be read.
    clock: str | None = None
    # Last, so that a call by position written before it existed means the same.
    constants: dict[str, float] | None = None
    # As on InfluentSeries: the measurements its composition was characterized from.
    _aquakin_lab: LabRecord | None = field(default=None, init=False, repr=False, compare=False)
    # As on InfluentSeries: the time_unit a spec's entry declared.
    _aquakin_clock: str | None = field(default=None, init=False, repr=False, compare=False)
    # As on InfluentSeries: what the measurements gave it.
    _aquakin_made: dict | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.composition = dict(self.composition or {})
        self.constants = {str(k): float(v) for k, v in (self.constants or {}).items()}
        if TEMPERATURE_OFFSET in self.constants:
            raise ValueError(
                f"the constant '{TEMPERATURE_OFFSET}' has the name of the influent's "
                "temperature-offset parameter, and both would be the parameter of that "
                "name; rename the constant"
            )
        unknown = sorted(s for s in self.composition if s not in self.model.species_index)
        if unknown:
            from aquakin.core.hints import did_you_mean

            hint = did_you_mean(unknown[0], list(self.model.species))
            raise ValueError(
                f"composition names {unknown}, which are not species of model "
                f"'{self.model.name}'.{hint}"
            )
        # An unreadable clock would otherwise give no conversion factor, which
        # reads as a scale of 1.
        for what in ("time_unit", "clock"):
            if getattr(self, what) is not None:
                check_time_unit(getattr(self, what), what)
        if self.units:
            _check_declared_units(self.units, self.model)
        self._read_expressions()

    def recheck(self) -> None:
        """Compile the expressions again, as a plant does after one was assigned
        (``influent.Q = "10 + t"``), with every check a new influent gets."""
        self.__post_init__()

    def _read_expressions(self) -> None:
        # Read every expression now, so a typo is a load-time error naming the
        # field rather than a failure inside the first solve.
        self._compile()
        self.check_temperature_scale()
        self._check_constants_read()

    def check_temperature_scale(self, values=None, owner: str = "the influent's") -> None:
        """Refuse a ``T`` on the other scale from the one it is declared in.

        ``T`` is read as written (Celsius when ``units["T"]`` says so, else
        kelvin) at the start of its clock, ``t = 0``, with ``values`` for its
        named constants, through the check every temperature entry point uses
        (:func:`~aquakin.core.temperature.refuse_temperature_on_other_scale`).
        An expression that reads on its scale at ``t = 0`` and leaves it later
        is not found; a traced value is not checked. Called when the influent
        is built, and by a plant run whose parameters set its constants.

        Parameters
        ----------
        values : mapping of str to array-like, optional
            The constants' values (``None``: those given).
        owner : str, optional
            What the message calls the influent.

        Raises
        ------
        ValueError
            If ``T`` reads as the other scale; the message gives the value to pass.
        """
        if self.T is None:
            return
        _refuse_T_on_other_scale(self._T_written(0.0, values), self.units, owner)

    def _values(self) -> dict:
        """Each expression's name to its value: the flow, the temperature when
        given, then the composition."""
        values = {"the flow": self.Q}
        if self.T is not None:
            values["the temperature"] = self.T
        assert self.composition is not None, "__post_init__ makes it a dict"
        values.update({f"species '{sp}'": v for sp, v in self.composition.items()})
        return values

    def _check_constants_read(self) -> None:
        """Refuse a constant none of the expressions reads, as a unit's are."""
        assert self.constants is not None, "__post_init__ makes it a dict"
        read: set[str] = set()
        for what, value in self._values().items():
            read.update(time_expression_reads(value, tuple(self.constants), what=what))
        unread = [name for name in self.constants if name not in read]
        if unread:
            raise ValueError(
                f"no expression of the influent reads the constant '{unread[0]}'; "
                "use it in one, or remove it"
            )

    @property
    def _expression_clock(self) -> str | None:
        """The clock the expressions are written on."""
        return (self.units or {}).get("t") or self.time_unit or self.model.time_unit

    def _scale(self, key: str, target: str) -> float:
        """Factor from the declared unit of ``key`` to ``target`` (1 when nothing
        is declared, or the target cannot be read)."""
        factor = _declared_factor(self.units or {}, key, target, self.model)
        return 1.0 if factor is None else factor

    def _compile(self) -> None:
        """Build the callables ``at`` evaluates, with the unit factors folded in.

        A declared unit cannot be applied to the stored value the way
        :class:`InfluentSeries` scales its arrays -- the value is a string -- so
        it is applied to the result instead, which is the same number.
        """
        expr_clock = self._expression_clock
        caller_clock = self.clock or expr_clock
        time_scale = 1.0
        if expr_clock is not None and caller_clock is not None and caller_clock != expr_clock:
            factor = conversion_factor(caller_clock, expr_clock)
            if factor is not None:
                time_scale = factor

        constants = self.constants
        # Every compiled expression, for switch_times.
        self._expressions = []

        def read(value, what, out_scale=1.0, offset=0.0):
            fn = compile_time_expression(
                value, time_scale=time_scale, what=what, constants=constants
            )
            self._expressions.append(fn)
            if out_scale == 1.0 and offset == 0.0:
                return fn
            return lambda t, values=None, f=fn, s=out_scale, o=offset: f(t, values) * s + o

        flow_target = "" if caller_clock is None else f"m3/{caller_clock}"
        # Q is declared per the expressions' own clock; it leaves per the
        # caller's, so the two conversions compose.
        if not expr_clock:
            _refuse_clockless_units(self.units or {}, ("Q",), self.model)
        q_scale = self._scale("Q", f"m3/{expr_clock}" if expr_clock else "")
        if expr_clock is not None and caller_clock is not None and flow_target:
            per_clock = conversion_factor(f"m3/{expr_clock}", flow_target)
            if per_clock is not None:
                q_scale *= per_clock
        self._Q_fn = read(self.Q, "the flow", q_scale)

        self._T_fn = None
        if self.T is not None:
            celsius = temperature_scale((self.units or {}).get("T", "")) == "celsius"
            t_scale = 1.0 if celsius else self._scale("T", "K")
            self._T_fn = read(self.T, "the temperature", t_scale, ZERO_CELSIUS if celsius else 0.0)
            # ``read`` appended the expression as written, before its unit factor.
            self._T_written = self._expressions[-1]

        self._C_fns = []
        assert self.composition is not None, "__post_init__ makes it a dict"
        for species, value in self.composition.items():
            scale = self._scale(species, self.model.species_units.get(species, ""))
            self._C_fns.append(
                (self.model.species_index[species], read(value, f"species '{species}'", scale))
            )

    def flow_varies(self) -> bool:
        """Whether the flow is an expression that reads ``t``: one over named
        constants alone is constant in time, like a number."""
        assert self.constants is not None, "__post_init__ makes it a dict"
        return "t" in time_expression_reads(self.Q, tuple(self.constants), what="the flow")

    def in_time_unit(self, time_unit: str | None) -> InfluentExpression:
        """This influent read on the clock ``time_unit``.

        The expressions are unchanged -- they still mean what they said on their
        own clock; only the ``t`` they are given, and the flow they return, are
        converted. Returns ``self`` when there is nothing to change.
        """
        if time_unit is None or time_unit == (self.clock or self._expression_clock):
            return self
        return dataclasses.replace(self, clock=time_unit)

    def switch_constants(self) -> frozenset[str]:
        """The named constants that set when the feed switches or jumps
        (:attr:`~aquakin.core.time_expr.TimeExpression.switch_constants`)."""
        return frozenset().union(*(f.switch_constants for f in self._expressions))

    def switch_times(self, values: Mapping[str, ArrayLike] | None = None) -> jnp.ndarray:
        """The times at which the feed's ``step`` calls switch.

        Every value (the flow, temperature and composition) is searched
        (:meth:`~aquakin.core.time_expr.TimeExpression.switch_times`), on the
        clock :meth:`at` is called on, so a plant solve can end a step on each
        and a short interval of the pattern (a two-second dose) is not stepped
        over.

        Parameters
        ----------
        values : mapping of str to array-like, optional
            As for :meth:`at`: each constant's value, possibly traced.

        Returns
        -------
        jnp.ndarray
            The switch times, unsorted, shape ``(n,)``.
        """
        return jnp.concatenate([fn.switch_times(values) for fn in self._expressions])

    def repeating_switches(self, values: Mapping[str, ArrayLike] | None = None) -> jnp.ndarray:
        """The feed's switches that repeat
        (:meth:`~aquakin.core.time_expr.TimeExpression.repeating_switches`), as
        :meth:`switch_times` searches and reads them: rows of a time and a
        period, shape ``(n, 2)``."""
        return jnp.concatenate([fn.repeating_switches(values) for fn in self._expressions])

    def unlocated_switches(self) -> list[str]:
        """The feed's expressions that switch at a time a solve cannot find
        (:attr:`~aquakin.core.time_expr.ClockSwitches.unlocated`)."""
        assert self.composition is not None, "__post_init__ makes it a dict"
        written = [self.Q, *([] if self.T is None else [self.T]), *self.composition.values()]
        pairs = zip(written, self._expressions, strict=True)
        return [str(text) for text, fn in pairs if fn.unlocated_switches]

    def at(self, t: jnp.ndarray, values: Mapping[str, ArrayLike] | None = None) -> Stream:
        """Return the influent :class:`Stream` at time ``t``.

        Every value is evaluated at ``t``; a species the composition does not
        name is zero.

        Parameters
        ----------
        t : jnp.ndarray
            The time, on the influent's clock.
        values : mapping of str to array-like, optional
            The value of each of :attr:`constants` this evaluation reads, which
            may be traced (a plant passes its parameters); ``None`` reads the
            values given at construction.

        Returns
        -------
        Stream
            The influent at ``t``.
        """
        t = jnp.asarray(t, dtype=float)
        C = jnp.zeros(self.model.n_species)
        for index, fn in self._C_fns:
            C = C.at[index].set(jnp.asarray(fn(t, values), dtype=float))
        T = None if self._T_fn is None else jnp.asarray(self._T_fn(t, values), dtype=float)
        return Stream(
            Q=expression_flow(self, t, values),
            C=C,
            model=self.model,
            scalars=make_scalars(T=T),
        )


def expression_flow(
    feed: InfluentExpression, t: ArrayLike, values: Mapping[str, ArrayLike] | None = None
) -> jnp.ndarray:
    """The flow of ``feed`` alone at ``t``, without its composition.

    Parameters
    ----------
    feed : InfluentExpression
        The influent.
    t : array-like
        The time or times, on the influent's clock.
    values : mapping of str to array-like, optional
        As for :meth:`InfluentExpression.at`.

    Returns
    -------
    jnp.ndarray
        The flow, of the shape of ``t``.
    """
    t = jnp.asarray(t, dtype=float)
    return jnp.broadcast_to(jnp.asarray(feed._Q_fn(t, values), dtype=float), t.shape)


def written_clock(feed: InfluentSeries | InfluentExpression) -> str | None:
    """The clock a feed's own times and flows are written on.

    An :class:`InfluentExpression`'s expressions are written on its
    ``units["t"]``, else its ``time_unit``, else its model's; an
    :class:`InfluentSeries`' samples on its declared ``units["t"]``, else its
    model's time unit. A flowsheet spec records this clock when it is not the
    plant's.

    Parameters
    ----------
    feed : InfluentSeries or InfluentExpression
        The influent.

    Returns
    -------
    str or None
        The time unit, or ``None`` when neither the feed nor its model has one.
    """
    if isinstance(feed, InfluentExpression):
        return feed._expression_clock
    return (feed.units or {}).get("t") or feed.model.time_unit


def written_as_record(settings: Mapping[str, Any]) -> bool:
    """Whether a flowsheet spec's influent settings are a constant record's.

    A constant :class:`InfluentSeries` is written as plain numbers on the plant's
    clock and in its model's units: no ``time_unit``, no ``units``, no
    ``constants`` and no species at zero (a record holds every species, so the
    absent ones are left out). Settings in exactly that form read back as that
    record; any others -- an expression, ``constants``, a clock or units of
    their own, a species written at zero -- are an
    :class:`InfluentExpression`'s, and read back as one, so a constant pattern
    keeps its own clock and units across a second save. This is the one test
    the spec reader and writer share, so they agree on which is which.

    Parameters
    ----------
    settings : Mapping[str, Any]
        The influent's ``Q``, ``T``, ``composition``, ``time_unit``, ``units``
        and ``constants``, as a spec holds them (a missing one is unset).

    Returns
    -------
    bool
        ``True`` when the settings are a constant record's.
    """
    composition = settings.get("composition") or {}
    values = (settings.get("Q"), settings.get("T"), *composition.values())
    return (
        not any(settings.get(key) for key in ("time_unit", "units", "constants"))
        and not any(is_time_expression(v) for v in values)
        and all(v != 0.0 for v in composition.values())
    )


def declare_clock(series: InfluentSeries, time_unit: str | None) -> InfluentSeries:
    """Mark ``series``' times and flows as written on ``time_unit``.

    Nothing is converted: the stored ``t`` and ``Q`` are taken to be per
    ``time_unit`` as they stand, and :meth:`InfluentSeries.in_time_unit`
    converts them to the plant's clock. A time or flow unit the series already
    declares is left as it is. The series is changed in place and returned, so
    what a reader recorded on it (the file :func:`read_influent_table` read)
    is kept.

    Parameters
    ----------
    series : InfluentSeries
        The influent, as just read.
    time_unit : str or None
        The clock its values are written on; ``None`` or the model's own time
        unit leaves the series as it is.

    Returns
    -------
    InfluentSeries
        ``series``.

    Raises
    ------
    ValueError
        If ``time_unit`` is not a unit of time.
    """
    if time_unit is None:
        return series
    check_time_unit(time_unit)
    if time_unit == series.model.time_unit:
        return series
    series.units = {"t": time_unit, "Q": f"m3/{time_unit}"} | dict(series.units or {})
    return series


def _varies_in_time(series: InfluentSeries) -> bool:
    """Whether the record's flow, concentrations or temperature differ between
    samples. A traced record cannot be inspected, so it counts as varying."""
    return any(_differs(a) for a in (series.Q, series.C, series.T) if a is not None)


def _differs(samples) -> bool:
    """Whether an array differs between samples (its rows); a traced one counts."""
    if is_traced(samples):
        return True
    values = np.asarray(samples)
    return bool(np.any(values != values[:1]))


def influent_peaks(influent) -> dict:
    """Each species' largest concentration in ``influent``, by name: over the
    samples of a record, and at ``t = 0`` for a feed given as expressions."""
    # Concrete also when a caller's trace adds the influent.
    with jax.ensure_compile_time_eval():
        if isinstance(influent, InfluentSeries):
            # The samples themselves: read at its own times, a step (one time given
            # twice) has the value of one side only.
            C = _influent_values(influent)["C"]
        else:
            _, C = _sampled(influent, jnp.zeros(1))
        if is_traced(C):
            return {}
        return dict(zip(influent.model.species, np.asarray(C).max(axis=0), strict=True))


def warn_if_outside_records(
    influents: Mapping[str, object], t0: float, t1: float | None, time_unit: str | None
) -> None:
    """Warn once for each time-varying record the span ``(t0, t1)`` leaves, or
    that the single time ``t0`` lies outside.

    Every plant solve calls this with its span on the plant's clock before
    integrating, and a steady state with the one time it reads the influents at
    (``t1=None``): the interpolant is evaluated inside a traced solve, so it
    cannot warn itself. A record whose samples are all equal (a constant feed)
    has the same value everywhere and never warns; neither does an
    :class:`InfluentExpression`, which is defined at every time.

    Parameters
    ----------
    influents : Mapping[str, object]
        The plant's influents by name, already on the plant's clock.
    t0 : float
        The start of the solve span, or the single time read (plant clock).
    t1 : float or None
        The end of the solve span; ``None`` when the influents are read at
        ``t0`` alone (a steady state's ``influent_time``).
    time_unit : str or None
        The plant's time unit, named in the message.

    Warns
    -----
    InfluentRangeWarning
        Naming the influent, its sampled range and the span or time.
    """
    unit = f" {time_unit}" if time_unit else ""
    end = t0 if t1 is None else t1
    for name, series in influents.items():
        if not isinstance(series, InfluentSeries) or is_traced(series.t):
            continue
        if not _varies_in_time(series):
            continue
        # Read the times on the host: indexing a jnp array under a trace would
        # give a tracer even for a concrete record.
        times = np.asarray(series.t)
        first, last = float(times[0]), float(times[-1])
        leaves = []
        if t0 < first:
            leaves.append("starts before its first sample")
        if end > last:
            leaves.append("runs past its last sample")
        if not leaves:
            continue
        if t1 is None:
            where = "before its first sample" if t0 < first else "after its last sample"
            read = f"it is read at t = {t0:g}{unit}, {where}"
        else:
            read = f"the solve spans t = {t0:g} to {t1:g}{unit}: it {' and '.join(leaves)}"
        warnings.warn(
            f"Influent '{name}' is a record over t = {first:g} to {last:g}{unit}, but "
            f"{read}, where the feed is held at the nearest sample. Extend the record to "
            "cover the solve, or write a load that repeats as an InfluentExpression.",
            InfluentRangeWarning,
            stacklevel=3,
        )
