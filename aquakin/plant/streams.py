"""Streams: the data passed between units in a plant flowsheet."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.core.kernels import at_least
from aquakin.integrate._common import PlottableSolutionMixin
from aquakin.integrate._solution import species_columns
from aquakin.integrate.seam import _HasNamedSpecies
from aquakin.plant._constants import EPS_Q, per_day
from aquakin.plant.readings import reading

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@dataclass(frozen=True)
class Stream:
    """A flow stream — bulk volumetric rate plus a concentration vector.

    Streams are produced by a unit's ``compute_outputs`` and consumed by
    downstream units' ``rhs`` / ``compute_outputs`` calls. They are
    intentionally immutable per evaluation: a connection delivers the
    upstream output directly, with optional :class:`StateTranslator`
    interposed for cross-model mappings.

    Attributes
    ----------
    Q : jnp.ndarray
        Volumetric flow rate (scalar), units must be consistent across the
        plant (typically m³/d for BSM-family plants).
    C : jnp.ndarray
        Concentration vector, shape ``(n_species,)`` where species ordering
        is ``model.species``.
    model : CompiledModel
        The kinetic model whose species ordering applies to ``C``.
    scalars : Mapping[str, jnp.ndarray]
        Per-stream **side-channel** scalars carried algebraically through the
        flowsheet alongside ``Q``/``C`` -- a single open-ended map rather than a
        fixed field per quantity, so a new carried scalar needs no new field, no
        ``with_*`` copier and no ``mixed_*`` combiner. Multi-inlet units combine
        them with the one shared :func:`mixed_scalars`; pass-through units forward
        them unchanged (``scalars=s_in.scalars``). A scalar **absent from the map**
        means the stream does not carry it (an agnostic feed / a zero-flow recycle
        seed); its presence is a static structural property (consistent across RHS
        calls), so callers stay jit-safe. The two used today are:

        * ``"T"`` -- stream temperature (K); reactors read their inlet temperature
          from it for temperature-dependent kinetics and fall back to their static
          condition when it is absent.
        * ``"org"`` -- indicator-organism density (e.g. CFU/100 mL) for
          disinfection; a disinfection unit reduces it by the computed
          log-inactivation and falls back to its design ``inlet_density`` when it
          is absent.

        Read a scalar with ``stream.scalars.get(name)`` (``None`` if not carried);
        build the map for a leaf stream with :func:`make_scalars`, which drops the
        agnostic (``None``) entries.
    """

    Q: jnp.ndarray
    C: jnp.ndarray
    model: CompiledModel
    scalars: Mapping[str, jnp.ndarray] = field(default_factory=dict)

    def mass_flow(self) -> jnp.ndarray:
        """Per-species mass flow rate ``Q * C``, shape ``(n_species,)``."""
        return self.Q * self.C

    def with_C(self, C: jnp.ndarray) -> Stream:
        """Return a new stream with a new ``C`` vector, everything else (including
        the side-channel ``scalars``) preserved."""
        return replace(self, C=C)

    def with_Q(self, Q: jnp.ndarray) -> Stream:
        """Return a new stream with a new flow rate, everything else (including the
        side-channel ``scalars``) preserved."""
        return replace(self, Q=Q)


def make_scalars(**values) -> dict:
    """Assemble a :attr:`Stream.scalars` map, dropping the agnostic (``None``) entries.

    A leaf stream (an influent sample, a recycle seed) builds its side-channel map
    from named quantities that may or may not be present -- e.g.
    ``make_scalars(T=T_t)`` where ``T_t`` is ``None`` for a temperature-agnostic
    feed. Absence, not a stored ``None``, is how :func:`mixed_scalars` tells a
    stream does not carry a scalar, so ``None`` values are omitted rather than
    stored. Not specific to any scalar name -- pass whichever the stream carries."""
    return {k: v for k, v in values.items() if v is not None}


#: The temperature a heated unit's feed had, carried on its outlet beside its own
#: ``T`` so an interface modelling a heat exchanger can restore it
#: (:func:`aquakin.plant.translators.translated_scalars`).
FEED_T_SCALAR = "T_feed"
#: The side-channel scalars combined by default: temperature and feed temperature
#: (heat balances) and indicator-organism density (an indicator mass balance).
_FIRST_CLASS_SCALARS = ("T", "org", FEED_T_SCALAR)


def mixed_scalars(inputs: dict[str, Stream], names, keys=_FIRST_CLASS_SCALARS) -> dict:
    """Flow-weighted outlet value for each side-channel scalar a unit's inlets carry.

    The single shared rule every multi-inlet unit (mixer, CSTR, clarifier,
    digester) uses to combine inlet side-channel scalars -- temperature ``T`` (a
    heat balance), indicator density ``org`` (a mass balance), and any future
    scalar -- so the convention cannot drift between units or between scalars.

    The feed temperature :data:`FEED_T_SCALAR` is combined when an inlet comes from
    a heated unit; an inlet that was not heated counts at its own ``T``, which is
    what a heat exchanger would leave it at.

    For each name in ``keys``, only the inlets that actually carry it
    (``name in stream.scalars``) are combined; an inlet that does not -- a
    temperature-agnostic feed, or a zero-flow recycle seed -- is **ignored**, not
    allowed to poison the result. (A single agnostic inlet used to force the whole
    mix to ``None``; for a recycle loop seeded with an agnostic zero-flow stream
    that disabled propagation around the entire loop.) A scalar that **no** inlet
    carries is omitted from the returned map entirely, so ``name in result`` is the
    same static structural property the old per-scalar ``None`` return was (callers
    stay jit-safe). The result drops straight into a downstream ``Stream``'s
    ``scalars=``.

    Zero-flow-safe: the weighting divides by the carriers' total flow, but if that
    is ~zero (every carrier momentarily at zero flow) it falls back to their plain
    mean instead of dividing by ~0, which would otherwise collapse a temperature
    toward 0 K and feed a garbage value to any Arrhenius correction downstream.

    Parameters
    ----------
    inputs : dict[str, Stream]
        The unit's inlet streams keyed by input-port name.
    names : iterable of str
        The input-port names to combine (the unit's ``input_port_names``).
    keys : iterable of str, optional
        The scalar names to combine (default: ``T``, ``org`` and the feed temperature).

    Returns
    -------
    dict[str, jnp.ndarray]
        The flow-weighted value of each combined scalar at least one inlet carries.
    """
    out = {}
    names = list(names)
    for key in keys:
        carriers = [
            (inputs[n].Q, inputs[n].scalars[key]) for n in names if key in inputs[n].scalars
        ]
        if key == FEED_T_SCALAR and carriers:
            unheated = [
                (inputs[n].Q, inputs[n].scalars["T"])
                for n in names
                if key not in inputs[n].scalars and "T" in inputs[n].scalars
            ]
            carriers += unheated
        if carriers:
            out[key] = _flow_weighted_scalar(carriers)
    return out


def _flow_weighted_scalar(carriers) -> jnp.ndarray:
    """Flow-weighted mean of a per-stream scalar over the streams that carry it.

    ``carriers`` is a list of ``(Q, value)``. Divides the flow-weighted sum by the
    carriers' total flow, falling back to the plain mean when that total is ~zero
    (every carrier momentarily at zero flow) rather than dividing by ~0. The shared
    kernel behind :func:`mixed_scalars` -- a heat balance for ``T``, an indicator
    mass balance for ``org``."""
    Q_total = jnp.zeros(())
    weighted = jnp.zeros(())
    for q, v in carriers:
        Q_total = Q_total + q
        weighted = weighted + q * v
    mean = sum(v for _, v in carriers) / len(carriers)
    return jnp.where(Q_total > EPS_Q, weighted / (Q_total + EPS_Q), mean)


def total_flow(flows) -> jnp.ndarray:
    """Total flow ``Σ Q`` over an iterable of per-port flows.

    ``flows`` is any iterable of scalar flows -- the callers pass a generator of
    either inlet-stream flows (``inputs[n].Q``) or the concentration-free flow-map
    values (``input_flows[n]``), so the one summation rule serves a unit's
    ``compute_outputs`` and its ``flow_outputs``. The flow sibling of
    :func:`mixed_scalars` / :func:`mixed_feed`.
    """
    total = jnp.zeros(())
    for q in flows:
        total = total + q
    return total


#: How far past a bound, as a share of the flow, a flow still counts as on it when a
#: derivative is taken. A recycle loop that no water enters runs at exactly its pumps'
#: flow, less the round-off of the flow solve; read as a shortage, that round-off returns
#: every outlet to the loop, whose equation is then singular and its derivative NaN. Far
#: wider than round-off, and far below any flow that matters.
FLOW_ROUND_OFF = 1e-10


def within(x, low, high, slack=None) -> jnp.ndarray:
    """``clip(x, low, high)``, whose derivative is ``x``'s on either bound too.

    The two-sided :func:`~aquakin.core.kernels.at_least`: a pump that is off, or that takes the whole feed.

    Parameters
    ----------
    x, low, high : jax.typing.ArrayLike
        The value and its bounds. As in ``jnp.clip``, ``high`` wins where they cross.
    slack : jax.typing.ArrayLike, optional
        How far past a bound still counts as on it for the derivative (default none).

    Returns
    -------
    jnp.ndarray
        The bounded value.
    """
    x = at_least(x, low, slack)
    if slack is None:
        return jnp.where(x > high, high, x)
    return -at_least(-x, -jnp.asarray(high), slack)


def _feeds(inputs: dict[str, Stream], names) -> list[tuple[jnp.ndarray, jnp.ndarray]]:
    """Each named inlet's flow and concentrations, in the model's own units."""
    return [(s.Q, s.C) for s in (inputs[n] for n in names)]


def mixed_feed(inputs: dict[str, Stream], names) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(Q_total, C_in)`` for a Q-weighted multi-inlet feed.

    The total inflow ``Σ Q`` and the flow-weighted inlet concentration
    ``Σ(Q·C) / Σ(Q)``: what a unit without a volume (the mixer) sends on. The
    concentration companion to :func:`mixed_scalars` (which combines the side-channel
    scalars) and :func:`total_flow`. The division is guarded by the shared ``EPS_Q``,
    so a zero total inflow gives ``0`` rather than ``nan``. A tank does not dilute with
    it: see :func:`feed_dilution`.

    Parameters
    ----------
    inputs : dict[str, Stream]
        The unit's inlet streams keyed by input-port name.
    names : iterable of str
        The input-port names to combine (the unit's ``input_port_names``).

    Returns
    -------
    Q_total : jnp.ndarray
        Scalar total inflow.
    C_in : jnp.ndarray
        ``(n_species,)`` flow-weighted inlet concentration.
    """
    Q_total = jnp.zeros(())
    mass = jnp.zeros(())
    for Q, C in _feeds(inputs, names):
        Q_total = Q_total + Q
        mass = mass + Q * C
    return Q_total, mass / (Q_total + EPS_Q)


def feed_dilution(inputs: dict[str, Stream], names, C: jnp.ndarray, volume) -> jnp.ndarray:
    """What the inlets change the contents ``C`` of a full, well-mixed tank by.

    ``sum(Q_i (C_i - C)) / V``: the shared rule of every tank whose outflow is its
    inflow (the CSTR, the digesters, the primary clarifier's holding tank, the IFAS
    bulk). It is written inlet by inlet, not through the mixed inlet concentration
    ``sum(Q_i C_i) / sum(Q_i)``: that has to be given a value at no flow, and the
    derivative by a closed inflow then misses what the inflow would bring.

    Parameters
    ----------
    inputs : dict[str, Stream]
        The unit's inlet streams keyed by input-port name.
    names : iterable of str
        The input-port names to combine (the unit's ``input_port_names``).
    C : jnp.ndarray
        ``(n_species,)`` the tank's concentrations.
    volume : float or jnp.ndarray
        The tank's volume.

    Returns
    -------
    jnp.ndarray
        ``(n_species,)`` the rate of change of ``C``.
    """
    change = jnp.zeros_like(C)
    for Q, C_in in _feeds(inputs, names):
        change = change + Q * (C_in - C)
    return change / volume


def split_by_capture(
    C_in: jnp.ndarray,
    part_mask: jnp.ndarray,
    capture_frac: jnp.ndarray,
    Q_in: jnp.ndarray,
    Q_under: jnp.ndarray,
    Q_over: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Mass-conserving capture partition of a feed into underflow + overflow.

    A fraction ``capture_frac`` of each *particulate* species' inflowing mass
    (``part_mask == 1``) is captured to the underflow and the rest to the
    overflow; solubles (``part_mask == 0``) pass through at the inlet
    concentration into both outlets (the flow split carries their partition).
    Returns the two outlet concentration vectors ``(C_under, C_over)``.

    The particulate outlet concentrations are the captured / escaped mass divided
    by the (separately determined) outlet flow, guarded by ``EPS_Q``. An outlet
    whose flow is zero takes no mass: the whole particulate inflow leaves by the
    other outlet. This is the fixed-capture-fraction separation the ideal
    secondary clarifier uses. (The ideal ``%TSS`` thickener is the *same*
    partition with ``capture_frac`` equal to its solids-removal fraction, but it
    writes it as per-species thickening-factor scales because its outlet *flows*
    are concentration-dependent; the Otterpohl primary clarifier differs
    genuinely -- it partitions its well-mixed *state*, not the inflow.)
    """
    sol_mask = 1.0 - part_mask
    mass_in_p = Q_in * C_in * part_mask
    sol_C = C_in * sol_mask
    # An outlet without flow cannot carry mass: its share goes to the other
    # outlet (all to the underflow when the overflow is shut, all to the
    # overflow when the underflow is), so the split conserves every species.
    to_under = jnp.where(Q_over <= 0.0, 1.0, jnp.where(Q_under <= 0.0, 0.0, capture_frac))
    C_under = sol_C + to_under * mass_in_p / (Q_under + EPS_Q)
    C_over = sol_C + (1.0 - to_under) * mass_in_p / (Q_over + EPS_Q)
    return C_under, C_over


@dataclass(frozen=True)
class StreamSeries(_HasNamedSpecies, PlottableSolutionMixin):
    """A stream's flow and concentration trajectory over time.

    Returned by :meth:`Plant.stream`, which reconstructs a named output stream
    (e.g. the clarifier effluent) from a solution's saved states -- the plant
    integrates unit *states*, not the inter-unit streams, so the effluent is
    recomputed after the fact.

    Attributes
    ----------
    t : jnp.ndarray
        Save times, shape ``(n_t,)``.
    Q : jnp.ndarray
        Volumetric flow rate at each time, shape ``(n_t,)``.
    C : jnp.ndarray
        Concentration over time, shape ``(n_t, n_species)`` in the model's
        species ordering.
    model : CompiledModel
        The kinetic model whose species ordering applies to ``C``.
    org : jnp.ndarray, optional
        Indicator-organism density trajectory, shape ``(n_t,)``, when the stream
        carries one (e.g. downstream of a disinfection unit); ``None`` otherwise.
    T : jnp.ndarray, optional
        Temperature trajectory, shape ``(n_t,)``, when the stream carries one
        (it descends from an influent with a temperature); ``None`` otherwise.
    _requested_time_unit : str, optional
        The unit :attr:`t` is in (its solution's :attr:`PlantSolution.time_unit`),
        which backs the :attr:`time_unit` property; ``None`` falls back to the
        model's unit. A declared field, as on :class:`PlantSolution`, since the
        series is frozen.
    _flow_time_unit : str, optional
        The time unit :attr:`Q` is per (the plant's clock), which :attr:`t` need
        not be in: a solve may be asked for another. ``None`` when not known, and
        then the exporters state no unit for the flow.
    """

    t: jnp.ndarray
    Q: jnp.ndarray
    C: jnp.ndarray
    model: CompiledModel
    org: jnp.ndarray | None = None
    T: jnp.ndarray | None = None
    _requested_time_unit: str | None = None
    _flow_time_unit: str | None = None

    # C_named / C_named_many / final_named / .final come from _HasNamedSpecies
    # (shared with the reactor solutions), keyed off .C and .model.

    def reading(self, name: str, *, params=None) -> jnp.ndarray:
        """What the stream holds of ``name`` over time, in ``g/m3``.

        It takes the stream in whatever units its model declares, so a stream of
        a model in ``kg/m3`` or ``mol/L`` reads the same as one in ``g/m3``.

        Parameters
        ----------
        name : str
            ``"TSS"``, ``"COD"``, ``"BOD"`` (BOD₅ of a treated effluent),
            ``"TKN"``, ``"NOx"``, ``"TN"`` or ``"TP"``.
        params : array-like, optional
            The model parameters its contents (``i_XB``) are read at; the
            model's defaults if omitted.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_t,)``.

        Raises
        ------
        KeyError
            If ``name`` is not a reading, or the model carries none of it.
        ValueError
            If the model does not determine it (a TSS or a BOD).

        Examples
        --------
        >>> plant.stream(sol, "effluent").reading("TKN")  # doctest: +SKIP
        """
        return reading(self.C, self.model, name, params=params)

    def load(self, name: str, *, params=None) -> jnp.ndarray:
        """The mass of ``name`` the stream carries over time, in ``kg/d``.

        Parameters
        ----------
        name, params
            As for :meth:`reading`.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_t,)``.

        Raises
        ------
        KeyError, ValueError
            As for :meth:`reading`; ``ValueError`` also when the time unit the
            flow is per is not known (a series built without its plant).
        """
        if self._flow_time_unit is None:
            raise ValueError(
                f"the {name} load needs the time unit the stream's flow is per, which a series "
                "from plant.stream(...) carries and this one does not; multiply its Q by "
                "reading(...) instead"
            )
        return self.reading(name, params=params) * per_day(self.Q, self._flow_time_unit) * 1e-3

    def to_dataframe(self, *, units_in_columns: bool = False, units=None):
        """Return the stream trajectory as a pandas ``DataFrame``.

        One row per save time, indexed by time ``t``, with a flow column ``Q``,
        a temperature column ``T`` (K) when the stream carries a temperature,
        then one column per species (in model ordering).

        Parameters
        ----------
        units_in_columns : bool, optional
            If ``True``, append ``" [unit]"`` to each column label, the flow's
            included (``Q [m3/d]``); otherwise columns are bare names and their
            units are stored in ``df.attrs["units"]``.
        units : str or dict[str, str], optional
            Units to tabulate the species in: one for every species, or
            ``{species: unit}`` for some of them (the rest stay in the model's
            units). Converted as by :meth:`C_named`; the labels and
            ``df.attrs["units"]`` give the units used. ``Q`` stays in m3 per
            the plant's time unit.

        Returns
        -------
        pandas.DataFrame

        Raises
        ------
        ImportError
            If pandas (an optional dependency) is not installed.
        """
        from aquakin.integrate._common import build_dataframe

        columns, units = species_columns(self.model, self.C, units)
        if self.T is not None:
            columns, units = [("T", self.T), *columns], {"T": "K", **units}
        columns = [("Q", self.Q), *columns]
        if self._flow_time_unit:
            units = {"Q": f"m3/{self._flow_time_unit}", **units}
        return build_dataframe(
            self.t,
            columns,
            index_name="t",
            units=units,
            units_in_columns=units_in_columns,
            index_units={"t": self.time_unit},
        )

    def to_csv(self, path_or_buf=None, *, units_in_columns: bool = True, units=None, **kwargs):
        """Write the stream trajectory to CSV (delegates to :meth:`to_dataframe`).

        :func:`~aquakin.plant.influent.read_influent_csv` reads the file back,
        its temperature included, so the stream can feed another plant. The
        flow is per the plant's time unit and the times are in the solve's, so
        the header states both (``t [h]``, ``Q [m3/d]``).

        ``units_in_columns`` defaults to ``True`` so the written file is
        self-describing (a CSV cannot carry ``df.attrs``); ``units`` picks the
        units to write the species in. Extra keyword arguments are forwarded to
        ``pandas.DataFrame.to_csv``.
        """
        df = self.to_dataframe(units_in_columns=units_in_columns, units=units)
        return df.to_csv(path_or_buf, **kwargs)
