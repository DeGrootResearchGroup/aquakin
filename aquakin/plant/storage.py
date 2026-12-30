"""Variable-volume storage tank with a level-gated overflow bypass.

A storage (equalization) tank buffers a stream of variable flow: it stores
liquid up to a maximum volume and releases it at a controlled output flow,
smoothing the load it passes downstream. In BSM2 it sits on the reject-water
recycle line, holding the high-ammonia thickener/dewatering liquor so it can be
returned to the plant front at a controlled rate rather than as an
uncontrolled spike.

The tank is a completely-mixed, variable-volume CSTR with **no reactions**::

    dV/dt   = Q_in_stored - Q_out
    dC_i/dt = Q_in_stored / V * (C_in,i - C_i)

with a level-gated automatic bypass that protects the tank's volume limits:

- normal (``empty_frac < V/Vmax < full_frac``): store the inflow, release the
  requested output flow ``Q_out``;
- full and filling (``V`` at ``full_frac*Vmax`` and ``Q_in`` above the ``Q_out`` it
  asks for at that level): divert the whole inflow to the bypass outlet (do not
  overfill). The feed turns to the bypass over the band of :data:`STORAGE_BAND` of
  ``Vmax`` below the full level, so the tank settles at that level. One started
  above it spills the excess over the bypass;
- full and draining (``Q_in <= Q_out``): behave normally (the tank is emptying);
- empty (``V`` at ``empty_frac*Vmax``): release no more than arrives
  (``Q_out -> min(Q_out, Q_in)``), so the tank cannot drain below its lower
  limit. The release ramps to that limit over a band of :data:`STORAGE_BAND`
  of ``Vmax`` below the empty level (:func:`limited_release`), and never below
  one band above the tank's bottom, so the right-hand side stays continuous and
  a tank released faster than it is fed holds its level there rather than
  switching its pump on and off.

The two outlets (``out`` -- the released stream at tank concentration, and
``bypass`` -- the diverted inflow at inlet concentration) are recombined
downstream. The flow split depends on the tank's own liquid volume (a state),
which the unit reads from the :class:`~aquakin.plant.units.FlowContext` the
plant passes into :meth:`flow_outputs` when resolving the flow network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from aquakin.core.kernels import at_least
from aquakin.plant._constants import check_fraction, check_not_negative, check_positive
from aquakin.plant.sized import SizedUnit
from aquakin.plant.state_layout import StateLayout, scalar, species_block
from aquakin.plant.streams import Stream, within
from aquakin.plant.units import DeclaredStateUnit, context_state

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel

# The least volume the feed mixes with, as a fraction of ``Vmax``. A tank that starts
# empty takes up its feed's concentrations at ``Q_in/V``, which has no bound as ``V``
# rises from 0: at a floor near zero no step can follow the first inflow. At this
# one the tank misses less than 1e-6 of the mass it holds once half full.
_MIXING_FLOOR = 1e-6

#: The level band, as a fraction of a holding volume, over which a release pump
#: that would draw it below its lower limit cuts back to what arrives
#: (:func:`limited_release`). Ramping linearly keeps the right-hand side
#: continuous, so the solve and its gradient need no event at that level.
STORAGE_BAND = 0.01


def limited_release(level, cut_out, band, demand, supply, refills: bool = False):
    """A release that cannot drain a holding volume below its lower limit.

    Above ``cut_out + band`` the pump delivers ``demand``; at ``cut_out`` and
    below it delivers ``min(demand, supply)``, what arrives at most; in between
    it ramps linearly from one to the other, so the release is continuous in
    the level and a volume drained faster than it is fed settles at ``cut_out``
    instead of switching the pump on and off at a level.

    Parameters
    ----------
    level : jax.typing.ArrayLike
        Liquid volume held (m³).
    cut_out : jax.typing.ArrayLike
        Level (m³) at and below which the pump releases only what arrives.
    band : jax.typing.ArrayLike
        Width (m³) of the ramp above ``cut_out``; positive.
    demand : jax.typing.ArrayLike
        Requested release (m³ per time).
    supply : jax.typing.ArrayLike
        Inflow to the holding volume (m³ per time).
    refills : bool, optional
        Whether the ramp goes on down below ``cut_out``, to no release at the
        least, so that a volume below it fills up to it. The release then has one
        slope through the level the volume rests at. Default ``False``.

    Returns
    -------
    jnp.ndarray
        The release (m³ per time).
    """
    pumping = jnp.clip((level - cut_out) / band, -1.0 if refills else 0.0, 1.0)
    release = pumping * demand + (1.0 - pumping) * jnp.where(supply < demand, supply, demand)
    release = at_least(release, 0.0) if refills else release
    # Neither fed nor asked for: a pump that opens finds only what is held, and a feed
    # that starts is not released. No one branch above has both derivatives.
    idle = (demand == 0.0) & (supply == 0.0)
    return jnp.where(idle, at_least(pumping, 0.0) * demand, release)


#: How near its full level, in bands, a tank counts as at rest when a derivative is
#: taken (:func:`_resting`): wider than the solver's error in the level, and too thin to
#: hold water that matters.
_REST = 1e-3


def _resting(share: jnp.ndarray) -> jnp.ndarray:
    """``share`` where it is positive, else 0: how far a flow is on that stops where a
    tank comes to rest. Within :data:`_REST` of there it counts as constant in a
    derivative. Its slope ends at the level the tank rests at, so round-off in the level
    would choose, step by step, whether a reverse pass sees it."""
    return jnp.where(share > _REST, share, jax.lax.stop_gradient(jnp.maximum(share, 0.0)))


class _Split(NamedTuple):
    """A storage tank's flows (m³ per time): released, bypassed (``spilled``, the
    tank's own water, included), stored, spilled, and the rise of its volume."""

    out: jnp.ndarray
    bypass: jnp.ndarray
    stored: jnp.ndarray
    spilled: jnp.ndarray
    rise: jnp.ndarray


def _share(part: jnp.ndarray, whole: jnp.ndarray) -> jnp.ndarray:
    """``part / whole``, 0 where nothing flows."""
    flows = whole > 0.0
    return jnp.where(flows, part / jnp.where(flows, whole, 1.0), 0.0)


@dataclass
class StorageTank(DeclaredStateUnit, SizedUnit):
    """A variable-volume storage tank with a level-gated overflow bypass.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
        Model of the stored / passed streams.
    volume : float
        Maximum (total) tank volume ``Vmax`` (m³).
    output_flow : float, optional
        Requested release flow ``Q_out`` (m³/d), the controlled pump-out rate.
        Default 0 -- with no release the tank fills and bypasses (the BSM2
        open-loop default). Ignored when ``level_setpoint`` is set. The plant
        parameter ``"<unit>.output_flow"``, as are the level controller's
        ``level_setpoint``, ``level_gain`` and ``output_flow_bias`` when it runs.
    level_setpoint : float, optional
        The liquid volume to hold (m³). If given, run a **proportional level
        controller**: the release request
        becomes ``clip(output_flow_bias + level_gain*(V - level_setpoint), 0,
        output_flow_max)`` instead of the fixed ``output_flow``. The release
        rises with the liquid level, so the tank self-regulates to a steady
        level and releases the inflow smoothly (closed-loop reject control)
        rather than filling and bypassing. The level law is a function of the
        volume state, so it resolves exactly in the flow network (the storage
        release feeds back into the plant, and a signal-bus controller's output
        is only available *after* the flow solve -- so the controller lives in
        the tank).
    input_port : str, optional
        Inlet port name (default ``"in"``).

    Other Parameters
    ----------------
    level_gain : float, optional
        Proportional gain of the level controller (1/d: m³/d per m³). Only used
        when ``level_setpoint`` is set.
    output_flow_bias : float, optional
        Feed-forward release at the setpoint level (m³/d). Only used with
        ``level_setpoint``.
    output_flow_max : float, optional
        Release pump capacity (m³/d); caps the controlled release. Default
        unbounded.
    initial_fraction : float, optional
        Initial liquid volume as a fraction of ``volume`` (default 0.5). A tank
        that starts empty or nearly so keeps near its ``initial_concentrations``
        until water has come in: the feed mixes with at least a millionth of
        ``volume``, so an empty one with ``V`` held since is still
        ``volume / (2.7e6 V)`` of the way from the feed's concentrations to the
        initial ones. Given 60 g/m³ and fed 100, a 1000 m³ tank is 16 % short of
        its feed at 0.9 L, 0.1 % at 127 L and 0.0015 % at 10 m³. The volume is
        right, so the difference is mass the tank does not account for.
    full_fraction, empty_fraction : float, optional
        Upper / lower safety levels as fractions of ``volume`` (defaults 0.9 /
        0.1) at which the bypass engages / the release falls to the inflow (over
        the :data:`STORAGE_BAND` below the lower level). A lower level under two
        bands (2 % of ``volume``) acts as one of two: the tank keeps at least one
        band of liquid, so it never runs dry.
    initial_concentrations : jnp.ndarray, optional
        Initial tank concentrations, shape ``(n_species,)``. Defaults to the
        model's default concentrations.
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the tank (default ``False``: a fixed size). It sets the
        safety levels; the initial level is a fraction of the built ``volume``.
    """

    name: str
    model: CompiledModel
    volume: float
    output_flow: float = 0.0
    level_setpoint: float | None = None
    level_gain: float = 0.0
    output_flow_bias: float = 0.0
    output_flow_max: float = float("inf")
    initial_fraction: float = 0.5
    full_fraction: float = 0.9
    empty_fraction: float = 0.1
    initial_concentrations: jnp.ndarray | None = None
    input_port: str = "in"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})

    parameter_settings = ("output_flow", "level_setpoint", "level_gain", "output_flow_bias")

    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        check_not_negative(
            self.name,
            output_flow=self.output_flow,
            output_flow_max=self.output_flow_max,
            level_setpoint=self.level_setpoint,
        )
        check_fraction(
            self.name,
            initial_fraction=self.initial_fraction,
            empty_fraction=self.empty_fraction,
            full_fraction=self.full_fraction,
        )

    def _setpoint_values(self) -> dict[str, float | str]:
        """The release settings of the tank's mode: ``output_flow`` for a fixed
        release, else the level controller's ``level_setpoint``, ``level_gain``
        and ``output_flow_bias``; then the sizes when they are parameters."""
        values = super()._setpoint_values()
        if self.level_setpoint is None:
            unused = ("level_setpoint", "level_gain", "output_flow_bias")
        else:
            unused = ("output_flow",)
        return {k: v for k, v in values.items() if k not in unused}

    def state_layout(self) -> StateLayout:
        """The declared state layout: the concentrations in the tank's liquid,
        then the liquid volume ``V`` (m³)."""
        return StateLayout.of(species_block(self.model), (scalar("V", "m3"),))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The tank's liquid volume (m³), its ``V`` state."""
        return {"liquid": state[self.model.n_species]}

    def held_water(self, state: jnp.ndarray, inputs: dict[str, Stream], params):
        """The liquid volume held (m³) and the inflow stored, the bypass left out."""
        V = state[self.model.n_species]
        flows = self._flow_split(V, inputs[self.input_port].Q, params)
        return self._mixed_volume(V, params), flows.stored

    def held_shares(self, state: jnp.ndarray, inputs: dict[str, Stream], params) -> dict:
        """The part of the bypass that the tank held: what a level above full
        spills over it."""
        V = state[self.model.n_species]
        flows = self._flow_split(V, inputs[self.input_port].Q, params)
        return {"bypass": _share(flows.spilled, flows.bypass)}

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return ["out", "bypass"]

    def initial_state(self) -> jnp.ndarray:
        C0 = (
            self.model.default_concentrations()
            if self.initial_concentrations is None
            else jnp.asarray(self.initial_concentrations)
        )
        V0 = jnp.asarray([self.initial_fraction * float(self.volume)])
        return jnp.concatenate([C0, V0])

    def _mixed_volume(self, V: jnp.ndarray, params) -> jnp.ndarray:
        """The water (m³) the feed mixes with: the level, at least
        :data:`_MIXING_FLOOR` of the tank."""
        return jnp.maximum(V, _MIXING_FLOOR * self._size("volume", params))

    def _release_request(self, V: jnp.ndarray, params=None) -> jnp.ndarray:
        """The requested release flow: fixed, or the level-control law, at the
        unit's parameter vector ``params`` (its own settings when ``None``)."""
        if self.level_setpoint is None:
            return self._setting("output_flow", params)
        bias = self._setting("output_flow_bias", params)
        gain = self._setting("level_gain", params)
        Q = bias + gain * (V - self._setting("level_setpoint", params))
        return within(Q, 0.0, self.output_flow_max)

    def _flow_split(self, V: jnp.ndarray, Q_in: jnp.ndarray, params) -> _Split:
        """Where the inflow and the tank's water go, from the level and inflow."""
        Vmax = self._size("volume", params)
        Q_req = self._release_request(V, params)
        band = STORAGE_BAND * Vmax
        full = self.full_fraction * Vmax
        # The ramp spans the band below empty, and stays above the tank's bottom.
        cut_out = jnp.maximum(self.empty_fraction * Vmax - band, band)
        release = limited_release(V, cut_out, band, Q_req, Q_in, refills=True)
        # A tank fills when it is fed more than it would release at full: a level
        # control that holds the level short of full releases the feed there. While it
        # fills, the feed turns to the bypass over the band below full, and a level
        # above full spills over it, so that full is where the tank settles.
        # The spill keeps growing with the excess, a slope a steady solve that stepped
        # past full returns by.
        surplus = Q_in - self._release_request(full, params)
        room = jnp.where(surplus > 0.0, jnp.minimum((full - V) / band, 1.0), 1.0)
        # The level's own rate has one slope through full. The feed that enters below it
        # and the spill above it each stop there with a kink (:func:`_resting`).
        rise = jnp.where(room > 0.0, room * (Q_in - release), room * surplus)
        storing = _resting(room)
        spilled = _resting(-room) * surplus
        bypass = (1.0 - storing) * Q_in + spilled
        return _Split(storing * release, bypass, storing * Q_in, spilled, rise)

    def sensed_species(self, port: str) -> frozenset[str]:
        """Every species on the released ``out`` stream (the tank's contents);
        none on ``bypass``, which carries the feed but for what a level above full
        spills (:class:`SensedUnit`)."""
        return frozenset(self.model.species) if port == "out" else frozenset()

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        s_in = inputs[self.input_port]
        C_tank = state[: self.model.n_species]
        V = state[-1]
        flows = self._flow_split(V, s_in.Q, params)
        C_bypass = s_in.C + _share(flows.spilled, flows.bypass) * (C_tank - s_in.C)
        return {
            # Released stream carries the (well-mixed) tank concentration.
            "out": Stream(Q=flows.out, C=C_tank, model=self.model, scalars=s_in.scalars),
            # Bypassed inflow passes straight through at its inlet concentration,
            # with what the tank spills.
            "bypass": Stream(Q=flows.bypass, C=C_bypass, model=self.model, scalars=s_in.scalars),
        }

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Flow split from the inlet flow and the current liquid level.

        The overflow bypass (and, under level control, the release) is gated by
        the liquid level, so this reads the unit's own state from ``ctx``.
        """
        V = context_state(ctx, self.name)[-1]
        flows = self._flow_split(V, input_flows[self.input_port], params)
        return {"out": flows.out, "bypass": flows.bypass}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        s_in = inputs[self.input_port]
        C_tank = state[: self.model.n_species]
        V = state[-1]
        flows = self._flow_split(V, s_in.Q, params)
        dC = flows.stored / self._mixed_volume(V, params) * (s_in.C - C_tank)
        dV = jnp.reshape(flows.rise, (1,))
        return jnp.concatenate([dC, dV])
