"""Settling models for batch clarification (the SBR settle phase).

A :class:`SettlingModel` is a pluggable strategy that answers one question for a
well-mixed batch reactor whose contents are allowed to settle: *what is the
particulate concentration of the supernatant drawn off during decant?* The bulk
reactor state stays the well-mixed average (the biology is well-mixed); a
settling model adds only the optional internal state needed to describe how the
clarity of the supernatant evolves while the tank settles, and reports a
per-species multiplier the decant draw is scaled by (1 for solubles, < 1 for
the particulates that have settled out of the top of the tank), and a second
multiplier for a sludge-waste draw from the bottom of the tank (1 when mixed,
> 1 for the particulates thickened in the settled blanket).

Mass is conserved by the consumer (:class:`~aquakin.plant.sbr.SBRUnit`): the
decant removes ``Q_out * C_decant`` (and a waste draw ``Q_w * C_waste``) and the
rest stays in the tank, so a model that clarifies the draw automatically
concentrates the retained solids -- no matter which model is plugged in. A
model's settling state is a ratio to the bulk, which a draw changes: the
consumer passes each draw's flow to :meth:`SettlingModel.draw_rhs`, so the
zones the draws leave behind are read against the bulk they now make up (a
decant of the whole clarified zone leaves a tank that is all blanket, wasted at
the bulk). Two models ship:

* :class:`InterfaceSettling` -- a one-state interface/blanket model: a clarified
  fraction grows at a settling velocity while the tank settles and relaxes back
  to fully mixed otherwise. Lightweight, captures the SBR's defining behaviour
  (a clarified effluent that improves with settle time).
* :class:`LayeredSettling` -- a vertical stack of layers (a Takács-style profile)
  resolving the particulate distribution, so the supernatant clarity emerges
  from the settling dynamics rather than a single velocity. Heavier state, more
  faithful.

Both implement the same interface, so the SBR's settle phase is configured by
passing one or the other; new models slot in by implementing :class:`SettlingModel`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.plant._constants import check_not_negative, check_positive, species_mask
from aquakin.plant.clock_defaults import day_default, day_value
from aquakin.plant.state_layout import StateEntry, scalar

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


class SettlingModel(ABC):
    """Strategy interface for the SBR settle/decant clarification.

    A model owns an optional block of *settling* state (appended to the SBR
    state after the bulk concentrations and volume) and answers, each RHS call,
    how that state evolves and what multiplier the decant draw is scaled by per
    species. It is *bound* to a model once (``bind``) so it can resolve which
    species are particulate; the SBR calls ``bind`` at construction.
    """

    #: set by ``bind`` -- the (n_species,) 0/1 mask of particulate species.
    _particulate_mask: jnp.ndarray | None = None

    def bind(self, model: CompiledModel, particulate_species) -> None:
        """Resolve the particulate-species mask against ``model`` (called once
        by the SBR at construction). ``particulate_species`` is the list of
        species names that settle."""
        self._particulate_mask = species_mask(
            model, particulate_species, what="particulate species"
        )
        self._n_species = model.n_species

    @abstractmethod
    def extra_state_size(self) -> int:
        """Number of internal settling-state variables (0 for a stateless model)."""

    @abstractmethod
    def initial_extra_state(self) -> jnp.ndarray:
        """Initial settling state, shape ``(extra_state_size(),)``."""

    @abstractmethod
    def extra_state_names(self) -> tuple[str, ...]:
        """Names of the settling-state entries, ``extra_state_size()`` of them."""

    def missing_state(self, entries: Mapping[str, float]) -> dict[str, float]:
        """The settling states a saved state leaves out, worked out from those it
        gives, for a state written before the model had them.

        Parameters
        ----------
        entries : Mapping
            ``{state name: value}`` of the unit, as saved.

        Returns
        -------
        dict
            ``{state name: value}`` to add; empty (the default) when none can be.
        """
        return {}

    def extra_state_layout(self) -> tuple[StateEntry, ...]:
        """The settling-state entries of the SBR's state layout: ratios to the
        bulk, dimensionless, which hold no material."""
        return tuple(scalar(name) for name in self.extra_state_names())

    @abstractmethod
    def extra_rhs(
        self,
        C: jnp.ndarray,
        V: jnp.ndarray,
        extra: jnp.ndarray,
        settling_active: jnp.ndarray,
        mixing_active: jnp.ndarray,
    ) -> jnp.ndarray:
        """``d(extra)/dt`` of the settling state.

        Three regimes are driven by two 0/1 scalars:

        * ``settling_active == 1`` (the settle phase) -- clarity grows.
        * ``mixing_active == 1`` (the tank is actively mixed: fed or aerated) --
          clarity relaxes back toward fully mixed.
        * both 0 (a quiescent phase: decant or idle) -- the clarity is *held*,
          so the supernatant the decant draws stays as clear as the settle left
          it. Re-mixing on ``settling_active == 0`` alone would wash the clarity
          out during the decant draw itself.

        The two flags are mutually exclusive (a settle phase is never mixed). A
        stateless model returns ``zeros((0,))``.
        """

    @abstractmethod
    def decant_multiplier(self, C: jnp.ndarray, V: jnp.ndarray, extra: jnp.ndarray) -> jnp.ndarray:
        """Per-species multiplier (shape ``(n_species,)``) the decant draw is
        scaled by: ``C_decant = multiplier * C``. 1 for solubles; ``<= 1`` for
        particulates that have settled below the decant level."""

    @abstractmethod
    def waste_multiplier(self, C: jnp.ndarray, V: jnp.ndarray, extra: jnp.ndarray) -> jnp.ndarray:
        """Per-species multiplier (shape ``(n_species,)``) a sludge-waste draw
        from the bottom of the tank is scaled by: ``C_waste = multiplier * C``.
        1 for solubles and in a fully mixed tank; ``>= 1`` for particulates
        thickened in the settled blanket."""

    def draw_rhs(
        self,
        C: jnp.ndarray,
        V: jnp.ndarray,
        extra: jnp.ndarray,
        q_decant: jnp.ndarray,
        q_waste: jnp.ndarray,
    ) -> jnp.ndarray:
        """``d(extra)/dt`` from the draws: the decant at ``q_decant`` off the top
        and the waste at ``q_waste`` off the bottom (m³ per plant time unit).

        A settling state that is a ratio to the bulk moves when a draw changes
        the bulk: a clarified decant leaves the bulk richer, so the zones left
        behind are a smaller multiple of it. The SBR adds this to
        :meth:`extra_rhs`. The default is no change, for a model whose state
        does not depend on the bulk.
        """
        return jnp.zeros((self.extra_state_size(),))


@dataclass
class InterfaceSettling(SettlingModel):
    """Two-zone interface model: a clarified zone over a settled blanket.

    Two states describe the tank. ``clarity`` ``c in [0, 1]`` is the clarified
    zone's share of the liquid volume (0 = fully mixed), and
    ``supernatant.ratio`` ``r`` is that zone's particulate concentration as a
    ratio to the bulk. While the tank settles ``c`` grows at the rate the
    sludge-water interface descends, ``v_settle / depth`` (depth ``= V /
    area``), and the newly clarified liquid lowers ``r`` by as much, so a tank
    settled from fully mixed has ``r = 1 - c``; while it is actively mixed ``c``
    relaxes to 0 and ``r`` to 1 at ``remix_rate``. Solubles are unaffected
    (they do not settle).

    The blanket below holds the rest, at ``b = (1 - c r) / (1 - c)`` of the
    bulk. The decant draws the clarified zone (particulates at ``r`` of the
    bulk; the bulk once the zone is drawn down to nothing); a waste draw takes
    the blanket at ``b``, capped at ``max_thickening`` (a blanket thickens only
    so far), and the bulk when the tank is mixed (``c = 0``).

    A draw changes the zones and the bulk (:meth:`draw_rhs`): the decant shrinks
    the clarified zone and the waste the blanket, and each leaves the bulk
    richer or leaner, so ``r`` follows. A decant of the whole clarified zone
    therefore removes ``c (1 - c)`` of the solids a fully mixed tank settled to
    clarity ``c`` held, and leaves a tank that is all blanket, wasted at the
    bulk. Inflow during a quiescent phase and the reactions are taken to keep
    the ratios.

    Parameters
    ----------
    v_settle : float
        Zone-settling (interface) velocity (m/d), on the plant's clock.
    area : float
        Tank cross-sectional area (m²), converting volume to depth.
    remix_rate : float
        First-order rate (1/d) at which the zones relax back to mixed while the
        tank is actively mixed. Large enough that the tank is well mixed within a
        fill/react phase; default 1e3 (effectively instant on a daily cycle).
    max_thickening : float
        The most the settled blanket concentrates the particulates, as a ratio
        to the bulk (>= 1): the cap on a waste draw's concentration. Default 3.
    """

    v_settle: float
    area: float
    remix_rate: float | None = day_default(1.0e3, -1)
    max_thickening: float = 3.0
    _particulate_mask: jnp.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        check_positive("InterfaceSettling", "area", self.area)
        check_not_negative("InterfaceSettling", v_settle=self.v_settle, remix_rate=self.remix_rate)
        if not self.max_thickening >= 1.0:
            raise ValueError(
                f"InterfaceSettling max_thickening must be >= 1 (a ratio to the bulk), "
                f"got {self.max_thickening}."
            )

    def extra_state_size(self) -> int:
        return 2

    def extra_state_names(self) -> tuple[str, ...]:
        return ("clarity", "supernatant.ratio")

    def initial_extra_state(self) -> jnp.ndarray:
        return jnp.asarray([0.0, 1.0])  # start fully mixed

    def missing_state(self, entries: Mapping[str, float]) -> dict[str, float]:
        """The clarified zone's ratio, ``1 - clarity``, for a state that gives the
        clarity alone (aquakin 0.6.0 had no ratio). That is what a tank settled
        from mixed holds; part-way through a decant it is an approximation."""
        if "clarity" not in entries or "supernatant.ratio" in entries:
            return {}
        return {"supernatant.ratio": 1.0 - min(max(float(entries["clarity"]), 0.0), 1.0)}

    def extra_rhs(self, C, V, extra, settling_active, mixing_active) -> jnp.ndarray:
        c, r = extra[0], extra[1]
        depth = jnp.maximum(V / self.area, 1e-9)
        grow = settling_active * (self.v_settle / depth) * (1.0 - c)  # interface descent
        # Settling grows c toward 1, the new clear liquid lowering r as much;
        # active mixing relaxes c to 0 and r to 1; a quiescent phase (decant/idle:
        # neither flag set) holds both so the decant draw stays clarified.
        remix_rate = day_value(self, "remix_rate")
        dc = grow - mixing_active * remix_rate * c
        dr = -grow + mixing_active * remix_rate * (1.0 - r)
        return jnp.stack([dc, dr])

    def _zones(self, extra):
        """``(c, r, b)``: the clarified share, its ratio to the bulk while it
        lasts (1 once drawn down to nothing), and the blanket's ratio, capped at
        ``max_thickening``."""
        c = jnp.clip(extra[0], 0.0, 1.0)
        r = jnp.where(c > 0.0, jnp.clip(extra[1], 0.0, None), 1.0)
        # What the clarified zone does not hold sits in the blanket below it;
        # guard 1-c so a fully clarified tank reaches the cap rather than a
        # division by zero.
        blanket = (1.0 - c * r) / jnp.maximum(1.0 - c, 1e-12)
        return c, r, jnp.minimum(blanket, self.max_thickening)

    def _scaled(self, ratio) -> jnp.ndarray:
        """The per-species multiplier: ``ratio`` on the particulates, 1 on the rest."""
        mask = self._particulate_mask
        assert mask is not None, "the SBR binds its settling model at construction"
        return 1.0 + (ratio - 1.0) * mask

    def decant_multiplier(self, C, V, extra) -> jnp.ndarray:
        return self._scaled(self._zones(extra)[1])

    def waste_multiplier(self, C, V, extra) -> jnp.ndarray:
        return self._scaled(self._zones(extra)[2])

    def draw_rhs(self, C, V, extra, q_decant, q_waste) -> jnp.ndarray:
        """The decant shrinks the clarified zone and the waste the blanket, so
        ``c`` falls by ``q_decant (1 - c) / V`` and rises by ``q_waste c / V``;
        the clarified zone's own concentration is unchanged, so ``r`` moves
        opposite to the bulk, which the draws enrich by ``(q_decant (1 - r) +
        q_waste (1 - b)) / V`` relative to itself. Nothing moves once the
        clarified zone is drawn down to nothing."""
        c, r, b = self._zones(extra)
        V_safe = jnp.maximum(V, 1e-9)
        bulk_rise = (q_decant * (1.0 - r) + q_waste * (1.0 - b)) / V_safe
        on = c > 0.0
        dc = jnp.where(on, (q_waste * c - q_decant * (1.0 - c)) / V_safe, 0.0)
        dr = jnp.where(on, -r * bulk_rise, 0.0)
        return jnp.stack([dc, dr])


@dataclass
class LayeredSettling(SettlingModel):
    """Vertical-layer settling profile (a Takács-style representation).

    Resolves the particulate distribution into ``n_layers`` equal-volume layers
    (layer 0 = top supernatant, layer ``n_layers-1`` = bottom). The internal
    state is the per-layer particulate-concentration *ratio* to the bulk average
    (so it is volume-independent and starts uniform at 1.0). While the tank
    settles, particulate ratio moves downward by a first-order interlayer flux
    proportional to the settling velocity, depleting the top layers and enriching
    the bottom; otherwise the profile relaxes back to uniform (re-mixing). The
    decant draws the **top layer**, so the supernatant clarity emerges from the
    profile rather than a single number, and a waste draw takes the **bottom
    layer**. Conserves the cross-layer average ratio
    (the bulk average, carried by the SBR's own state, is untouched by the
    redistribution).

    The layers divide the current liquid volume, so a draw moves the profile
    through them (:meth:`draw_rhs`): a decant lifts every layer's contents
    toward the top, a waste draw lowers them toward the bottom, and the ratios
    follow the bulk the draw leaves. A decant longer than the clear top layer
    therefore reaches the solids below it.

    Parameters
    ----------
    n_layers : int
        Number of vertical layers (>= 2).
    v_settle : float
        Settling velocity (m/d), on the plant's clock. Default 100 m/d.
    area : float
        Tank cross-sectional area (m²).
    remix_rate : float
        Re-mixing relaxation rate (1/d) while the tank is actively mixed.
        Default 1e3.
    """

    n_layers: int = 4
    v_settle: float | None = day_default(100.0, -1)
    area: float = 1.0
    remix_rate: float | None = day_default(1.0e3, -1)
    _particulate_mask: jnp.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        check_positive("LayeredSettling", "area", self.area)
        check_not_negative("LayeredSettling", v_settle=self.v_settle, remix_rate=self.remix_rate)
        if self.n_layers < 2:
            raise ValueError("LayeredSettling needs n_layers >= 2.")

    def extra_state_size(self) -> int:
        return self.n_layers

    def extra_state_names(self) -> tuple[str, ...]:
        # Layer 1 is the top (the supernatant the decant draws).
        return tuple(f"layer{k}.ratio" for k in range(1, self.n_layers + 1))

    def initial_extra_state(self) -> jnp.ndarray:
        return jnp.ones((self.n_layers,))  # uniform profile (ratio 1 everywhere)

    def extra_rhs(self, C, V, extra, settling_active, mixing_active) -> jnp.ndarray:
        # Per-layer particulate ratio r (mean 1). Settling moves mass from layer
        # k to k+1 at a velocity-set rate; the downward flux out of the bottom is
        # reflected (no mass leaves the profile -- the average ratio is conserved).
        r = extra
        depth = jnp.maximum(V / self.area, 1e-9)
        layer_depth = depth / self.n_layers
        k = day_value(self, "v_settle") / jnp.maximum(layer_depth, 1e-9)  # interlayer rate
        # Downward flux f_k = k * r_k out of each layer except the bottom.
        flux = k * r
        flux = flux.at[-1].set(0.0)  # bottom is a sink/floor
        # dr_k = (flux into k from above) - (flux out of k).
        inflow = jnp.concatenate([jnp.zeros((1,)), flux[:-1]])
        d_settle = inflow - flux
        # Re-mixing relaxes the profile to uniform (mean of r).
        mean_r = jnp.mean(r)
        d_mix = day_value(self, "remix_rate") * (mean_r - r)
        # Settle -> redistribute; actively mixed -> relax to uniform; a quiescent
        # phase (decant/idle) holds the profile so the decant draw stays clarified.
        dr = settling_active * d_settle + mixing_active * d_mix
        return dr

    def decant_multiplier(self, C, V, extra) -> jnp.ndarray:
        # Top layer's particulate ratio (clamped to >= 0) scales the bulk draw.
        top = jnp.clip(extra[0], 0.0, None)
        mask = self._particulate_mask
        assert mask is not None, "the SBR binds its settling model at construction"
        return 1.0 - (1.0 - top) * mask

    def waste_multiplier(self, C, V, extra) -> jnp.ndarray:
        # Bottom layer's particulate ratio (clamped to >= 0) scales the waste draw.
        bottom = jnp.clip(extra[-1], 0.0, None)
        mask = self._particulate_mask
        assert mask is not None, "the SBR binds its settling model at construction"
        return 1.0 + (bottom - 1.0) * mask

    def draw_rhs(self, C, V, extra, q_decant, q_waste) -> jnp.ndarray:
        """Move the profile through the layers as the draws empty the tank.

        A decant off the top lifts liquid at height ``z`` (the share of the
        volume below it) at ``q_decant z / V``; a waste draw off the bottom
        lowers it at ``q_waste (1 - z) / V``. The particulate concentration
        is carried by that velocity, upwind between layers (a first-order
        finite volume), so the top layer leaves with the decant and the bottom
        one with the waste; a layer's concentration is otherwise unchanged as
        the liquid around it is drawn, so its ratio moves opposite to the bulk,
        which the draws enrich by ``(q_decant (1 - r_top) + q_waste (1 -
        r_bottom)) / V`` relative to itself. The cross-layer mean stays 1.
        """
        r = extra
        n = self.n_layers
        V_safe = jnp.maximum(V, 1e-9)
        # Upward velocity at each face, top (z = 1) to bottom (z = 0), and the
        # upwind flux through it: from the layer below when rising, above when
        # falling. The outer faces carry the draws themselves.
        z = jnp.linspace(1.0, 0.0, n + 1)
        u = (q_decant * z - q_waste * (1.0 - z)) / V_safe
        below = jnp.concatenate([r, r[-1:]])
        above = jnp.concatenate([r[:1], r])
        flux = jnp.maximum(u, 0.0) * below + jnp.minimum(u, 0.0) * above
        transport = n * (flux[1:] - flux[:-1])
        stretch = (q_decant + q_waste) / V_safe * r  # the liquid around it is drawn
        bulk_rise = (q_decant * (1.0 - r[0]) + q_waste * (1.0 - r[-1])) / V_safe
        return transport + stretch - r * bulk_rise
