"""Takács 1-D layered secondary clarifier (Takács, Patry & Nolasco 1991).

The clarifier is modelled as a stack of well-mixed layers with vertical
flux exchange:

- **Soluble species** (e.g. SS, SNH, SNO) don't settle. By default they are
  computed by mass balance on the inlet flow split between overflow and
  underflow: Q_overflow + Q_underflow = Q_in, and C_soluble is identical in
  both (pass-through, no holdup). With the opt-in ``soluble_holdup=True`` they
  instead occupy the layers as well-mixed states advected by the bulk flow
  (convection only, no settling), so the clarifier's liquid volume damps the
  soluble signal -- the overflow soluble is the top layer, the underflow the
  bottom. A non-reacting soluble reaches a uniform = feed concentration at
  steady state (overflow = underflow = feed), so the holdup changes only the
  dynamic response, not the steady state.
- **Particulate species** (e.g. XS, XB_H, XB_A) settle at a velocity
  given by the Takács double-exponential function::

      v_s(X) = max(0, min(v0', v0 * (exp(-rh * (X - X_min))
                                     - exp(-rp * (X - X_min)))))

  where X_min = fns * X_in (the non-settleable fraction). Each layer's
  particulate mass balance combines convective transport (down for
  layers at or below the feed; up for layers above) with the settling
  flux from the layer above and to the layer below.

  The settling flux across an interface is, by default, the Godunov flux of
  the settling conservation law (Bürger, Diehl & Nopens 2011).
  ``interface_flux="takacs"`` selects instead the Takács rule of the BSM1 and
  BSM2 benchmark settlers: the smaller of the two adjacent layers' fluxes
  ``v_s(X) * X`` (above the feed, the upper layer's flux while the lower layer
  is dilute). The two differ only where the upper layer is the denser one; see
  ``interface_flux`` below for why the default departs from the benchmark.

The clarifier exposes ``overflow`` and ``underflow`` output ports. The
overflow flow rate is set as a property of the unit; the underflow takes
the remainder.

References
----------
Takács, I., Patry, G.G., & Nolasco, D. (1991). A dynamic model of the
clarification-thickening process. Water Research, 25(10), 1263-1271.

Bürger, R., Diehl, S., & Nopens, I. (2011). A consistent modelling methodology
for secondary settling tanks in wastewater treatment. Water Research, 45(6),
2247-2260.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.plant._constants import (
    ASM1_SETTLING_SPECIES,
    ASM1_TSS_FACTOR,
    ASM1_TSS_SPECIES,
    EPS_Q,
    check_not_negative,
    check_positive,
    grams_per_m3_factors,
    species_indices,
)
from aquakin.plant._flow_split import (
    split_controlled_flows,
    validate_controlled_split,
)
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.derived import derived, settings
from aquakin.plant.flow_setpoint import NamedConstantsUnit
from aquakin.plant.schedule import PiecewiseConstantSchedule
from aquakin.plant.sized import SizedUnit
from aquakin.plant.state_layout import StateEntry, StateLayout, species_block
from aquakin.plant.streams import Stream
from aquakin.plant.units import DeclaredStateUnit
from aquakin.utils.units import conversion_factor

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


# A standard ASM1 ↔ TSS conversion used to identify the "particulate
# mass" that settles. Each particulate species contributes to the
# settling solid concentration in proportion to its COD-to-TSS factor.
# XND settles with XS but is N attached to it, not separate solids, so it
# carries a zero TSS factor.
_DEFAULT_TSS_FACTORS = {
    **dict.fromkeys(ASM1_TSS_SPECIES, ASM1_TSS_FACTOR),
    "XND": 0.0,
}

# Ternary-search steps locating the settling-flux peak (``_flux_peak``): each
# keeps two thirds of the bracket, so 90 steps shrink the BSM bracket
# (20 / rh ~ 3.5e4 g/m³) to ~5e-12 g/m³.
_FLUX_PEAK_STEPS = 90

# Standard BSM1 Takács parameter set (Alex et al. 2008, Table 1.7).
_BSM1_TAKACS_DEFAULTS = dict(
    v0=474.0,  # max theoretical settling velocity, m/d
    vmax=250.0,  # max practical settling velocity, m/d
    rh=5.76e-4,  # hindered settling parameter, m³/g
    rp=2.86e-3,  # flocculant settling parameter, m³/g
    fns=2.28e-3,  # non-settleable fraction
    # Clarification-zone flux-limiting threshold (g/m³): above the feed, the
    # downward settling flux is limited by the layer below only when that layer
    # exceeds this concentration (Takács 1991). NOT a settling-velocity cutoff.
    X_threshold=3000.0,
)


#: The settling parameters that are plant parameters (``"<unit>.v0"``, ...).
_SETTLING_PARAMETERS = ("v0", "vmax", "rh", "rp", "fns")


@dataclass(frozen=True)
class SettlingCoefficients:
    """The Takács settling coefficients one evaluation uses.

    Attributes
    ----------
    v0, vmax : jnp.ndarray
        Maximum Vesilind and practical settling velocities (m per plant time unit).
    rh, rp : jnp.ndarray
        Hindered- and flocculant-zone settling parameters (m³/g).
    fns : jnp.ndarray
        Non-settleable fraction of the inlet solids.
    """

    v0: jnp.ndarray
    vmax: jnp.ndarray
    rh: jnp.ndarray
    rp: jnp.ndarray
    fns: jnp.ndarray


class _SettlerArrays(NamedTuple):
    """What a :class:`TakacsClarifier` derives from its settings.

    Attributes
    ----------
    part_indices, soluble_indices : list of int
        The model index of each settling species, and of every other one.
    part_tss_factors : list of float
        The TSS (g) per model unit of each settling species.
    unconverted_tss : list of str
        The solids species whose declared unit is no mass per volume.
    part_idx, sol_idx, factors : jnp.ndarray
        The three lists as arrays.
    solids_per_tss : jnp.ndarray
        Each settling species' concentration per unit of TSS at the model's
        default solids composition, shape ``(n_part,)``.
    is_below_feed, is_above_feed, is_feed : jnp.ndarray
        1 for the layers below, above and at the feed, shape ``(n_layers,)``.
    """

    part_indices: list[int]
    soluble_indices: list[int]
    part_tss_factors: list[float]
    unconverted_tss: list[str]
    part_idx: jnp.ndarray
    sol_idx: jnp.ndarray
    factors: jnp.ndarray
    solids_per_tss: jnp.ndarray
    is_below_feed: jnp.ndarray
    is_above_feed: jnp.ndarray
    is_feed: jnp.ndarray


def _equal_shares(factors) -> np.ndarray:
    """The concentration of each species per unit of TSS shared equally among
    those that count towards it (a nonzero factor); zeros when none does."""
    factors = np.asarray(factors, dtype=np.float64)
    counted = factors != 0.0
    n_counted = float(np.count_nonzero(counted))
    if n_counted == 0.0:
        return np.zeros_like(factors)
    frac = np.where(counted, 1.0 / np.where(counted, factors, 1.0), 0.0)
    return frac / n_counted


def _solids_at_defaults(model, part_indices, factors) -> tuple[np.ndarray, float]:
    """The model's default concentration of each settling species, and their TSS."""
    frac = np.asarray(model.default_concentrations(), dtype=np.float64)[part_indices]
    return frac, float(np.sum(frac * np.asarray(factors)))


@dataclass
class TakacsClarifier(DeclaredStateUnit, SizedUnit, NamedConstantsUnit, CouplingAware):
    """A 10-layer 1-D secondary clarifier.

    Parameters
    ----------
    name : str
    model : CompiledModel
        The model whose species ordering applies to the inlet and
        outlet streams.
    area : float
        Cross-sectional area (m²).
    height : float
        Total settler depth (m). Divided equally among layers.
    overflow_Q : float or str, optional
        Fixed overflow (clarified effluent) flow rate, m³/d; underflow takes
        ``Q_in - overflow_Q``. Supply exactly one of ``overflow_Q`` /
        ``underflow_Q``. Either may be an expression of time
        (``"385 + 75*sin(2*pi*t)"``), clipped to ``>= 0``, or from Python a
        :class:`~aquakin.plant.schedule.PiecewiseConstantSchedule`.
    underflow_Q : float or str, optional
        Fixed underflow flow rate, m³/d (the controlled RAS+wastage pump flow
        ``Q_r + Q_w``); the effluent overflow is then the remainder and tracks
        the feed (``Q_e = Q_f - Q_u``). Preferred under dynamic influent -- a
        fixed overflow forces a near-singular recycle-flow gain. Supply exactly
        one of ``overflow_Q`` / ``underflow_Q``.
    input_port : str
    overflow_port : str
    underflow_port : str

    Other Parameters
    ----------------
    n_layers : int
        Number of layers (default 10 per BSM1).
    feed_layer : int
        Index of the layer where the inlet enters (0-based from the
        bottom; BSM1 uses index 5 for a 10-layer clarifier, counting
        from the bottom).
    particulate_species : list[str]
        Species names that settle. Defaults to ASM1's standard set:
        XS, XI, XB_H, XB_A, XP, XND.
    settling_params : dict[str, float]
        Takács settling parameters (v0, vmax, rh, rp, fns, X_threshold).
        Defaults to the standard BSM1 values. ``v0``, ``vmax``, ``rh``, ``rp``
        and ``fns`` are plant parameters, ``"<unit>.v0"`` and so on, in the
        units given here.
    composition_mode : str
        How the particulate composition of the outlet streams is determined.

        - ``"per_species"`` (default): the state carries every particulate
          species per layer, shape ``(n_layers, n_part)``. Each layer keeps its
          own evolving composition, and the outlet particulates are read straight
          from the relevant boundary layer. This carries per-layer composition
          memory, which neither IWA reference settler has (``settler1dv4``
          for BSM1 and ``settler1dv5_bsm2`` for BSM2 both use the lumped form
          below).
        - ``"lumped_tss"``: the state carries a single total-suspended-solids
          value per layer, shape ``(n_layers,)``. The settling/convection
          dynamics act on that one TSS variable, and each outlet stream's
          particulate composition is the *instantaneous feed* composition scaled
          by the boundary-layer-to-feed TSS ratio, as in the BSM1 and BSM2
          reference settlers ``settler1dv4`` and ``settler1dv5_bsm2``. The two modes agree at steady state but
          diverge under dynamic flow, because the lumped form has no per-layer
          composition memory. Having no composition, the lumped blanket's N
          and P inventory is only estimated (see :meth:`state_layout`),
          so off steady state :meth:`aquakin.plant.Plant.mass_balance` closes
          N and P only approximately (COD stays exact) and says so in their
          ``notes``.
    soluble_holdup : bool
        If ``True`` (default ``False``), the soluble species also occupy the
        layers as well-mixed states advected by the bulk flow (no settling), so
        the clarifier's liquid volume (~``area × height``) damps the soluble
        effluent signal. The overflow soluble is the top layer, the underflow
        the bottom; a soluble holdup block of shape ``(n_layers, n_soluble)`` is
        appended to the tail of the state vector (so the particulate state
        layout and ``state_size`` are unchanged when this is off). Orthogonal to
        ``composition_mode``. A non-reacting soluble reaches a uniform = feed
        concentration at steady state, so this leaves every steady state
        unchanged and only adds the dynamic hydraulic smoothing. This is the
        ten-layer soluble model of the BSM1 and BSM2 reference settlers
        (``settler1dv4`` / ``settler1dv5_bsm2`` with their default
        ``MODELTYPE`` 0), and it is independent of ``composition_mode``.
    interface_flux : {"godunov", "takacs"}
        The settling flux across each interface between adjacent layers.

        - ``"godunov"`` (default): the Godunov flux of the settling
          conservation law for the unimodal flux ``v_s(X) * X`` (Bürger,
          Diehl & Nopens 2011), at every interface. It equals the Takács
          minimum when the upper layer is the more dilute one, and differs
          where it is the denser one: there the Takács rule holds the upper
          layer back to the lower layer's flux, while the Godunov flux is the
          largest flux between the two concentrations. On the rising branch of
          the flux curve the Godunov flux is therefore the upper layer's flux
          whatever the ordering, so neighbouring layers at nearly equal
          concentration no longer switch the rule between them.
          ``X_threshold`` is not used.
        - ``"takacs"``: the smaller of the two layers' fluxes ``v_s(X) * X``;
          above the feed, the upper layer's flux while the lower layer is below
          ``X_threshold``. This is the rule of the BSM1 and BSM2 benchmark
          settlers (``settler1dv4`` / ``settler1dv5_bsm2``); choose it to
          reproduce them exactly.

        **The default departs from the benchmark settlers.** In a sludge
        blanket whose layers sit at nearly equal concentration -- the BSM2
        blanket under a dynamic influent -- the Takács rule switches between
        the two layers' fluxes every time their order flips, hundreds of times
        a day. That makes the blanket layers pulse and forces every integrator
        into small steps. The Godunov flux has no such switch there. Where the
        two rules agree -- wherever no layer is denser than the one below it,
        as at the BSM2 constant-influent steady state -- the results are
        identical; on the dynamic BSM2 influent the effluent's 8-day mean
        concentrations stay within 0.1% of the Takács model's while a forward
        solve takes about a third of the steps.
    init_underflow_Q : float, optional
        The underflow rate (m³/d) to seed a settled sludge blanket for. When
        given, the initial state is a settled profile (clarification layers
        near the non-settleable floor, a thickened bottom blanket) rather than
        a uniform fill, which avoids the startup transient of a blanket forming
        from scratch.
    init_feed_tss : float, optional
        The expected feed TSS (g/m³) for that settled start; by default, from
        the model's default particulate concentrations.
    tss_factors : dict of str to float
        TSS per unit of each particulate species (g TSS/g COD); a species not
        listed counts 1. With the default settling parameters, each factor is
        taken per gram of its species and scaled from the unit the model
        declares for the species to ``g/m3`` (kgCOD/m3 gives 1000).
    tss_factors_per_model_unit : bool
        ``True`` when each factor is already the TSS, in g, per unit of its
        species as the model declares it (g TSS per mol of a precipitate held
        in mol/m3, say), as :func:`~aquakin.plant._constants.lumped_tss_settler_factors`
        gives for a model with a TSS state. No unit conversion is then applied,
        and no species is reported as assumed to be in ``g/m3``. Default
        ``False``: the factors are per gram of each species.
    size_parameters : bool
        Make ``area`` and ``height`` the plant parameters ``"<unit>.area"`` and
        ``"<unit>.height"``, for a design study that sizes the settler (default
        ``False``: fixed sizes). The layer count and the feed layer stay fixed.
    constants : dict[str, float]
        Named numbers the settings written as expressions read (``"Q0 + A*sin(2*pi*t)"`` with ``{"Q0": 385.0, "A": 75.0}``).
        Each is the plant parameter ``"<unit>.<name>"`` (default: none).
    """

    name: str
    model: CompiledModel
    area: float
    height: float
    overflow_Q: float | str | None = None
    underflow_Q: float | str | None = None
    n_layers: int = 10
    feed_layer: int = 5
    # Initial-condition operating point for a settled-blanket start (state-point
    # analysis). When ``init_underflow_Q`` is given, ``initial_state`` seeds a
    # settled profile -- clarification layers near the non-settleable floor, a
    # thickened bottom blanket -- instead of a uniform fill, which avoids the
    # violent startup transient (the blanket forming from scratch through the
    # flux kinks). ``init_feed_tss`` is the expected feed TSS (MLSS); if None it
    # is taken from the model's default particulate concentrations.
    init_underflow_Q: float | None = None
    init_feed_tss: float | None = None
    particulate_species: list[str] = field(default_factory=lambda: list(ASM1_SETTLING_SPECIES))
    settling_params: dict[str, float] = field(default_factory=lambda: dict(_BSM1_TAKACS_DEFAULTS))
    tss_factors: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_TSS_FACTORS))
    tss_factors_per_model_unit: bool = field(default=False, metadata={"written_when_set": True})
    composition_mode: str = "per_species"
    soluble_holdup: bool = False
    interface_flux: str = "godunov"
    input_port: str = "inlet"
    overflow_port: str = "overflow"
    underflow_port: str = "underflow"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})
    constants: dict[str, float] = field(default_factory=dict, metadata={"written_when_set": True})

    size_settings = ("area", "height")

    #: The plant's time unit, set by :meth:`set_time_unit`.
    _clock: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._flow_setpoints()  # read any expression now: a bad one fails here
        _ = self._layers  # built now, so a setting it refuses is refused here

    @property
    def _layers(self) -> _SettlerArrays:
        """What the settler derives from its settings, rebuilt with their checks
        when one is edited (:func:`~aquakin.plant.derived.derived`)."""
        return derived(self, "_layers_memo", settings(self), self._build_layers)

    @property
    def _part_indices(self) -> list[int]:
        """The model index of each particulate species."""
        return self._layers.part_indices

    @property
    def _part_tss_factors(self) -> list[float]:
        """The TSS (g) per model unit of each particulate species."""
        return self._layers.part_tss_factors

    @property
    def _soluble_indices(self) -> list[int]:
        """The model index of each species that does not settle."""
        return self._layers.soluble_indices

    @property
    def _n_part(self) -> int:
        """The number of particulate species."""
        return len(self._part_indices)

    @property
    def _n_sol(self) -> int:
        """The number of species that do not settle."""
        return len(self._soluble_indices)

    @property
    def _sol_idx_arr(self) -> jnp.ndarray:
        """:attr:`_soluble_indices` as an array."""
        return self._layers.sol_idx

    @property
    def _factors_arr(self) -> jnp.ndarray:
        """:attr:`_part_tss_factors` as an array, shape ``(n_part,)``."""
        return self._layers.factors

    @property
    def _solids_per_tss(self) -> jnp.ndarray:
        """Each particulate species' concentration per unit of TSS at the
        model's default solids composition, shape ``(n_part,)``."""
        return self._layers.solids_per_tss

    def _validate(self) -> None:
        """Validate the configuration that does not depend on resolved indices."""
        check_positive(self.name, "area", self.area)
        check_positive(self.name, "height", self.height)
        owner = f"TakacsClarifier '{self.name}'"
        check_not_negative(
            owner, init_feed_tss=self.init_feed_tss, init_underflow_Q=self.init_underflow_Q
        )
        check_not_negative(owner, **self.settling_params)
        check_not_negative(owner, **{f"tss_factors[{sp}]": f for sp, f in self.tss_factors.items()})
        if self.composition_mode not in ("per_species", "lumped_tss"):
            raise ValueError(
                f"TakacsClarifier '{self.name}': composition_mode must be "
                f"'per_species' or 'lumped_tss'; got {self.composition_mode!r}."
            )
        if self.interface_flux not in ("godunov", "takacs"):
            raise ValueError(
                f"TakacsClarifier '{self.name}': interface_flux must be "
                f"'godunov' or 'takacs'; got {self.interface_flux!r}."
            )
        if self.feed_layer < 0 or self.feed_layer >= self.n_layers:
            raise ValueError(f"feed_layer must be in [0, {self.n_layers}); got {self.feed_layer}")
        validate_controlled_split(
            f"TakacsClarifier '{self.name}'", self.overflow_Q, self.underflow_Q
        )

    def _equal_solids_per_tss(self) -> np.ndarray:
        """Per-species concentration share per unit TSS when defaults hold no solids."""
        return _equal_shares(self._part_tss_factors)

    def _build_layers(self) -> _SettlerArrays:
        """Check the settings and build :attr:`_layers` from them."""
        self._validate()
        part_indices = species_indices(
            self.model,
            self.particulate_species,
            what=f"TakacsClarifier '{self.name}': particulate species",
        )
        factors, unconverted = self._tss_factors_per_model_unit()
        frac, tss_per_unit = _solids_at_defaults(self.model, part_indices, factors)
        if tss_per_unit <= 0.0:
            # The model's defaults hold no solids: share a unit of TSS equally
            # among the species that count towards it.
            solids_per_tss = _equal_shares(factors)
        else:
            solids_per_tss = frac / tss_per_unit
        soluble_indices = [i for i in range(self.model.n_species) if i not in part_indices]
        layer = jnp.arange(self.n_layers)
        return _SettlerArrays(
            part_indices=part_indices,
            soluble_indices=soluble_indices,
            part_tss_factors=factors,
            unconverted_tss=unconverted,
            part_idx=jnp.asarray(part_indices),
            sol_idx=jnp.asarray(soluble_indices),
            factors=jnp.asarray(factors),
            solids_per_tss=jnp.asarray(solids_per_tss),
            is_below_feed=(layer < self.feed_layer).astype(jnp.float64),
            is_above_feed=(layer > self.feed_layer).astype(jnp.float64),
            is_feed=(layer == self.feed_layer).astype(jnp.float64),
        )

    def _tss_factors_per_model_unit(self) -> tuple[list[float], list[str]]:
        """The TSS (g) per model unit of each particulate species, and the
        species whose declared unit could not be put on the ``g/m3`` basis."""
        factors = [self._tss_factor(sp) for sp in self.particulate_species]
        if self.settling_params != _BSM1_TAKACS_DEFAULTS or self.tss_factors_per_model_unit:
            return factors, []
        # The default settling parameters are per g/m3 of solids, so the TSS
        # each particulate contributes is put on that basis from the unit
        # the model declares for it (kgCOD/m3 gives 1000). The per-species
        # flux split is a ratio, so the species themselves stay in the
        # model's units. User-supplied parameters are in the model's units
        # and need no conversion.
        solids = [sp for sp, f in zip(self.particulate_species, factors, strict=True) if f != 0.0]
        per_gram, unconverted = grams_per_m3_factors(self.model, solids)
        to_g = dict(zip(solids, per_gram, strict=True))
        converted = [
            f if to_g.get(sp, 1.0) == 1.0 else f * to_g[sp]
            for sp, f in zip(self.particulate_species, factors, strict=True)
        ]
        return converted, unconverted

    @property
    def _velocity_scale(self) -> float:
        """The factor taking ``v0`` and ``vmax`` as given to metres per plant
        time unit: the BSM1 defaults are in m/d, the user's own already in the
        plant's (:meth:`set_time_unit`)."""
        if self._clock is None or self.settling_params != _BSM1_TAKACS_DEFAULTS:
            return 1.0
        factor = conversion_factor("m/d", f"m/{self._clock}")
        return 1.0 if factor is None else float(factor)

    def _settling(self, params=None) -> SettlingCoefficients:
        """The settling coefficients at the unit's parameter vector ``params``
        (its own ``settling_params`` when ``None``), the velocities on the plant
        clock."""
        scale = self._velocity_scale
        return SettlingCoefficients(
            v0=self._setting("v0", params) * scale,
            vmax=self._setting("vmax", params) * scale,
            rh=self._setting("rh", params),
            rp=self._setting("rp", params),
            fns=self._setting("fns", params),
        )

    def settings_at(self, values) -> dict[str, object]:
        """The settling coefficients (``v0``, ``rh``, ...) put in
        ``settling_params``, with the unit's own settings."""
        inside = {k: v for k, v in values.items() if k in _SETTLING_PARAMETERS}
        changed = {"settling_params": {**self.settling_params, **inside}} if inside else {}
        return {**super().settings_at(values), **changed}

    @property
    def _v0(self) -> float:
        """The given ``v0`` on the plant clock."""
        return float(self.settling_params["v0"]) * self._velocity_scale

    @property
    def _vmax(self) -> float:
        """The given ``vmax`` on the plant clock."""
        return float(self.settling_params["vmax"]) * self._velocity_scale

    @property
    def _part_block_size(self) -> int:
        """Size of the particulate portion of the state (the head block)."""
        if self.composition_mode == "lumped_tss":
            return self.n_layers
        return self.n_layers * self._n_part

    def state_layout(self) -> StateLayout:
        """The declared state layout, layer 1 at the bottom to ``n_layers`` at
        the top, each layer its own compartment (``layer<k>``): per layer the
        lumped solids ``layer<k>.TSS`` (g TSS/m³), carrying the particulate
        species at the model-default solids composition, an estimate of N and
        P (``"lumped_tss"``), or each particulate species (``"per_species"``);
        then, with ``soluble_holdup``, each layer's soluble species."""
        layers = range(1, self.n_layers + 1)
        if self.composition_mode == "lumped_tss":
            frac, tss_per_unit = self._default_solids()
            carries = (
                tuple(
                    (sp, float(f) / tss_per_unit)
                    for sp, f in zip(self.particulate_species, frac, strict=True)
                )
                if tss_per_unit > 0
                else ()
            )
            caveats = tuple(self._inventory_caveats().items())
            solids = tuple(
                StateEntry(
                    name=f"layer{k}.TSS",
                    phase="particulate",
                    unit="gTSS/m3",
                    compartment=f"layer{k}",
                    carries=carries,
                    approximate=caveats,
                )
                for k in layers
            )
        else:
            solids = tuple(
                e
                for k in layers
                for e in species_block(
                    self.model,
                    prefix=f"layer{k}",
                    compartment=f"layer{k}",
                    species=self.particulate_species,
                )
            )
        holdup = ()
        if self.soluble_holdup:
            solubles = [self.model.species[i] for i in self._soluble_indices]
            holdup = tuple(
                e
                for k in layers
                for e in species_block(
                    self.model, prefix=f"layer{k}", compartment=f"layer{k}", species=solubles
                )
            )
        return StateLayout.of(solids, holdup)

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """Each layer's volume (m³): area times depth, split evenly."""
        layer = self._size("area", params) * self._size("height", params) / self.n_layers
        return {f"layer{k}": layer for k in range(1, self.n_layers + 1)}

    def _unpack(self, state: jnp.ndarray):
        """Split the flat state into ``(particulate_state, soluble_layered)``.

        The particulate head block keeps its existing layout (per the
        ``composition_mode``); the soluble holdup, when enabled, is a tail block
        reshaped to ``(n_layers, n_soluble)``. Returns ``soluble_layered = None``
        when ``soluble_holdup`` is off.
        """
        if not self.soluble_holdup:
            return state, None
        pb = self._part_block_size
        part = state[:pb]
        sol = state[pb:].reshape((self.n_layers, self._n_sol))
        return part, sol

    @property
    def volume(self) -> float:
        """Total liquid volume (m³) = settling area × depth.

        Exposed so a :class:`~aquakin.plant.temperature.HeatBalanceTemperature`
        model gives the settler a (well-mixed) bulk temperature state; it does
        not enter the settling physics, which are layered.
        """
        return float(self.area) * float(self.height)

    def volume_at(self, params_unit):
        """Total liquid volume (m³), area × depth, at ``params_unit``.

        Parameters
        ----------
        params_unit : jnp.ndarray or None
            The unit's parameter vector.

        Returns
        -------
        float or jnp.ndarray
            The volume.
        """
        if not self.size_parameters:
            return self.volume
        return self._size("area", params_unit) * self._size("height", params_unit)

    def _layer_volume(self, params_unit):
        """The volume of one layer (m³), ``area × height / n_layers``."""
        return self._size("area", params_unit) * self._size("height", params_unit) / self.n_layers

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The particulates that settle (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
        return "particulate_species", self.particulate_species

    def counted_solids(self) -> tuple[str, Mapping[str, float]]:
        """The TSS factors as given (:class:`~aquakin.plant.units.SolidsCountingUnit`)."""
        return "tss_factors", {sp: self._tss_factor(sp) for sp in self.particulate_species}

    def _tss_factor(self, species: str) -> float:
        """The factor given for ``species``; one not listed counts 1."""
        return self.tss_factors.get(species, 1.0)

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.overflow_port, self.underflow_port]

    def assumed_units(self) -> dict[str, str]:
        """Solids species whose declared unit could not be put on the ``g/m3``
        basis of the default settling parameters (an amount in moles, say);
        they are used as if in ``g/m3``, and :meth:`Plant.check_units` flags
        them (see :class:`~aquakin.plant.units.AssumedUnits`). Empty when every
        solids unit is a mass per volume (converted) or the settling parameters
        are the user's own (in the model's units)."""
        return dict.fromkeys(self._layers.unconverted_tss, "g/m3")

    def units_advisories(self, time_unit: str | None) -> list[str]:
        """Warn when ``settling_params`` are the user's own on a plant where the
        BSM1 defaults would have been converted
        (:class:`~aquakin.plant.units.UnitsAdvisoryUnit`).

        Changing any one settling parameter makes all of them the user's, read
        in the model's solids units and on the plant's clock, so a value left
        at its BSM1 default (``v0`` in m/d, ``X_threshold`` in g/m³) is no
        longer converted.

        Parameters
        ----------
        time_unit : str or None
            The plant's time unit.

        Returns
        -------
        list of str
            One message when a conversion is switched off this way; empty
            otherwise.
        """
        if self.settling_params == _BSM1_TAKACS_DEFAULTS:
            return []
        solids = [
            sp
            for sp, f in zip(self.particulate_species, self._part_tss_factors, strict=True)
            if f != 0.0
        ]
        factors, _ = grams_per_m3_factors(self.model, solids)
        off = []
        if any(f != 1.0 for f in factors):
            off.append("solids in the model's units, not g/m3")
        velocity = None if time_unit is None else conversion_factor("m/d", f"m/{time_unit}")
        if velocity is not None and velocity != 1.0:
            off.append(f"velocities in m/{time_unit}, not m/d")
        if not off:
            return []
        changed = sorted(
            k for k, v in self.settling_params.items() if _BSM1_TAKACS_DEFAULTS.get(k) != v
        )
        return [
            f"settling_params {changed} differ from the BSM1 defaults, so every settling "
            f"parameter is read unconverted ({'; '.join(off)}), including those left at "
            "their default values; give them all in those units, or use the defaults."
        ]

    def set_time_unit(self, time_unit: str | None) -> None:
        """Express the default settling velocities in the plant's time unit.

        The BSM1 defaults give ``v0`` and ``vmax`` in ``m/d``; they are
        converted to metres per ``time_unit``. Settling parameters supplied by
        the user are taken to be in the plant's units and left alone (see
        :class:`~aquakin.plant.units.PlantTimeUnitAware`).
        """
        self._clock = time_unit

    def coupling_pattern(self):
        """Structural Jacobian sparsity, AD-derived.

        The Takacs settling velocity ``v_s(X)`` and the feed flux-split are
        nonlinear, so the settler's couplings switch regime with the solids load
        and a single-operating-point probe goes stale on them. Unlike Monod
        kinetics (whose saturated terms are numerically invisible at any state),
        the settling law is a smooth nonlinearity whose every branch is exercised
        by sampling diverse physical profiles -- so AD of the RHS unioned over
        such states (:func:`aquakin.plant.coupling.ad_union`) gives a structural
        superset. ``params=None`` resolves the default flow setpoints, so this is
        a standalone derivation. ``self`` = d(rhs)/d(layer state); ``inlet`` =
        d(rhs)/d(feed concentration).
        """
        import jax
        import jax.numpy as jnp
        import numpy as np

        from aquakin.plant.coupling import CouplingPattern, ad_union
        from aquakin.plant.streams import Stream

        net = self.model
        state0 = np.asarray(self.initial_state())
        base_C = np.asarray(net.default_concentrations())
        Q0 = jnp.asarray(2.0e4)  # representative positive throughput
        t0 = jnp.asarray(0.0)

        def make_inputs(C):
            return {self.input_port: Stream(Q=Q0, C=C, model=net)}

        # The layer state and the feed are sampled *jointly*: the feed reaches a
        # layer's settling flux through the non-settleable floor X_min, which a
        # layer sees only where its velocity is not clipped and where the fluxes
        # across its two interfaces do not cancel. Holding the layers at one
        # profile while sampling the feed (a uniform seed, equal neighbours)
        # hides that coupling for every interior layer.
        m = state0.size
        joint_jac = lambda z: jax.jacfwd(lambda x: self.rhs(t0, x[:m], make_inputs(x[m:]), None))(z)
        joint_pat = ad_union(joint_jac, np.concatenate([state0, base_C]))
        self_pat, inlet_pat = joint_pat[:, :m], joint_pat[:, m:]

        return CouplingPattern(self_pattern=self_pat, inlet_pattern=inlet_pat)

    def initial_state(self) -> jnp.ndarray:
        part_state = self._particulate_initial_state()
        if not self.soluble_holdup:
            return part_state
        # Seed every layer at the model's default soluble concentrations; a
        # non-reacting soluble relaxes to the feed concentration anyway, so the
        # seed only affects the initial transient.
        sol_defaults = self._default_concentrations()[self._soluble_indices]
        sol_block = np.tile(sol_defaults, self.n_layers)  # (n_layers * n_sol,)
        return jnp.concatenate([part_state, jnp.asarray(sol_block)])

    def _default_concentrations(self) -> np.ndarray:
        """The model's default concentrations as a host NumPy array.

        The initial-state seed is built entirely in NumPy from these constants,
        so :meth:`initial_state` stays a concrete value when it is called inside
        a ``jax.jit`` / ``jax.grad`` trace (as ``Plant.solve`` does to form its
        default ``atol``): a ``jnp`` operation there would be staged into the
        trace and its result could not be converted to a Python scalar.
        """
        return np.asarray(self.model.default_concentrations(), dtype=np.float64)

    def _particulate_initial_state(self) -> jnp.ndarray:
        """The particulate head block of the initial state (layout per
        ``composition_mode``); unchanged by ``soluble_holdup``."""
        part_defaults = self._default_concentrations()[self._part_indices]
        factors = np.asarray(self._part_tss_factors, dtype=np.float64)
        X_f = float(np.sum(part_defaults * factors))

        if self.init_underflow_Q is None:
            # Backward-compatible uniform seed: every layer at the inlet's
            # default particulate concentration.
            if self.composition_mode == "lumped_tss":
                # The single per-layer TSS is the default composition summed to
                # total solids, identical in every layer.
                return jnp.full((self.n_layers,), X_f)
            return jnp.asarray(np.tile(part_defaults, self.n_layers))

        tss = self._initial_blanket_tss(X_f, self.init_underflow_Q)
        if self.composition_mode == "lumped_tss":
            return jnp.asarray(tss)

        # Apportion each layer's TSS across particulate species by the feed
        # composition: C_k = d_k * (TSS_layer / X_f), so sum_k C_k * f_k = TSS.
        if X_f <= 0.0:
            # The model's defaults hold no solids: share each layer's TSS
            # equally among the species that count towards it (as in
            # _build_layers).
            per_tss = self._equal_solids_per_tss()
            state = tss[:, None] * per_tss[None, :]
        else:
            scale = tss / X_f  # (n_layers,)
            state = scale[:, None] * part_defaults[None, :]  # (n_layers, n_part)
        return jnp.asarray(state.reshape(-1))

    def _initial_blanket_tss(self, default_tss: float, init_underflow_Q: float) -> np.ndarray:
        """Per-layer TSS (g/m³) for a settled-blanket start, shape ``(n_layers,)``.

        Builds a state-point-analysis profile -- clarification (above-feed)
        layers near the non-settleable floor, a thickened bottom blanket -- from
        the TSS of the model's default particulate concentrations and the
        blanket operating point. Built in NumPy, so it is trace-safe. Layer 0 is the bottom (underflow); ``n_layers - 1`` is
        the top (effluent). Shared by both composition modes.

        Parameters
        ----------
        default_tss : float
            TSS (g/m³) of the model's default particulate concentrations, used
            as the feed TSS when ``init_feed_tss`` is not set.
        init_underflow_Q : float
            The design underflow flow (m³/d): ``self.init_underflow_Q``, which
            the caller has found set.

        Returns
        -------
        np.ndarray
            Per-layer total-suspended-solids profile, shape ``(n_layers,)``.
        """
        # --- State-point-analysis settled blanket ----------------------
        # Feed TSS (MLSS) the blanket is built for. The clarifier feed at
        # startup is the reactors' initial mixed-liquor, so default to the TSS
        # implied by the model's particulate defaults.
        X_f = float(self.init_feed_tss) if self.init_feed_tss is not None else default_tss
        # Thickening ratio Q_feed / Q_underflow. For a well-functioning
        # clarifier (clean effluent) a solids balance puts the underflow at
        # X_u = X_f * Q_feed / Q_underflow; here Q_feed = Q_overflow + Q_under.
        # In underflow-controlled mode the design overflow is not given, so use
        # the blanket underflow as a stand-in (ratio ~2, right for BSM loading) --
        # this only seeds the initial profile, which then relaxes.
        Q_u = float(init_underflow_Q)
        design_over = (
            self._flow_setpoints()["overflow_Q"].initial()
            if "overflow_Q" in self._flow_setpoints()
            else init_underflow_Q
        )
        ratio = (float(design_over) + Q_u) / Q_u
        X_u = X_f * ratio
        # Clarification (above-feed) layers sit at the non-settleable floor.
        X_clar = max(float(self.settling_params["fns"]) * X_f, 1.0)

        # Per-layer TSS, layer 0 = bottom (underflow) ... n-1 = top (effluent).
        # Below feed and the feed layer carry the mixed-liquor TSS; the very
        # bottom layer carries the thickened blanket; clarification layers are
        # clear. (Matches the reference settled profile's flat-then-spike shape.)
        layer_idx = np.arange(self.n_layers)
        tss = np.where(layer_idx > self.feed_layer, X_clar, X_f)
        tss[0] = X_u
        return tss

    def _layered(self, state: jnp.ndarray) -> jnp.ndarray:
        """Reshape the flat state into ``(n_layers, n_part)``."""
        return state.reshape((self.n_layers, self._n_part))

    def solids_mass(self, state: jnp.ndarray, params=None) -> jnp.ndarray:
        """Total settleable-solids mass held in the clarifier (g).

        Sums each layer's TSS over the equal layer volumes
        (``area × height / n_layers``). Used by the activated-sludge design
        layer to include the secondary-clarifier sludge inventory in the
        system solids-retention-time calculation.

        Parameters
        ----------
        state : jnp.ndarray
            The clarifier's flat state vector: shape ``(n_layers × n_part,)`` in
            ``"per_species"`` mode, ``(n_layers,)`` in ``"lumped_tss"`` mode.
        params : jnp.ndarray, optional
            The unit's parameter vector, for its ``area`` and ``height`` when they
            are parameters (its own sizes when ``None``).

        Returns
        -------
        jnp.ndarray
            Scalar total settleable-solids mass (g).
        """
        part_state, _ = self._unpack(state)
        if self.composition_mode == "lumped_tss":
            tss_per_layer = part_state  # the particulate block IS the per-layer TSS
        else:
            layered = self._layered(part_state)  # (n_layers, n_part)
            tss_per_layer = jnp.sum(layered * self._factors_arr[None, :], axis=1)
        return jnp.sum(tss_per_layer) * self._layer_volume(params)

    def _default_solids(self) -> tuple[np.ndarray, float]:
        """The model-default particulate concentrations and their TSS.

        Returns
        -------
        frac : np.ndarray
            The default concentration of each particulate species, shape
            ``(n_part,)``: the solids composition a lumped-TSS blanket is
            taken to have.
        tss_per_unit : float
            The TSS of ``frac`` (g/m³ on the settling basis).
        """
        return _solids_at_defaults(self.model, self._part_indices, self._part_tss_factors)

    def _inventory_caveats(self):
        """The components the declared layout only estimates, each with the
        reason, for :func:`aquakin.plant.balance.mass_balance` to attach to that
        component's closure.

        The lumped blanket stores one TSS per layer, so its layout carries the
        particulate species at the model-default solids composition. That is
        exact for COD (the TSS factors are COD ratios) but an estimate for N
        and P: when the blanket's real composition differs from the default
        and its solids mass changes, the N (P) inventory change is off by that
        mass change times the difference in N (P) per g TSS. At steady state
        the balance closes; off it, the error does not shrink with finer
        ``t_eval`` (2.2e-3 relative in N on BSM1, days 1-3 from the warm
        start). ``per_species`` mode is exact.

        Returns
        -------
        dict of str to str
            ``{"N": note, "P": note}`` in ``lumped_tss`` mode, whose blanket
            N/P is valued at the model-default solids composition; empty in
            ``per_species`` mode, whose inventory is exact.
        """
        if self.composition_mode != "lumped_tss":
            return {}
        return {
            q: (
                f"TakacsClarifier '{self.name}' (composition_mode='lumped_tss') "
                f"values its blanket's {q} at the model-default solids composition, "
                f"so off steady state the {q} closure is approximate (of order 1e-3 "
                "relative on BSM1) whatever the t_eval sampling; "
                "composition_mode='per_species' gives an exact inventory."
            )
            for q in ("N", "P")
        }

    def _tss(self, layer_C: jnp.ndarray) -> jnp.ndarray:
        """Total settleable solids (g/m³) in a layer from per-species
        particulate concentrations."""
        return jnp.sum(layer_C * self._factors_arr)

    def _interface_flux(self, tss_above, tss_below, f_above, f_below, X_min, coef=None):
        """Downward TSS flux across each interface, shape ``(n_layers - 1,)``.

        Interface ``i`` lies between layer ``i`` (below) and ``i + 1`` (above);
        ``tss_*`` are the two layers' TSS and ``f_*`` their fluxes
        ``v_s(X) * X``.

        - ``"takacs"``: the *limiting* (minimum) of the two fluxes -- except in
          the clarification zone (interfaces above the feed) while the
          receiving layer is dilute (``<= X_threshold``), where the upper layer
          settles freely (this keeps the effluent clean). Below the feed the
          minimum applies everywhere, so a dense blanket limits its own loading.
        - ``"godunov"``: the Godunov flux of ``X_t + F(X)_z = 0`` with ``z``
          pointing down, for the unimodal ``F(X) = v_s(X) * X``. With the upper
          layer the upstream state: if it is the more dilute, the minimum of
          ``F`` between the two concentrations (the Takács minimum, as ``F`` is
          unimodal); if it is the denser, the maximum of ``F`` between them --
          ``F`` at its peak when the two straddle it, else the larger of the two
          fluxes.

        ``coef`` is the evaluation's :class:`SettlingCoefficients` (the unit's
        own when ``None``).
        """
        if self.interface_flux == "takacs":
            interface_idx = jnp.arange(self.n_layers - 1)
            is_clarification = interface_idx >= self.feed_layer  # static bool
            below_threshold = tss_below <= float(self.settling_params["X_threshold"])
            return jnp.where(
                is_clarification & below_threshold, f_above, jnp.minimum(f_above, f_below)
            )
        x_peak, f_peak = self._flux_peak(X_min, coef)
        straddles = (tss_below < x_peak) & (x_peak < tss_above)
        expansion = jnp.where(straddles, f_peak, jnp.maximum(f_above, f_below))
        return jnp.where(tss_above <= tss_below, jnp.minimum(f_above, f_below), expansion)

    def _flux_peak(self, X_min, coef=None):
        """Location and value of the maximum of ``F(X) = v_s(X) * X``.

        ``F`` is unimodal (rising while the velocity grows or is capped at
        ``vmax``, falling once hindered settling dominates), so a fixed number
        of ternary-search steps over ``[X_min, X_min + 20 / rh]`` brackets the
        peak to round-off. The peak value is ``F`` at the (gradient-stopped)
        location: at an interior maximum ``F'`` vanishes, so its derivative with
        respect to ``X_min`` and the parameters is exact without
        differentiating the search. ``coef`` as for :meth:`_interface_flux`.
        """
        X_min = jnp.asarray(X_min)
        coef = self._settling() if coef is None else coef

        def flux(X):
            return self._settling_velocity(X, X_min, coef) * X

        def narrow(_, bounds):
            lo, hi = bounds
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            left = flux(m1) < flux(m2)
            return jnp.where(left, m1, lo), jnp.where(left, hi, m2)

        lo, hi = jax.lax.fori_loop(0, _FLUX_PEAK_STEPS, narrow, (X_min, X_min + 20.0 / coef.rh))
        x_peak = jax.lax.stop_gradient(0.5 * (lo + hi))
        return x_peak, flux(x_peak)

    def _settling_velocity(self, X: jnp.ndarray, X_min: jnp.ndarray, coef=None) -> jnp.ndarray:
        """Takács double-exponential settling velocity.

        ``X`` is total solids (g/m³) in a layer; ``X_min`` is the
        non-settleable threshold based on the inflow; ``coef`` as for
        :meth:`_interface_flux`.
        """
        coef = self._settling() if coef is None else coef
        # The reference Takács expression clamps only the *output* velocity, not
        # the exponent argument: below the non-settleable floor (X < X_min) the
        # double exponential is already <= 0 (since rp > rh), so the outer
        # clip(., 0, .) yields v = 0 -- the same result without an inner
        # max(X-X_min, 0). The arguments stay O(1) (rh, rp ~ 1e-3; |X-X_min| is
        # bounded by X_min ~ f_ns*feed_tss), so no exp overflow.
        excess = X - X_min
        v_takacs = coef.v0 * (jnp.exp(-coef.rh * excess) - jnp.exp(-coef.rp * excess))
        return jnp.clip(v_takacs, 0.0, coef.vmax)

    def input_sample_times(self) -> np.ndarray | None:
        """The break times of a scheduled outflow, on the plant's clock, or
        ``None`` when neither ``underflow_Q`` nor ``overflow_Q`` is a
        :class:`~aquakin.plant.schedule.PiecewiseConstantSchedule`
        (:class:`~aquakin.plant.units.SampledInputUnit`): every dynamic solve
        steps onto them, so a short interval of the schedule (a pump run for a
        few minutes) is not stepped over."""
        breaks = [
            np.asarray(q.t_breaks, dtype=float)
            for q in (self.underflow_Q, self.overflow_Q)
            if isinstance(q, PiecewiseConstantSchedule)
        ]
        return np.concatenate(breaks) if breaks else None

    def _setpoint_values(self) -> dict[str, float | str]:
        """The controlled outflow, a flow setpoint (a differentiable parameter, or
        an expression of time) -- but a *scheduled* setpoint (a
        ``PiecewiseConstantSchedule`` with ``.at(t)``) is left as the schedule --
        then the settling coefficients ``v0``, ``vmax``, ``rh``, ``rp``, ``fns``,
        then the sizes when they are parameters."""
        name = "underflow_Q" if self.underflow_Q is not None else "overflow_Q"
        value = getattr(self, name)
        controlled = {} if hasattr(value, "at") else {name: value}
        settling = {k: self.settling_params[k] for k in _SETTLING_PARAMETERS}
        return {**controlled, **settling, **self._size_values()}

    def _resolve_setpoint(self, q, t, params, name):
        """Evaluate a setpoint: a time schedule, a differentiable parameter, an
        expression of time, or a constant. A scheduled setpoint (``.at(t)``)
        takes precedence; otherwise the controlled flow is read through its
        setpoint (so a constant is differentiable)."""
        if q is None:
            return None
        if hasattr(q, "at"):
            return q.at(t)
        return self._setting(name, params, t)

    def _split_flows(self, Q_in: jnp.ndarray, clamp: bool, t, params):
        return split_controlled_flows(
            self._resolve_setpoint(self.overflow_Q, t, params, "overflow_Q"),
            self._resolve_setpoint(self.underflow_Q, t, params, "underflow_Q"),
            Q_in,
            clamp,
        )

    def sensed_species(self, port: str) -> frozenset[str]:
        """The species the layers hold, on either outlet (:class:`SensedUnit`):
        the particulates in ``"per_species"`` mode (the boundary layer's
        composition), and the solubles with ``soluble_holdup`` (the boundary
        layer's held liquid). In ``"lumped_tss"`` mode the particulates follow
        the feed's composition, and without the holdup the solubles pass through,
        so those depend on the feed."""
        held = set()
        if self.composition_mode == "per_species":
            held.update(self.particulate_species)
        if self.soluble_holdup:
            held.update(self.model.species[i] for i in self._soluble_indices)
        return frozenset(held)

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray | None,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        """Split the feed into a clarified overflow and a thickened underflow.

        Returns
        -------
        dict of str to Stream
            The two outlet streams keyed by port name: ``overflow_port`` (the
            clarified top-layer effluent) and ``underflow_port`` (the thickened
            bottom-layer sludge/RAS). Solubles pass through unchanged (or carry
            the held top/bottom layers when ``soluble_holdup`` is on);
            particulates take their respective boundary layers.
        """
        s_in = inputs[self.input_port]
        # Overflow = top layer (index n_layers - 1). Underflow = bottom (0).
        # Soluble species pass through (same concentration in both outlets).
        # The controlled flow is fixed and the other is the remainder, clamped
        # into [0, Q_in] so neither outflow goes negative (a negative RAS would
        # make the downstream mixer produce negative concentrations).
        overflow_Q, underflow_Q = self._split_flows(s_in.Q, clamp=True, t=t, params=params)

        n_species = self.model.n_species
        sol_idx, part_idx = self._sol_idx_arr, self._layers.part_idx
        part_state, sol_layered = self._unpack(state)

        # Soluble outlets: feed pass-through by default; the held top/bottom
        # layers when soluble_holdup is on (so the liquid volume has damped them).
        if sol_layered is not None:
            sol_overflow = sol_layered[self.n_layers - 1]
            sol_underflow = sol_layered[0]
        else:
            sol_overflow = sol_underflow = s_in.C[sol_idx]

        state = part_state  # the particulate logic below reads the head block
        if self.composition_mode == "lumped_tss":
            # Particulates carry no per-layer composition memory: each outlet
            # takes the *instantaneous feed* particulate composition scaled by
            # the boundary-layer-to-feed TSS ratio, so a layer thicker than the
            # feed concentrates every particulate by the same factor and a clear
            # layer dilutes them. (At steady state this matches the per-species
            # reading; under dynamic flow it has no composition lag.)
            C_in_part = s_in.C[part_idx]  # (n_part,)
            tss_feed = jnp.sum(C_in_part * self._factors_arr)
            # With no feed solids there is no feed composition to scale, but the
            # blanket still drains through both outlets: the outlets then carry
            # the boundary layers' TSS at the model-default solids composition
            # (the composition the lumped inventory is valued at), so the
            # solids the state loses leave in the streams.
            has_feed = tss_feed > 0.0
            safe_tss = jnp.where(has_feed, tss_feed, 1.0)
            fallback = self._solids_per_tss
            part_overflow = jnp.where(
                has_feed,
                C_in_part * (state[self.n_layers - 1] / safe_tss),
                fallback * state[self.n_layers - 1],
            )
            part_underflow = jnp.where(
                has_feed, C_in_part * (state[0] / safe_tss), fallback * state[0]
            )
        else:
            # Particulates take the top layer for overflow and the bottom layer
            # for underflow, straight from the per-layer composition state.
            layered = self._layered(state)  # (n_layers, n_part)
            part_overflow = layered[self.n_layers - 1]
            part_underflow = layered[0]

        # Build the per-species C vectors with two scatters each (not a Python
        # loop of scalar scatters): solubles pass through; particulates as above.
        C_overflow = (
            jnp.zeros((n_species,)).at[sol_idx].set(sol_overflow).at[part_idx].set(part_overflow)
        )
        C_underflow = (
            jnp.zeros((n_species,)).at[sol_idx].set(sol_underflow).at[part_idx].set(part_underflow)
        )

        return {
            self.overflow_port: Stream(
                Q=overflow_Q, C=C_overflow, model=self.model, scalars=s_in.scalars
            ),
            self.underflow_port: Stream(
                Q=underflow_Q, C=C_underflow, model=self.model, scalars=s_in.scalars
            ),
        }

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Linear flow rule for the recycle-flow solve: the controlled flow
        (``underflow_Q`` or ``overflow_Q``) is the setpoint at the current time
        and the other outflow is the remainder, so the map stays affine and
        ``_resolve_flows`` is exact. A scheduled setpoint reads the time from
        ``ctx``; a constant setpoint ignores it. The clamp in compute_outputs/rhs
        is the concentration-stage safeguard, inactive at the steady-state feed."""
        Q_in = input_flows[self.input_port]
        t = None if ctx is None else ctx.t
        Q_over, Q_under = self._split_flows(Q_in, clamp=False, t=t, params=params)
        return {self.overflow_port: Q_over, self.underflow_port: Q_under}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray | None,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        s_in = inputs[self.input_port]
        Q_in = s_in.Q
        # Controlled flow fixed, the other the remainder, clamped into [0, Q_in]
        # so the up/down convective velocities stay non-negative (see
        # compute_outputs): a negative underflow would make the RAS recycle a
        # negative-flow stream and destabilize the solve.
        overflow_Q, underflow_Q = self._split_flows(Q_in, clamp=True, t=t, params=params)

        # Particulate inlet concentrations — gather via the precomputed index array.
        C_in_part = s_in.C[self._layers.part_idx]  # (n_part,)

        # Inlet TSS sets the non-settleable floor X_min.
        tss_in = jnp.sum(C_in_part * self._factors_arr)
        coef = self._settling(params)
        X_min = coef.fns * tss_in

        area = self._size("area", params)
        h_layer = self._size("height", params) / self.n_layers
        v_up = overflow_Q / area
        v_down = underflow_Q / area

        part_state, sol_layered = self._unpack(state)

        if self.composition_mode == "lumped_tss":
            # A single total-solids variable per layer. The settling velocity is
            # already TSS-based, so the lumped dynamics are the identical Takács
            # flux/convection math applied to the one TSS variable -- treat the
            # state as an (n_layers, 1) array and run the SAME component-agnostic
            # helpers the per-species path uses, with a unit TSS factor and the
            # feed TSS as the single inlet "concentration". The result equals the
            # per-species dTSS/dt aggregated over species for the same profile.
            tss = part_state[:, None]  # (n_layers, 1)
            settling = self._settling_divergence(
                tss, X_min, h_layer, factors=jnp.ones((1,)), coef=coef
            )
            convection = self._convection(tss, tss_in[None], Q_in, v_up, v_down, h_layer, area)
            part_dstate = (convection + settling).reshape((-1,))
        else:
            layered = self._layered(part_state)  # (n_layers, n_part)
            # The per-layer derivative is convection (bulk up/down transport plus
            # the feed inflow) plus the Takács settling divergence.
            settling = self._settling_divergence(layered, X_min, h_layer, coef=coef)
            convection = self._convection(layered, C_in_part, Q_in, v_up, v_down, h_layer, area)
            part_dstate = (convection + settling).reshape((-1,))

        if sol_layered is None:
            return part_dstate

        # Soluble holdup: bulk convection through the layers, no settling (the
        # feed soluble enters at the feed layer and is carried up/down by the
        # same v_up/v_down field). The shared _convection serves both blocks.
        C_in_sol = s_in.C[self._sol_idx_arr]  # (n_sol,)
        sol_dstate = self._convection(
            sol_layered, C_in_sol, Q_in, v_up, v_down, h_layer, area
        ).reshape((-1,))
        return jnp.concatenate([part_dstate, sol_dstate])

    def _settling_divergence(
        self,
        layered: jnp.ndarray,
        X_min: jnp.ndarray,
        h_layer: ArrayLike,
        factors: jnp.ndarray | None = None,
        coef: SettlingCoefficients | None = None,
    ) -> jnp.ndarray:
        """Net settling flux per layer, shape ``(n_layers, n_comp)``.

        Solids settle down the column at the bulk velocity ``v_s(TSS)``; the
        TSS flux across each interface is :meth:`_interface_flux` of the two
        adjacent layers (the Godunov flux, or the Takács rule).

        The interface TSS flux is apportioned to columns by the upper (source)
        layer's composition: all particulates in a layer settle at the same
        bulk velocity, so column ``k``'s flux is ``flux_tss * X_k / TSS`` of
        that layer (no extra TSS factor -- that would mis-scale to the column's
        TSS flux). Summing ``flux_per_col * factor`` over columns recovers
        ``flux_tss`` exactly, conserving total settleable solids.

        Component-count agnostic (the column count is inferred from
        ``layered.shape[1]``), so the per-species particulate state and the
        single-column lumped-TSS state both route through here: the per-species
        caller passes the species TSS ``factors``, and the lumped caller a
        one-element ``[1.0]`` (the state already *is* the TSS, so its fraction
        of the layer total is 1). ``coef`` as for :meth:`_interface_flux`.
        """
        coef = self._settling() if coef is None else coef
        if factors is None:
            factors = self._factors_arr
        n_comp = layered.shape[1]
        tss_per_layer = jnp.sum(layered * factors[None, :], axis=1)
        # Interface i lies between layer i (below, receiving) and i+1 (above).
        tss_above = tss_per_layer[1:]  # upper layer at each interface (n-1,)
        tss_below = tss_per_layer[:-1]  # lower (receiving) layer at each interface
        f_above = self._settling_velocity(tss_above, X_min, coef) * tss_above
        f_below = self._settling_velocity(tss_below, X_min, coef) * tss_below

        flux_tss = self._interface_flux(tss_above, tss_below, f_above, f_below, X_min, coef)

        species_frac_above = layered[1:, :] / (tss_above[:, None] + EPS_Q)
        flux_per_species = flux_tss[:, None] * species_frac_above
        # (n_layers - 1, n_comp) — downward positive, at interface i.

        # flux_per_species[i] is the flux from layer i+1 down to layer i: it
        # enters layer i from above and leaves layer i+1 below. Pad with a zero
        # row for the no-flux top/bottom boundaries.
        flux_in_from_above = (
            jnp.concatenate([flux_per_species, jnp.zeros((1, n_comp))], axis=0) / h_layer
        )  # (n_layers, n_comp); top layer has 0
        flux_out_to_below = (
            jnp.concatenate([jnp.zeros((1, n_comp)), flux_per_species], axis=0) / h_layer
        )  # (n_layers, n_comp); bottom layer has 0
        return flux_in_from_above - flux_out_to_below

    def _convection(
        self,
        layered: jnp.ndarray,
        C_in_part: jnp.ndarray,
        Q_in: jnp.ndarray,
        v_up: jnp.ndarray,
        v_down: jnp.ndarray,
        h_layer: ArrayLike,
        area: ArrayLike,
    ) -> jnp.ndarray:
        """Net convective transport per layer (inflow minus outflow), shape
        ``(n_layers, n_comp)``.

        Below the feed the bulk moves down at ``v_down``, above it up at
        ``v_up``; the feed layer takes the inlet and sheds both ways. The zone
        masks are pure geometry, precomputed in ``__post_init__``. Component-count
        agnostic (inferred from ``layered.shape[1]``) so it serves both the
        particulate transport and the optional soluble-holdup transport.
        """
        # Padded "layer above"/"layer below" each i; the zero rows give
        # no convective flux across the top/bottom boundaries.
        zero_row = jnp.zeros((1, layered.shape[1]))
        below = jnp.concatenate([layered[1:, :], zero_row], axis=0)
        above = jnp.concatenate([zero_row, layered[:-1, :]], axis=0)

        is_below_feed = self._layers.is_below_feed
        is_above_feed = self._layers.is_above_feed
        is_feed = self._layers.is_feed

        # Inflow: downflow from above in the underflow zone, upflow from below
        # in the clarification zone, and the inlet at the feed layer.
        conv_in_down = (v_down / h_layer) * below * is_below_feed[:, None]
        conv_in_up = (v_up / h_layer) * above * is_above_feed[:, None]
        feed_inflow = (Q_in / (area * h_layer)) * C_in_part[None, :] * is_feed[:, None]
        conv_in = conv_in_down + conv_in_up + feed_inflow

        # Outflow: v_down below feed, v_up above, (v_up + v_down) at the feed.
        conv_out = (
            (v_down / h_layer) * layered * is_below_feed[:, None]
            + (v_up / h_layer) * layered * is_above_feed[:, None]
            + ((v_up + v_down) / h_layer) * layered * is_feed[:, None]
        )
        return conv_in - conv_out
