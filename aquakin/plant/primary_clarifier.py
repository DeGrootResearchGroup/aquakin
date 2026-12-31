"""BSM2 primary clarifier (Otterpohl & Freund 1992 / Gernaey et al. 2014).

A well-mixed holding tank (a CSTR with *no* reaction) whose content is split
into a clarified effluent and a thickened primary sludge by a retention-time-
dependent particulate-removal efficiency:

    n_COD = f_corr · (2.88·f_X − 0.118) · (1.45 + 6.15·ln(HRT_minutes))   [%]
    n_X   = clip(n_COD / f_X, 0, 100)                                     [%]

``n_X`` is the fraction of *particulate* COD removed to the sludge; solubles are
not removed. The primary-sludge (underflow) flow is a fixed fraction of the
feed, ``Q_u = f_PS · Q_in`` (concentration-independent, so the flow split is
exact for the recycle-flow pre-solve), and the thickening factor is
``E = Q_in / Q_u = 1 / f_PS``.

The HRT is computed from a **first-order filtered** inflow, as in BSM2:

    HRT = V / (Q_f + 0.001),    dQ_f/dt = (Q_in − Q_f) / t_m

so under a flow peak the removal efficiency lags the flow by ``t_m`` rather than
dropping instantly. The filter is identity at steady state but not dynamically:
on the BSM2 dynamic influent, evaluating the HRT on the instantaneous flow lets
too many particulates through at the peaks and raises the average effluent
ammonia by about 3%. With ``t_m > 0`` the state is ``[C..., Q_f]``; ``t_m = 0``
drops the filter (the HRT follows the instantaneous inflow) and the state is the
concentration vector alone. Only the removal efficiency reads ``Q_f`` — the flow
split stays on the instantaneous inflow, so it remains exact for the recycle-flow
pre-solve.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import jax.numpy as jnp

from aquakin.core.kernels import at_least
from aquakin.core.time_expr import is_time_expression
from aquakin.plant._constants import (
    ASM1_SETTLING_SPECIES,
    EPS_Q,
    MINUTES_PER_DAY,
    check_not_negative,
    check_positive,
    species_mask,
)
from aquakin.plant.derived import derived
from aquakin.plant.flow_setpoint import FRACTION_RANGE, NamedConstantsUnit
from aquakin.plant.sized import SizedUnit
from aquakin.plant.species_hints import settling_hint
from aquakin.plant.state_layout import CLOCK, StateLayout, scalar, species_block
from aquakin.plant.streams import Stream, feed_dilution, mixed_scalars, total_flow
from aquakin.plant.units import DeclaredStateUnit
from aquakin.utils.units import conversion_factor

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@dataclass
class PrimaryClarifier(DeclaredStateUnit, SizedUnit, NamedConstantsUnit):
    """Otterpohl–Freund dynamic primary clarifier.

    Parameters
    ----------
    name : str
    model : CompiledModel
    volume : float
        Clarifier liquid volume (m³); sets the hydraulic retention time.
    input_port_names : list[str]
        Incoming-stream ports; multiple inflows are Q-weighted-mixed (the raw
        influent plus any recycled reject water).
    effluent_port, sludge_port : str

    Other Parameters
    ----------------
    f_corr : float
        Efficiency correction factor ``rho`` (BSM2: 0.65). The plant parameter
        ``"<unit>.f_corr"``.
    f_X : float
        Mean particulate-COD / total-COD ratio ``K`` (BSM2: 0.85). The plant
        parameter ``"<unit>.f_X"``.
    f_PS : float or str
        Primary-sludge (underflow) flow as a fraction of the feed (BSM2: 0.007).
        May be an expression of time (``"0.007 + 0.002*step(t - 30)"``),
        clipped to ``[0, 1]``.
    t_m : float
        Time constant (d) of the first-order inflow filter the HRT is computed
        from (BSM2: 0.125). Default ``0``: no filter, the HRT follows the
        instantaneous inflow and the state is the concentration vector alone.
        With ``t_m > 0`` the filtered flow is one extra trailing state entry.
    initial_flow : float, optional
        Initial filtered flow (m³/d), required when ``t_m > 0``. Set it to the
        design inflow, so a steady start or a warm start begins at the filter's
        steady state.
    settling_species : tuple[str, ...]
        Particulates removed to the sludge. Defaults to the ASM1 settling set.
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the clarifier (default ``False``: a fixed size).
    constants : dict[str, float]
        Named numbers the settings written as expressions read (``"f0 + 0.002*step(t - 30)"`` with ``{"f0": 0.007}``).
        Each is the plant parameter ``"<unit>.<name>"`` (default: none).
    """

    name: str
    model: CompiledModel
    volume: float
    input_port_names: list[str] = field(default_factory=lambda: ["inlet"])
    f_corr: float = 0.65
    f_X: float = 0.85
    f_PS: float | str = 0.007
    t_m: float = 0.0
    initial_flow: float | None = None
    settling_species: tuple[str, ...] = ASM1_SETTLING_SPECIES
    effluent_port: str = "effluent"
    sludge_port: str = "underflow"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})
    constants: dict[str, float] = field(default_factory=dict, metadata={"written_when_set": True})

    parameter_settings = ("f_PS", "f_corr", "f_X")
    setting_ranges: ClassVar = {"f_PS": FRACTION_RANGE}

    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        if not is_time_expression(self.f_PS) and not (0.0 < float(self.f_PS) < 1.0):
            raise ValueError(
                f"PrimaryClarifier '{self.name}': f_PS must be in (0, 1); got {self.f_PS}"
            )
        check_not_negative(
            self.name,
            f_corr=self.f_corr,
            f_X=self.f_X,
            initial_flow=self.initial_flow,
        )
        if self.t_m < 0.0:
            raise ValueError(f"PrimaryClarifier '{self.name}': t_m must be >= 0; got {self.t_m}")
        if self.t_m > 0.0 and self.initial_flow is None:
            raise ValueError(
                f"PrimaryClarifier '{self.name}': t_m > 0 filters the inflow, so "
                f"initial_flow (the design inflow, m3/d) must be given."
            )
        _ = self._settle_mask  # built now, so an unknown species is refused here
        self._flow_setpoints()  # read any expression now: a bad one fails here

    @property
    def _settle_mask(self) -> jnp.ndarray:
        """A ``(n_species,)`` mask, 1.0 on the settling species, of the live
        settings (:func:`~aquakin.plant.derived.derived`)."""
        return derived(
            self,
            "_mask_memo",
            (self.model, self.settling_species),
            lambda: species_mask(
                self.model,
                self.settling_species,
                what="settling species",
                advice=lambda: settling_hint(self.model, "settling_species"),
            ),
        )

    @property
    def _filtered(self) -> bool:
        return self.t_m > 0.0

    def state_layout(self) -> StateLayout:
        """The declared state layout: the concentrations in the clarifier's
        liquid, then, with an inflow filter, the filtered flow ``Q_filtered``
        (m³ per plant time unit)."""
        filtered = (scalar("Q_filtered", f"m3/{CLOCK}"),) if self._filtered else ()
        return StateLayout.of(species_block(self.model), filtered)

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The clarifier's liquid volume (m³), its ``volume`` setting."""
        return {"liquid": self.volume_at(params)}

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The particulates that settle (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
        return "settling_species", self.settling_species

    @property
    def input_ports(self) -> list[str]:
        return list(self.input_port_names)

    @property
    def output_ports(self) -> list[str]:
        return [self.effluent_port, self.sludge_port]

    def set_time_unit(self, time_unit: str | None) -> None:
        """Convert the HRT ``V/Q`` (in the plant's time unit) to the minutes the
        removal correlation is written in; days when the plant has none (see
        :class:`~aquakin.plant.units.PlantTimeUnitAware`)."""
        factor = None if time_unit is None else conversion_factor(time_unit, "min")
        self._minutes_per_time = MINUTES_PER_DAY if factor is None else float(factor)

    def initial_state(self) -> jnp.ndarray:
        C0 = self.model.default_concentrations()
        if not self._filtered:
            return C0
        assert self.initial_flow is not None, "__post_init__ requires it when t_m > 0"
        return jnp.concatenate([C0, jnp.asarray([float(self.initial_flow)])])

    def _hrt_flow(self, state: jnp.ndarray, Q_in: jnp.ndarray) -> jnp.ndarray:
        """The flow the HRT is computed from: the filtered flow, or ``Q_in``."""
        return state[self.model.n_species] if self._filtered else Q_in

    def _removal_fraction(self, Q: jnp.ndarray, params=None) -> jnp.ndarray:
        """Particulate-COD removal fraction n_X in [0, 1] from the HRT ``V/Q``, at
        the ``f_corr`` and ``f_X`` of the unit's parameter vector ``params``
        (its own when ``None``)."""
        f_corr, f_X = self._setting("f_corr", params), self._setting("f_X", params)
        # The two floors here are deliberate *physical* floors, not the shared
        # numerical EPS_Q divide-by-zero guard: 1e-3 m3 per time unit caps the HRT at a large
        # but finite value as the feed vanishes (a zero-flow clarifier does not
        # retain forever), and 1e-6 min keeps the log argument in domain. Their
        # magnitudes are modelling choices, so they stay local.
        hrt = self._size("volume", params) / (Q + 1e-3)
        hrt_min = hrt * getattr(self, "_minutes_per_time", MINUTES_PER_DAY)
        n_cod = f_corr * (2.88 * f_X - 0.118) * (1.45 + 6.15 * jnp.log(jnp.maximum(hrt_min, 1e-6)))
        n_x = jnp.clip(n_cod / f_X, 0.0, 100.0) / 100.0
        return n_x

    def sensed_species(self, port: str) -> frozenset[str]:
        """The solubles, on either outlet: they leave at the tank's
        concentration. A particulate's removal follows the inflow, so its outlet
        concentration is not set by the state alone (:class:`SensedUnit`)."""
        return frozenset(sp for sp in self.model.species if sp not in self.settling_species)

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        """Split the feed into a clarified effluent and a settled sludge stream.

        Returns
        -------
        dict of str to Stream
            The two outlet streams keyed by port name: ``effluent_port`` (the
            clarified overflow) and ``sludge_port`` (the underflow at flow
            ``f_PS·Q_in``). Solubles pass through; particulates lose the removal
            fraction to the sludge.
        """
        C = state[: self.model.n_species]
        Q_in = total_flow(inputs[name].Q for name in self.input_port_names)
        # Flow-weighted inlet side-channel scalars (temperature, ...), passed
        # through to both outlets.
        scalars_out = mixed_scalars(inputs, self.input_port_names)

        f_PS = self._setting("f_PS", params, t)
        Qu = f_PS * Q_in
        # Thickening factor Q_in/Q_u. The guard only bites for an expression
        # clipped to a zero fraction (a constant is refused outside (0, 1)).
        E = 1.0 / jnp.maximum(f_PS, EPS_Q)
        n_x = self._removal_fraction(self._hrt_flow(state, Q_in), params)

        # ff_i = fraction of species i that stays in the effluent. Solubles
        # (settle_mask=0) keep ff=1; particulates lose n_x to the sludge.
        ff = 1.0 - self._settle_mask * n_x
        C_eff = at_least(ff * C, 0.0)
        C_sludge = at_least(((1.0 - ff) * E + ff) * C, 0.0)

        return {
            self.effluent_port: Stream(Q=Q_in - Qu, C=C_eff, model=self.model, scalars=scalars_out),
            self.sludge_port: Stream(Q=Qu, C=C_sludge, model=self.model, scalars=scalars_out),
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Exact linear flow rule: underflow = f_PS·Q_in, effluent the rest."""
        Q_in = total_flow(input_flows[name] for name in self.input_port_names)
        t = None if ctx is None else ctx.t
        f_PS = self._setting("f_PS", params, t)
        Qu = f_PS * Q_in
        return {self.effluent_port: Q_in - Qu, self.sludge_port: Qu}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        # Well-mixed holding tank: convection only (no reaction).
        n = self.model.n_species
        volume = self._size("volume", params)
        dC = feed_dilution(inputs, self.input_port_names, state[:n], volume)
        if not self._filtered:
            return dC
        Q_total = total_flow(inputs[name].Q for name in self.input_port_names)
        dQ_f = (Q_total - state[n]) / self.t_m
        return jnp.concatenate([dC, jnp.reshape(dQ_f, (1,))])
