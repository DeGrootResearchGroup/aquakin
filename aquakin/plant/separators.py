"""Ideal %TSS sludge separators — BSM2 thickener and dewatering units.

Both are the same stateless ideal model (Gernaey et al. 2014 BSM2): the
underflow is concentrated to a target solids fraction (``%TSS``) and a fixed
fraction of the incoming solids (``tss_removal_percent``) is captured to the
underflow, the rest leaving with the (reject-water) overflow. Solubles are not
separated — they pass through at the inlet concentration, split only by flow.

The two BSM2 uses differ only in the target solids fraction:

- **thickener** — ``target_tss_percent = 7``  (thickens the secondary wastage)
- **dewatering** — ``target_tss_percent = 28`` (dewaters the digester output)

Unlike the secondary clarifier's flow-controlled RAS pump, the underflow flow
here is *concentration-dependent*: ``Q_underflow = Q_in · removal/(100·f)`` with
``f = target_TSS / TSS_in``, so a denser feed is thickened into a smaller
underflow. ``compute_outputs`` implements this exactly; ``flow_outputs`` (used
only to seed the linear recycle-flow pre-solve) uses a fixed nominal underflow
fraction, since it cannot see the concentration — the concentration sweep then
carries the true split.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import jax.numpy as jnp

from aquakin.plant._constants import (
    ASM1_SETTLING_SPECIES,
    ASM1_TSS_FACTOR,
    ASM1_TSS_SPECIES,
    EPS_Q,
    check_not_negative,
    species_indices,
    species_mask,
    tss_concentration,
    weights_in_grams,
)
from aquakin.plant.derived import derived
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.species_hints import thickener_hint
from aquakin.plant.streams import Stream
from aquakin.plant.units import StatelessUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


class _ThickenerMasks(NamedTuple):
    """The species vectors an :class:`IdealThickener` derives from its settings:
    the separated particulates (``settle``), the rest (``soluble``), the TSS
    weights in g/m3 of TSS (``tss``), and the TSS species whose units could not
    be put on that basis (``unconverted``)."""

    settle: jnp.ndarray
    soluble: jnp.ndarray
    tss: jnp.ndarray
    unconverted: list


@dataclass
class IdealThickener(StatelessUnit, FlowParameterized):
    """Stateless ideal %TSS separator (BSM2 thickener / dewatering).

    Parameters
    ----------
    name : str
    model : CompiledModel
    target_tss_percent : float
        Target solids fraction of the underflow (%); BSM2 uses 7 for the
        thickener and 28 for dewatering. The underflow is concentrated so its TSS
        equals ``target_tss_percent · 10000`` mg/L (``%`` → mg/L). The plant
        parameter ``"<unit>.target_tss_percent"``.
    tss_removal_percent : float
        Fraction of inflowing solids captured to the underflow (%), 98 by
        default as in BSM2. The remainder leaves with the overflow (reject).
        The plant parameter ``"<unit>.tss_removal_percent"``.
    input_port, overflow_port, underflow_port : str

    Other Parameters
    ----------------
    settling_species : tuple[str, ...]
        Particulates that are separated (concentrated to the underflow).
        Defaults to the ASM1 settling set (includes XND).
    tss_species : tuple[str, ...]
        Particulates that contribute to the TSS used for the thickening factor.
    tss_factor : float
        COD→TSS conversion factor for ``tss_species`` (Copp 2002, 0.75), in
        g TSS per g of the species. The species' concentrations are converted
        to ``g/m3`` from the units the model declares for them, so a model in
        ``kgCOD/m3`` thickens to the same target.
    nominal_underflow_fraction : float
        Fixed underflow/feed flow ratio used *only* by ``flow_outputs`` to seed
        the linear recycle-flow pre-solve (which cannot see concentration). The
        true, concentration-dependent split is applied in ``compute_outputs``.
    """

    name: str
    model: CompiledModel
    target_tss_percent: float
    tss_removal_percent: float = 98.0
    settling_species: tuple[str, ...] = ASM1_SETTLING_SPECIES
    tss_species: tuple[str, ...] = ASM1_TSS_SPECIES
    tss_factor: float = ASM1_TSS_FACTOR
    nominal_underflow_fraction: float = 0.02
    input_port: str = "inlet"
    overflow_port: str = "overflow"
    underflow_port: str = "underflow"

    parameter_settings = ("target_tss_percent", "tss_removal_percent")

    # state_size / initial_state / rhs come from StatelessUnit.

    def __post_init__(self) -> None:
        if not (0.0 <= self.tss_removal_percent <= 100.0):
            raise ValueError(
                f"IdealThickener '{self.name}': tss_removal_percent must be in "
                f"[0, 100]; got {self.tss_removal_percent}"
            )
        if self.target_tss_percent <= 0.0:
            raise ValueError(
                f"IdealThickener '{self.name}': target_tss_percent must be "
                f"positive; got {self.target_tss_percent}"
            )
        check_not_negative(
            self.name,
            nominal_underflow_fraction=self.nominal_underflow_fraction,
            tss_factor=self.tss_factor,
        )
        _ = self._masks  # built now, so an unknown species is refused here

    @property
    def _masks(self) -> _ThickenerMasks:
        """The species vectors of the live settings, rebuilt when the model or
        a species setting is edited (:func:`~aquakin.plant.derived.derived`)."""
        source = (self.model, self.settling_species, self.tss_species, self.tss_factor)
        return derived(self, "_masks_memo", source, self._build_masks)

    def _build_masks(self) -> _ThickenerMasks:
        """Build :attr:`_masks` from the settings."""
        # Mask of separated particulates (1.0 where concentrated/thinned).
        settle = species_mask(
            self.model,
            self.settling_species,
            what="settling species",
            advice=lambda: thickener_hint(self.model),
        )
        # TSS contribution vector (factor on the tss_species, 0 elsewhere), in
        # g/m3 of TSS whatever units the model declares for those species: the
        # target underflow TSS below is in g/m3.
        idx = species_indices(
            self.model,
            self.tss_species,
            what="TSS species",
            advice=lambda: thickener_hint(self.model),
        )
        weights, unconverted = weights_in_grams(
            self.model, dict.fromkeys(self.tss_species, self.tss_factor)
        )
        tss = jnp.zeros(self.model.n_species)
        tss = tss.at[jnp.asarray(idx, dtype=int)].set(
            jnp.asarray([weights[s] for s in self.tss_species])
        )
        return _ThickenerMasks(settle, 1.0 - settle, tss, unconverted)

    @property
    def _settle_mask(self) -> jnp.ndarray:
        return self._masks.settle

    @property
    def _soluble_mask(self) -> jnp.ndarray:
        return self._masks.soluble

    @property
    def _tss_vec(self) -> jnp.ndarray:
        return self._masks.tss

    @property
    def _unconverted_tss(self) -> list:
        return self._masks.unconverted

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The particulates that settle (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
        return "settling_species", self.settling_species

    def counted_solids(self) -> tuple[str, Mapping[str, float]]:
        """The species that make up the TSS (:class:`~aquakin.plant.units.SolidsCountingUnit`)."""
        return "tss_species", dict.fromkeys(self.tss_species, self.tss_factor)

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.overflow_port, self.underflow_port]

    def assumed_units(self) -> dict[str, str]:
        """TSS species whose declared unit could not be put on the ``g/m3``
        basis of the target underflow TSS (an amount in moles, say); they are
        used as if in ``g/m3``, and :meth:`Plant.check_units` flags them (see
        :class:`~aquakin.plant.units.AssumedUnits`). Empty for any mass per
        volume, which is converted."""
        return dict.fromkeys(self._unconverted_tss, "g/m3")

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        """Thicken the feed to the target underflow TSS in one instantaneous step.

        Returns
        -------
        dict of str to Stream
            The two outlet streams keyed by port name: ``underflow_port`` (the
            thickened stream at the target TSS) and ``overflow_port`` (the
            thinned remainder). When the feed is already at/above the target the
            overflow is empty and the whole feed leaves via the underflow.
        """
        s_in = inputs[self.input_port]
        Q_in = s_in.Q
        C = s_in.C

        tss_in = tss_concentration(C, self._tss_vec)
        # Thickening factor f = target_TSS / TSS_in. f > 1 means the feed can be
        # concentrated to the target; f <= 1 means it is already at/above target,
        # so everything leaves with the underflow (overflow is empty).
        target_tss = self._setting("target_tss_percent", params) * 1.0e4  # %TSS -> mg/L
        removal_frac = self._setting("tss_removal_percent", params) / 100.0
        f = target_tss / jnp.maximum(tss_in, EPS_Q)
        can = f > 1.0
        Qu_factor = removal_frac / jnp.maximum(f, EPS_Q)
        thin_factor = (1.0 - removal_frac) / jnp.maximum(1.0 - Qu_factor, EPS_Q)

        # Per-species multipliers for the two outlets. Settled particulates scale
        # by f (underflow) / thin_factor (overflow); solubles pass through (×1)
        # to the underflow and split by flow to the overflow (also ×1, the flow
        # split carries the partition).
        uf_scale = jnp.where(can, self._settle_mask * f + self._soluble_mask, 1.0)
        of_scale = jnp.where(can, self._settle_mask * thin_factor + self._soluble_mask, 0.0)
        C_under = C * uf_scale
        C_over = C * of_scale

        Q_under = jnp.where(can, Q_in * Qu_factor, Q_in)
        Q_over = jnp.where(can, Q_in * (1.0 - Qu_factor), 0.0)

        return {
            self.underflow_port: Stream(
                Q=Q_under, C=C_under, model=self.model, scalars=s_in.scalars
            ),
            self.overflow_port: Stream(Q=Q_over, C=C_over, model=self.model, scalars=s_in.scalars),
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Nominal linear flow rule for the recycle-flow pre-solve.

        The true underflow flow is concentration-dependent (see the class
        docstring), which the concentration-free flow network cannot express, so
        this uses the fixed ``nominal_underflow_fraction``. It only seeds the
        recycle edges; ``compute_outputs`` applies the exact split during the
        concentration sweep.
        """
        Q_in = input_flows[self.input_port]
        frac = jnp.asarray(float(self.nominal_underflow_fraction))
        return {
            self.underflow_port: Q_in * frac,
            self.overflow_port: Q_in * (1.0 - frac),
        }
