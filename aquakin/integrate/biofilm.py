"""Layered (1-D) biofilm reactor: depth-resolved diffusion--reaction.

A lumped reactor (:class:`~aquakin.integrate.batch.BatchReactor`) applies the
biofilm chemistry to a single well-mixed bulk concentration scaled by an
area-to-volume ratio. That cannot represent processes that are controlled by how
far a solute *penetrates* the biofilm --- e.g. an electron acceptor that is
consumed in the outer layers and never reaches organisms deeper in, while those
deep organisms keep turning over a substrate that diffuses in freely. Resolving
the biofilm in the direction normal to the wall is required to capture this
(Wanner & Gujer 1986; the 1-D multispecies sewer-biofilm model of Jiang et al.
2009; the stratified sulfide/methane sewer biofilms of Sun et al. 2014).

:class:`BiofilmReactor` discretises the biofilm into ``n_layers`` layers between
a well-mixed bulk compartment and the (no-flux) wall, and integrates a
diffusion--reaction system:

- **Solubles** diffuse between adjacent layers (Fick's law, effective diffusivity
  ``D_eff`` per species) and exchange with the bulk across an external boundary
  layer (mass-transfer coefficient ``k_L``). They also react in every
  compartment.
- **Particulates** (biomass and particulate substrate) do not diffuse. Whether
  each one is *held fixed* (net rate zeroed -- a sustained, non-depleting
  "mature biofilm" source/sink) or *evolves* (grows, decays, drains) is a
  separate choice governed by ``fixed_mask`` (see below), decoupled from
  diffusion. The default holds every particulate fixed; but a reactive
  particulate (a draining substrate pool, a growing biomass, elemental sulfur,
  precipitated FeS) must be left out of ``fixed_mask`` so it reacts -- otherwise
  it becomes a non-depleting source/sink and silently breaks mass balance.

The same :class:`~aquakin.core.model.CompiledModel` runs in every
compartment --- the point is that identical chemistry behaves differently once
depth is resolved. A model intended for this reactor should express its rates
per unit volume with the local biomass as an explicit reactant (so a compartment
with little biomass carries little rate), rather than lumping the biofilm into an
area-to-volume multiplier.

The diffusion operator conserves the volume-weighted total exactly, and the
reactions conserve every element their stoichiometry balances (checked by
``aquakin.utils.balance``): the model's ``positivity_limiter`` throttles each
process as a whole, so it keeps the states non-negative without breaking a
balance.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.conditions import SpatialConditions
from aquakin.core.model import CompiledModel
from aquakin.core.phases import particulate_species
from aquakin.core.populations import warn_past_store_limits
from aquakin.core.tracing import is_traced
from aquakin.integrate._common import (
    ExportableSolutionMixin,
    GradientCheckMixin,
    PlottableSolutionMixin,
    _HasNamedSpecies,
    _run_diffeqsolve,
    friendly_solve_errors,
    init_solver_settings,
    native_units_per_day,
    reactor_settings_key,
    require_increasing_t_span,
    resolve_layered_atol,
    to_native_time,
    validate_t_eval,
)
from aquakin.integrate._config import (
    FixedWhenBuilt,
    ScaleCheckedConditions,
    SolverSettings,
    settings_snapshot,
)
from aquakin.integrate._moved import names_moved_settings
from aquakin.integrate._solution import report_steady_convergence
from aquakin.integrate._solver import (
    check_solve_result,
    init_atol,
    jitted_span_solve,
    warn_if_dtmax_not_rescaled,
)
from aquakin.integrate.checks import CheckReport
from aquakin.integrate.day_tolerance import PerDay, rate_on_clock
from aquakin.integrate.finite_volume import (
    diffusive_flux,
    divergence,
    robin_face_value,
)
from aquakin.integrate.forward_sensitivity import (
    ForwardSensitivityMixin,
    SensitivityConfig,
    sensitivity_request,
)
from aquakin.integrate.mineral_check import check_profile
from aquakin.integrate.negative_check import check_saved_states
from aquakin.integrate.steady import solve_steady_state, steady_scale_floor
from aquakin.integrate.steady_check import check_reactor_state
from aquakin.integrate.trace_release import program_added


@dataclass
class BiofilmSolution(_HasNamedSpecies, PlottableSolutionMixin, ExportableSolutionMixin):
    """Solution returned by :meth:`BiofilmReactor.solve`.

    Attributes
    ----------
    t : jnp.ndarray
        Times at which the solution was recorded, shape ``(n_t,)``.
    C : jnp.ndarray
        **Bulk** concentration trajectory, shape ``(n_t, n_species)``. This is
        the measurable (well-mixed liquid) signal; :meth:`C_named` reads it. It
        is the raw integrated state (likewise ``profile``): if the model sets
        ``clip_negative_states``, entries may be **small transient negatives**,
        because the ``max(C, 0)`` clamp is applied only when evaluating the
        reaction rates, not to the saved state. These are a normal numerical
        transient, not an error; clip with ``jnp.maximum(sol.C, 0.0)`` for
        display if needed.
    profile : jnp.ndarray
        Full depth-resolved trajectory, shape ``(n_t, n_compartments,
        n_species)``, where compartment 0 is the bulk and 1..``n_layers`` run
        from the biofilm surface (adjacent to the bulk) to the wall.
    depth : jnp.ndarray
        Mid-point depth of each biofilm layer from the surface, shape
        ``(n_layers,)`` (metres). Bulk has no depth and is omitted.
    model : CompiledModel
        The model that produced this solution.
    converged : bool, jnp.ndarray or None
        From :meth:`BiofilmReactor.steady_state`: ``True`` if the scaled
        residual fell to ``rtol`` within ``newton_steps`` iterations. A
        ``False`` result is the last iterate, not a steady profile. ``None``
        for a time integration.
    iterations : int, jnp.ndarray or None
        From :meth:`BiofilmReactor.steady_state`: the iteration count.
        ``None`` for a time integration.
    residual : float, jnp.ndarray or None
        From :meth:`BiofilmReactor.steady_state`: the final scaled residual
        ``max_i |f_i| / max(|y_i|, floor_i)``, the floor the seed's own scale.
        ``None`` for a time integration.
        Under an outer ``jit`` trace, ``converged``, ``iterations``
        and ``residual`` are traced values, as for
        :meth:`aquakin.Plant.steady_state`.
    check : CheckReport or None
        From :meth:`BiofilmReactor.steady_state`: what a check of the profile, apart from the search,
        found (``print`` it). One that failed it is not ``converged``. ``None`` for a time
        integration, and where nothing was checked.
    """

    t: jnp.ndarray
    C: jnp.ndarray
    profile: jnp.ndarray
    depth: jnp.ndarray
    model: CompiledModel
    converged: bool | jnp.ndarray | None = None
    iterations: int | jnp.ndarray | None = None
    residual: float | jnp.ndarray | None = None
    check: CheckReport | None = None

    def profile_named(self, species: str) -> jnp.ndarray:
        """Depth profile of one species over time, shape ``(n_t, n_compartments)``."""
        if species not in self.model.species_index:
            raise KeyError(f"Unknown species '{species}'. Available: {self.model.species}")
        return self.profile[:, :, self.model.species_index[species]]

    def to_dataframe(self, *, profile: bool = False, units_in_columns: bool = False):
        """Return the solution as a pandas ``DataFrame``.

        By default this is the **bulk** (measurable) trajectory: one row per
        time, one column per species, indexed by time -- identical to the other
        solutions.

        Parameters
        ----------
        profile : bool, optional
            If ``True``, return the full depth-resolved trajectory instead: a
            ``MultiIndex`` of ``(t, compartment)`` rows (compartment 0 is the
            bulk, 1..``n_layers`` run surface->wall), a ``depth`` column (NaN
            for the bulk row), and one column per species.
        units_in_columns : bool, optional
            Append ``" [unit]"`` to each species column label.
        """
        if not profile:
            return super().to_dataframe(units_in_columns=units_in_columns)

        import numpy as np

        from aquakin.integrate._common import build_dataframe, require_pandas

        pd = require_pandas()
        prof = np.asarray(self.profile)  # (n_t, n_comp, n_species)
        n_t, n_comp, _ = prof.shape
        t = np.asarray(self.t)
        index = pd.MultiIndex.from_arrays(
            [np.repeat(t, n_comp), np.tile(np.arange(n_comp), n_t)],
            names=["t", "compartment"],
        )
        flat = prof.reshape(n_t * n_comp, prof.shape[2])
        # depth aligned to compartments: NaN for the bulk (compartment 0).
        depth_per_comp = np.concatenate([[np.nan], np.asarray(self.depth)])
        depth_col = np.tile(depth_per_comp, n_t)
        columns = [(sp, flat[:, j]) for j, sp in enumerate(self.model.species)]
        units = {sp: self.model.units_of(sp) for sp in self.model.species}
        return build_dataframe(
            index,
            columns,
            units=units,
            units_in_columns=units_in_columns,
            extra=[("depth", depth_col)],
            index_units={"t": self.time_unit},
        )


def _diffusion_transport(C, D, kL, dz, area_per_volume, n_species):
    """Diffusive transport for the whole state, shape ``(n_comp, n_species)``.

    Pure function (no reactor ``self``) so it can be closed over by a jit-compiled
    solve without leaking trace-created state. ``C[0]`` is the bulk; ``C[1:]`` the
    layers (surface..wall). Particulate columns are zero where ``D == 0``. Uses
    the conservative finite-volume (face-flux) form of
    :mod:`aquakin.integrate.finite_volume`, so the volume-weighted total is
    conserved exactly. The boundary faces are this operator's own: a Robin
    mass-transfer flux from the bulk at the surface, no flux at the wall.
    """
    bulk = C[0]  # (n_species,)
    layers = C[1:]  # (n_layers, n_species)
    # Internal interface fluxes between layer j and j+1 (positive toward the wall).
    f_internal = diffusive_flux(layers, D, dz)  # (n_layers-1, n_species)
    # Bulk <-> surface flux across the boundary layer (positive into the film).
    # The surface face sits half a cell outside layers[0], so the boundary
    # layer and that half cell resist the transfer in series; the face value
    # is where the two fluxes agree. Taking layers[0] as the face value drops
    # the half cell and overstates the flux to first order in dz.
    half_cell = D / (0.5 * dz)  # (n_species,) conductance of the half cell
    c_face = robin_face_value(layers[0], bulk, kL, half_cell)
    # Read the flux from the film side. It equals kL * (bulk - c_face) exactly,
    # but that form cancels when the boundary layer is thin (kL >> half_cell):
    # c_face sits almost on the bulk, and the small remainder is then multiplied
    # by a large kL, so its rounding error reaches the layer rate magnified by
    # kL / dz. From this side the difference is the well-scaled one.
    f_bs = half_cell * (c_face - layers[0])  # (n_species,)
    zero = jnp.zeros((1, n_species))  # wall: no flux out
    faces = jnp.concatenate([f_bs[None, :], f_internal, zero], axis=0)
    d_layers = divergence(faces, dz)  # (n_layers, n_species)
    d_bulk = -area_per_volume * f_bs  # bulk loses surface flux
    return jnp.concatenate([d_bulk[None, :], d_layers], axis=0)


def _attachment_transport(C, k_att, attach_mask, dz, area_per_volume, n_species):
    """Particulate attachment from the bulk onto the biofilm surface (Eq 1).

    ``r_att = k_att * X_i^bulk`` (per bulk volume, 1/d * conc) removes particulate
    from the bulk and deposits it in the surface layer. Mass-conserving: the bulk
    loss ``k_att*X_bulk`` over the bulk volume equals the surface-layer gain
    ``k_att*X_bulk/(A_V*dz)`` over the layer volume (A*dz). Returns a
    ``(n_comp, n_species)`` rate; zero everywhere if ``k_att == 0``.
    """
    bulk = C[0]  # (n_species,)
    r = (k_att * bulk) * attach_mask  # (n_species,) bulk loss rate
    d = jnp.zeros((C.shape[0], n_species))
    d = d.at[0].add(-r)  # bulk loses attached mass
    d = d.at[1].add(r / (area_per_volume * dz))  # surface layer gains it
    return d


def _detachment_transport(C, k_det, detach_mask, dz, area_per_volume, n_species):
    """Biofilm particulate detachment back to the bulk (Eqs 2-3, first order).

    Each biofilm layer loses ``k_det * X_i,j``; the eroded mass enters the bulk
    (where it then washes out with the feed). Mass-conserving: the per-layer loss
    over the layer volume (A*dz) equals the bulk gain over the bulk volume. Zero
    if ``k_det == 0``.
    """
    layers = C[1:]  # (n_layers, n_species)
    r = (k_det * layers) * detach_mask[None, :]  # per-layer loss rate
    d = jnp.zeros((C.shape[0], n_species))
    d = d.at[1:].add(-r)  # layers lose biomass
    d = d.at[0].add(r.sum(axis=0) * dz * area_per_volume)  # bulk gains it
    return d


def _default_soluble_mask(model: CompiledModel) -> np.ndarray:
    """Classify species as soluble (diffuses, evolves) vs particulate (fixed).

    Every species that is not particulate (its ``phase``, see
    :mod:`aquakin.core.phases`) diffuses. Callers can override with an explicit
    mask. A NumPy array, so it stays concrete when the reactor is built inside
    ``jax.jit``.
    """
    particulate = set(particulate_species(model))
    return np.asarray([s not in particulate for s in model.species], dtype=bool)


class BiofilmReactor(
    FixedWhenBuilt, GradientCheckMixin, ForwardSensitivityMixin, ScaleCheckedConditions
):
    """Stateless 1-D layered biofilm reactor (diffusion--reaction over depth).

    Parameters
    ----------
    model : CompiledModel
        Compiled reaction model, run in every compartment.
    conditions : SpatialConditions
        Condition fields. The same conditions are used in every compartment
        (location ``loc_idx=0``).
    n_layers : int
        Number of biofilm layers between the bulk and the wall.
    thickness : float
        Total biofilm thickness ``L_f`` (metres). Layer thickness is
        ``thickness / n_layers``.
    area_per_volume : float
        Biofilm-area-to-bulk-volume ratio ``A_V`` (m^2 biofilm per m^3 bulk,
        i.e. 1/m). Sets how strongly the (small) biofilm exchange moves the
        (large) bulk pool.
    diffusivity : float or jnp.ndarray
        Effective diffusivity ``D_eff`` of solubles inside the biofilm
        (m^2/day). This and the other settings documented per day below stay
        per day whatever the model's time unit, and are converted to it. A
        scalar applies to every soluble; an array of shape
        ``(n_species,)`` gives a per-species value (entries for particulates are
        ignored). Particulates never diffuse.
    boundary_layer : float
        External boundary-layer thickness ``L_bl`` (metres) across which the
        bulk exchanges with the surface layer. The per-species mass-transfer
        coefficient is ``k_L = D_bl / L_bl``.
    boundary_diffusivity : float or jnp.ndarray, optional
        Diffusivity used in the external boundary layer (m^2/day). The boundary
        layer is *liquid* (outside the biofilm matrix), so it should carry the
        free-water diffusivity ``D_w``, not the density-reduced in-biofilm
        ``D_eff``. Same shape rules as ``diffusivity``. ``None`` (default) reuses
        ``diffusivity`` for backward compatibility, which understates the
        bulk<->film transfer by the biofilm reduction factor; pass the water
        values to model the boundary layer correctly.
    soluble_mask : jnp.ndarray, optional
        Boolean ``(n_species,)`` mask: ``True`` for solubles (which diffuse),
        ``False`` for particulates (which do not). Defaults to every species
        whose ``phase`` is not particulate. This controls **diffusion only** --- whether a species is
        held fixed is a separate question governed by ``fixed_mask``.
    fixed_mask : jnp.ndarray, optional
        Boolean ``(n_species,)`` mask: ``True`` for species **held fixed** (net
        rate zeroed everywhere --- the "mature biofilm" sustained source/sink),
        ``False`` for species that evolve. Defaults to ``~soluble_mask`` (every
        particulate held fixed), which is correct for *inert* particulates
        (biomass, inert solids) but **wrong for reactive particulates** that do
        not diffuse yet must still react --- e.g. elemental sulfur or precipitated
        FeS, whose inventory genuinely drains and fills. For such species pass a
        ``fixed_mask`` that holds only the inert biomass/solids fixed and lets the
        reactive particulates evolve; otherwise a held-fixed reactive particulate
        becomes a non-depleting source/sink and silently breaks mass balance.
    max_density : float or jnp.ndarray, optional
        Maximum density ``rho_i`` of each species in the film (concentration
        units), a scalar for every species or a ``(n_species,)`` array; an
        entry that is zero, negative or infinite leaves that species uncapped.
        The solid volume fraction ``sum_i X_i / rho_i`` of a **layer** throttles
        every reaction producing a capped species, by
        ``clip(1 - fraction / packing_fraction, 0, 1)``, so uptake and growth
        scale together. The bulk liquid has no packing limit and is never
        throttled. ``None`` (default) caps nothing.
    packing_fraction : float, optional
        The solid volume fraction at which a layer's growth stops (default
        ``0.8``). Read only with ``max_density``.
    k_att : float, optional
        First-order attachment rate (1/day): the bulk particulates in
        ``attach_mask`` deposit on the surface layer at ``k_att * X_bulk``,
        mass-conserving between the volumes. ``0`` (default) is off.
    attach_mask : jnp.ndarray, optional
        Boolean ``(n_species,)`` mask of the species that attach (default: the
        particulates, ``~soluble_mask``).
    k_det : float, optional
        First-order detachment rate (1/day): each layer's species in
        ``detach_mask`` erode to the bulk at ``k_det * X``, mass-conserving.
        ``0`` (default) is off.
    detach_mask : jnp.ndarray, optional
        Boolean ``(n_species,)`` mask of the species that detach (default: the
        particulates, ``~soluble_mask``).
    clamp_bulk : bool, optional
        Hold the bulk fixed as a reservoir (its net rate zeroed), so only the
        layers evolve (default ``False``).
    feed : float or jnp.ndarray, optional
        Concentration fed continuously to the bulk, a scalar or a
        ``(n_species,)`` array: the bulk gains ``dilution_rate * (feed - bulk)``,
        a CSTR balance whose steady bulk is the effluent. ``None`` (default) is
        no feed.
    dilution_rate : float, optional
        ``Q / V`` of that feed (1/day); ``0`` (default) is no feed.
    biofilm_reactions : list of str or jnp.ndarray, optional
        Which reactions are biofilm processes --- they run in the biofilm
        **layers** only, never in the well-mixed bulk. Given as a list of
        reaction names or a boolean ``(n_reactions,)`` mask. The remaining
        reactions (bulk-suspended and bulk-chemical) run in the **bulk** only.
        ``None`` (default) runs every reaction in every compartment, appropriate
        for a single-phase model. For a WATS-style model the biofilm
        reactions are those carrying the ``A_V`` area factor; bulk reactions
        carry the suspended biomass ``[X_BH]`` or are abiotic. This separation,
        not a zeroed biomass state, is what keeps the two phases from leaking
        into each other.
    settings : SolverSettings, optional
        Tolerances and solver configuration; see
        :class:`~aquakin.integrate.batch.BatchReactor` for each field. Here:

        - ``rtol`` is applied across the whole layered state.
        - ``atol`` ``None`` (default) uses the per-component
          :func:`~aquakin.integrate._common.default_atol` noise floor scaled off
          the model's reference concentrations, tiled across every compartment
          (so g/m3 ASM/ADM states get a sensible floor instead of a fixed scalar
          ~9 orders too tight). A scalar broadcasts to the whole state; a
          ``(n_species,)`` array is tiled across the ``n_layers+1``
          compartments.
        - ``integrator``: a stiff per-layer-biomass model with a tight
          ``dtmax`` can exceed the default ``max_steps``; raise it if the solve
          raises a max-steps error.

    Notes
    -----
    The state is a ``(n_layers + 1, n_species)`` array: row 0 is the bulk, rows
    1..``n_layers`` are the biofilm layers from surface to wall. The wall is a
    no-flux boundary. Species in ``fixed_mask`` have their net rate zeroed
    everywhere (held fixed); all others evolve. Diffusion is governed separately
    by ``soluble_mask``.

    Examples
    --------
    Sulfur biofilm models carry *reactive* non-diffusing particulates ---
    elemental sulfur ``X_S0`` and precipitated ``X_FeS`` --- whose inventory
    genuinely drains and fills. The default ``fixed_mask`` would freeze them and
    silently break mass balance (the reactor warns when it would). Build a mask
    that holds **only the inert solids** fixed and lets every reactive pool
    evolve:

    >>> net = aquakin.load_model_from_file("sulfur_biofilm.yaml")
    >>> inert = {"X_I"}   # the only genuinely inert, non-depleting solid
    >>> fixed_mask = jnp.array([s in inert for s in net.species])
    >>> reactor = aquakin.BiofilmReactor(
    ...     net, conditions, n_layers=6, thickness=8e-4, area_per_volume=50.0,
    ...     diffusivity=1e-4, boundary_layer=1e-4, fixed_mask=fixed_mask)

    Everything not named in ``inert`` --- the heterotrophs and functional-group
    biomass, the stored-substrate reservoirs ``X_S1``/``X_S2``, and the reactive
    sulfur pools ``X_S0``/``X_FeS`` --- then evolves and conserves mass. (A
    model whose biofilm reactions carry an areal ``{A_V}`` factor instead of a
    per-layer biomass state may deliberately freeze its biomass as a sustained
    "mature biofilm" reservoir, so its mask holds the biomass fixed too; the
    rule is always "freeze only what is genuinely non-depleting".)
    """

    _fixed = ("n_layers", "thickness", "boundary_layer", "soluble_mask")

    @names_moved_settings
    def __init__(
        self,
        model: CompiledModel,
        conditions: SpatialConditions,
        *,
        n_layers: int,
        thickness: float,
        area_per_volume: float,
        diffusivity,
        boundary_layer: float,
        boundary_diffusivity=None,
        soluble_mask: ArrayLike | None = None,
        fixed_mask: jnp.ndarray | None = None,
        max_density=None,
        packing_fraction: float = 0.8,
        k_att: float = 0.0,
        attach_mask: jnp.ndarray | None = None,
        k_det: float = 0.0,
        detach_mask: jnp.ndarray | None = None,
        clamp_bulk: bool = False,
        feed=None,
        dilution_rate: float = 0.0,
        biofilm_reactions=None,
        settings: SolverSettings = SolverSettings(),
    ) -> None:
        conditions.validate_required(model.conditions_required)
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1; got {n_layers}.")
        if not (thickness > 0 and boundary_layer > 0 and area_per_volume > 0):
            raise ValueError("thickness, boundary_layer and area_per_volume must be positive.")
        init_solver_settings(self, model, settings)
        self.conditions = conditions
        self.n_layers = int(n_layers)
        self.thickness = float(thickness)
        self.area_per_volume = float(area_per_volume)
        self.boundary_layer = float(boundary_layer)
        # Per-component absolute tolerance over the (n_layers+1, n_species)
        # compartment state: the per-species default_atol noise floor tiled
        # across every compartment (atol=None), or the user's scalar/array
        # resolved to that shape. A full-shape atol array is exactly what
        # diffrax's error test wants, so the multi-compartment state is no
        # obstacle -- a single scalar floor was ~9 orders too tight for g/m3
        # ASM/ADM states.
        layered = partial(resolve_layered_atol, model, n_compartments=self.n_layers + 1)
        init_atol(self, settings.atol, layered, state_scaled=False)

        n = model.n_species
        if soluble_mask is None:
            soluble_mask = _default_soluble_mask(model)
        self.soluble_mask = jnp.asarray(soluble_mask, dtype=bool)
        if self.soluble_mask.shape != (n,):
            raise ValueError(f"soluble_mask must have shape ({n},); got {self.soluble_mask.shape}")

        # Which species are held fixed (net rate zeroed). Decoupled from
        # diffusion: a reactive particulate diffuses (soluble_mask False) yet must
        # still react (fixed_mask False). Default: every particulate fixed.
        fixed_defaulted = fixed_mask is None
        if fixed_mask is None:
            fixed_mask = ~self.soluble_mask
        self.fixed_mask = fixed_mask
        # Footgun guard: the default freezes every particulate, which is wrong for
        # a REACTIVE particulate (one that some reaction produces/consumes) -- a
        # frozen reactive particulate becomes a non-depleting source/sink and
        # silently breaks mass balance (e.g. elemental sulfur feeding a sulfate
        # source). Only warn for the default; an explicit fixed_mask is a
        # deliberate choice (a particulate may be frozen on purpose as a sustained
        # "mature biofilm" source).
        #
        # "Reactive" is ANY nonzero stoichiometry, not "appears with both signs".
        # A precipitation sink like X_FeS is only ever PRODUCED (consumed > 0
        # never), so a both-signs test would miss it -- yet freezing it is exactly
        # the mass-balance break this guards against. Any-nonzero catches it; the
        # cost is also flagging inert solids (X_I) and stored reservoirs, but under
        # the default mask freezing those is wrong too, so the broad warning is the
        # right "pass an explicit mask here" signal.
        #
        # The check runs on the concrete default parameters, evaluated eagerly
        # even when the reactor is built inside ``jax.jit``, so it never needs a
        # ``bool()`` of a traced value. A ``soluble_mask`` that is itself traced
        # (computed inside the jitted function) cannot be checked, so it is
        # skipped.
        if fixed_defaulted and not is_traced(soluble_mask):
            with jax.ensure_compile_time_eval():
                stoich = model.compute_stoich(model.default_parameters())
                reactive = np.any(np.asarray(stoich) != 0.0, axis=0)  # (n_species,)
                # The default mask is ``~soluble_mask``, rebuilt from the input.
                frozen_reactive = reactive & ~np.asarray(soluble_mask, dtype=bool)
            offenders = [s for s, f in zip(model.species, frozen_reactive, strict=True) if f]
            if offenders:
                warnings.warn(
                    "BiofilmReactor is holding reactive particulate(s) "
                    f"{offenders} fixed by the default fixed_mask: their reactions "
                    "are zeroed everywhere, so they act as non-depleting "
                    "source/sinks and can break mass balance (e.g. a frozen "
                    "elemental-sulfur or FeS pool). Pass an explicit fixed_mask "
                    "holding only the genuinely inert solids fixed (e.g. "
                    "jnp.array([s in {'X_I'} for s in model.species])) and "
                    "letting every reactive particulate evolve.",
                    stacklevel=2,
                )

        # Per-reaction phase mask: which reactions are biofilm processes (run in
        # the layers only) vs bulk/chemical (run in the bulk only). ``None`` ->
        # every reaction runs in every compartment (a single-phase model).
        # Accepts a list of reaction names or a boolean ``(n_reactions,)`` array.
        if biofilm_reactions is None:
            self._biofilm_mask = None
        elif all(isinstance(x, str) for x in biofilm_reactions):
            names = set(biofilm_reactions)
            unknown = names - set(model.reaction_names)
            if unknown:
                raise ValueError(f"Unknown biofilm reaction names: {sorted(unknown)}")
            self._biofilm_mask = jnp.asarray(
                [rn in names for rn in model.reaction_names], dtype=bool
            )
        else:
            bm = jnp.asarray(biofilm_reactions, dtype=bool)
            if bm.shape != (model.n_reactions,):
                raise ValueError(
                    f"biofilm_reactions mask must have shape ({model.n_reactions},); got {bm.shape}"
                )
            self._biofilm_mask = bm

        # The transport settings are stated per day; the solve runs on the
        # model's clock.
        days = native_units_per_day(model.time_unit)
        D = jnp.broadcast_to(jnp.asarray(diffusivity, dtype=float) / days, (n,))
        # Particulates do not diffuse: zero their diffusivity regardless.
        self._D = jnp.where(self.soluble_mask, D, 0.0)  # (n_species,)
        self._dz = self.thickness / self.n_layers
        # Boundary layer is liquid: use the free-water diffusivity if supplied,
        # else fall back to the in-biofilm value (backward compatible).
        if boundary_diffusivity is None:
            D_bl = self._D
        else:
            D_bl = jnp.broadcast_to(jnp.asarray(boundary_diffusivity, dtype=float) / days, (n,))
            D_bl = jnp.where(self.soluble_mask, D_bl, 0.0)
        self._kL = D_bl / self.boundary_layer  # (n_species,)
        # Mid-point depth of each layer from the surface (for reporting).
        self._depth = (jnp.arange(self.n_layers) + 0.5) * self._dz

        # Biofilm-growth closure (Jiang 2009 Eqs 8-10): a per-species maximum
        # density rho_i^f caps the solid volume fraction. The inverse density
        # 1/rho_i (0 where uncapped) gives the volume fraction X_i/rho_i; biomass
        # GROWTH is throttled as the layer's total solid fraction approaches the
        # packing limit ``packing_fraction`` (= 1 - eps_l, taken constant since
        # Jiang Eq 9 varies only at cm scale). Without this closure a growing
        # biofilm has no unique steady state. ``max_density=None`` -> no cap.
        self.packing_fraction = float(packing_fraction)
        self._has_cap = max_density is not None
        if max_density is None:
            self._inv_rho = jnp.zeros((n,))
        else:
            rho = jnp.broadcast_to(jnp.asarray(max_density, dtype=float), (n,))
            # Uncapped (rho<=0 or inf) contribute no volume fraction.
            self._inv_rho = jnp.where(jnp.isfinite(rho) & (rho > 0), 1.0 / rho, 0.0)

        # Attachment (Jiang 2009 Eq 1): bulk particulates attach to the biofilm
        # surface at rate k_att * X_i^bulk, seeding the layers. ``k_att=0`` -> off.
        self._k_att = float(k_att) / days
        self._has_att = self._k_att != 0.0

        # Detachment (Jiang 2009 Eqs 2-3, lumped to first order): biofilm
        # particulates erode back to the bulk at rate k_det * X_i,j, where they
        # then wash out with the feed. This -- not the density cap -- is what sets
        # the steady state (growth = decay + detachment, a chemostat-like fixed
        # point), gives the weeks-to-months maturation timescale, and (as a
        # -k_det Jacobian-diagonal term) regularizes the steady-state solve. With
        # no sewer shear data, k_det is a calibration knob (low shear -> low k_det
        # -> thicker, denser biofilm). ``k_det=0`` -> off.
        self._k_det = float(k_det) / days
        self._has_det = self._k_det != 0.0
        if detach_mask is None:
            detach_mask = ~self.soluble_mask  # particulates detach
        self._detach_mask = jnp.asarray(detach_mask, dtype=bool)
        if self._detach_mask.shape != (n,):
            raise ValueError(f"detach_mask must have shape ({n},); got {self._detach_mask.shape}")

        # Hold the bulk (compartment 0) fixed as a reservoir at its initial value
        # -- a Dirichlet boundary representing a sustained operating condition
        # against which the biofilm matures. The biofilm still exchanges with it.
        self.clamp_bulk = bool(clamp_bulk)

        # Continuous feed into the bulk: d_bulk += dilution_rate*(feed - bulk),
        # a CSTR mass balance (dilution_rate = Q/V, 1/d). The steady bulk is then
        # the predicted effluent. ``feed=None`` or dilution_rate=0 -> off.
        self.dilution_rate = float(dilution_rate)
        self._has_feed = feed is not None
        if feed is None:
            self._feed = jnp.zeros((n,))
        else:
            self._feed = jnp.broadcast_to(jnp.asarray(feed, dtype=float), (n,))
        if attach_mask is None:
            attach_mask = ~self.soluble_mask  # particulates attach
        self._attach_mask = jnp.asarray(attach_mask, dtype=bool)
        if self._attach_mask.shape != (n,):
            raise ValueError(f"attach_mask must have shape ({n},); got {self._attach_mask.shape}")

        self._jit_cache: dict = {}
        self._sens_jit_cache: dict = {}

    def _check_params(self, params: jnp.ndarray) -> jnp.ndarray:
        """Coerce and shape-check the parameter vector."""
        params = jnp.asarray(params)
        if params.shape != (self.model.n_params,):
            raise ValueError(f"params has shape {params.shape}, expected ({self.model.n_params},)")
        return params

    @property
    def fixed_mask(self) -> jnp.ndarray:
        """The species held fixed, shape ``(n_species,)``; one assigned is used by
        the next solve."""
        return self._fixed_mask

    @fixed_mask.setter
    def fixed_mask(self, value) -> None:
        mask, n = jnp.asarray(value, dtype=bool), self.model.n_species
        if mask.shape != (n,):
            raise ValueError(f"fixed_mask must have shape ({n},); got {mask.shape}")
        self._fixed_mask = mask
        # Stands for this mask in the key of the compiled solves, since the mask
        # itself cannot be read in a reactor built inside a trace. No two
        # assignments share one, also on a copy that shares its original's solves.
        self._fixed_mask_token = object()

    def _settings_read_at_solve(self) -> tuple:
        """The settings a compiled solve holds that can be assigned."""
        return (
            self._fixed_mask_token,
            float(self.area_per_volume),
            float(self.packing_fraction),
            float(self.dilution_rate),
            bool(self.clamp_bulk),
        )

    def _place_names(self) -> list[str]:
        """The compartments, bulk first, as a message names them."""
        return ["the bulk liquid", *(f"biofilm layer {k + 1}" for k in range(self.n_layers))]

    def _check_minerals(self, what, ts, profiles, params, condition_arrays) -> None:
        """Warn of a mineral absent from the ``profiles`` that would grow."""

        make_rhs = settings_snapshot(self)._make_rhs

        def rhs(t, y, args):
            p, fields = args
            return make_rhs(fields, p)(t, y, p)

        def cached(build):
            # The probe is compiled for this reactor's geometry, as its solves are.
            key = ("absent_minerals", self._settings_read_at_solve())
            if key not in self._jit_cache:
                self._jit_cache[key] = build()
            return self._jit_cache[key]

        check_profile(
            what,
            self.model,
            ts,
            profiles,
            (params, condition_arrays),
            rhs,
            self._place_names(),
            cached,
        )

    def _coerce_y0(self, C0: jnp.ndarray) -> jnp.ndarray:
        """Validate and broadcast the initial state to ``(n_layers+1, n_species)``.

        Accepts ``(n_species,)`` --- the same composition in the bulk and every
        layer --- or the full ``(n_layers+1, n_species)`` bulk-plus-per-layer
        profile.
        """
        n = self.model.n_species
        n_comp = self.n_layers + 1
        C0 = jnp.asarray(C0)
        if C0.shape == (n,):
            return jnp.broadcast_to(C0, (n_comp, n))
        if C0.shape == (n_comp, n):
            return C0
        raise ValueError(f"C0 has shape {C0.shape}, expected ({n},) or ({n_comp}, {n}).")

    def solve(
        self,
        C0: jnp.ndarray,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        params: jnp.ndarray | None = None,
        conditions: SpatialConditions | None = None,
        time_unit: str | None = None,
    ) -> BiofilmSolution:
        """Integrate the layered biofilm over a time span.

        Parameters
        ----------
        C0 : jnp.ndarray
            Initial state. Either ``(n_species,)`` --- the same composition in
            the bulk and every layer --- or ``(n_layers + 1, n_species)`` to set
            the bulk and each layer explicitly (row 0 bulk, rows 1.. surface to
            wall). The latter sets the stratified particulate (biomass) profile.
        t_span : tuple of float
            ``(t_start, t_end)`` integration interval, in the model's time unit
            unless ``time_unit`` is given. The required second positional argument.
        t_eval : jnp.ndarray, optional
            Times at which to record the solution. If ``None`` only the endpoint.
        params : jnp.ndarray, optional, keyword-only
            Rate constant vector, shape ``(n_params,)``. Defaults to
            ``model.default_parameters()``. Keyword-only so a positional
            ``t_span`` can never land in it.
        conditions : SpatialConditions, optional
            Override the reactor conditions for this call.
        time_unit : str, optional
            The time unit ``t_span`` / ``t_eval`` are in (``"s"``/``"min"``/
            ``"h"``/``"d"``); see :meth:`BatchReactor.solve`. Default ``None``
            uses the model's native unit. ``dtmax`` stays in the native unit,
            and a ``UserWarning`` says so when both are set.

        Returns
        -------
        BiofilmSolution
        """
        if params is None:
            params = self.model.default_parameters()
        params = self._check_params(params)
        y0 = self._coerce_y0(C0)

        if t_span is None:
            raise ValueError("t_span=(t_start, t_end) is required.")
        t_span, t_eval, _time_factor = to_native_time(
            self.model.time_unit, time_unit, t_span, t_eval
        )
        warn_if_dtmax_not_rescaled(self.dtmax, self.model.time_unit, time_unit, _time_factor)
        t0, t1 = require_increasing_t_span(t_span)
        active = self._active_conditions(conditions)
        condition_arrays = active.fields

        if t_eval is None:
            t_eval_arr, sig = None, None
        else:
            t_eval_arr = jnp.asarray(t_eval)
            validate_t_eval(t_eval_arr, t0, t1)
            sig = tuple(t_eval_arr.shape)

        # Key the compiled solve on the solver settings too (adjoint, tolerances,
        # dtmax, max_steps, ...), which the build bakes into the closure; the time
        # span is an argument, so a solve to a new end time reuses it. A traced
        # call (solve inside an outer jit/grad) yields a None settings key and
        # bypasses the cache.
        settings = reactor_settings_key(self)
        if settings is None:
            jitted = self._build_jitted_solve()
        else:
            cache_key = (sig, settings, self._settings_read_at_solve())
            jitted = self._jit_cache.get(cache_key)
            if jitted is None:
                jitted = self._build_jitted_solve()
                self._jit_cache[cache_key] = jitted

        with friendly_solve_errors(what="biofilm reactor solve"):
            ts, ys, result = jitted(y0, params, condition_arrays, t0, t1, t_eval_arr)
            ts, ys = check_solve_result(
                result, (ts, ys), max_steps=self.max_steps, what="biofilm reactor solve"
            )
        check_saved_states(self, "biofilm reactor solve", y0, ys, self._place_names().__getitem__)
        self._check_minerals("biofilm reactor solve", ts, ys, params, condition_arrays)
        # ys: (n_t, n_comp, n_species). Bulk is compartment 0.
        if _time_factor != 1.0:
            ts = ts / _time_factor  # native -> requested unit
        sol = BiofilmSolution(t=ts, C=ys[:, 0, :], profile=ys, depth=self._depth, model=self.model)
        if time_unit is not None:
            sol._requested_time_unit = time_unit
        return sol

    def solve_sensitivity(
        self,
        C0: jnp.ndarray,
        t_span: tuple[float, float],
        t_eval: jnp.ndarray | None = None,
        *,
        params: jnp.ndarray,
        sens_params,
        conditions: SpatialConditions | None = None,
        options: SensitivityConfig = SensitivityConfig(),
    ) -> tuple[BiofilmSolution, jnp.ndarray]:
        """Solve and return the forward sensitivity of the **bulk** ``dC/dtheta``.

        Integrates the augmented ``[y; S]`` system over the full layered state
        with adaptive control over both, so the sensitivity is exact and finite
        without the ``dtmax`` cap that ordinary AD through this stiff
        diffusion--reaction solve needs (see
        :mod:`aquakin.integrate.forward_sensitivity`). This is the canonical use
        case: the biofilm models are stiff enough that capping ``dtmax`` for a
        reverse-mode gradient is an ~10x penalty, and this removes it.

        Parameters
        ----------
        C0, t_span, t_eval, conditions
            As for :meth:`solve` (``C0`` may be ``(n_species,)`` or
            ``(n_layers + 1, n_species)``).
        params : jnp.ndarray
            Full parameter vector; keyword-only, matching :meth:`solve`.
        sens_params : list of str or int
            Namespaced parameter names (or integer indices into ``params``).
        options : SensitivityConfig, optional
            Tolerances on ``S`` (CVODES defaults: the state's ``rtol`` and
            ``atol / |theta_k|``) and the linear-solve choice: ``shared_factor``
            ``None`` uses the simultaneous corrector for more than one
            sensitivity parameter.

        Returns
        -------
        sol : BiofilmSolution
            The usual solution (bulk ``C`` and full ``profile``).
        S : jnp.ndarray
            Sensitivity of the **bulk** (measurable) concentration,
            ``dC_bulk/dtheta``, shape ``(n_t, n_species, n_sens_params)`` --
            aligned with ``sol.C``.
        """
        params = self._check_params(params)
        y0 = self._coerce_y0(C0)
        n_comp = self.n_layers + 1
        span = require_increasing_t_span(t_span)
        request = sensitivity_request(self.model, sens_params, options)
        active = self._active_conditions(conditions)
        n = self.model.n_species
        make_rhs = settings_snapshot(self)._make_rhs

        def make_f_flat(condition_arrays):
            def f_flat(t, y_flat, p):
                rhs = make_rhs(condition_arrays, p)
                return rhs(0.0, y_flat.reshape(n_comp, n), p).reshape(-1)

            return f_flat

        ts, y_traj, S_traj = self._forward_sensitivity_solve(
            make_f_flat,
            y0,
            params,
            active.fields,
            request,
            span=span,
            t_eval=t_eval,
            rhs_key=self._settings_read_at_solve(),
        )
        # The state's layout is (n_comp, n_species) flattened; S keeps only the
        # bulk (measurable) row, aligned with sol.C.
        n_t = ts.shape[0]
        k = request.free_idx.shape[0]
        profile = y_traj.reshape(n_t, n_comp, n)
        sol = BiofilmSolution(
            t=ts, C=profile[:, 0, :], profile=profile, depth=self._depth, model=self.model
        )
        return sol, S_traj.reshape(n_t, n_comp, n, k)[:, 0, :, :]

    def _make_rhs(self, condition_arrays, params, dz=None, area_per_volume=None):
        """Build the depth-resolved diffusion--reaction RHS ``f(t, y, args)``.

        Shared by the time-stepping solve and :meth:`steady_state`. Reads only
        concrete ``__init__`` arrays on ``self``, so it bakes as constants when
        traced/jitted (no trace leak). ``args`` carries the (possibly traced)
        parameter vector for the rate evaluation; the stoichiometry is built from
        ``params`` so the whole RHS depends on the parameters through both.

        ``dz`` overrides the layer thickness, which is otherwise the fixed
        ``thickness / n_layers``. A caller that grows the biofilm passes the
        current value -- it may be a tracer, since the RHS is rebuilt per
        evaluation there -- so the diffusion operator follows the moving
        boundary. See :mod:`aquakin.integrate.biofilm_growth`.

        ``area_per_volume`` overrides the biofilm area per bulk volume likewise:
        a caller whose carrier geometry is a (possibly traced) parameter passes
        its current value.
        """
        model = self.model
        fixed_mask = self.fixed_mask
        biofilm_mask = self._biofilm_mask
        D, kL = self._D, self._kL
        dz = self._dz if dz is None else dz
        area_per_volume = self.area_per_volume if area_per_volume is None else area_per_volume
        n_species = model.n_species
        inv_rho, packing = self._inv_rho, self.packing_fraction
        has_cap, has_att = self._has_cap, self._has_att
        k_att, attach_mask = self._k_att, self._attach_mask
        has_det, k_det, detach_mask = self._has_det, self._k_det, self._detach_mask
        clamp_bulk = self.clamp_bulk
        has_feed, feed = self._has_feed and self.dilution_rate != 0.0, self._feed
        dilution = self.dilution_rate / native_units_per_day(model.time_unit)

        stoich = model.compute_stoich(params)
        # Phase split: zeroing a reaction's stoichiometry row removes its
        # contribution to dCdt (= stoich.T @ rates), so the positivity limiter
        # still sees the correct per-compartment net term. Bulk reactions run only
        # in the bulk; biofilm reactions only in the layers.
        if biofilm_mask is None:
            stoich_bulk = stoich_film = stoich
        else:
            stoich_bulk = stoich * (~biofilm_mask)[:, None]  # bulk + chemical
            stoich_film = stoich * biofilm_mask[:, None]  # biofilm only
        # Growth reactions: those producing a density-capped species. The cap
        # throttles the WHOLE reaction (not the net per-species rate), so substrate
        # uptake and biomass production scale together -- mass-conserving.
        if has_cap:
            capped = inv_rho > 0
            growth_rxn = jnp.any((stoich > 0) & capped[None, :], axis=1)

        def cell(c, st, args, capped_space):
            # chemistry in one compartment via the canonical dCdt (clip inputs +
            # positivity limiter), with the optional growth throttle as a
            # per-reaction rate_scale so uptake and production scale together.
            # The throttle is the film's packing limit, so only a layer
            # (capped_space) takes it: the bulk liquid has no such limit.
            rate_scale = None
            if has_cap and capped_space:
                # space availability: 1 when empty, 0 at the packing limit
                s = jnp.clip(1.0 - (c @ inv_rho) / packing, 0.0, 1.0)
                rate_scale = jnp.where(growth_rxn, s, 1.0)
            return model.dCdt(c, args, condition_arrays, 0, stoich=st, rate_scale=rate_scale)

        def rhs(t, y, args):
            bulk = cell(y[0], stoich_bulk, args, capped_space=False)
            layers = jax.vmap(lambda c: cell(c, stoich_film, args, capped_space=True))(y[1:])
            react = jnp.concatenate([bulk[None, :], layers], axis=0)
            transport = _diffusion_transport(y, D, kL, dz, area_per_volume, n_species)
            if has_att:
                transport = transport + _attachment_transport(
                    y, k_att, attach_mask, dz, area_per_volume, n_species
                )
            if has_det:
                transport = transport + _detachment_transport(
                    y, k_det, detach_mask, dz, area_per_volume, n_species
                )
            if has_feed:
                transport = transport.at[0].add(dilution * (feed - y[0]))
            dydt = react + transport
            # Held-fixed species (mature-biofilm sustained sources/sinks) have
            # their net rate zeroed; everything else evolves. Reactive particulates
            # (D==0, not in fixed_mask) react but do not diffuse.
            dydt = jnp.where(fixed_mask[None, :], 0.0, dydt)
            if clamp_bulk:
                dydt = dydt.at[0].set(0.0)  # bulk held as a fixed reservoir
            return dydt

        return rhs

    def _build_jitted_solve(self):
        """Build the jit-compiled solve, ``(y0, params, condition_arrays, t0, t1[,
        t_eval])``: the time span is an argument, so one compile serves every span."""
        program_added()
        make_rhs = settings_snapshot(self)._make_rhs
        rtol, atol, adjoint, dtmax = self.rtol, self.atol, self.adjoint, self.dtmax
        max_steps = self.max_steps
        order, factormax, solver = self.order, self.factormax, self.solver

        def run(y0, params, condition_arrays, t0, t1, saveat):
            return _run_diffeqsolve(
                make_rhs(condition_arrays, params),
                t0=t0,
                t1=t1,
                y0=y0,
                args=params,
                saveat=saveat,
                rtol=rtol,
                atol=atol,
                adjoint=adjoint,
                dtmax=dtmax,
                max_steps=max_steps,
                order=order,
                factormax=factormax,
                solver=solver,
            )

        return jitted_span_solve(run)

    def steady_state(
        self,
        C0: jnp.ndarray,
        params: jnp.ndarray,
        *,
        conditions: SpatialConditions | None = None,
        warmup: float = 20.0,
        rtol: float = PerDay(1e-6),
        atol: float = 1e-8,
        newton_steps: int = 200,
        check: bool = True,
    ) -> BiofilmSolution:
        """Solve for the steady-state profile by pseudo-transient continuation.

        Instead of integrating to steady state (slow for a maturing biofilm), this
        finds ``y*`` such that ``f(y*, params) = 0`` directly, by pseudo-transient
        continuation (PTC) -- damped-Newton steps that ramp from a stable
        time-stepping move to a full Newton step as the residual falls, robust on
        the stiff/slow biofilm where a plain Newton / Levenberg--Marquardt
        root-find stalls (see :func:`aquakin.integrate.steady.solve_steady_state`). A
        short forward integration to ``warmup`` seeds the iteration (the seed is
        detached from the gradient). The result is differentiable w.r.t. ``params``
        and the condition fields via the implicit function theorem, so it composes
        with :func:`~aquakin.calibrate` -- the intended use is the continuous-feed
        maturation (``feed=...``, ``dilution_rate>0``) whose steady bulk is the
        predicted effluent and whose biofilm profile is a downstream batch IC.

        Nothing here checks that the profile found is the one the reactor reaches from
        ``C0``: one with an organism washed out can be found where a long
        :meth:`solve` keeps it (:meth:`aquakin.Plant.steady_state` checks for that).

        Parameters
        ----------
        C0 : jnp.ndarray
            Initial guess, ``(n_species,)`` (broadcast) or ``(n_layers+1,
            n_species)``.
        params : jnp.ndarray
            Rate constant vector.
        conditions : SpatialConditions, optional
            Override the reactor conditions for this call.
        warmup : float
            Forward-integration time used to seed the iteration. ``0`` uses
            ``C0`` directly.
        rtol : float
            Convergence tolerance on the scaled steady-state residual
            ``max_i |f_i| / max(|y_i|, floor_i)``, the floor the seed's own
            scale (:func:`aquakin.integrate.steady.steady_scale_floor`), so the
            test stays relative for concentrations far below 1. It is a rate, per the
            model's time unit; the default is 1e-6 per day on every clock.
        atol : float
            Retained for backward compatibility; unused (PTC converges on the
            relative residual ``rtol``).
        newton_steps : int
            Maximum PTC iterations.
        check : bool
            Check the profile found, apart from the search
            (:mod:`aquakin.integrate.steady_check`): that a small disturbance of it dies
            out, and that it would not still move by more than 1 %. What was found is in the result's
            ``check``; a profile that fails is not ``converged``. Nothing is checked under
            a ``jit``, ``grad`` or ``vmap`` trace, nor with ``False``. Default ``True``.

        Returns
        -------
        BiofilmSolution
            With ``t = [inf]``, a single time slice holding the steady profile,
            the iteration's ``converged``, ``iterations`` and ``residual``, and ``check``.
            A result with ``converged=False`` is the last iterate, not a
            steady profile.

        Warns
        -----
        RuntimeWarning
            When the iteration stops without reaching ``rtol``, with its
            iteration count and residual. Not under an outer ``jit`` trace, where
            ``converged`` is a traced value: read it from the result.
        CheckWarning
            When the profile failed its check.

        Notes
        -----
        Not compatible with ``clamp_bulk`` or held-fixed species (their RHS rows
        are identically zero, making the residual Jacobian singular). Use the
        continuous feed to drive the bulk instead.
        """
        params = self._check_params(params)
        rtol = rate_on_clock(rtol, self.model.time_unit)
        y0 = self._coerce_y0(C0)
        n = self.model.n_species
        n_comp = self.n_layers + 1
        active = self._active_conditions(conditions)
        condition_arrays = active.fields

        if warmup and warmup > 0.0:
            seed = self.solve(
                y0, params=params, t_span=(0.0, float(warmup)), conditions=active
            ).profile[-1]
        else:
            seed = y0
        seed = jax.lax.stop_gradient(seed)  # root-find seed: no path gradient

        # Solve RHS=0 on the flattened ``(n_comp, n)`` profile by pseudo-transient
        # continuation. PTC follows the film in time far from the root, with steps as
        # long as their error allows, and takes full Newton steps near it,
        # so it is robust to the difficulties of the stiff/slow
        # biofilm steady state that defeat a plain Newton or Levenberg--Marquardt
        # root-find: a generically singular reaction Jacobian (dormant species
        # under an anaerobic feed, or a density-capped layer, give zero rows) and
        # Newton overshoot into non-physical states. The result is
        # differentiable w.r.t. ``params`` through the implicit function theorem
        # (see :func:`aquakin.integrate.steady.solve_steady_state`).
        # The condition fields go in with the parameters, so the
        # implicit-function gradient reaches them as it does the transient's.
        def rhs_flat(y_flat, args):
            p, fields = args
            rhs = self._make_rhs(fields, p)
            return rhs(0.0, y_flat.reshape(n_comp, n), p).reshape(-1)

        start = seed.reshape(-1)
        sol = solve_steady_state(
            rhs_flat,
            (params, condition_arrays),
            start,
            tol=rtol,
            max_iter=newton_steps,
            scale_floor=steady_scale_floor(start),
            nonneg=True,
        )
        y_star = sol.state.reshape(n_comp, n)
        converged, iterations, residual = report_steady_convergence(
            sol.converged,
            sol.iterations,
            sol.residual,
            solver="BiofilmReactor.steady_state",
            tolerance=f"rtol={rtol:g}",
            remedy="raise newton_steps, give a closer C0, or integrate forward first with warmup=.",
        )
        report = None
        if check:
            given = (params, condition_arrays)
            converged, report = check_reactor_state(
                "BiofilmReactor.steady_state",
                converged,
                sol.state,
                start,
                lambda y: rhs_flat(jnp.asarray(y), given),
                (sol.rate, sol.jacobian),
                self.model,
                self._place_names(),
            )
        warn_past_store_limits(
            "biofilm steady state",
            [(where, self.model, y_star[k], params) for k, where in enumerate(self._place_names())],
        )
        self._check_minerals(
            "biofilm steady state", [jnp.inf], y_star[None], params, condition_arrays
        )
        return BiofilmSolution(
            t=jnp.asarray([jnp.inf]),
            C=y_star[0][None, :],
            profile=y_star[None, :, :],
            depth=self._depth,
            model=self.model,
            converged=converged,
            iterations=iterations,
            residual=residual,
            check=report,
        )


def solves_a_batch(film: BiofilmReactor) -> bool:
    """Whether ``film``'s solve from one composition is that of a batch reactor.

    It is when nothing sets a compartment apart: every layer then reacts as the bulk
    does, no gradient forms and nothing diffuses. A feed, a held bulk, a species held
    fixed that a reaction changes, reactions of the layers alone, a density cap,
    attachment and detachment each set one apart.
    """
    model = film.model
    reacts = np.any(np.asarray(model.stoich_matrix) != 0.0, axis=0)
    reacts[[column for _, column, _ in model.stoich_dynamic]] = True
    return not (
        (film._has_feed and film.dilution_rate != 0.0)
        or film.clamp_bulk
        or np.any(np.asarray(film.fixed_mask) & reacts)
        or film._biofilm_mask is not None
        or film._has_cap
        or film._has_att
        or film._has_det
    )
