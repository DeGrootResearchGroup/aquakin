"""The nitrous oxide that aeration strips from a solved plant's reactors.

Every figure is a mass of nitrogen (kg N₂O-N per day), as the dissolved state is;
:func:`aquakin.plant.ghg.n2o_n_to_co2e` takes it to the gas's mass (44/28) and to
its CO₂-equivalent.
"""

from __future__ import annotations

import jax.numpy as jnp

from aquakin.plant._constants import grams_per_m3_factors
from aquakin.plant.aeration_history import kla_history, mixed_reactors, tank_volumes
from aquakin.plant.balance import oxygen_transfer_history
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.ghg import stripped_n2o
from aquakin.plant.metrics import time_average
from aquakin.plant.phase_switches import split_if_resolved
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant

# The dissolved N₂O state name in the N₂O kinetic models (Pocquet 2016 form).
_N2O_SPECIES = "SN2O"


def direct_n2o_emission(
    plant,
    solution,
    params: jnp.ndarray | None = None,
    *,
    n2o_species: str = _N2O_SPECIES,
    kla_ratio: float | None = None,
) -> float:
    """Direct N₂O stripped from the activated-sludge reactors (kg N₂O-N/d).

    The activated-sludge model must track a dissolved nitrous-oxide state
    (``n2o_species``, default ``"SN2O"`` -- present in the N₂O kinetic models,
    e.g. ``asm3_2step_n2o``). N₂O is stripped at the aeration mass-transfer rate,
    so only the aerated reactors emit; this reconstructs each reactor's oxygen
    ``kLa`` (the same control-aware reconstruction ``evaluate_bsm2`` uses) and its
    dissolved N₂O trajectory, and time-averages the stripping flux
    (:func:`aquakin.plant.ghg.stripped_n2o`).

    When a reactor strips the gas inside the solve (``Aeration(stripped=
    {"SN2O": ratio})``) and ``kla_ratio`` is not given, its flux is the transfer
    the solve integrated (the same term :meth:`Plant.mass_balance` counts),
    aeration temperature correction included, so the result is the emission the
    solve actually removed. Otherwise the gas stayed in the liquid during the
    solve, and this is a post-solve estimate of what aeration would strip, from
    the oxygen kLa in process water (times ``alpha``) without the temperature
    correction.

    If the model has no ``n2o_species`` state (the standard ASM1 BSM2 plant,
    which does not resolve N₂O), the direct N₂O emission is **0** -- the model has
    no nitrous oxide to strip. Use an N₂O-capable activated-sludge model to get
    a non-zero direct footprint.

    Parameters
    ----------
    plant : Plant
        A plant whose activated-sludge reactors carry ``n2o_species``.
    solution : PlantSolution
        A solved trajectory over the evaluation window.
    params : jnp.ndarray, optional
        Plant parameters used for the run (default: the one the solution holds; another raises ``ValueError``).
    n2o_species : str
        Dissolved N₂O-N state name (default ``"SN2O"``).
    kla_ratio : float, optional
        N₂O-to-O₂ mass-transfer-coefficient ratio. ``None`` (default) takes each
        reactor's in-solve ratio from its ``Aeration(stripped=...)``, or 1.0 for a
        reactor that does not strip the gas in the solve. A value overrides it
        for every reactor.

    Returns
    -------
    float
        Time-averaged stripped N₂O-N mass flow (kg N/d), whatever the plant's
        time unit; on a plant without one (``plant.time_unit`` is ``None``), kg N
        per unit of its clock.
    """
    plant = solved_plant(plant, solution)
    params = solution_parameters(plant, solution, params)
    reactors = mixed_reactors(plant)
    # Reactors whose model resolves the dissolved N₂O state.
    n2o_reactors = [n for n in reactors if n2o_species in plant.units[n].model.species_index]
    if not n2o_reactors:
        return 0.0
    solution, _ = split_if_resolved(plant, solution)  # an SBR's kLa steps at each phase
    # The gas the solve stripped is read from the solve's own transfer term;
    # the rest is estimated from the oxygen kLa.
    in_solve = [
        n
        for n in n2o_reactors
        if kla_ratio is None and n2o_species in plant.units[n].stripped_gases
    ]
    estimated = [n for n in n2o_reactors if n not in in_solve]
    per_time_unit = _solved_n2o_emission(plant, solution, params, in_solve, n2o_species) + (
        _estimated_n2o_emission(plant, solution, params, estimated, n2o_species, kla_ratio)
    )
    # The transfers are rates per the plant's time unit; report per day.
    return per_time_unit * per_day_factor(plant)


def counted_n2o(plant, solution, params, aerated) -> tuple[float | None, str, list[str]]:
    """The N₂O a footprint counts: what the solve stripped, and why any is left out.

    Only a tank whose ``Aeration`` strips the gas counts, so the figure is N₂O that
    left the water in the solve. A tank that makes N₂O and does not strip it kept
    the gas in the water, and it is named rather than estimated.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
        A solution of ``plant``, split at an SBR's phase switches where it has them.
    params : array-like
        The plant parameter vector the solve used.
    aerated : sequence of str
        The tanks aerated at some time in ``solution``.

    Returns
    -------
    emission : float or None
        kg N₂O-N/d, ``None`` when no tank strips the gas.
    reason : str
        Why the emission is ``None``; empty when it is a number.
    notes : list of str
        What a model that holds N₂O leaves uncounted, and why. Empty for a model
        without the species :data:`_N2O_SPECIES`, which has none to leave out.
    """
    making = [
        n for n in mixed_reactors(plant) if _N2O_SPECIES in plant.units[n].model.species_index
    ]
    if not making:
        return None, "the model makes no N2O", []
    stripping = [n for n in making if _N2O_SPECIES in plant.units[n].stripped_gases]
    held = [n for n in making if n in aerated and n not in stripping]
    notes = []
    if held:
        notes.append(
            f"carbon: direct N2O of {held} not counted: their Aeration does not strip it "
            f"(stripped=); direct_n2o_emission estimates it"
        )
    if not stripping:
        reason = "no tank strips it"
        return None, reason, notes or [f"carbon: direct N2O not counted: {reason}"]
    total = _solved_n2o_emission(plant, solution, params, stripping, _N2O_SPECIES)
    return total * per_day_factor(plant), "", notes


def _solved_n2o_emission(plant, solution, params, tanks, n2o_species) -> float:
    """Time-averaged N₂O-N (kg per plant time unit) the solve stripped from ``tanks``: minus each
    tank's in-solve transfer of ``n2o_species`` times its volume."""
    if not tanks:
        return 0.0
    transfers = oxygen_transfer_history(plant, solution, params, tanks)
    volumes = tank_volumes(plant, solution, params, tanks)
    flux = 0.0  # g N per time unit, at each saved time
    for i, (n, to_g) in enumerate(
        zip(tanks, _grams_factors(plant, tanks, n2o_species), strict=True)
    ):
        unit = plant.units[n]
        stripped = transfers[n][1][:, unit.model.species_index[n2o_species]]
        if to_g != 1.0:
            stripped = stripped * to_g
        flux = flux - stripped * volumes[..., i]
    return float(time_average(flux * 1e-3, solution.t))


def _estimated_n2o_emission(plant, solution, params, tanks, n2o_species, kla_ratio) -> float:
    """Time-averaged N₂O-N (kg per plant time unit) aeration would strip from ``tanks`` at
    ``kla_ratio`` (default 1.0) times the oxygen kLa in process water (times
    ``alpha``), toward each tank's in-solve saturation of the gas if it has one,
    else zero."""
    if not tanks:
        return 0.0
    kla_hist = kla_history(plant, solution, params, tanks, process_water=True)
    volumes = tank_volumes(plant, solution, params, tanks)
    s_n2o = jnp.stack([solution.C_named(n, n2o_species) for n in tanks], axis=1)
    sats = []
    for n in tanks:
        unit = plant.units[n]
        in_solve = n2o_species in unit.stripped_gases
        sats.append(
            float(unit.saturation_vector[unit.model.species_index[n2o_species]])
            if in_solve
            else 0.0
        )
    ratio = 1.0 if kla_ratio is None else float(kla_ratio)
    sats = jnp.asarray(sats)
    # stripped_n2o takes the gas in g N/m3.
    to_g = _grams_factors(plant, tanks, n2o_species)
    if any(f != 1.0 for f in to_g):
        s_n2o, sats = s_n2o * jnp.asarray(to_g), sats * jnp.asarray(to_g)
    return stripped_n2o(solution.t, kla_hist, s_n2o, volumes, kla_ratio=ratio, s_n2o_sat=sats)


def _grams_factors(plant, tanks, species) -> list[float]:
    """Each tank's factor from its model's unit of ``species`` to ``g/m3``."""
    return [grams_per_m3_factors(plant.units[n].model, [species])[0][0] for n in tanks]
