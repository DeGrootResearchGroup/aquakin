"""The nitrous oxide that aeration strips from a solved plant's reactors.

Every figure is a mass of nitrogen (kg N₂O-N per day), as the dissolved state is;
:func:`aquakin.plant.ghg.n2o_n_to_co2e` takes it to the gas's mass (44/28) and to
its CO₂-equivalent.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from aquakin.plant._constants import grams_per_m3_factors
from aquakin.plant.aeration_history import kla_history, mixed_reactors, tank_volumes
from aquakin.plant.balance import oxygen_transfer_history
from aquakin.plant.biogas import per_day_factor
from aquakin.plant.ghg import stripped_n2o
from aquakin.plant.metrics import time_average
from aquakin.plant.phase_switches import SWITCH_OFFSET, split_if_resolved, switches_in
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant

# The dissolved N₂O state name in the N₂O kinetic models (Pocquet 2016 form).
_N2O_SPECIES = "SN2O"

#: The share of the N₂O that may rest on how far apart the saved times are
#: before a note says so (:func:`_rests_on_spacing`).
_SPACING_TOLERANCE = 0.1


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
    {"SN2O": ratio})``, or an ``Aeration`` whose own ``species`` it is) and
    ``kla_ratio`` is not given, its flux is the transfer the solve integrated (the same term :meth:`Plant.mass_balance` counts),
    aeration temperature correction included, so the result is the emission the
    solve actually removed. It is averaged over the saved times, or taken from the
    solver's own steps where the solution has them (``plant.solve(balance=True)``):
    an SBR loses most of its N₂O within minutes of the air coming on, so without
    them save it often. Otherwise the gas stayed in the liquid during the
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
    flux = solution.boundary_flux  # the split below drops it
    solution, _ = split_if_resolved(plant, solution)  # an SBR's kLa steps at each phase
    # The gas the solve stripped is read from the solve's own transfer term;
    # the rest is estimated from the oxygen kLa.
    in_solve = (
        _stripped_rates(plant, solution, params, n2o_reactors, n2o_species)
        if kla_ratio is None
        else {}
    )
    estimated = [n for n in n2o_reactors if n not in in_solve]
    per_time_unit = _mean_stripped(plant, solution, in_solve, n2o_species, flux) + (
        _estimated_n2o_emission(plant, solution, params, estimated, n2o_species, kla_ratio)
    )
    # The transfers are rates per the plant's time unit; report per day.
    return per_time_unit * per_day_factor(plant)


def counted_n2o(plant, solution, params, aerated, flux=None) -> tuple[float | None, str, list[str]]:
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
    flux : BoundaryFlux, optional
        What the solve integrated on its own steps over the same window
        (``plant.solve(balance=True)``); the emission is then read from it and
        does not depend on the saved times.

    Returns
    -------
    emission : float or None
        kg N₂O-N/d, ``None`` when no tank strips the gas.
    reason : str
        Why the emission is ``None``; empty when it is a number.
    notes : list of str
        What a model that holds N₂O leaves uncounted, and why, and whether the
        saved times are too far apart for the figure. Empty for a model without
        the species :data:`_N2O_SPECIES`, which has none to leave out.
    """
    reactors = mixed_reactors(plant)
    making = [n for n in reactors if _N2O_SPECIES in plant.units[n].model.species_index]
    if not making:
        return None, _why_none_is_made([plant.units[n].model for n in reactors]), []
    rates = _stripped_rates(plant, solution, params, making, _N2O_SPECIES)
    held = [n for n in making if n in aerated and n not in rates]
    notes = []
    if held:
        notes.append(
            f"carbon: direct N2O of {held} not counted: their Aeration does not strip it "
            f"(stripped=); direct_n2o_emission estimates it"
        )
    if not rates:
        reason = "no tank strips it"
        return None, reason, notes or [f"carbon: direct N2O not counted: {reason}"]
    unreadable = [n for n in rates if grams_per_m3_factors(plant.units[n].model, [_N2O_SPECIES])[1]]
    if unreadable:
        reason = f"{_N2O_SPECIES} is not in a mass of nitrogen per volume"
        notes.append(f"carbon: direct N2O of {unreadable} not counted: {reason}")
        rates = {n: r for n, r in rates.items() if n not in unreadable}
        if not rates:
            return None, reason, notes
    spacing = 0.0 if flux is not None else _rests_on_spacing(plant, solution, sum(rates.values()))
    if spacing > _SPACING_TOLERANCE:
        notes.append(
            "carbon: direct N2O is approximate: it changes quickly between the saved times. "
            "Solve with balance=True, which integrates it, or save more often"
        )
    total = _mean_stripped(plant, solution, rates, _N2O_SPECIES, flux)
    return total * per_day_factor(plant), "", notes


def _why_none_is_made(models) -> str:
    """Why a plant whose ``models`` lack :data:`_N2O_SPECIES` has no N₂O to count."""
    named = sorted({s for m in models for s in m.species if "N2O" in s.upper()})
    if named:
        return f"the N2O is read from a species named {_N2O_SPECIES}, and the model has {named}"
    return "the model makes no N2O"


def _stripped_rates(plant, solution, params, tanks, species) -> dict:
    """``{tank: g N per plant time unit}`` leaving the water at each saved time, for
    each of ``tanks`` whose aeration strips ``species`` in the solve: as a
    co-stripped gas, or as the species the ``Aeration`` itself moves."""
    transfers = oxygen_transfer_history(plant, solution, params, tanks)
    volumes = tank_volumes(plant, solution, params, tanks)
    out = {}
    for i, (n, to_g) in enumerate(zip(tanks, _grams_factors(plant, tanks, species), strict=True)):
        unit = plant.units[n]
        aerated, stripped = transfers[n]
        moved = (aerated + stripped)[:, unit.model.species_index[species]]
        if species in unit.stripped_gases or bool(jnp.any(moved != 0.0)):
            out[n] = -moved * to_g * volumes[..., i]
    return out


def _mean_stripped(plant, solution, rates, species, flux) -> float:
    """The time average of the summed ``rates`` (:func:`_stripped_rates`), in kg N
    per plant time unit: from ``flux``, the solver's own integral over the same
    window, where the solve kept one, else over the saved times."""
    if not rates:
        return 0.0
    span = float(solution.t_native[-1] - solution.t_native[0])
    if flux is None or span == 0.0:
        return float(time_average(sum(rates.values()) * 1e-3, solution.t))
    total = 0.0
    for n, to_g in zip(rates, _grams_factors(plant, list(rates), species), strict=True):
        i = plant.units[n].model.species_index[species]
        moved = flux.over_window("oxygen", n)[i] + flux.over_window("stripped", n)[i]
        total -= float(moved) * to_g
    return total * 1e-3 / span


def _rests_on_spacing(plant, solution, rate) -> float:
    """The share of the integral of ``rate`` that rests on the spacing of the saves.

    How much the trapezoid integral of each phase changes when every other save
    inside it is left out, over the integral of the magnitude. A phase with no save
    inside it cannot be checked this way, so all of it counts. A save on a phase
    switch and the point the split adds beside it are one point here: taken as two,
    leaving one out changes nothing and the first interval, the steepest, is never
    tested.
    """
    t, y = np.asarray(solution.t_native, dtype=float), np.asarray(rate, dtype=float)
    if t.size < 2:
        return 0.0  # a steady state
    phase = np.searchsorted(switches_in(plant, t[0], t[-1]), t, side="right")
    together = 4.0 * SWITCH_OFFSET * max(t[-1] - t[0], float(np.abs(t).max()))
    doubt, total = 0.0, float(np.trapezoid(np.abs(y), t))
    for p in np.unique(phase):
        at = np.flatnonzero(phase == p)
        fine = np.trapezoid(y[at], t[at])
        apart = at[np.append(np.diff(t[at]) > together, True)]
        half = np.unique(np.append(apart[::2], apart[-1]))
        coarse = np.trapezoid(y[half], t[half]) if half.size < apart.size else 0.0
        doubt += abs(float(fine - coarse))
    return doubt / total if total > 0.0 else 0.0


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
