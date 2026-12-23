"""The precipitation reactions a ``precipitation:`` block implies, and the
molar-mass audit of the ``speciation:`` and ``precipitation:`` blocks.

Both run when a :class:`~aquakin.schema.model_spec.ModelSpec` is validated: the
synthesized reactions join the hand-written ones, and the audit's messages are
issued as :class:`~aquakin.schema.model_spec.SpeciationUnitsWarning`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from aquakin.core.hints import did_you_mean
from aquakin.core.precipitation_plan import resolve_solid_molar_mass
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.unit_parse import parse_units, unit_base

if TYPE_CHECKING:
    from aquakin.schema.model_spec import (
        MineralSpec,
        PrecipitationSpec,
        SpeciationSpec,
        SpeciesSpec,
    )


def _synthesize_precipitation_reactions(
    precipitation: PrecipitationSpec, species_units: dict[str, str]
) -> list[dict]:
    """Build the precipitation reactions implied by the mineral definitions.

    For each mineral declaring a ``solid`` + ``rate_constant`` (see
    :class:`MineralSpec`), emit a reaction ``<name>_precipitation`` whose rate is
    ``k * [solid] * {R_<name>}`` and whose stoichiometry consumes each ion's
    ``species`` at ``-count * molar_mass / solid_molar_mass`` (``-count`` when
    the ions and the solid share their units) and produces ``solid`` at ``+1``.
    Ions with no ``species`` (the ``proton`` / ``hydroxide`` specials) carry no
    mass term. Minerals without a ``solid`` are skipped (their reaction is
    hand-written), as are ``mode: equilibrium`` minerals (whose ``solid`` is for
    the equilibrium engine and whose reaction is the hand-written relaxation
    toward ``Xeq_<name>``), once their solid molar mass is resolved.

    Raises
    ------
    ValueError
        If a solid or an ion species is not declared, or a solid's molar mass
        cannot be resolved
        (:func:`~aquakin.core.precipitation_plan.resolve_solid_molar_mass`).

    Each reaction is returned as the fields of a :class:`ReactionSpec`, which
    :class:`ModelSpec` validates.
    """
    out: list[dict] = []
    for m in precipitation.minerals:
        if m.solid is None:
            continue
        # Resolved for every solid, so a mineral whose solid units cannot be
        # inferred is refused at load in either mode.
        solid_mm = resolve_solid_molar_mass(
            m.name,
            m.solid_molar_mass,
            ((ion.fraction, ion.molar_mass) for ion in m.ions),
            species_units.get(m.solid, ""),
        )
        if m.mode == "equilibrium":
            continue
        if m.solid not in species_units:
            raise ValueError(
                f"mineral '{m.name}' solid '{m.solid}' is not a declared species."
                f"{did_you_mean(m.solid, species_units)}"
            )
        stoich: dict[str, float] = {}
        for ion in m.ions:
            if ion.species is None:
                continue
            if ion.species not in species_units:
                raise ValueError(
                    f"mineral '{m.name}' ion species '{ion.species}' is not declared."
                    f"{did_you_mean(ion.species, species_units)}"
                )
            # One unit of solid state is 1/solid_mm mol/L of formula units,
            # which holds count * molar_mass / solid_mm units of the ion's state.
            used = float(ion.count) * (ion.molar_mass / solid_mm)
            stoich[ion.species] = stoich.get(ion.species, 0.0) - used
        stoich[m.solid] = stoich.get(m.solid, 0.0) + 1.0
        # A solid comes with its rate constant (the mineral's validator).
        assert m.rate_constant is not None, "a kinetic mineral with a solid has a rate"
        out.append(
            {
                "name": f"{m.name}_precipitation",
                "description": f"Auto-derived SI-driven precipitation / dissolution of {m.name}.",
                "rate": f"k * [{m.solid}] * {{R_{m.name}}}",
                "parameters": {"k": m.rate_constant},
                "stoichiometry": dict(stoich),
            }
        )
    return out


def _units_measure(units: str) -> str | None:
    """Classify a species' unit string as ``"molar"`` (an amount, e.g. mol/L,
    kmol/m3) or ``"mass"`` (a mass, e.g. g/m3, kgCOD/m3), or ``None`` when it is
    blank / unparseable / neither (skipped, as ``check_units`` skips unknowns).
    """
    if not units:
        return None
    dim = parse_units(units)
    if dim is None:
        return None
    numerator = {unit_base(tok) for tok, exp in dim.tokens if exp > 0}
    if "mol" in numerator:
        return "molar"
    if "g" in numerator:
        return "mass"
    return None


def _is_power_of_ten(x: float) -> bool:
    """True if ``x`` is (within float tolerance) an integer power of ten -- a
    pure unit-conversion factor (1, 1000, 0.001, ...) rather than a molecular
    weight."""
    if x <= 0.0:
        return False
    lg = math.log10(x)
    return abs(round(lg) - lg) < 1e-9


# The atomic weights (g/mol) of the elements a mass unit can name as its
# currency (``g_N/m3``, ``gP/m3``, ...). A species in such a unit is counted as
# that element, so its molar_mass is fixed by the unit up to rounding.
_ELEMENT_WEIGHTS = {"C": 12.011, "N": 14.007, "P": 30.974, "S": 32.06}
# How far a molar_mass on an element-mass species may sit from the one the unit
# implies: wide enough for the rounded weights models write (12000 for C, 31000
# for P), narrow enough to catch a different formula's weight (17 for NH3 where
# the unit counts N).
_ELEMENT_WEIGHT_RTOL = 0.05
# A mass-based state value must be divided by a molecular weight to reach mol/L,
# and the lightest element (H) is ~1 g/mol. A molar_mass implying a weight below
# this (once the unit's own scale is taken out) applied no molecular weight.
_MIN_MOLECULAR_WEIGHT = 1.0
# How far a molar_mass on an amount species may sit from the factor its unit
# implies (float round-off only: the factor is exact).
_MOLAR_FACTOR_RTOL = 1.0e-6


def _per_litre_factor(units: str, measure: str) -> float:
    """The factor that takes a state in ``units`` to mol/L (an amount) or
    g/L (a mass), currency tokens (``N``, ``COD``) dropped."""
    factor = conversion_factor(units, "mol/L" if measure == "molar" else "g/L")
    # ``_units_measure`` parsed the unit and found the amount or the mass.
    assert factor is not None, "a classified unit converts"
    return factor


def _element_of(units: str) -> str | None:
    """The element a mass unit counts its species as (``"N"`` for ``g_N/m3``),
    or ``None`` when it names none, or a currency that is not an element."""
    dim = parse_units(units)
    assert dim is not None, "a classified unit parses"
    named = [tok for tok, exp in dim.tokens if exp > 0 and tok in _ELEMENT_WEIGHTS]
    return named[0] if len(named) == 1 else None


def _molar_mass_finding(sp_name: str, units: str, molar_mass: float) -> str | None:
    """What is wrong with ``molar_mass`` for a species in ``units``, or ``None``.

    ``molar_mass`` takes the state to mol/L (``mol/L = state / molar_mass``).
    For an amount the unit fixes it exactly (1000 for mol/m3, 1 for kmol/m3);
    for a mass it is a molecular weight times the unit's scale (1000 for g/m3),
    and for a mass counted as one element (``g_N/m3``) that weight is the
    element's.
    """
    measure = _units_measure(units)
    if measure is None:
        return None
    factor = _per_litre_factor(units, measure)
    if measure == "molar":
        expected = 1.0 / factor
        if math.isclose(molar_mass, expected, rel_tol=_MOLAR_FACTOR_RTOL):
            return None
        looks = ", which looks like a molecular weight" if not _is_power_of_ten(molar_mass) else ""
        return (
            f"species '{sp_name}' (units '{units}', already an amount) has "
            f"molar_mass={molar_mass:g}{looks}, but '{units}' converts to mol/L "
            f"by dividing by {expected:g}. An amount needs only that unit factor."
        )
    weight = molar_mass * factor  # g/mol
    if weight < _MIN_MOLECULAR_WEIGHT:
        return (
            f"species '{sp_name}' (units '{units}', a mass) has molar_mass="
            f"{molar_mass:g}, a weight of {weight:g} g/mol, below any molecular "
            f"weight. A mass in '{units}' is divided by its molecular weight times "
            f"{1.0 / factor:g} to reach mol/L."
        )
    element = _element_of(units)
    if element is None:
        return None
    expected_weight = _ELEMENT_WEIGHTS[element]
    if math.isclose(weight, expected_weight, rel_tol=_ELEMENT_WEIGHT_RTOL):
        return None
    return (
        f"species '{sp_name}' (units '{units}', a mass of {element}) has "
        f"molar_mass={molar_mass:g}, a weight of {weight:g} g/mol, but '{units}' "
        f"counts it as {element} ({expected_weight:g} g/mol, molar_mass "
        f"{expected_weight / factor:g})."
    )


def _audit_speciation_molar_mass(
    species: list[SpeciesSpec],
    speciation: SpeciationSpec | None,
    precipitation: PrecipitationSpec | None,
) -> list[str]:
    """Advisory messages on how the ``speciation:`` and ``precipitation:``
    blocks read the state.

    ``molar_mass`` converts the species state value to mol/L (``mol/L = state /
    molar_mass``), so the species' declared ``units`` fix it: exactly the unit
    factor for an amount (1000 for mol/m3), a molecular weight times the unit's
    scale for a mass (at least 1 g/mol), and that of the element for a mass
    counted as one (14.007 g/mol for ``g_N/m3``). Entries whose species is
    absent (a ``proton`` / ``hydroxide`` pH-special) or whose units are blank,
    unparseable or neither a mass nor an amount are skipped. The activity-model
    check is :func:`_audit_activity_models`.
    """
    units_of = {s.name: s.units for s in species}
    messages: list[str] = []

    def _check(label: str, sp_name: str | None, molar_mass: float) -> None:
        if sp_name is None:
            return
        finding = _molar_mass_finding(sp_name, units_of.get(sp_name, ""), molar_mass)
        if finding is not None:
            messages.append(f"{label}: {finding} Check molar_mass matches the species units.")

    if speciation is not None:
        for key, total in speciation.totals.items():
            _check(f"speciation.totals['{key}']", total.species, total.molar_mass)
        for ion in speciation.strong_anions:
            _check("speciation.strong_anions", ion.species, ion.molar_mass)
        for ion in speciation.strong_cations:
            _check("speciation.strong_cations", ion.species, ion.molar_mass)
    if precipitation is not None:
        for mineral in precipitation.minerals:
            for ion in mineral.ions:
                _check(
                    f"precipitation mineral '{mineral.name}' ion",
                    ion.species,
                    ion.molar_mass,
                )
            if mineral.solid is not None:
                messages.extend(_solid_findings(mineral, units_of))
        if precipitation.ion_pairs is not None:
            for key, comp in precipitation.ion_pairs.components.items():
                _check(f"precipitation ion_pairs component '{key}'", comp.species, comp.molar_mass)
        for activity in precipitation.activities:
            _check(
                f"precipitation activity '{activity.name}'",
                activity.species,
                activity.molar_mass,
            )
    return [*messages, *_audit_activity_models(speciation, precipitation)]


def _solid_findings(mineral: MineralSpec, units_of: dict[str, str]) -> list[str]:
    """The audit of a mineral's solid: its ``solid_molar_mass`` against the
    solid's units, and a mass solid that does not give one (its factor is then
    taken from the ions, which are rarely in the solid's mass units)."""
    label = f"precipitation mineral '{mineral.name}' solid"
    units = units_of.get(mineral.solid or "", "")
    if mineral.solid_molar_mass is None:
        if _units_measure(units) != "mass":
            return []
        return [
            f"{label}: species '{mineral.solid}' (units '{units}', a mass) has no "
            f"solid_molar_mass, so its factor is taken from the ions' molar_mass. "
            f"Give solid_molar_mass, the solid's molecular weight times "
            f"{1.0 / _per_litre_factor(units, 'mass'):g} for '{units}'."
        ]
    finding = _molar_mass_finding(mineral.solid or "", units, mineral.solid_molar_mass)
    if finding is None:
        return []
    return [f"{label}: {finding.replace('molar_mass=', 'solid_molar_mass=', 1)}"]


def _check_ion_pairs_without_speciation(
    speciation: SpeciationSpec | None, precipitation: PrecipitationSpec | None
) -> None:
    """Refuse ``precipitation.ion_pairs`` beside a ``speciation:`` block.

    The charge-balance pH does not pair, so with both the saturation indices
    would pair the ions at a pH solved without the pairs.

    Raises
    ------
    ValueError
        If both blocks are present and precipitation declares ``ion_pairs``.
    """
    if speciation is None or precipitation is None or precipitation.ion_pairs is None:
        return
    raise ValueError(
        "precipitation.ion_pairs is not supported in a model with a speciation: "
        "block: the charge-balance pH is solved without the pairs. Fix the pH as "
        "a condition, or leave ion_pairs out."
    )


def _audit_activity_models(
    speciation: SpeciationSpec | None, precipitation: PrecipitationSpec | None
) -> list[str]:
    """An advisory message when precipitation reads the speciation pH under a
    different activity model.

    ``speciation:`` reports ``-log10 a_H`` with an activity model and
    ``-log10 [H+]`` without one, while ``precipitation:`` reads its pH field as
    ``-log10 a_H`` and corrects with its own model, so the saturation indices
    are off by the activity coefficients the two blocks disagree on.
    """
    if speciation is None or precipitation is None:
        return []
    if precipitation.pH_field != speciation.field:
        return []
    if precipitation.activity_model == speciation.activity_model:
        return []
    return [
        f"precipitation reads the pH that speciation produces ('{speciation.field}') "
        f"with activity_model '{precipitation.activity_model}', but speciation "
        f"solves it with activity_model '{speciation.activity_model}', so the "
        f"saturation indices take the hydrogen-ion activity from a different "
        f"model than the pH. Give both blocks the same activity_model."
    ]
