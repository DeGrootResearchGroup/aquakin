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

if TYPE_CHECKING:
    from aquakin.schema.model_spec import PrecipitationSpec, SpeciationSpec, SpeciesSpec


def _synthesize_precipitation_reactions(
    precipitation: PrecipitationSpec, species_set: set
) -> list[dict]:
    """Build the precipitation reactions implied by the mineral definitions.

    For each mineral declaring a ``solid`` + ``rate_constant`` (see
    :class:`MineralSpec`), emit a reaction ``<name>_precipitation`` whose rate is
    ``k * [solid] * {R_<name>}`` and whose stoichiometry consumes each ion's
    ``species`` at ``-count`` and produces ``solid`` at ``+1``. Ions with no
    ``species`` (the ``proton`` / ``hydroxide`` specials) carry no mass term.
    Minerals without a ``solid`` are skipped (their reaction is hand-written), as
    are ``mode: equilibrium`` minerals (whose ``solid`` is for the equilibrium
    engine and whose reaction is the hand-written relaxation toward ``Xeq_<name>``).

    Each reaction is returned as the fields of a :class:`ReactionSpec`, which
    :class:`ModelSpec` validates.
    """
    out: list[dict] = []
    for m in precipitation.minerals:
        if m.solid is None or m.mode == "equilibrium":
            continue
        if m.solid not in species_set:
            raise ValueError(
                f"mineral '{m.name}' solid '{m.solid}' is not a declared species."
                f"{did_you_mean(m.solid, species_set)}"
            )
        stoich: dict[str, float] = {}
        for ion in m.ions:
            if ion.species is None:
                continue
            if ion.species not in species_set:
                raise ValueError(
                    f"mineral '{m.name}' ion species '{ion.species}' is not declared."
                    f"{did_you_mean(ion.species, species_set)}"
                )
            stoich[ion.species] = stoich.get(ion.species, 0.0) - float(ion.count)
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
    from aquakin.utils.units import parse_units, unit_base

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


# A mass-based state value must be divided by a molecular weight to reach mol/L,
# and the lightest element (H) is ~1 g/mol; every shipped mass entry is >= 12.
# A molar_mass below this on a mass species means no molecular weight was
# applied -- the conversion is wrong. Kept well under the lightest real MW so the
# check never fires on a legitimate model.
_MIN_MASS_MOLAR_MASS = 1.0


def _audit_speciation_molar_mass(
    species: list[SpeciesSpec],
    speciation: SpeciationSpec | None,
    precipitation: PrecipitationSpec | None,
) -> list[str]:
    """Advisory messages where a speciation/precipitation ``molar_mass`` is
    dimensionally inconsistent with the referenced species' declared ``units``.

    ``molar_mass`` converts the species state value to mol/L (``mol/L = state /
    molar_mass``), so for an already-molar species it is a pure unit-conversion
    factor (a power of ten) and for a mass species it is a molecular weight
    (never a clean power of ten, always well above 1). A value on the wrong side
    of that split is flagged. Entries whose species is absent (a ``proton`` /
    ``hydroxide`` pH-special) or whose units are blank / unparseable are skipped.
    """
    units_of = {s.name: s.units for s in species}
    messages: list[str] = []

    def _check(label: str, sp_name: str | None, molar_mass: float) -> None:
        if sp_name is None:
            return
        measure = _units_measure(units_of.get(sp_name, ""))
        if measure is None:
            return
        units = units_of.get(sp_name, "")
        if measure == "molar" and not _is_power_of_ten(molar_mass):
            messages.append(
                f"{label} maps species '{sp_name}' (units '{units}', already an "
                f"amount) with molar_mass={molar_mass:g}, which looks like a "
                f"molecular weight. An already-molar state needs only a unit "
                f"conversion factor (a power of ten: 1 for kmol/m3, 1000 for "
                f"mol/m3). Check molar_mass matches the species units."
            )
        elif measure == "mass" and molar_mass <= _MIN_MASS_MOLAR_MASS:
            messages.append(
                f"{label} maps species '{sp_name}' (units '{units}', a mass) with "
                f"molar_mass={molar_mass:g}, which is below any molecular weight. "
                f"A mass state must be divided by a molecular weight to reach "
                f"mol/L. Check molar_mass matches the species units."
            )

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
    return messages
