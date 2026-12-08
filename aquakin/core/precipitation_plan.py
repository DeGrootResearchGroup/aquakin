"""The ``precipitation:`` block resolved once, for both precipitation engines.

:func:`plan_precipitation` reads the block as the schema validated it (every
default filled in, every fraction and required species checked there) and
resolves each mineral's ions to state indices. The kinetic engine
(:mod:`aquakin.core.precipitation`) and the equilibrium engine
(:mod:`aquakin.core.precipitation_equilibrium`) both build from the one
:class:`PrecipitationPlan`, so they cannot read the block differently.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aquakin.core.hints import did_you_mean
from aquakin.core.precipitation import PH_SPECIALS


@dataclass(frozen=True)
class PlannedIon:
    """One constituent ion of a mineral.

    Attributes
    ----------
    index : int
        The ion's species index in the state vector, or ``-1`` for a pH special
        (``fraction`` ``"proton"`` / ``"hydroxide"``), which has none.
    molar_mass : float
        Converts the species' state value to mol/L.
    count : int
        Ions per formula unit of the mineral.
    z2 : float
        The squared charge, for the activity coefficient.
    fraction : str or None
        An acid/base system key, a pH special, or ``None`` for a free cation.
    """

    index: int
    molar_mass: float
    count: int
    z2: float
    fraction: str | None


@dataclass(frozen=True)
class PlannedMineral:
    """One mineral of the block.

    Attributes
    ----------
    name : str
    pKsp : float
        ``-log10 Ksp`` at the reference temperature.
    order : float
        The power-law rate order (kinetic minerals).
    dH_sp : float
        The enthalpy of dissolution (J/mol) of the van't Hoff ``Ksp(T)``.
    mode : str
        ``"kinetic"`` or ``"equilibrium"``.
    supersaturation_form : str
        ``"power"`` or ``"bounded"`` (kinetic minerals).
    solid : int or None
        The precipitate's species index, when one is declared.
    ions : tuple of PlannedIon
    """

    name: str
    pKsp: float
    order: float
    dH_sp: float
    mode: str
    supersaturation_form: str
    solid: int | None
    ions: tuple[PlannedIon, ...]


@dataclass(frozen=True)
class PrecipitationPlan:
    """A validated ``precipitation:`` block with its species resolved.

    Attributes
    ----------
    pH_field, temperature_field : str
        The condition fields read for the pH and the temperature.
    temperature_units : str
        ``"celsius"`` or ``"kelvin"``.
    activity_model : str
        ``"none"``, ``"davies"`` or ``"debye_huckel"``.
    ionic_strength_offset : float
        The background ionic strength (mol/L).
    ionic_strength_field : str or None
        A condition field to read the ionic strength from instead.
    minerals : tuple of PlannedMineral
        Every mineral, kinetic and equilibrium, in declaration order.
    ionic_strength_ions : tuple of tuple
        The distinct dissolved ions ``(index, molar_mass, z2, fraction)`` of
        every mineral, each counted once (see :func:`plan_precipitation`).
    """

    pH_field: str
    temperature_field: str
    temperature_units: str
    activity_model: str
    ionic_strength_offset: float
    ionic_strength_field: str | None
    minerals: tuple[PlannedMineral, ...]
    ionic_strength_ions: tuple[tuple[int, float, float, str | None], ...]

    def of_mode(self, mode: str) -> tuple[PlannedMineral, ...]:
        """The minerals of one ``mode``, in declaration order."""
        return tuple(m for m in self.minerals if m.mode == mode)

    def required_fields(self) -> set[str]:
        """The condition fields an engine reads: the pH and the temperature,
        and the ionic strength when it is read from a field with an activity
        model."""
        required = {self.pH_field, self.temperature_field}
        if self.ionic_strength_field is not None and self.activity_model != "none":
            required.add(self.ionic_strength_field)
        return required


def plan_precipitation(block: Mapping, species_index: Mapping[str, int]) -> PrecipitationPlan:
    """Resolve a validated ``precipitation:`` block against the state's species.

    Parameters
    ----------
    block : Mapping
        The block as the schema validated it
        (``PrecipitationSpec.model_dump()``): every key present, defaults
        filled in, each ion's ``fraction`` valid and each ion that is not a pH
        special given a ``species``.
    species_index : Mapping[str, int]
        Map from species name to its index in the state vector.

    Returns
    -------
    PrecipitationPlan
        The block with each ion and solid resolved to its state index.
        ``ionic_strength_ions`` de-duplicates the dissolved ions on
        ``(index, fraction)`` across every mineral, kinetic and equilibrium
        alike, keeping the first declaration's molar mass and charge: one
        species often appears in several minerals (iron and phosphate in both
        strengite and vivianite), and the ionic strength counts it once.

    Raises
    ------
    KeyError
        If a mineral's ion species or its ``solid`` is not a declared species.
    """
    minerals = []
    distinct: dict[tuple, tuple] = {}
    for m in block["minerals"]:
        name = m["name"]
        solid = m["solid"]
        if solid is not None and solid not in species_index:
            raise KeyError(
                f"mineral {name!r} solid {solid!r} is not a declared "
                f"species; declared: {sorted(species_index)}"
            )
        ions = []
        for ion in m["ions"]:
            frac, sp = ion["fraction"], ion["species"]
            if frac in PH_SPECIALS:
                index = -1
            elif sp not in species_index:
                raise KeyError(
                    f"mineral {name!r} references undeclared species {sp!r}."
                    f"{did_you_mean(sp, species_index)}"
                )
            else:
                index = species_index[sp]
            planned = PlannedIon(
                index=index,
                molar_mass=float(ion["molar_mass"]),
                count=int(ion["count"]),
                z2=float(ion["charge"]) ** 2,
                fraction=frac,
            )
            ions.append(planned)
            if index >= 0 and (index, frac) not in distinct:
                distinct[(index, frac)] = (index, planned.molar_mass, planned.z2, frac)
        minerals.append(
            PlannedMineral(
                name=name,
                pKsp=float(m["pKsp"]),
                order=float(m["order"]),
                dH_sp=float(m["dH_sp"]),
                mode=m["mode"],
                supersaturation_form=m["supersaturation_form"],
                solid=None if solid is None else species_index[solid],
                ions=tuple(ions),
            )
        )
    return PrecipitationPlan(
        pH_field=block["pH_field"],
        temperature_field=block["temperature_field"],
        temperature_units=block["temperature_units"],
        activity_model=block["activity_model"],
        ionic_strength_offset=float(block["ionic_strength_offset"]),
        ionic_strength_field=block["ionic_strength_field"],
        minerals=tuple(minerals),
        ionic_strength_ions=tuple(distinct.values()),
    )
