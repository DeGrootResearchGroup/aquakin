"""The ``precipitation:`` block resolved once, for both precipitation engines.

:func:`plan_precipitation` reads the block as the schema validated it (every
default filled in, every fraction and required species checked there) and
resolves each mineral's ions to state indices. The kinetic engine
(:mod:`aquakin.core.precipitation`) and the equilibrium engine
(:mod:`aquakin.core.precipitation_equilibrium`) both build from the one
:class:`PrecipitationPlan`, so they cannot read the block differently.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from aquakin.core.hints import did_you_mean
from aquakin.core.ion_pairs import COMPONENTS, ION_PAIRS
from aquakin.core.precipitation import PH_SPECIALS
from aquakin.utils.unit_convert import conversion_factor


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
    solid_molar_mass : float or None
        Converts the solid's state value to mol/L of formula units, when a
        solid is declared (see :func:`resolve_solid_molar_mass`).
    ions : tuple of PlannedIon
    """

    name: str
    pKsp: float
    order: float
    dH_sp: float
    mode: str
    supersaturation_form: str
    solid: int | None
    solid_molar_mass: float | None
    ions: tuple[PlannedIon, ...]


@dataclass(frozen=True)
class PlannedActivity:
    """One free-ion activity the block exposes as a condition field.

    Attributes
    ----------
    name : str
        The derived condition field it produces.
    index : int
        The ion's species index in the state vector.
    molar_mass : float
        Converts the species' state value to mol/L.
    z2 : float
        The squared charge, for the activity coefficient.
    fraction : str or None
        An acid/base system key, or ``None`` for a free ion.
    """

    name: str
    index: int
    molar_mass: float
    z2: float
    fraction: str | None


@dataclass(frozen=True)
class PlannedPair:
    """One aqueous ion pair of the block, resolved against its components.

    Attributes
    ----------
    name : str
        The pair's key in :data:`~aquakin.core.ion_pairs.ION_PAIRS`.
    cation : int
        The position of its cation in :attr:`PlannedPairing.components`.
    ligand : int
        The position of its ligand there, or ``-1`` for hydroxide.
    ligand_fraction : str
        The free ion of the ligand system that pairs (or ``"hydroxide"``).
    ligand_z2 : float
        That ion's squared charge.
    z2 : float
        The pair's squared charge, for its activity coefficient and the ionic
        strength.
    log_K : float
        ``log10`` of the formation constant at 25 °C.
    dH : float
        The formation enthalpy (J/mol).
    """

    name: str
    cation: int
    ligand: int
    ligand_fraction: str
    ligand_z2: float
    z2: float
    log_K: float
    dH: float


@dataclass(frozen=True)
class PlannedPairing:
    """The block's ``ion_pairs:``, resolved to state indices.

    Attributes
    ----------
    components : tuple of tuple
        ``(name, index, molar_mass)`` of each paired component, cations first.
    pairs : tuple of PlannedPair
    """

    components: tuple[tuple[str, int, float], ...]
    pairs: tuple[PlannedPair, ...]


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
    activities : tuple of PlannedActivity
        The free-ion activities exposed as condition fields, in declaration
        order. They add nothing to ``ionic_strength_ions``.
    pairing : PlannedPairing or None
        The aqueous ion pairs, when the block declares ``ion_pairs:``.
    """

    pH_field: str
    temperature_field: str
    temperature_units: str
    activity_model: str
    ionic_strength_offset: float
    ionic_strength_field: str | None
    minerals: tuple[PlannedMineral, ...]
    ionic_strength_ions: tuple[tuple[int, float, float, str | None], ...]
    activities: tuple[PlannedActivity, ...] = ()
    pairing: PlannedPairing | None = None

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


def resolve_solid_molar_mass(
    name: str,
    declared: float | None,
    ions: Iterable[tuple[str | None, float]],
    solid_units: str,
) -> float:
    """The factor taking a mineral's solid state value to mol/L.

    A mineral converts between its ions and its solid through their molar
    masses: one unit of solid state is ``1 / solid_molar_mass`` mol/L of
    formula units, which takes ``count * molar_mass / solid_molar_mass`` units
    of each ion's state. The schema and the plan both resolve the factor here,
    so the auto-derived reaction and the equilibrium mass balance agree.

    Parameters
    ----------
    name : str
        The mineral's name, for the message.
    declared : float or None
        The mineral's ``solid_molar_mass``, if it gives one.
    ions : iterable of (str or None, float)
        Each ion's ``(fraction, molar_mass)``. A pH special (``proton`` /
        ``hydroxide``) has no state, so its molar mass is not used.
    solid_units : str
        The solid species' declared units (``""`` when unknown). An amount per
        volume fixes the factor itself (1000 for ``mol/m3``, 1 for
        ``kmol/m3``), whatever molar scale the ions are on.

    Returns
    -------
    float
        ``declared`` when given. Otherwise, when the state-backed ions share
        one molar mass: the factor ``solid_units`` implies if it is an amount
        per volume (so ions in ``kmol/m3`` and a solid in ``mol/m3`` give
        1000), else that shared molar mass (the solid's units are blank,
        unreadable or a mass).

    Raises
    ------
    ValueError
        If ``declared`` is not given and the state-backed ions do not share
        one molar mass (or there is none), whatever ``solid_units`` is.
    """
    if declared is not None:
        return float(declared)
    factors = {float(mm) for frac, mm in ions if frac not in PH_SPECIALS}
    if len(factors) == 1:
        per_litre = _molar_per_litre(solid_units)
        return factors.pop() if per_litre is None else 1.0 / per_litre
    found = f"values {sorted(factors)} differ" if factors else "are none (no ion has a state)"
    raise ValueError(
        f"mineral {name!r}: its ions' molar_mass {found}, so the solid's units "
        f"cannot be taken from them. Give solid_molar_mass, "
        f"the factor taking the solid's state to mol/L (100090 for calcite in g/m3), "
        f"so each ion is consumed at count * molar_mass / solid_molar_mass."
    )


def _molar_per_litre(units: str) -> float | None:
    """The factor taking a state in ``units`` to mol/L, or ``None`` when
    ``units`` is blank, unreadable or not an amount per volume (a mass)."""
    try:
        return conversion_factor(units, "mol/L")
    except ValueError:
        return None


def plan_precipitation(
    block: Mapping,
    species_index: Mapping[str, int],
    species_units: Mapping[str, str] | None = None,
) -> PrecipitationPlan:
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
    species_units : Mapping[str, str], optional
        Each species' declared units, which fix a molar solid's factor
        (:func:`resolve_solid_molar_mass`). Without them every solid with no
        ``solid_molar_mass`` takes its ions' molar mass.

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
        If a mineral's ion species, its ``solid``, an ``activities:`` entry's
        species or an ``ion_pairs:`` component's species is not a declared
        species.
    ValueError
        If a mineral's solid molar mass cannot be resolved
        (:func:`resolve_solid_molar_mass`).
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
                solid_molar_mass=None
                if solid is None
                else resolve_solid_molar_mass(
                    name,
                    m["solid_molar_mass"],
                    ((ion["fraction"], ion["molar_mass"]) for ion in m["ions"]),
                    (species_units or {}).get(solid, ""),
                ),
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
        activities=tuple(_plan_activity(a, species_index) for a in block["activities"]),
        pairing=None
        if block["ion_pairs"] is None
        else _plan_pairing(block["ion_pairs"], species_index),
    )


def _plan_activity(entry: Mapping, species_index: Mapping[str, int]) -> PlannedActivity:
    """One validated ``activities:`` entry resolved to its state index."""
    sp = entry["species"]
    if sp not in species_index:
        raise KeyError(
            f"precipitation activity {entry['name']!r} references undeclared species "
            f"{sp!r}.{did_you_mean(sp, species_index)}"
        )
    return PlannedActivity(
        name=entry["name"],
        index=species_index[sp],
        molar_mass=float(entry["molar_mass"]),
        z2=float(entry["charge"]) ** 2,
        fraction=entry["fraction"],
    )


def _plan_pairing(block: Mapping, species_index: Mapping[str, int]) -> PlannedPairing:
    """A validated ``ion_pairs:`` resolved to state indices: the components
    in :data:`~aquakin.core.ion_pairs.COMPONENTS` order, each pair pointing at
    its cation's and ligand's positions there."""
    declared = block["components"]
    components = []
    for name in (c for c in COMPONENTS if c in declared):
        sp = declared[name]["species"]
        if sp not in species_index:
            raise KeyError(
                f"ion_pairs component {name!r} references undeclared species "
                f"{sp!r}.{did_you_mean(sp, species_index)}"
            )
        components.append((name, species_index[sp], float(declared[name]["molar_mass"])))
    position = {name: i for i, (name, _, _) in enumerate(components)}
    pairs = []
    for name in block["pairs"]:
        pair = ION_PAIRS[name]
        pairs.append(
            PlannedPair(
                name=name,
                cation=position[pair.cation],
                ligand=-1 if pair.ligand is None else position[pair.ligand],
                ligand_fraction=pair.ligand_fraction,
                ligand_z2=float(pair.ligand_charge) ** 2,
                z2=float(pair.charge) ** 2,
                log_K=pair.log_K,
                dH=pair.dH,
            )
        )
    return PlannedPairing(components=tuple(components), pairs=tuple(pairs))
