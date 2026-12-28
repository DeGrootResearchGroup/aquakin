"""Shared ASM1 particulate / TSS constants and species-mask helpers for the
plant units.

Single source of truth for the ASM1 particulate-species sets that the
clarifiers (settling) and the effluent metrics (TSS) would otherwise each
hardcode, plus the :func:`species_indices` / :func:`species_mask` helpers the
separator/clarifier family shares to resolve a species-name list against a
model. The two species sets are deliberately different:

- :data:`ASM1_SETTLING_SPECIES` are the particulates that *settle* in a
  secondary clarifier, including ``XND`` (organic nitrogen attached to the
  settling ``XS``).
- :data:`ASM1_TSS_SPECIES` are the particulates that contribute to *total
  suspended solids*. ``XND`` is excluded: it is nitrogen carried on ``XS``,
  not a separate solid (Copp 2002, ``TSS = 0.75 * (XS + XI + XBH + XBA + XP)``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.phases import particulate_species
from aquakin.utils.unit_convert import cod_per_unit

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel

# Shared near-zero-denominator guard for the plant units' flow-/mass-weighted
# concentration divisions -- mass/flow and load/flow mixing, the capture split,
# a TSS-fraction denominator, and the derived flow/solids/volume ratios. One
# magnitude everywhere so a near-zero total flow yields a finite (~0)
# concentration instead of 0/0, rather than each unit picking its own epsilon.
# This is *only* the numerical divide-by-zero floor; a physically meaningful
# small-quantity floor (a minimum settler depth, a minimum flow that sets a
# maximum HRT, a log-domain floor) is a modelling choice, keeps its own value,
# and is deliberately not folded in here.
EPS_Q: float = 1e-12

# Time-unit conversion factors, shared by the aeration, disinfection, clarifier
# and metrics units so each conversion is defined once rather than re-hardcoded.
SECONDS_PER_DAY: float = 86400.0
HOURS_PER_DAY: float = 24.0
MINUTES_PER_DAY: float = 1440.0

# Pressure: the headspace digester's settings are in bar, the gas library in Pa.
PA_PER_BAR: float = 1.0e5

# Molar mass of methane (g/mol), as BSM2 rounds it in its biogas evaluation.
CH4_G_PER_MOL: float = 16.0

# ASM1 particulates that settle in a secondary clarifier (includes XND).
ASM1_SETTLING_SPECIES: tuple[str, ...] = ("XS", "XI", "XB_H", "XB_A", "XP", "XND")

# ASM1 particulates that contribute to TSS (excludes XND), and the COD->TSS
# conversion factor (Copp 2002).
ASM1_TSS_SPECIES: tuple[str, ...] = ("XS", "XI", "XB_H", "XB_A", "XP")
ASM1_TSS_FACTOR: float = 0.75


def dissolved_oxygen(model) -> str | None:
    """The model's dissolved oxygen, read from its composition table.

    Oxygen is the one species whose content is negative COD and nothing else
    (nitrate and N₂ hold nitrogen too).

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    str or None
        The species' name; ``None`` when the table is absent or does not single
        one out.
    """
    table = model.composition() or {}
    found = [
        s
        for s, content in table.items()
        if {k for k, v in content.items() if v} == {"COD"} and content["COD"] < 0.0
    ]
    return found[0] if len(found) == 1 else None


def lumped_tss_state(model: CompiledModel) -> str | None:
    """The state that carries a model's suspended solids, or ``None``.

    Parameters
    ----------
    model : CompiledModel
        The model.

    Returns
    -------
    str or None
        The species the model declares ``lumped_tss`` (``XTSS`` in ASM2d,
        ``XSS`` in ASM3), or ``None`` for a model without one (ASM1).
    """
    return model.lumped_tss


def _declared_tss_state(model: CompiledModel) -> str:
    """The model's lumped TSS state; ``ValueError`` when it declares none."""
    if model.lumped_tss is None:
        raise ValueError(
            f"model '{model.name}' has no TSS state (no species sets `lumped_tss: true`); "
            "give the settler's TSS factors explicitly."
        )
    return model.lumped_tss


def lumped_tss_weights(model: CompiledModel, params=None) -> dict[str, float]:
    """TSS per unit of each particulate of a model that tracks its TSS as a state.

    ASM2d and ASM3 carry the suspended solids as a state (``XTSS`` / ``XSS``):
    each reaction changes it by the TSS of the particulates it makes or
    consumes, through factors such as ``iTSS_XI`` (g TSS/g COD) or ``iTSS_XPP``
    (g TSS/g P). The weights returned are the ones under which the reactions
    change the TSS state by exactly the weighted change of the other
    particulates, solved from the stoichiometry, so they follow the model
    however its parameters are named. A particulate declared in the TSS state's
    own unit (a metal precipitate in g TSS/m³) is suspended solids already and
    weighs 1. The TSS state itself weighs 0, so a weighted sum over every
    particulate counts each solid once.

    The particulates are the species whose name starts with ``X``, as in
    :func:`solids_species`.

    Parameters
    ----------
    model : CompiledModel
        A model that declares a lumped TSS state (``lumped_tss``).
    params : jnp.ndarray, optional
        Parameter vector whose stoichiometry is read; the model defaults if
        omitted.

    Returns
    -------
    dict of str to float
        Weight per particulate, in model order, the TSS state included at 0.

    Raises
    ------
    ValueError
        If the model has no TSS state, if its stoichiometry does not determine
        every weight (a particulate that changes in no reaction, or two that
        only ever change together), or if no weights reproduce the TSS
        state's stoichiometry.
    """

    from aquakin.utils.units import units_match

    tss = _declared_tss_state(model)
    tss_unit = model.species_units.get(tss, "")
    parts = [s for s in particulate_species(model) if s != tss]
    fixed = [s for s in parts if units_match(model.species_units.get(s, ""), tss_unit) is True]
    free = [s for s in parts if s not in fixed]
    S = np.asarray(model.compute_stoich(model.default_parameters() if params is None else params))
    col = model.species_index
    A = S[:, [col[s] for s in free]]
    b = S[:, col[tss]] - S[:, [col[s] for s in fixed]].sum(axis=1)
    w, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < len(free):
        raise ValueError(
            f"model '{model.name}': the stoichiometry does not determine the TSS weight of "
            f"every particulate in {free}; give the settler's TSS factors explicitly."
        )
    if np.max(np.abs(A @ w - b), initial=0.0) > 1e-9 * max(np.max(np.abs(b), initial=0.0), 1.0):
        raise ValueError(
            f"model '{model.name}': no particulate TSS weights reproduce the stoichiometry "
            f"of {tss}; give the settler's TSS factors explicitly."
        )
    weights = dict(zip(free, map(float, w), strict=True)) | dict.fromkeys(fixed, 1.0)
    weights[tss] = 0.0
    return {s: weights[s] for s in model.species if s in weights}


def lumped_tss_settler_factors(model: CompiledModel, params=None) -> dict[str, float]:
    """TSS factors for a settler: ``g TSS`` per model unit of each particulate.

    :func:`lumped_tss_weights` gives each particulate's TSS in the TSS state's
    unit; this puts it on ``g/m3`` (``g_TSS/m3`` gives a factor of 1, so the
    weights come back unchanged). Each factor already holds the particulate's
    own unit, a mass or an amount (``g TSS`` per mol of a precipitate), so a
    :class:`~aquakin.plant.takacs.TakacsClarifier` given these factors takes
    ``tss_factors_per_model_unit=True`` and applies no conversion of its own.
    """
    weights = lumped_tss_weights(model, params=params)
    tss = _declared_tss_state(model)
    (tss_factor,), _ = grams_per_m3_factors(model, [tss])
    if tss_factor == 1.0:
        return weights
    return {sp: w * tss_factor for sp, w in weights.items()}


def settler_tss_factors(model: CompiledModel) -> tuple[dict[str, float], bool]:
    """The TSS factor of each particulate of ``model`` for a layered settler.

    Parameters
    ----------
    model : CompiledModel
        The model the settler carries.

    Returns
    -------
    tuple of (dict of str to float, bool)
        A factor per particulate, in model order (0 for the model's TSS state
        and for one that is no solid of its own, such as ``XND``), and whether
        they are per model unit
        (:class:`~aquakin.plant.takacs.TakacsClarifier`'s
        ``tss_factors_per_model_unit``).

    Raises
    ------
    ValueError
        As :func:`tss_weights`.
    """
    lumped = lumped_tss_state(model) is not None
    weights = lumped_tss_settler_factors(model) if lumped else tss_weights(model)
    return {sp: weights.get(sp, 0.0) for sp in particulate_species(model)}, lumped


def with_lumped_tss(model: CompiledModel, composition: dict[str, float]) -> dict[str, float]:
    """A composition with its TSS state set from its particulates.

    The TSS state (``XTSS`` / ``XSS``) is the :func:`lumped_tss_weights`-weighted
    sum of the composition's particulates, the value the model's reactions
    keep it at, unless ``composition`` gives it.

    Parameters
    ----------
    model : CompiledModel
        A model with a TSS state.
    composition : dict of str to float
        Concentrations by species name, in the model's units (unlisted species
        are 0).

    Returns
    -------
    dict of str to float
        A copy of ``composition`` with the TSS state added.
    """
    weights = lumped_tss_weights(model)
    tss = _declared_tss_state(model)
    out = dict(composition)
    out.setdefault(tss, sum(w * composition.get(s, 0.0) for s, w in weights.items()))
    return out


def solids_species(model: CompiledModel) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The ``(settling_species, tss_species)`` of an activated-sludge model.

    A model whose particulates (each species' ``phase``, see
    :mod:`aquakin.core.phases`) are exactly the ASM1 settling species gets the
    ASM1 sets unchanged (:data:`ASM1_SETTLING_SPECIES`, :data:`ASM1_TSS_SPECIES`).
    In any other model (an ASM1 variant that splits the autotrophs into AOB and
    NOB, or one that adds a particulate to ASM1) every particulate settles, and
    the particulates carrying COD are the TSS species. COD content comes from the model's composition table; without one,
    from the declared units: a particulate in a COD mass per volume counts as
    TSS, one in other units (moles, g P, g TSS) does not, and one whose unit
    cannot be read counts unless it is ``XND`` (nitrogen carried on ``XS``).

    Parameters
    ----------
    model : CompiledModel
        The activated-sludge model.

    Returns
    -------
    tuple of (tuple of str, tuple of str)
        The settling species and the TSS species, in model order for a non-ASM1
        model.

    Raises
    ------
    ValueError
        If the model has no particulate species.
    """
    settling = particulate_species(model)
    if set(settling) == set(ASM1_SETTLING_SPECIES):
        return ASM1_SETTLING_SPECIES, ASM1_TSS_SPECIES
    if not settling:
        raise ValueError(
            f"model '{model.name}' has no particulate species; pass the "
            "settling and TSS species explicitly."
        )
    return settling, cod_carrying_species(model, settling)


def cod_carrying_species(model: CompiledModel, species) -> tuple[str, ...]:
    """Those of ``species`` that carry COD, in the order given.

    The rule :func:`solids_species` picks a model's TSS species by: COD
    content from the model's composition table (declared, or a shipped
    base's); without one, from the declared units, a species in a COD mass per
    volume counting and one in other units (moles, g P, g TSS) not, and one
    whose unit cannot be read counting unless it is ``XND`` (nitrogen carried
    on ``XS``).

    Parameters
    ----------
    model : CompiledModel
        The model the species belong to.
    species : iterable of str
        The species to sort.

    Returns
    -------
    tuple of str
        The COD-carrying species among ``species``.
    """
    comp = model.composition()
    if comp:
        return tuple(s for s in species if comp.get(s, {}).get("COD", 0.0) > 0.0)
    return tuple(s for s in species if _counts_as_cod_solid(s, model.species_units.get(s)))


def _cod_tss_species(model: CompiledModel) -> tuple[str, ...]:
    """The TSS species of a model without a TSS state (:func:`solids_species`).

    Raises
    ------
    ValueError
        If none of the model's particulates carries COD (or it has none).
    """
    tss = solids_species(model)[1] if particulate_species(model) else ()
    if not tss:
        raise ValueError(
            f"model '{model.name}' has no TSS species: no particulate of it carries COD"
        )
    return tss


def tss_weights(model: CompiledModel) -> dict[str, float]:
    """TSS per unit of each species that counts towards a model's suspended solids.

    The one definition of TSS that the clarifiers, the sludge metrics
    (:func:`~aquakin.plant.design.tss_of`), the effluent metrics
    (:func:`~aquakin.plant.metrics.derived_TSS`) and the measured ``TSS``
    channel share. A model that tracks its suspended solids as a state
    (ASM2d, ASM3) weighs each particulate by its own TSS factor
    (:func:`lumped_tss_weights`, the TSS state itself at 0); any other weighs
    each of its TSS species (:func:`solids_species`) by the ASM1 COD-to-TSS
    factor :data:`ASM1_TSS_FACTOR`, so ASM1 reads ``0.75 × (XS + XI + XB_H +
    XB_A + XP)``.

    On a model with a TSS state the measured ``TSS`` channel reads that state
    (weight 1) rather than these weights. The two are one definition in two
    forms: the weights are the ones under which every reaction changes the
    state by exactly the weighted change of the particulates, so a state that
    starts consistent with its particulates stays equal to their weighted sum.
    The channel reads the state because that is what the model reports as its
    TSS; the clarifier settles the particulates, so it needs their weights.
    :func:`model_tss` evaluates the weights, keeping the Copp (2002) order of
    operations for a model without a TSS state.

    Parameters
    ----------
    model : CompiledModel
        The model.

    Returns
    -------
    dict of str to float
        Weight per species, in model order (species not listed weigh 0).

    Raises
    ------
    ValueError
        If the model has no TSS state and none of its particulates carries COD,
        or if its TSS state's weights are not determined
        (:func:`lumped_tss_weights`).
    """
    if lumped_tss_state(model) is not None:
        return lumped_tss_weights(model)
    return dict.fromkeys(_cod_tss_species(model), ASM1_TSS_FACTOR)


def model_tss(C, model: CompiledModel) -> jnp.ndarray:
    """Total suspended solids of concentrations ``C`` of ``model``, by :func:`tss_weights`.

    Parameters
    ----------
    C : jax.typing.ArrayLike
        Concentrations, shape ``(..., n_species)``.
    model : CompiledModel
        The model ``C`` belongs to.

    Returns
    -------
    jnp.ndarray
        TSS, shape ``(...)``.

    Raises
    ------
    ValueError
        As :func:`tss_weights`.
    """
    if lumped_tss_state(model) is None:
        # One factor for every TSS species, applied to their sum: the Copp
        # (2002) expression's evaluation order, so BSM1 / BSM2 stay bit-identical.
        idx = jnp.asarray([model.species_index[s] for s in _cod_tss_species(model)])
        return ASM1_TSS_FACTOR * jnp.sum(jnp.asarray(C)[..., idx], axis=-1)
    weights = tss_weights(model)
    return tss_concentration(C, jnp.asarray([weights.get(s, 0.0) for s in model.species]))


def model_tss_grams(C, model: CompiledModel) -> jnp.ndarray:
    """Total suspended solids of concentrations ``C`` of ``model``, in ``g/m3``.

    For a model without a TSS state, concentrations are converted to ``g/m3``
    before :func:`model_tss` weighs them. For a model with a TSS state,
    :func:`lumped_tss_weights` are solved in raw model stoichiometry units
    (TSS-state unit per species unit), so :func:`model_tss` evaluates raw ``C``
    and only the resulting TSS is converted from the TSS state's unit to
    ``g/m3``.
    """
    tss_state = lumped_tss_state(model)
    if tss_state is None:
        return model_tss(grams_per_m3(C, model), model)
    (tss_factor,), _ = grams_per_m3_factors(model, [tss_state])
    values = model_tss(C, model)
    return values if tss_factor == 1.0 else values * tss_factor


def tss_unit(model: CompiledModel) -> str:
    """The unit TSS is in on a stream of ``model`` (:func:`tss_weights`).

    A model with a TSS state measures it in that state's unit. Any other
    converts COD to solids, so its TSS is in its TSS species' COD unit without
    the COD (``kgCOD/m³`` gives ``kg/m3``, ``g_COD/m3`` gives ``g/m3``). A
    model whose TSS species' units cannot be read, or disagree, is taken to be
    in ``g/m3``, the ASM1 convention.

    Parameters
    ----------
    model : CompiledModel
        The model.

    Returns
    -------
    str
        The unit.

    Raises
    ------
    ValueError
        As :func:`tss_weights`, for a model with no TSS species.
    """
    from aquakin.utils.unit_parse import Dimension, parse_units

    state = lumped_tss_state(model)
    if state is not None:
        return model.species_units.get(state, "")
    units = set()
    for s in _cod_tss_species(model):
        dim = parse_units(model.species_units.get(s, ""))
        if dim is not None:
            solids = {token: power for token, power in dim.as_dict().items() if token != "COD"}
            units.add(str(Dimension(solids)).replace("^", ""))
    return units.pop() if len(units) == 1 else "g/m3"


def _counts_as_cod_solid(species: str, units: str | None) -> bool:
    """Whether a particulate without composition data counts towards TSS.

    The TSS factor converts COD to suspended solids, so only a particulate
    whose declared unit carries COD (:func:`~aquakin.utils.unit_convert.cod_per_unit`) counts. A particulate
    whose unit cannot be read falls back to the naming convention: every one
    but ``XND`` (the nitrogen carried on ``XS``).
    """
    cod = cod_per_unit(units)
    if cod is None:
        return species != "XND"
    return cod > 0.0


def cod_content(model: CompiledModel, params=None) -> dict[str, float]:
    """COD per unit of each COD-bearing species of a model (lab COD).

    Read from the model's composition (its declared ``composition:`` block,
    else ADM1's or a shipped base's table), on the lab-COD convention: only the
    species an analyst's COD test oxidizes carry COD, so oxygen, nitrate and
    N₂ do not. A model with no composition is read from its declared units
    (see the COD-unit rule of :func:`solids_species`).

    Parameters
    ----------
    model : CompiledModel
        The model.
    params : jnp.ndarray, optional
        Parameter vector the composition is evaluated at; the model
        defaults if omitted.

    Returns
    -------
    dict of str to float
        COD content of each species carrying a positive amount, in model
        order.

    Raises
    ------
    ValueError
        If the model has no composition and the unit of some species cannot be
        read, so whether it carries COD is unknown; or if no species carries
        COD.
    """
    comp = model.composition(params=params, electron_acceptor_cod=False)
    if comp:
        cod = {s: float(comp.get(s, {}).get("COD", 0.0)) for s in model.species}
    else:
        cod = {s: cod_per_unit(model.species_units.get(s)) for s in model.species}
        unknown = [s for s, c in cod.items() if c is None]
        if unknown:
            raise ValueError(
                f"model '{model.name}' has no composition, and the units of {unknown} do "
                "not say whether they carry COD; declare a `composition:` block."
            )
    # Every content is known here (an unknown one is refused above).
    cod = {s: c for s, c in cod.items() if c is not None and c > 0.0}
    if not cod:
        raise ValueError(f"model '{model.name}' has no species that carries COD.")
    return cod


def species_indices(
    model: CompiledModel, names, *, what: str = "species", advice: Callable[[], str] | None = None
) -> list[int]:
    """Resolve species ``names`` to their model indices, raising on any missing.

    The **single, decided** missing-species policy for the separator/clarifier
    family: a name in ``names`` that is not a species of ``model`` raises a
    :class:`ValueError` naming the offending species. This deliberately replaces
    the two contradictory behaviours these units used to have -- some *silently
    dropped* an unknown species (which under-settles / under-counts TSS without
    warning), others raised a bare ``KeyError``. A species you asked a unit to
    settle but the model does not define is almost always a misconfiguration, so
    it fails loudly and early, at construction, with a clear message.

    Parameters
    ----------
    model : CompiledModel
        The model whose ``species_index`` the names are resolved against.
    names : iterable of str
        Species names (e.g. a unit's ``settling_species`` / ``particulate_species``
        / ``tss_species``).
    what : str, optional
        A label for the names in the error message (e.g. ``"settling species"``).
    advice : callable, optional
        Gives a sentence that ends the error message, saying what to pass
        instead (:mod:`aquakin.plant.species_hints`). Called only on an error.

    Returns
    -------
    list of int
        The flat model index of each name, in the order given.

    Raises
    ------
    ValueError
        If any name is not a species of ``model``.
    """
    idx = model.species_index
    missing = [s for s in names if s not in idx]
    if missing:
        hint = advice() if advice is not None else ""
        end = f". {hint}" if hint else ""
        raise ValueError(f"{what} {missing} not in model species {sorted(idx)}{end}")
    return [idx[s] for s in names]


def species_mask(
    model: CompiledModel,
    names,
    *,
    weight: float = 1.0,
    what: str = "species",
    advice: Callable[[], str] | None = None,
) -> jnp.ndarray:
    """An ``(n_species,)`` array that is ``weight`` at each named species, 0 else.

    The shared particulate/settling/TSS-contribution mask the separator and
    clarifier units build. ``weight`` is the scalar value placed at every named
    species -- ``1.0`` for a 0/1 settling mask, the COD->TSS conversion factor for
    a TSS-contribution vector. Raises on any name not in ``model`` (the single
    missing-species policy; see :func:`species_indices`).
    """
    indices = species_indices(model, names, what=what, advice=advice)
    mask = jnp.zeros((model.n_species,))
    if indices:
        mask = mask.at[jnp.asarray(indices, dtype=int)].set(weight)
    return mask


def per_day(rate: ArrayLike, time_unit: str | None) -> ArrayLike:
    """A rate per ``time_unit`` (a kLa in 1/h, a flow in m3/h) as one per day.

    Parameters
    ----------
    rate : float or array-like
        The rate, per ``time_unit``.
    time_unit : str or None
        Its time unit (``"h"``, ``"min"``, ``"d"``, ...); ``None`` means it is
        already per day, and ``rate`` is returned as given.

    Returns
    -------
    float or array-like
        The rate per day; ``rate`` itself when no scaling is needed.

    Raises
    ------
    ValueError
        If ``time_unit`` is not a time unit.
    """
    if time_unit is None:
        return rate
    from aquakin.utils.units import conversion_factor

    try:
        factor = conversion_factor(f"1/{time_unit}", "1/d")
    except ValueError:
        factor = None
    if factor is None:
        raise ValueError(f"time_unit {time_unit!r} is not a unit of time")
    return rate if factor == 1.0 else jnp.asarray(rate) * factor


def grams_per_m3_factors(model: CompiledModel, names) -> tuple[list, list]:
    """Per-species factors turning each named species' concentration, in the
    unit ``model`` declares for it, into ``g/m3``.

    A unit's built-in solids constants (a thickener's target underflow TSS, the
    Takács settling parameters) are per ``g/m3``; multiplying a species' TSS
    weight by its factor puts the TSS it contributes on that basis whatever the
    model declares (``kgCOD/m3`` gives 1000). A chemical currency in the model's
    unit is ignored (``g/m3`` names none). A blank or unreadable unit is taken
    to be ``g/m3`` already (factor 1).

    Returns
    -------
    factors : list of float
        One factor per name.
    unconverted : list of str
        Names whose unit is not a mass per volume (an amount in moles, say),
        which no scale factor can turn into ``g/m3``. Their factor is 1, so the
        unit uses them as if they were in ``g/m3``; it should report them as
        :meth:`~aquakin.plant.units.AssumedUnits.assumed_units` so
        :meth:`Plant.check_units` flags the mismatch.
    """
    from aquakin.utils.units import conversion_factor

    factors, unconverted = [], []
    for name in names:
        try:
            factor = conversion_factor(model.species_units.get(name, ""), "g/m3")
        except ValueError:
            factor = None
            unconverted.append(name)
        factors.append(1.0 if factor is None else float(factor))
    return factors, unconverted


def weights_in_grams(
    model: CompiledModel, weights: Mapping[str, float]
) -> tuple[dict[str, float], list[str]]:
    """``weights`` per ``g/m3`` of each species, turned into weights per unit of the
    species as ``model`` declares it.

    A unit that weighs its solids (a separator's TSS vector, a settler's TSS
    factors, a biofilm's density) multiplies concentrations as they are by these.

    Parameters
    ----------
    model : CompiledModel
    weights : mapping of str to float
        Weight per species. A species of weight 0 is not converted.

    Returns
    -------
    weights : dict of str to float
        In the order given; a species already in ``g/m3`` keeps its weight exactly.
    unconverted : list of str
        As :func:`grams_per_m3_factors`.
    """
    counted = [name for name, weight in weights.items() if weight != 0.0]
    factors, unconverted = grams_per_m3_factors(model, counted)
    to_g = dict(zip(counted, factors, strict=True))
    return {name: w * to_g.get(name, 1.0) for name, w in weights.items()}, unconverted


def grams_per_m3(C: jnp.ndarray, model: CompiledModel) -> jnp.ndarray:
    """Concentrations ``C`` of ``model`` on a ``g/m3`` basis.

    Each species is scaled by its :func:`grams_per_m3_factors` factor, so a
    plant metric that weighs ``g/m3`` (the benchmark EQI weights, a ``g`` to
    ``kg`` load) reads the same physical stream whatever unit the model
    declares. A model already in ``g/m3`` gets ``C`` back unchanged (no
    multiply, so its numbers are bit-identical); a species whose unit is not a
    mass per volume keeps factor 1, as :func:`grams_per_m3_factors` says.

    Parameters
    ----------
    C : jnp.ndarray
        Concentrations, shape ``(..., n_species)``, in the model's units.
    model : CompiledModel
        The model of ``C``.

    Returns
    -------
    jnp.ndarray
        ``C`` in ``g/m3``, same shape.
    """
    factors, _ = grams_per_m3_factors(model, model.species)
    if all(f == 1.0 for f in factors):
        return C
    return C * jnp.asarray(factors)


def tss_concentration(C: jnp.ndarray, tss_vec: jnp.ndarray) -> jnp.ndarray:
    """Total suspended solids of a composition ``C`` given a TSS-weight vector.

    ``tss_vec`` is an ``(n_species,)`` vector carrying each species' COD->TSS
    contribution factor (0 for non-solids) -- build it with
    :func:`species_mask(model, tss_species, weight=tss_factor) <species_mask>`.
    The TSS is the weighted sum ``sum(tss_vec * C)`` over the last axis, so it
    vectorises over any leading (time / layer / batch) axes of ``C``. The single
    full-vector TSS form shared by the ideal separators and the effluent metrics.
    (The layered Takacs settler keeps a gather over its particulate indices in its
    per-layer hot loop -- the same weighted sum, restricted to the nonzero terms.)
    """
    return jnp.sum(tss_vec * C, axis=-1)


#: The largest ``alpha`` or ``beta`` taken for a factor rather than a percentage.
MOST_TRANSFER_FACTOR = 2.0


def check_not_negative(owner: str, **values) -> None:
    """Refuse a negative physical quantity (a flow, an area, a rate constant).

    Parameters
    ----------
    owner : str
        The unit or setting object, for the message.
    **values
        Each quantity by its setting's name: a number or an array of them. One
        not given (``None``) or written as an expression of time (whose value is
        clipped where it is read) is passed over.

    Raises
    ------
    ValueError
        Naming the owner and the setting.
    """
    for name, value in values.items():
        if value is None or isinstance(value, str):
            continue
        if np.any(np.asarray(value) < 0.0):
            raise ValueError(f"{owner}: {name} must be >= 0; got {value!r}")


def check_fraction(owner: str, most: float = 1.0, **values) -> None:
    """Refuse a fraction that cannot be one, as a percentage typed for it is not.

    Parameters
    ----------
    owner : str
        The unit or setting object, for the message.
    most : float
        The largest value possible: 1, or more for a ratio that can pass 1.
    **values
        Each fraction by its setting's name; ``None`` and an expression of time are
        passed over.

    Raises
    ------
    ValueError
        Naming the owner and the setting, and the fraction a percentage would be.
    """
    check_not_negative(owner, **values)
    for name, value in values.items():
        if value is None or isinstance(value, str) or float(value) <= most:
            continue
        hint = f" (for {value:g} %, give {value / 100:g})" if value <= 100.0 else ""
        raise ValueError(f"{owner}: {name} is a fraction, at most {most:g}; got {value!r}{hint}")


def check_positive(unit: str, name: str, value) -> None:
    """Refuse a size that is not a positive finite number (a volume, say).

    A zero or negative volume builds a unit whose mass balance divides by it,
    and a steady-state solve of such a plant does not end.

    Raises
    ------
    ValueError
        Naming the unit and the setting.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{unit}: {name} must be a positive number; got {value!r}") from None
    if not (v > 0.0 and v != float("inf")):
        raise ValueError(f"{unit}: {name} must be a positive number; got {value!r}")
