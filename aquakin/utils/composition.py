"""Per-species composition tables (COD / N / P / C content).

A *composition table* maps each species to its content of a conserved quantity
per unit of the species' own measure -- ``{"COD": 1.0}`` for an organic (1 g COD
per g COD), ``{"COD": -1.0}`` for dissolved oxygen (an electron acceptor, i.e.
negative COD), ``{"N": 1.0}`` for ammonia-N, and so on. These are the vectors a
conservation check dots against the stoichiometry
(:mod:`aquakin.utils.balance`) and that a results-level balance
(:meth:`aquakin.plant.Plant.mass_balance`) dots against concentrations.

A model declares its table in its file (``species[].composition``), as numbers
or expressions of its own parameters, so a calibrated N or P fraction flows
straight through. ADM1's table is still built here, from its ``N_*`` and
``C_*`` parameters, because its contents are in kg COD, kmol N and kmol C. A model file that
declares none but has a shipped model's species (a study snapshot's flattened
copy written before the shipped models declared theirs) uses that model's
table, evaluated with its own parameters. :func:`canonical_content` folds in
the unit conversion (kg COD -> g COD, kmol N -> g N, kmol C -> g C) so a balance can sum
inventories across models of different units (the ASM water line in g/m³,
the ADM digester in kg/m³ and kmol/m³) on one canonical g basis.
"""

from __future__ import annotations

import json
import warnings
from functools import cache

import numpy as np

from aquakin.core.declared_composition import DeclaredComposition, compile_composition_table
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.utils.unit_convert import conversion_factor

# species name -> {component -> content per unit of the species' own measure}
Composition = dict[str, dict[str, float]]


def _p(net: CompiledModel, name: str, default: float = 0.0, params=None) -> float:
    """A model parameter value by name, or ``default`` if it has no such
    parameter (so one table serves a family with different parameter sets).

    ``params`` (a parameter vector) overrides the model defaults -- so a
    composition tracks the *calibrated / run* fractions (e.g. a BSM2 i_XB) rather
    than the YAML defaults."""
    if name in net.param_index:
        vec = net.default_parameters() if params is None else params
        return float(vec[net.param_index[name]])
    return default


# Recognised ADM1 species that carry no conserved quantity of the table (the
# strong ions, charge only): these legitimately map to ``{}``. A species that is
# neither a carrier nor in this set fell through unrecognised -- see
# ``_warn_unmapped``.
_ADM1_NO_CONTENT = {"S_cat", "S_an"}


def _warn_unmapped(net: CompiledModel, unmapped: list[str]) -> None:
    """Warn that ``unmapped`` species got no composition content.

    The ADM1 table assigns an unrecognised species zero COD / N, which silently
    treats it as inert mass -- so a conservation check would validate the
    stoichiometry against wrong reference data. Flag it loudly instead of
    inventing content."""
    warnings.warn(
        f"Model {net.name!r}: species {sorted(unmapped)} are not recognised by "
        f"the shipped ADM1 composition table, so they were assigned no "
        f"COD/N/C content. A conservation check would then treat them as inert "
        f"mass and could mask a real imbalance. Declare a `composition:` block "
        f"for every species (or confirm they carry no conserved quantity).",
        stacklevel=3,
    )


# --- ADM1 (BSM2 form) --------------------------------------------------------
# COD carriers (all kg COD / m³) besides the biomass (read from the
# ``populations:`` block): substrates, the four VFAs, H2, CH4, the soluble inert,
# the composite/particulates, and the H2/CH4 gas headspace.
_ADM1_COD = {
    "S_su",
    "S_aa",
    "S_fa",
    "S_va",
    "S_bu",
    "S_pro",
    "S_ac",
    "S_h2",
    "S_ch4",
    "S_I",
    "X_c",
    "X_ch",
    "X_pr",
    "X_li",
    "X_I",
    "S_gas_h2",
    "S_gas_ch4",
}


# Carbon content of each organic species, by the parameter that holds it
# (kmol C / kg COD); the biomass species take ``C_bac``. H2 carries none.
_ADM1_CARBON = {
    "S_su": "C_su",
    "S_aa": "C_aa",
    "S_fa": "C_fa",
    "S_va": "C_va",
    "S_bu": "C_bu",
    "S_pro": "C_pro",
    "S_ac": "C_ac",
    "S_ch4": "C_ch4",
    "S_gas_ch4": "C_ch4",
    "S_I": "C_sI",
    "X_c": "C_xc",
    "X_ch": "C_ch",
    "X_pr": "C_pr",
    "X_li": "C_li",
    "X_I": "C_xI",
}
# Inorganic carbon, liquid and headspace, is measured in kmol C / m³ itself.
_ADM1_INORGANIC_CARBON = {"S_IC", "S_gas_co2"}


def _adm1_composition(net: CompiledModel, params=None) -> Composition:
    """COD / N / C content for ADM1 (BSM2 form), in the species' native measure.

    N is ``S_IN``'s own kmol N / m³, else the model's ``N_*`` fractions in
    kmol N / kg COD; C is ``S_IC`` and ``S_gas_co2``'s own kmol C / m³, else the
    model's ``C_*`` fractions in kmol C / kg COD (biomass ``C_bac``). Both are
    converted to the canonical g basis by :func:`canonical_content`. ADM1
    tracks no phosphorus."""
    N_aa, N_bac = _p(net, "N_aa", params=params), _p(net, "N_bac", params=params)
    N_I, N_xc = _p(net, "N_I", params=params), _p(net, "N_xc", params=params)
    C_bac = _p(net, "C_bac", params=params)

    biomass = {pop.biomass for pop in net.populations}
    comp: Composition = {}
    unmapped: list[str] = []
    for sp in net.species:
        c: dict[str, float] = {}
        recognized = sp in _ADM1_COD or sp in biomass
        if recognized:
            c = {"COD": 1.0}
        if sp in biomass:
            c["N"] = N_bac
            c["C"] = C_bac
        elif sp in ("S_aa", "X_pr"):
            c["N"] = N_aa
        elif sp in ("S_I", "X_I"):
            c["N"] = N_I
        elif sp == "X_c":
            c["N"] = N_xc
        elif sp == "S_IN":
            c["N"] = 1.0
            recognized = True
        elif sp in _ADM1_INORGANIC_CARBON:
            c["C"] = 1.0
            recognized = True
        if sp in _ADM1_CARBON:
            c["C"] = _p(net, _ADM1_CARBON[sp], params=params)
        if not recognized and sp not in _ADM1_NO_CONTENT:
            unmapped.append(sp)
        comp[sp] = {k: v for k, v in c.items() if v != 0.0}
    if unmapped:
        _warn_unmapped(net, unmapped)
    return comp


# The shipped tables still built in code, by model name.
_CODE_TABLES = {"adm1": _adm1_composition}

# Conversion of one unit of a model's content *ratio* into canonical grams of
# the component -- i.e. the gram value of the ratio's numerator unit. It is a
# property of the model's content convention, not of the per-species
# concentration unit: the currency in the species' concentration (g COD, kg COD)
# cancels with the per-currency in the content (the ASM ``g N / g COD`` and the
# ADM ``kmol N / kg COD`` are both *per the species' own COD*), so only the
# numerator's unit converts. The ASM family states grams (factor 1); ADM1 states
# kg COD (×1000), kmol N (×14000 = 14 g/mol × 1000) and kmol C (×12000).
_CONTENT_FACTOR = {
    "adm1": {"COD": 1000.0, "N": 14000.0, "P": 1000.0, "C": 12000.0},
}
_GRAMS = {"COD": 1.0, "N": 1.0, "P": 1.0}


def composition_table(
    model: CompiledModel, *, electron_acceptor_cod: bool = True, params=None
) -> Composition:
    """The COD / N / P composition table of a model.

    The model's declared ``species[].composition``, evaluated at ``params``.
    For a model that declares none: ADM1's table, built from its ``N_*``
    and ``C_*`` parameters; or, for a model file with a shipped model's species (see
    :func:`composition_base`), that model's table evaluated with this model's
    parameters.

    Parameters
    ----------
    model : CompiledModel
    electron_acceptor_cod : bool, optional
        If ``True`` (default) every declared COD is kept: oxidized nitrogen
        carries its NH₄-referenced electron-equivalent COD, the convention under
        which the stoichiometry conserves COD (use this for
        :func:`aquakin.check_conservation`). If ``False``, the species declared
        ``excluded_from_lab_cod`` carry no COD (**lab COD**: a reported COD is
        then the organic oxygen demand an analyst measures), the right choice
        for reporting a results balance.
    params : array-like, optional
        The parameter vector the table is evaluated at, so it tracks a
        calibrated or run-specific composition (``i_XB``, ``iN_*``,
        ``N_bac``, ...); the defaults if omitted.

    Returns
    -------
    dict
        ``{species: {component: content}}`` in the species' native measure.
        Species with no COD / N / P content (alkalinity, TSS, metal hydroxide)
        map to an empty dict.

    Raises
    ------
    KeyError
        If the model has no table: it declares no composition and has no
        shipped base (pass an explicit composition to the
        :mod:`aquakin.utils.balance` / :meth:`Plant.mass_balance` functions).
    """
    declared = _declared_table(model)
    if isinstance(declared, str):
        return _CODE_TABLES[declared](model, params)
    p = model.default_parameters() if params is None else params
    return declared.evaluate(p, electron_acceptor_cod=electron_acceptor_cod)


def nitrogen_forms(model: CompiledModel) -> dict[str, str]:
    """What a nitrogen measurement takes each species for, as the model declares it.

    The species' ``nitrogen_form`` (``"oxidized"``: nitrate, nitrite;
    ``"gas"``: dissolved N2, N2O, NO; ``"kjeldahl"``: Kjeldahl nitrogen), read
    from the model's declared composition or the shipped one it borrows (see
    :func:`composition_table`). A species with none, and every species of a
    table built in code (ADM1's, which carries no oxidized nitrogen), is
    Kjeldahl nitrogen.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    dict
        ``{species: form}`` of the species that declare one.

    Raises
    ------
    KeyError
        If the model has no composition table (as :func:`composition_table`).
    """
    declared = _declared_table(model)
    return {} if isinstance(declared, str) else dict(declared.nitrogen_forms)


def _declared_table(model) -> DeclaredComposition | str:
    """The declared table a model's composition reads: its own, or its shipped
    base's compiled for its parameters; for a table built in code, the name it
    is built under in ``_CODE_TABLES``."""
    declared = model.declared_composition if isinstance(model, CompiledModel) else None
    if declared is not None:
        return declared
    base = composition_base(model)
    if base in _CODE_TABLES:
        return base
    if base is None:
        raise _no_table(model)
    return _borrowed(base, model)


def _no_table(model, why: str = "") -> KeyError:
    """The error for a model with no composition table; ``why`` adds a clause."""
    tables = sorted(_table_models())
    suffix = did_you_mean(model.name, tables)
    return KeyError(
        f"No shipped composition table for model '{model.name}'{why}. Tables: {tables}.{suffix}"
    )


@cache
def _table_models() -> frozenset[str]:
    """The shipped models with a composition table: those built in code and those
    whose file declares one, read without compiling them."""
    from aquakin.schema.loader import shipped_model_data, shipped_model_names

    declared = {
        name
        for name in shipped_model_names()
        if all("composition" in sp for sp in shipped_model_data(name).get("species", []))
    }
    return frozenset(declared | set(_CODE_TABLES))


def _borrowed(base: str, model: CompiledModel):
    """The shipped model ``base``'s declared table, compiled for ``model``'s parameters."""
    return _borrowed_for(base, tuple(sorted(model.param_index.items())))


@cache
def _borrowed_for(base: str, param_index: tuple):
    from aquakin.schema.loader import load_model

    shipped = load_model(base).declared_composition
    assert shipped is not None, "_table_models lists only shipped models with a table"
    return compile_composition_table(
        shipped.table,
        shipped.excluded_from_lab_cod,
        dict(param_index),
        nitrogen_forms=shipped.nitrogen_forms,
    )


def composition_base(model: CompiledModel) -> str | None:
    """The shipped model whose composition table and units ``model`` uses, or ``None``.

    A shipped model with a table is its own base (a model of the same name but
    other species has none). A model read from a file that
    ``extends:`` a shipped model (directly or through other files) with the same
    species list -- a parameter variant such as a 15 degC ASM1 -- has that
    model as its base, and so the base's content units (ADM1 states kg COD and
    kmol N); it inherits a declared table through the merge. The chain is the
    one the loader resolved and recorded on the model
    (:attr:`Source.bases <aquakin.core.provenance.Source.bases>`), so a file
    changed since the model was loaded does not change its base. A model file
    that extends nothing (a flattened copy) has as its base a shipped model with
    the same species list, when all such models share one table.

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    str or None
    """
    # One of the two sanctioned upward imports (see the layering test): only the
    # loader can give a shipped model's species list to compare against.
    from aquakin.schema.loader import load_model

    tables = _table_models()
    if model.name in tables:
        # Its own base only if it is that model's species list (a file model
        # may take a shipped name without being that model).
        same = list(load_model(model.name).species) == list(model.species)
        return model.name if same else None
    # Any object with a name may be asked for its table; only a loaded model has a source.
    source = model._aquakin_source if isinstance(model, CompiledModel) else None
    if source is None or source.kind != "file":
        return None
    for kind, base in source.bases:
        if kind == "shipped":
            same = base in tables and list(load_model(base).species) == list(model.species)
            return base if same else None
    return _base_by_species(model)


def _table_key(name: str):
    """What makes two shipped models' tables and units the same."""
    from aquakin.schema.loader import load_model

    declared = load_model(name).declared_composition
    table = (
        ("code", name)
        if declared is None
        else (
            json.dumps(declared.table, sort_keys=True),
            tuple(sorted(declared.excluded_from_lab_cod)),
            tuple(sorted(declared.nitrogen_forms.items())),
        )
    )
    return table, tuple(sorted(_CONTENT_FACTOR.get(name, {}).items()))


def _base_by_species(model: CompiledModel) -> str | None:
    """The shipped base of a model file that extends nothing (a study snapshot's
    flattened copy): a shipped model with the same species list, when every such
    model has the same table and units, so the choice cannot matter."""
    from aquakin.schema.loader import load_model

    matches = [
        name
        for name in sorted(_table_models())
        if list(load_model(name).species) == list(model.species)
    ]
    return matches[0] if len({_table_key(n) for n in matches}) == 1 else None


def canonical_content(
    model: CompiledModel,
    component: str,
    composition: Composition | None = None,
    *,
    electron_acceptor_cod: bool = True,
    params=None,
) -> np.ndarray:
    """Per-species canonical content vector for one component, shape ``(n_species,)``.

    Entry ``j`` is ``composition[species_j][component] × unit_factor`` -- the
    grams of ``component`` (COD / N / P / C) per cubic metre of bulk per unit of the
    species' native concentration. Dotting it with a concentration vector ``C``
    gives that volume's areal content in canonical g/m³, so inventories and
    fluxes are summable across models whose species use different units (the
    ASM water line in g/m³, the ADM digester in kg/m³ and kmol/m³). Each
    species is read in the unit the model declares for it: ASM1 with its
    biomass declared in ``kgCOD/m3`` gives a vector 1000 times larger in those
    entries, so ``vec @ C`` is the same content.

    Parameters
    ----------
    model : CompiledModel
    component : str
        ``"COD"``, ``"N"``, ``"P"``, or any other quantity the table carries
        (ADM1's ``"C"``).
    composition : dict, optional
        A table to use instead of the model's own (:meth:`CompiledModel.composition
        <aquakin.core.model.CompiledModel.composition>`: its declared
        ``composition:``, else the shipped :func:`composition_table`).
    electron_acceptor_cod : bool, optional
        The COD convention of the model's own table (``False`` selects lab COD;
        see :func:`composition_table`).
    params : array-like, optional
        The parameter vector the model's own table is evaluated at; the
        defaults if omitted.

    Raises
    ------
    KeyError
        If ``composition`` is not given and the model has no table: it declares
        no ``composition:`` and has no shipped table.
    ValueError
        If a species carrying ``component`` is declared in a unit of another
        quantity than the one its content is stated against (a mass where the
        content is per mole).
    """
    if composition is None:
        comp = model.composition(params=params, electron_acceptor_cod=electron_acceptor_cod)
        if not comp:
            raise _no_table(model, ", and it declares no `composition:` on its species")
    else:
        comp = composition
    base = composition_base(model)
    factor = _CONTENT_FACTOR.get(base or model.name, _GRAMS).get(component, 1.0)
    stated = _content_units(base)
    vec = np.zeros(model.n_species)
    for sp, content in comp.items():
        if sp in model.species_index and component in content:
            scale = _unit_scale(model, sp, stated.get(sp), bool(content[component]))
            value = content[component] * factor
            vec[model.species_index[sp]] = value if scale == 1.0 else value * scale
    return vec


def _content_units(base: str | None) -> dict:
    """The species units a shipped base's content is stated against, by species."""
    from aquakin.schema.loader import load_model

    return {} if base is None else dict(load_model(base).species_units)


def _unit_scale(model: CompiledModel, species: str, stated: str | None, carries: bool) -> float:
    """How many of the units ``species``'s content is stated against make one of
    the unit ``model`` declares it in.

    A content ratio is per the species' own currency (``g N / g COD``), so a
    species declared in ``kgCOD/m3`` holds 1000 times the content per unit of
    concentration that the ratio states per ``gCOD/m3``. The content is stated
    against the shipped base's unit for that species, or, for a model with no
    base, against ``g/m3`` (``mol/m3`` for an amount of substance). A blank or
    unreadable unit is taken to be that unit already.

    Raises
    ------
    ValueError
        If the species carries the component and its unit measures a quantity
        its content cannot be read against (a mass where the content is per
        mole, say).
    """
    declared = model.species_units.get(species, "")
    for reference in (stated,) if stated else ("g/m3", "mol/m3"):
        try:
            factor = conversion_factor(declared, reference)
        except ValueError:
            continue
        return 1.0 if factor is None else float(factor)
    if not carries:
        return 1.0
    against = repr(stated) if stated else "g/m3 or mol/m3"
    raise ValueError(
        f"model '{model.name}' declares {species} in {declared!r}, which its composition "
        f"content cannot be read against: the content is stated per {against}; declare "
        f"{species} in a unit of that quantity"
    )
