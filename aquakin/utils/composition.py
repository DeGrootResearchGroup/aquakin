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
straight through. A content is in grams of the quantity per gram (or per mole)
of the species' own measure, so ADM1's biomass in kg COD/m³ carries
``14 * N_bac`` g N per g COD. A model file that declares none but has a shipped
model's species (a study snapshot's flattened copy written before the shipped
models declared theirs) uses that model's table, evaluated with its own
parameters. :func:`canonical_content` folds in each species' declared unit
(kg COD/m³ -> g COD/m³, kmol N/m³ -> mol N/m³) so a balance can sum inventories
across models of different units (the ASM water line in g/m³, the ADM digester
in kg/m³ and kmol/m³) on one canonical g basis.
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np

from aquakin.core.declared_composition import DeclaredComposition, compile_composition_table
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.utils.unit_convert import concentration_scale, conversion_factor

# species name -> {component -> content per unit of the species' own measure}
Composition = dict[str, dict[str, float]]


def composition_table(
    model: CompiledModel, *, electron_acceptor_cod: bool = True, params=None
) -> Composition:
    """The COD / N / P composition table of a model.

    The model's declared ``species[].composition``, evaluated at ``params``.
    For a model file that declares none but has a shipped model's species (see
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
    p = model.default_parameters() if params is None else params
    return declared.evaluate(p, electron_acceptor_cod=electron_acceptor_cod)


def nitrogen_forms(model: CompiledModel) -> dict[str, str]:
    """What a nitrogen measurement takes each species for, as the model declares it.

    The species' ``nitrogen_form`` (``"oxidized"``: nitrate, nitrite;
    ``"gas"``: dissolved N2, N2O, NO; ``"kjeldahl"``: Kjeldahl nitrogen), read
    from the model's declared composition or the shipped one it borrows (see
    :func:`composition_table`). A species with none is Kjeldahl nitrogen.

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
    return dict(_declared_table(model).nitrogen_forms)


def dissolved_gases(model: CompiledModel) -> frozenset[str]:
    """The species a model declares ``dissolved_gas``: gases dissolved in the liquid.

    A sample loses them before it is analyzed, so a measured COD leaves them
    out. Read from the model's declared composition or the shipped one it
    borrows (see :func:`composition_table`).

    Parameters
    ----------
    model : CompiledModel

    Returns
    -------
    frozenset of str

    Raises
    ------
    KeyError
        If the model has no composition table (as :func:`composition_table`).
    """
    return _declared_table(model).dissolved_gases


def _declared_table(model) -> DeclaredComposition:
    """The declared table a model's composition reads: its own, or its shipped
    base's compiled for its parameters."""
    declared = model.declared_composition if isinstance(model, CompiledModel) else None
    if declared is not None:
        return declared
    base = composition_base(model)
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
    """The shipped models whose file declares a composition table, read without
    compiling them."""
    from aquakin.schema.loader import shipped_model_data, shipped_model_names

    declared = {
        name
        for name in shipped_model_names()
        if all("composition" in sp for sp in shipped_model_data(name).get("species", []))
    }
    return frozenset(declared)


def _borrowed(base: str, model: CompiledModel):
    """The shipped model ``base``'s declared table, compiled for ``model``'s
    parameters, each content read in the units ``model`` declares
    (:func:`~aquakin.core.declared_composition.content_unit_factor`)."""
    return _borrowed_for(
        base,
        tuple(sorted(model.param_index.items())),
        tuple(sorted(model.species_units.items())),
        tuple(sorted(model.parameter_units.items())),
    )


@cache
def _borrowed_for(base: str, param_index: tuple, species_units: tuple, parameter_units: tuple):
    from aquakin.schema.loader import load_model

    shipped = load_model(base).declared_composition
    assert shipped is not None, "_table_models lists only shipped models with a table"
    return compile_composition_table(
        shipped.table,
        shipped.excluded_from_lab_cod,
        dict(param_index),
        nitrogen_forms=shipped.nitrogen_forms,
        dissolved_gases=shipped.dissolved_gases,
        species_units=dict(species_units),
        parameter_units=dict(parameter_units),
    )


def composition_base(model: CompiledModel) -> str | None:
    """The shipped model whose composition table ``model`` uses, or ``None``.

    A shipped model with a table is its own base (a model of the same name but
    other species has none). A model read from a file that
    ``extends:`` a shipped model (directly or through other files) with the same
    species list -- a parameter variant such as a 15 degC ASM1 -- has that
    model as its base; it inherits a declared table through the merge. The chain is the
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
    """What makes two shipped models' tables the same."""
    from aquakin.schema.loader import load_model

    declared = load_model(name).declared_composition
    assert declared is not None, "_table_models lists only shipped models with a table"
    return (
        json.dumps(declared.table, sort_keys=True),
        tuple(sorted(declared.excluded_from_lab_cod)),
        tuple(sorted(declared.nitrogen_forms.items())),
        tuple(sorted(declared.dissolved_gases)),
    )


def _base_by_species(model: CompiledModel) -> str | None:
    """The shipped base of a model file that extends nothing (a study snapshot's
    flattened copy): a shipped model with the same species list, when every such
    model has the same table, so the choice cannot matter."""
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
        If a species carrying ``component`` is declared in a unit that is neither
        a mass nor an amount of substance per volume.
    """
    if composition is None:
        comp = model.composition(params=params, electron_acceptor_cod=electron_acceptor_cod)
        if not comp:
            raise _no_table(model, ", and it declares no `composition:` on its species")
    else:
        comp = composition
    stated = _content_units(composition_base(model))
    vec = np.zeros(model.n_species)
    for sp, content in comp.items():
        if sp in model.species_index and component in content:
            scale = unit_scale(model, sp, stated.get(sp), bool(content[component]))
            value = content[component]
            vec[model.species_index[sp]] = value if scale == 1.0 else value * scale
    return vec


def _content_units(base: str | None) -> dict:
    """The species units a shipped base's content is written for, by species."""
    from aquakin.schema.loader import load_model

    return {} if base is None else dict(load_model(base).species_units)


def unit_scale(
    model: CompiledModel, species: str, stated: str | None = None, carries: bool = True
) -> float:
    """How many ``g/m3`` (or ``mol/m3``, for an amount of substance) make one of
    the unit ``model`` declares ``species`` in.

    A content is in grams per gram (or per mole) of the species' own measure
    (``g N / g COD``), so a species declared in ``kgCOD/m3`` holds 1000 times
    the content per unit of concentration. A blank or unreadable unit is taken
    to be ``g/m3`` already. ``stated`` is the unit the content was written for
    (the shipped base's unit for the species), checked only: a species
    redeclared in another quantity (grams where the content is per mole) would
    read its content with the wrong reference.

    Raises
    ------
    ValueError
        If the species carries the component and its unit is neither a mass nor
        an amount of substance per volume, or measures another quantity than
        ``stated``.
    """
    if stated and carries:
        try:
            conversion_factor(model.species_units.get(species, ""), stated)
        except ValueError:
            raise _unreadable(model, species, repr(stated)) from None
    try:
        scale = concentration_scale(model.species_units.get(species, ""))
    except ValueError:
        if not carries:
            return 1.0
        raise _unreadable(model, species, "g/m3 or mol/m3") from None
    return 1.0 if scale is None else scale[1]


def _unreadable(model: CompiledModel, species: str, against: str) -> ValueError:
    """The error for a species whose unit its content cannot be read against."""
    declared = model.species_units.get(species, "")
    return ValueError(
        f"model '{model.name}' declares {species} in {declared!r}, which its composition "
        f"content cannot be read against: the content is stated per {against}; declare "
        f"{species} in a unit of that quantity"
    )
