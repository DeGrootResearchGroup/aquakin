"""What a stream or a tank holds, read in fixed units: TSS, COD, BOD, TKN, ...

A reading is a weighted sum of a model's species, and the weights carry the units:
grams per cubic metre of what is read, per unit of each species as its model
declares it (:func:`reading_weights`). So a reading takes concentrations as they
are, with the model they belong to, and nobody converts anything first. The effluent
metrics, the sludge figures and the evaluation read streams this way, and the
composition weights are the ones a measured channel uses
(:mod:`aquakin.plant.measures`).

``TSS`` is the solids themselves, on the clarifiers' basis
(:func:`~aquakin.plant._constants.tss_weights`), also in a model that tracks its
suspended solids as a state; the measured ``TSS`` channel reads that state.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.model import CompiledModel
from aquakin.plant._constants import cod_content, model_tss_grams
from aquakin.plant.measures import composition_weights
from aquakin.utils.composition import unit_scale
from aquakin.utils.unit_convert import conversion_factor

#: BOD₅ as a fraction of the biodegradable COD of a treated effluent (Copp 2002).
BOD5_EFFLUENT_FACTOR = 0.25
#: BOD₅ as a fraction of the biodegradable COD of raw sewage: the BSM2 bypass's
#: and an influent load's.
BOD5_RAW_FACTOR = 0.65

#: The readings, each with its unit.
READING_UNITS = {
    "TSS": "g_TSS/m3",
    "COD": "g_COD/m3",
    "BOD": "g/m3",
    "TKN": "g_N/m3",
    "NOx": "g_N/m3",
    "TN": "g_N/m3",
    "TP": "g_P/m3",
}

# The ASM1 species whose nitrogen a model named like ASM1, but without a
# composition, is read by: the standard contents, or its own parameter of the name.
ASM1_NITROGEN = {
    "SNH": 1.0,
    "SND": 1.0,
    "XND": 1.0,
    "XB_H": ("i_XB", 0.086),
    "XB_A": ("i_XB", 0.086),
    "XP": ("i_XP", 0.06),
    "XI": ("i_XP", 0.06),
}


def reading_weights(model: CompiledModel, name: str, params=None) -> np.ndarray:
    """The weights of a composition reading or of the biodegradable COD.

    Parameters
    ----------
    model : CompiledModel
    name : str
        ``"COD"``, ``"TKN"``, ``"NOx"``, ``"TN"``, ``"TP"``, or ``"BODu"`` for the
        biodegradable COD a BOD₅ is a fraction of.
    params : array-like, optional
        The model parameters the contents are read at; the defaults if omitted.

    Returns
    -------
    np.ndarray
        ``g/m3`` per unit of each species as declared, shape ``(n_species,)``.

    Raises
    ------
    KeyError
        If the model has no composition to read a nutrient from, or nothing it
        carries counts.
    ValueError
        If the model does not say which of its species carry COD, or its
        stoichiometry does not determine a species' biodegradable share.
    """
    if name == "BODu":
        return _biodegradable_weights(model, params)
    if name == "COD" and not model.composition(params=params):
        return cod_weights(model, params)
    try:
        weights = composition_weights(model, name, params)
    except KeyError:
        if name != "TKN" or not set(ASM1_NITROGEN) <= set(model.species):
            raise
        weights = _asm1_nitrogen(model, params)
    if not np.any(weights):
        raise KeyError(f"model '{model.name}' carries nothing measured as {name}")
    return weights


def shared_parameters(model: CompiledModel, source: CompiledModel, params) -> ArrayLike:
    """``model``'s parameters, with those ``source`` has too at its values.

    A feed may belong to another model than the tank it enters, or to the same one
    in other units, and a run sets the tank's parameters. A parameter of the same
    name counts as the same when its units measure one quantity, and is converted.

    Parameters
    ----------
    model : CompiledModel
        The model the parameters are for; one ``source`` lacks keeps its default.
    source : CompiledModel
    params : array-like
        ``source``'s parameters, shape ``(source.n_params,)``.

    Returns
    -------
    array-like
        Shape ``(model.n_params,)``; ``params`` itself when the models are one.
    """
    if model is source:
        return params
    values = np.array(model.default_parameters())
    for name in model.param_index.keys() & source.param_index.keys():
        ours, theirs = (m.parameter_units.get(name, "") for m in (model, source))
        try:
            factor = 1.0 if ours == theirs else conversion_factor(theirs, ours)
        except ValueError:  # another quantity under the same name
            continue
        if factor is not None:
            values[model.param_index[name]] = factor * params[source.param_index[name]]
    return values


def cod_weights(model: CompiledModel, params=None) -> np.ndarray:
    """COD (``g/m3``) per unit of each species, dissolved and headspace gases
    included (:func:`~aquakin.plant._constants.cod_content`), which the ``COD``
    reading leaves out as a COD test does."""
    weights = np.zeros(model.n_species)
    for species, content in cod_content(model, params).items():
        weights[model.species_index[species]] = content * unit_scale(model, species)
    return weights


def _asm1_nitrogen(model: CompiledModel, params) -> np.ndarray:
    values = model.default_parameters() if params is None else params
    weights = np.zeros(model.n_species)
    for species, content in ASM1_NITROGEN.items():
        if isinstance(content, tuple):
            name, standard = content
            at = model.param_index.get(name)
            content = standard if at is None else float(values[at])
        weights[model.species_index[species]] = content * unit_scale(model, species)
    return weights


def _biodegradable_weights(model: CompiledModel, params=None) -> np.ndarray:
    """The biodegradable COD (``g/m3``) per unit of each species.

    A COD-bearing species that no reaction consumes is inert (``SI``, ``XI``,
    ``XP``). Every other one is biodegradable, less the share of its COD that
    the reactions consuming it turn into inert COD -- the inert fraction a
    decaying biomass leaves (``f_P`` in ASM1, ``fXI`` in ASM2d and ASM3) or
    that hydrolysis releases (``fSI``) -- read from the stoichiometry at
    ``params``. This is the generalization of the Copp (2002) BOD weights
    ``SS + XS + (1 - f_P)(XB_H + XB_A)``.

    Raises
    ------
    ValueError
        If the reactions consuming a species leave different inert fractions,
        so its biodegradable share is not one number.
    """
    cod = cod_weights(model, params)
    # g COD of each species a unit of each reaction makes.
    made = cod * np.asarray(
        model.compute_stoich(model.default_parameters() if params is None else params)
    )
    carries = cod > 0.0
    degradable = carries & np.any(made < 0.0, axis=0)
    weights = np.zeros(model.n_species)
    for j in np.flatnonzero(degradable):
        ratios = []
        for row in made[made[:, j] < 0.0]:
            consumed = -sum(row[degradable & (row < 0.0)])
            ratios.append(sum(row[carries & ~degradable]) / consumed)
        if max(ratios) - min(ratios) > 1e-9:
            raise ValueError(
                f"model '{model.name}': the reactions consuming {model.species[j]} leave "
                'different inert fractions, so its BOD cannot be determined; use substrate="COD" '
                "(derived_COD) instead."
            )
        weights[j] = (1.0 - ratios[0]) * cod[j]
    return weights


def weighted_sum(C, weights: np.ndarray) -> jnp.ndarray:
    """``C @ weights``, the species of one weight summed before they are weighed.

    The largest weight comes first, so ASM1's TKN and BOD are evaluated in the
    order of the benchmark's own expressions and come out bit for bit the same.

    Parameters
    ----------
    C : array-like
        Concentrations, shape ``(..., n_species)``.
    weights : np.ndarray
        Shape ``(n_species,)``.

    Returns
    -------
    jnp.ndarray
        Shape ``(...)``.
    """
    C = jnp.asarray(C)
    total = jnp.zeros(C.shape[:-1])
    for k, weight in enumerate(sorted({float(w) for w in weights if w}, reverse=True)):
        group = jnp.sum(C[..., np.flatnonzero(weights == weight)], axis=-1)
        term = group if weight == 1.0 else weight * group
        total = term if k == 0 else total + term
    return total


def reading(
    C, model: CompiledModel, name: str, *, params=None, bod_factor: float = BOD5_EFFLUENT_FACTOR
) -> jnp.ndarray:
    """What concentrations ``C`` of ``model`` hold of ``name``, in ``g/m3``.

    Parameters
    ----------
    C : array-like
        Concentrations in the model's own units, shape ``(..., n_species)``.
    model : CompiledModel
        The model ``C`` belongs to.
    name : str
        One of :data:`READING_UNITS`.
    params : array-like, optional
        The model parameters the contents are read at; the defaults if omitted.
    bod_factor : float, optional
        For ``"BOD"``, BOD₅ per unit of biodegradable COD:
        :data:`BOD5_EFFLUENT_FACTOR` (the default) or :data:`BOD5_RAW_FACTOR`.

    Returns
    -------
    jnp.ndarray
        Shape ``(...)``, in the unit :data:`READING_UNITS` gives.

    Raises
    ------
    KeyError
        If ``name`` is not a reading, or the model carries none of it.
    ValueError
        If the model does not determine it (its TSS, COD or BOD).

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.plant.readings import reading
    >>> model = aquakin.load_model("asm1")
    >>> float(reading(model.concentrations({"XB_H": 100.0}, base="zero"), model, "TKN"))
    8.6
    """
    if name not in READING_UNITS:
        raise KeyError(f"'{name}' is not a reading; one of {tuple(READING_UNITS)}")
    if name == "TSS":
        return model_tss_grams(C, model)
    if name == "BOD":
        return bod_factor * weighted_sum(C, reading_weights(model, "BODu", params))
    return weighted_sum(C, reading_weights(model, name, params))
