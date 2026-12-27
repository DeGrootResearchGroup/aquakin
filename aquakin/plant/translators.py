"""State translators: convert a stream from one kinetic model to another.

For single-model plants like BSM1, every translator is the
:class:`IdentityTranslator`. The interface exists so that BSM2-style
plants — which use ASM1 in the activated-sludge tanks and ADM1 in the
anaerobic digester — can plug an ASM↔ADM mapping into the framework
without touching plant assembly code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax.numpy as jnp

from aquakin.plant.units import unit_model
from aquakin.utils.units import conversion_factor

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@runtime_checkable
class StateTranslator(Protocol):
    """Maps a concentration vector from one model's species ordering to
    another's. Must be AD-clean (used inside the plant RHS).

    Attributes
    ----------
    source_model : CompiledModel
        The kinetic model whose species ordering the input concentration
        vector follows.
    target_model : CompiledModel
        The kinetic model the output concentration vector is expressed
        in.
    """

    source_model: CompiledModel
    target_model: CompiledModel

    def translate(self, C_source: jnp.ndarray, digester_pH=None) -> jnp.ndarray:
        """Map ``C_source`` to the target model's species ordering.

        ``digester_pH`` optionally supplies the digester's instantaneous,
        state-derived pH for a translator whose mapping has a pH-dependent
        (charge-balance) term; a translator without one ignores it. The plant
        supplies it when the translator declares ``needs_dest_pH``.
        """
        ...


@runtime_checkable
class ParameterizedTranslator(Protocol):
    """A translator whose mapping reads parameters of the two models it connects.

    The plant calls :meth:`translate_with_parameters` with each model's block of
    the run's parameter vector, so a run, a calibration or a sensitivity that
    changes one of those parameters changes the mapping with it. The plain
    ``translate`` of such a translator uses the models' default parameters.
    (The ASM1 <-> ADM1 interfaces read their nitrogen contents this way.)

    Attributes
    ----------
    source_model, target_model : CompiledModel
        The models whose species orderings the input and output follow, and
        whose parameter vectors the mapping reads.
    """

    source_model: CompiledModel
    target_model: CompiledModel

    def translate_with_parameters(
        self, C_source: jnp.ndarray, source_params, target_params, digester_pH=None
    ) -> jnp.ndarray:
        """Map ``C_source`` with the source and target models' parameter vectors
        (``None`` for a model's defaults); ``digester_pH`` as for ``translate``."""
        ...


@runtime_checkable
class SourceModelTranslator(Protocol):
    """A translator that states the model it reads, whether or not it states the
    one it writes (a user's own may give either)."""

    source_model: CompiledModel


@runtime_checkable
class TargetModelTranslator(Protocol):
    """A translator that states the model it writes (:class:`SourceModelTranslator`)."""

    target_model: CompiledModel


@runtime_checkable
class ModelCheckedTranslator(Protocol):
    """A translator that can say whether it can read the models at its ends.

    A plant asks it before a solve, since a unit's model can be replaced after
    the connection was made.
    """

    def models_problem(self, source_model, target_model) -> str | None:
        """Why it cannot connect these two models, or ``None`` when it can."""
        ...


@runtime_checkable
class ScalarTranslator(Protocol):
    """A translator that also maps a stream's side-channel scalars.

    Most translators change only the concentrations and pass the scalars on as
    they are; one that models more of the interface (BSM2's ``ADM1toASM1``,
    whose heat exchangers return the digester effluent to the temperature the
    sludge had on the way in) implements :meth:`translate_scalars`.
    """

    def translate_scalars(self, scalars: dict) -> dict:
        """The scalars the translated stream carries, from the source's."""
        ...


def translated_scalars(translator, scalars) -> dict:
    """The side-channel scalars of a stream after ``translator``.

    Parameters
    ----------
    translator : StateTranslator
        The connection's translator.
    scalars : Mapping[str, jax.Array]
        The source stream's scalars.

    Returns
    -------
    Mapping[str, jax.Array]
        ``scalars`` unchanged, or what a :class:`ScalarTranslator` maps them to.
    """
    if isinstance(translator, ScalarTranslator):
        return translator.translate_scalars(dict(scalars))
    return scalars


def end_models(plant, conn) -> tuple:
    """The models at the two ends of a connection, as the plant runs them now.

    A translator holds the models it was built with. The plant's can have been
    replaced since: a model is edited by assigning a changed copy to its units.

    Parameters
    ----------
    plant : Plant
    conn : Connection

    Returns
    -------
    tuple of (CompiledModel or None, CompiledModel or None)
        The source's and the destination unit's. An influent's is the units'
        model of the same name where there is one: that model laid out the run's
        parameters, so the influent's own can only read them by name.
    """
    if conn.from_unit is None:
        own = plant.influents[conn.from_port].model
        running = (unit_model(unit) for unit in plant.units.values())
        named = (model for model in running if model is not None and model.name == own.name)
        source = next(named, own)
    else:
        source = unit_model(plant.units[conn.from_unit])
    return source, unit_model(plant.units[conn.to_unit])


def feed_model(plant, name: str) -> CompiledModel:
    """The model an influent's concentrations are in, as the plant runs it now.

    An influent keeps the model it was made with. Where its stream enters a unit
    as it is, with no translator, that unit's model is the one it is read by, so
    a changed copy assigned to the units is the feed's too: its nitrogen, say, is
    counted with the same contents on both sides of the inlet.

    Parameters
    ----------
    plant : Plant
    name : str
        The influent.

    Returns
    -------
    CompiledModel
    """
    own = plant.influents[name].model
    for conn in plant.connections:
        if conn.from_unit is None and conn.from_port == name:
            entered = unit_model(plant.units[conn.to_unit])
            as_it_is = passes_on_as_is(conn.translator)
            if as_it_is and entered is not None and list(entered.species) == list(own.species):
                return entered
    return own


def parameters_as(own: CompiledModel, run: CompiledModel, params) -> jnp.ndarray:
    """The parameters of ``run`` in the order and units of ``own``, by name.

    A parameter that ``run`` does not have keeps ``own``'s default, and so does
    one whose units in the two models measure different things.
    """
    if own is run:
        return params
    values = own.default_parameters()
    for name, i in own.param_index.items():
        j = run.param_index.get(name)
        if j is None:
            continue
        try:
            factor = conversion_factor(
                run.parameter_units.get(name, ""), own.parameter_units.get(name, "")
            )
        except ValueError:
            continue
        values = values.at[i].set(params[j] * (1.0 if factor is None else factor))
    return values


def apply_translator(
    translator,
    C_source: jnp.ndarray,
    digester_pH=None,
    params_full=None,
    model_blocks=None,
    ends: tuple = (None, None),
) -> jnp.ndarray:
    """Translate ``C_source``, giving a :class:`ParameterizedTranslator` the
    parameters of the models it connects.

    Parameters
    ----------
    translator : StateTranslator
        The connection's translator.
    C_source : jax.Array, shape (n_source_species,)
        The stream's concentrations in the source model's ordering.
    digester_pH : float or jax.Array, optional
        Passed through to the translator.
    params_full : jax.Array, optional
        The run's parameter vector. ``None`` (no run, as in the control-signal
        sweep) gives a parameterized translator the models' defaults.
    model_blocks : dict of str to (int, int), optional
        Each model's ``(start, size)`` block of ``params_full``, by model name; a
        model with no block gets its defaults.
    ends : tuple of CompiledModel, optional
        The models the connection runs between (:func:`end_models`), whose
        parameters are read by name; ``None`` for the translator's own.

    Returns
    -------
    jax.Array, shape (n_target_species,)
        The concentrations in the target model's ordering.
    """
    if not isinstance(translator, ParameterizedTranslator):
        return translator.translate(C_source, digester_pH=digester_pH)
    blocks = model_blocks or {}

    def parameters(own, run):
        run = own if run is None else run
        block = blocks.get(run.name)
        if params_full is None or block is None:
            return None if run is own else parameters_as(own, run, run.default_parameters())
        start, size = block
        return parameters_as(own, run, params_full[start : start + size])

    return translator.translate_with_parameters(
        C_source,
        parameters(translator.source_model, ends[0]),
        parameters(translator.target_model, ends[1]),
        digester_pH=digester_pH,
    )


def translator_coupling_pattern(translator, n_states: int = 96, seed: int = 0):
    """Structural coupling of a translator: which target species each source
    species can influence, as a boolean ``(n_target, n_source)`` matrix.

    This is what lets a translator participate in the plant's colored-Jacobian
    sparsity pattern (issue #388): a cross-model edge (ASM<->ADM) introduces
    couplings that live in the *translator*, not in either model, and that are
    regime-dependent (an interface's greedy nitrogen-budget allocation switches
    branches with the influent), so a numerical probe at one operating point
    misses the branches that activate at another. The branches also switch with
    the parameters of a :class:`ParameterizedTranslator` (whether biomass carries
    more nitrogen than the proteins it becomes), so such a translator is also
    probed over a spread of its models' parameters, and the pattern is the union.

    The pattern is derived by **forward-AD of ``translate`` unioned over many
    diverse source states** (each component scaled over a wide multiplicative
    range), so every min/max allocation branch is exercised and the result is a
    structural superset, not a single-state snapshot. The map is small and cheap,
    so a far denser sample than a stiff plant solve could afford is used. A
    translator may **override** this by defining its own ``coupling_pattern()``
    method -- e.g. a declarative translator built from per-species expressions
    could emit its pattern exactly from that declaration. This is the extension
    point that lets a user add a custom cross-model translator and have it work
    with the colored solver automatically.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    override = getattr(translator, "coupling_pattern", None)
    if callable(override):
        return np.asarray(override(), dtype=bool)

    src = translator.source_model
    n_src = src.n_species
    n_tgt = translator.target_model.n_species
    base = np.maximum(np.abs(np.asarray(src.default_concentrations())), 1e-3)
    rng = np.random.default_rng(seed)
    P = np.zeros((n_tgt, n_src), dtype=bool)
    # fixed representative pH for the (value-independent) coupling structure
    fj = jax.jit(lambda c: jax.jacfwd(lambda x: translator.translate(x, 7.0))(c))
    for _ in range(n_states):
        c = jnp.asarray(base * 10.0 ** rng.uniform(-2.0, 2.0, size=n_src))
        P |= np.abs(np.asarray(fj(c))) > 0.0
    if isinstance(translator, ParameterizedTranslator):
        p_src = np.asarray(src.default_parameters())
        p_tgt = np.asarray(translator.target_model.default_parameters())
        fjp = jax.jit(
            lambda c, ps, pt: jax.jacfwd(
                lambda x: translator.translate_with_parameters(x, ps, pt, digester_pH=7.0)
            )(c)
        )
        for _ in range(n_states):
            c = jnp.asarray(base * 10.0 ** rng.uniform(-2.0, 2.0, size=n_src))
            ps = jnp.asarray(p_src * 10.0 ** rng.uniform(-0.5, 0.5, size=p_src.size))
            pt = jnp.asarray(p_tgt * 10.0 ** rng.uniform(-0.5, 0.5, size=p_tgt.size))
            P |= np.abs(np.asarray(fjp(c, ps, pt))) > 0.0
    return P


class IdentityTranslator:
    """Pass-through translator for when source and target models are the
    same — the only kind of translator BSM1 needs.

    The plant inserts one of these automatically on any connection whose
    source and target units share a model reference, so users don't
    normally need to instantiate it directly.
    """

    def __init__(self, model: CompiledModel) -> None:
        self.source_model = model
        self.target_model = model

    def translate(self, C_source: jnp.ndarray, digester_pH=None) -> jnp.ndarray:
        return C_source

    def coupling_pattern(self):
        """The identity map couples each species only to itself."""
        import numpy as np

        return np.eye(self.source_model.n_species, dtype=bool)


def passes_on_as_is(translator) -> bool:
    """Whether a connection's stream arrives as it left.

    Only the class itself does: a user's translator can be built on
    :class:`IdentityTranslator` and map the species in its own ``translate``.
    """
    return type(translator) is IdentityTranslator


class UnitScalingTranslator:
    """Translator between two models with the same species in different units.

    Each species is multiplied by the factor from the unit the source model
    declares for it to the unit the target model declares (``kgCOD/m3`` to
    ``g_COD/m3`` is 1000). :meth:`Plant.connect` and :meth:`Plant.add_influent`
    insert one automatically when the two ends' models list the same species in
    the same order but declare some of them in different units; build one
    yourself only to pass it as ``translator=``.

    Parameters
    ----------
    source_model, target_model : CompiledModel
        Models with identical species lists.

    Raises
    ------
    ValueError
        If the species lists differ, or a species' two units cannot be
        compared: one measures another quantity (moles against grams, g N
        against g COD), or one is unreadable while the other differs from it.

    Examples
    --------
    >>> units = {**asm1.species_units, "XS": "kgCOD/m3"}
    >>> asm1_kg = dataclasses.replace(asm1, species_units=units)
    >>> C_g = UnitScalingTranslator(asm1_kg, asm1).translate(C_kg)  # XS x 1000
    """

    def __init__(self, source_model: CompiledModel, target_model: CompiledModel) -> None:
        self.source_model = source_model
        self.target_model = target_model
        self._scale = unit_scaling(source_model, target_model)

    def translate(self, C_source: jnp.ndarray, digester_pH=None) -> jnp.ndarray:
        """``C_source`` in the target model's units."""
        if self._scale is None:
            return C_source
        return C_source * self._scale

    def coupling_pattern(self):
        """Each species maps only to itself."""
        import numpy as np

        return np.eye(self.source_model.n_species, dtype=bool)


def unit_scaling(source_model: CompiledModel, target_model: CompiledModel):
    """Per-species factors from ``source_model``'s units to ``target_model``'s.

    Returns ``None`` when every factor is exactly 1, else a ``(n_species,)``
    array. Raises ``ValueError`` when the species lists differ or a pair of
    units cannot be compared (see :class:`UnitScalingTranslator`).
    """
    from aquakin.utils.units import conversion_factor

    species = list(source_model.species)
    if species != list(target_model.species):
        raise ValueError(
            f"models '{source_model.name}' and '{target_model.name}' do not list the "
            f"same species in the same order, so their units cannot be matched "
            f"species by species."
        )
    factors = []
    for sp in species:
        src = source_model.species_units.get(sp, "")
        dst = target_model.species_units.get(sp, "")
        if src.strip() == dst.strip():
            factors.append(1.0)
            continue
        try:
            factor = conversion_factor(src, dst)
        except ValueError as exc:
            raise ValueError(f"species '{sp}': {exc}") from None
        if factor is None:
            raise ValueError(
                f"species '{sp}' is in '{src}' in model '{source_model.name}' and "
                f"'{dst}' in model '{target_model.name}', and one of the two cannot "
                f"be read, so the factor between them is unknown."
            )
        factors.append(float(factor))
    if all(f == 1.0 for f in factors):
        return None
    return jnp.asarray(factors)
