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
import numpy as np

from aquakin.core.jacobian_pattern import jacobian_pattern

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


def apply_translator(
    translator, C_source: jnp.ndarray, digester_pH=None, params_full=None, model_blocks=None
) -> jnp.ndarray:
    """Translate ``C_source``, giving a :class:`ParameterizedTranslator` the
    parameters of its two models.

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
        sweep) gives a parameterized translator its models' defaults.
    model_blocks : dict of str to (int, int), optional
        Each model's ``(start, size)`` block of ``params_full``, by model name; a
        model with no block gets its defaults.

    Returns
    -------
    jax.Array, shape (n_target_species,)
        The concentrations in the target model's ordering.
    """
    if params_full is None or not isinstance(translator, ParameterizedTranslator):
        return translator.translate(C_source, digester_pH=digester_pH)
    blocks = model_blocks or {}

    def block(model):
        found = blocks.get(model.name)
        if found is None:
            return None
        start, size = found
        return params_full[start : start + size]

    return translator.translate_with_parameters(
        C_source,
        block(translator.source_model),
        block(translator.target_model),
        digester_pH=digester_pH,
    )


def translator_coupling_pattern(translator):
    """Structural coupling of a translator: which target species each source
    species can influence, as a boolean ``(n_target, n_source)`` matrix.

    This is what lets a translator participate in the plant's colored-Jacobian
    sparsity pattern: a cross-model edge (ASM<->ADM) introduces couplings that
    live in the *translator*, not in either model, and that switch on and off with
    the influent (an interface's greedy nitrogen-budget allocation) and with the
    parameters of a :class:`ParameterizedTranslator` (whether biomass carries more
    nitrogen than the proteins it becomes).

    The pattern is **traced** from ``translate`` with the source state, the digester
    pH and the parameters unknown (:func:`~aquakin.core.jacobian_pattern.jacobian_pattern`):
    every branch is taken, no state is tried, and a guard inside the translator
    (``ASM1toADM1(strict=True)``) is never run. What cannot be traced exactly counts
    as coupled. A translator may **override** this with its own
    ``coupling_pattern()``.
    """
    override = getattr(translator, "coupling_pattern", None)
    if callable(override):
        return np.asarray(override(), dtype=bool)

    source, target = translator.source_model, translator.target_model
    # As the plant passes it: the pH to a translator that asks for it, else None.
    asks = any(getattr(translator, flag, False) for flag in ("needs_dest_pH", "needs_src_pH"))
    pH = jnp.asarray(7.0) if asks else None
    if isinstance(translator, ParameterizedTranslator):
        translate = translator.translate_with_parameters
        contents = (source.default_parameters(), target.default_parameters())
    else:
        translate, contents = translator.translate, ()
    traced = jacobian_pattern(
        lambda x, pH, contents: translate(x, *contents, digester_pH=pH),
        source.default_concentrations(),
        pH,
        contents,
    )
    return traced.pattern.reshape(target.n_species, source.n_species)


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
