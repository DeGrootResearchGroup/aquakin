"""The typed pieces :func:`~aquakin.core.model.compile_model` assembles a
:class:`~aquakin.core.model.CompiledModel` from.

``compile_model`` builds groups of fields in separate steps and unpacks each
into ``CompiledModel(...)``. Each group is a :class:`typing.TypedDict` naming
its fields' types, so a type checker sees each value's own type rather than a
union of all of them; at run time a group is a plain ``dict``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict

from aquakin.core.units import prettify_units

if TYPE_CHECKING:  # pragma: no cover
    import jax.numpy as jnp

    from aquakin.core.nodes import ASTNode, RateCallable


class ReactionFields(TypedDict):
    """The :class:`CompiledModel` fields :func:`_reaction_fields` returns."""

    stoich_matrix: jnp.ndarray
    reaction_names: list[str]
    rate_callables: list[RateCallable]
    rate_asts: list[ASTNode]
    stoich_dynamic: list[tuple[int, int, Callable]]
    _stoich_dynamic_rows: jnp.ndarray | None
    _stoich_dynamic_cols: jnp.ndarray | None


class MetadataFields(TypedDict):
    """The :class:`CompiledModel` fields :func:`_metadata_fields` returns."""

    name: str
    description: str
    references: list[str]
    species_units: dict[str, str]
    species_descriptions: dict[str, str]
    conditions_required: list[str]
    _condition_defaults: dict[str, float]
    condition_units: dict[str, str]
    units_acknowledged: dict[str, str]


def metadata_fields(spec) -> MetadataFields:
    """The ``CompiledModel`` fields that describe the model rather than compute
    with it: its name and references, the species' units and descriptions, and
    the declared conditions with their defaults and units."""
    return MetadataFields(
        name=spec.model.name,
        description=spec.model.description or "",
        references=list(spec.model.references or []),
        # Units are prettified for display (plain-ASCII ``m3`` -> ``m³``); the YAML
        # keeps the easy-to-type ASCII form.
        species_units={s.name: prettify_units(s.units) for s in spec.species},
        species_descriptions={s.name: s.description for s in spec.species},
        # The declared conditions; reactors validate runtime SpatialConditions
        # against this list.
        conditions_required=[c.name for c in spec.conditions],
        _condition_defaults={c.name: float(c.default) for c in spec.conditions},
        # Advisory units per condition field (blank when undeclared), for check_units.
        condition_units={c.name: c.units or "" for c in spec.conditions},
        units_acknowledged={
            r.name: r.units_acknowledged for r in spec.reactions if r.units_acknowledged
        },
    )
