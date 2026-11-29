"""Compile-time context used by ASTNode.compile()."""

from __future__ import annotations

from collections.abc import Container
from dataclasses import dataclass


def resolve_param_key(name: str, reaction_name: str, keys: Container[str]) -> str | None:
    """The stored key a parameter name in a rate expression refers to.

    A bare name resolves reaction-local first (``<reaction>.<name>``), then
    model-level (``<name>``). Every reader of a rate expression's parameters
    -- the scalar closure, the vectorized kernel, a ``temperature.theta``
    reference and the units audit -- resolves through here, so they cannot
    disagree about which parameter a name means.

    Parameters
    ----------
    name : str
        The name as written (un-namespaced).
    reaction_name : str
        The reaction the expression belongs to; ``""`` for none, which skips
        the reaction-local lookup.
    keys : Container[str]
        The stored (namespaced) parameter names, e.g. a ``param_index``.

    Returns
    -------
    str or None
        The matching key, or ``None`` when neither is declared.

    Examples
    --------
    >>> index = {"k": 0, "R1.k": 1}
    >>> resolve_param_key("k", "R1", index), resolve_param_key("k", "R2", index)
    ('R1.k', 'k')
    >>> resolve_param_key("K", "R1", index) is None
    True
    """
    if reaction_name:
        local_key = f"{reaction_name}.{name}"
        if local_key in keys:
            return local_key
    return name if name in keys else None


@dataclass(frozen=True)
class CompileContext:
    """
    Index maps used during AST compilation.

    Attributes
    ----------
    species_index : dict[str, int]
        Maps species name to its position in the concentration vector ``C``.
    param_index : dict[str, int]
        Maps fully-namespaced parameter name (e.g. ``"O3_Br_direct.k1"``) to
        its position in the flat ``params`` vector.
    condition_fields : frozenset[str]
        Set of valid condition field names. Used to validate
        ``ConditionNode`` references at parse/compile time.
    reaction_name : str
        The reaction that owns the expression currently being compiled. Used
        for namespacing local parameter names.
    """

    species_index: dict[str, int]
    param_index: dict[str, int]
    condition_fields: frozenset[str]
    reaction_name: str = ""
