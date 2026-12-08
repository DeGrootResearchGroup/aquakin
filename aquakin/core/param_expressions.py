"""Expressions of parameters and numbers: stoichiometric coefficients and composition contents.

A stoichiometric coefficient and a species' composition content may be written
as an expression, such as ``"-1 / Y_H"`` or ``"i_XB"``. Both are read here, by
the rate-expression parser, and restricted to numbers, parameters and
arithmetic: neither may depend on the state, so each is evaluated from the
parameter vector alone.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np

from aquakin.core.context import CompileContext
from aquakin.core.hints import did_you_mean
from aquakin.core.nodes import ASTNode, ConstantNode, NegateNode, ParamNode, _BinaryNode
from aquakin.core.parser import ParseError, parse_rate_expression

# The nodes such an expression may contain. Species, conditions, named
# expressions and functions are refused, so the value depends on the parameters
# only and can be evaluated once per parameter vector.
_ALLOWED_NODES = (ConstantNode, ParamNode, NegateNode, _BinaryNode)

# Empty state and conditions for evaluating an expression that reads only
# ``params``; built once rather than per call, in numpy so that importing the
# module starts no JAX backend.
_EMPTY_C = np.zeros(0)
_EMPTY_COND: dict[str, jnp.ndarray] = {}


def _capitalized(what: str) -> str:
    return what[:1].upper() + what[1:]


def validate_param_expression(ast: ASTNode, what: str) -> None:
    """Refuse an expression that reads anything but numbers and parameters.

    Generic over the AST via ``children()``: an allowed node's children are
    checked recursively, so a new node type cannot slip through unchecked.

    Parameters
    ----------
    ast : ASTNode
        The parsed expression.
    what : str
        What the expression is, for the message, e.g.
        ``"stoichiometric coefficient 'growth'/'SO'"``.

    Raises
    ------
    ValueError
        If the expression uses a species, a condition, a named expression or a
        function.
    """
    if not isinstance(ast, _ALLOWED_NODES):
        raise ValueError(
            f"{_capitalized(what)} uses an unsupported expression element "
            f"({type(ast).__name__}). It may only reference parameters, numeric "
            f"constants, and arithmetic / negation; species, conditions, named "
            f"expressions, and domain functions (arrhenius, pH_switch, monod, ...) "
            f"are not allowed."
        )
    for child in ast.children():
        validate_param_expression(child, what)


def _unresolved_params(ast: ASTNode, rxn_name: str, param_index: dict) -> list[str]:
    """ParamNode names in ``ast`` resolving to neither a reaction-local
    (``<rxn>.<name>``) nor a model-level parameter."""
    return [
        p
        for p in ast.param_names()
        if f"{rxn_name}.{p}" not in param_index and p not in param_index
    ]


def _params_only_callable(inner):
    """Adapt a full rate callable to a ``(params,)``-only callable.

    The expression is compiled as an ordinary rate AST but reads only
    ``params``; this wraps it to be called with just the parameter vector,
    supplying the shared empty state and conditions. A module-level factory
    (rather than a closure defined in a compile loop) so the captured ``inner``
    binds per call.
    """

    def _params_only(p):
        return inner(_EMPTY_C, p, _EMPTY_COND, 0)

    return _params_only


def compile_param_expression(
    text: str, what: str, param_index: dict[str, int], reaction_name: str = ""
) -> Callable:
    """Compile an expression of parameters and numbers to ``f(params) -> scalar``.

    Parameters
    ----------
    text : str
        The expression as written.
    what : str
        What the expression is, for the messages, e.g.
        ``"composition of 'XB_H' ['N']"``.
    param_index : dict[str, int]
        The model's parameter index.
    reaction_name : str, optional
        The reaction the expression belongs to, whose local parameters a bare
        name resolves to first; ``""`` for a model-level expression.

    Returns
    -------
    callable
        ``f(params)``, the expression's value at a parameter vector.

    Raises
    ------
    ValueError
        If the text cannot be parsed, or it reads anything but numbers and
        parameters.
    KeyError
        If a name in it is not a parameter of the model.
    """
    try:
        ast = parse_rate_expression(text)
    except ParseError as exc:
        raise ValueError(f"Failed to parse {what}: {exc}") from exc
    validate_param_expression(ast, what)
    bad = _unresolved_params(ast, reaction_name, param_index)
    if bad:
        kind = "a reaction-local nor model-level" if reaction_name else "a model-level"
        raise KeyError(
            f"{_capitalized(what)} references identifier '{bad[0]}' which is not "
            f"{kind} parameter.{did_you_mean(bad[0], param_index)}"
        )
    ctx = CompileContext(
        species_index={},  # species not allowed
        param_index=param_index,
        condition_fields=frozenset(),  # conditions not allowed
        reaction_name=reaction_name,
    )
    return _params_only_callable(ast.compile(ctx))
