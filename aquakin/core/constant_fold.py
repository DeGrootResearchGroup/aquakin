"""The value of a rate-expression subtree written with literals only.

``2 - 1``, ``1/2`` and ``-1`` parse to arithmetic nodes over
:class:`~aquakin.core.nodes.ConstantNode` leaves rather than to one constant.
:func:`constant_value` folds such a subtree to its number, evaluating each node
by its own ``op`` (the arithmetic the rates use), so every reader that needs a
fixed number from an expression (the unit check's exponent, the rational
export's fixed values) folds it the same way.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aquakin.core.nodes import ASTNode, ConstantNode, RateFunction


def constant_value(node: ASTNode) -> float | None:
    """The value of ``node`` when it reads only literals, else ``None``.

    Parameters
    ----------
    node : ASTNode
        A parsed rate-expression subtree.

    Returns
    -------
    float or None
        The subtree's value, each node evaluated by its own ``op``; ``None``
        when it reads a species, a parameter or a condition (a node with
        ``EXTRA_CONDITIONS`` reads one too).

    Examples
    --------
    >>> from aquakin.core.parser import parse_rate_expression
    >>> constant_value(parse_rate_expression("(2 - 1) / 2"))
    0.5
    >>> constant_value(parse_rate_expression("-1"))
    -1.0
    >>> constant_value(parse_rate_expression("2 * [A]")) is None
    True
    """
    if isinstance(node, ConstantNode):
        return float(node.value)
    if not isinstance(node, RateFunction) or node.EXTRA_CONDITIONS:
        return None
    operands = []
    for child in node.children():
        value = constant_value(child)
        if value is None:
            return None
        operands.append(value)
    # Literals have a value also while a function that reads them is traced.
    with jax.ensure_compile_time_eval():
        return float(type(node).op(tuple(jnp.asarray(value) for value in operands)))
