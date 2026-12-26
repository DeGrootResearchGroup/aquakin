"""Write an expression tree in SumoSlang, the language of Dynamita's SUMO.

SumoSlang is documented in *The Book of SumoSlang*
(https://wiki.dynamita.com/en/boss): ``^`` is a power, ``;`` separates a
function's arguments, and ``If(condition; a; b)`` chooses between two values.
:func:`to_sumoslang` renders the tree a model's rate is compiled from, so an
expression is never translated as text.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal

from aquakin.core import nodes
from aquakin.core.nodes import ASTNode
from aquakin.core.temperature import ZERO_CELSIUS


class SumoExportError(ValueError):
    """The model holds something a SumoSlang workbook cannot carry."""


# --- expressions ------------------------------------------------------------

# How tightly each spelling binds. SumoSlang's documentation lists its operators
# without their precedence, so only the one rule every notation shares (products
# before sums) is relied on, and everything else is parenthesized.
_SUM, _PRODUCT, ATOM = 1, 2, 3
Text = tuple[str, int]


def number_text(value: float) -> str:
    """A number as SumoSlang text: every digit, a decimal point, no exponent.

    The point keeps a quotient of whole numbers (``1.0 / 7.0``) from being an
    integer division once SUMO has turned the expression into C++.

    Examples
    --------
    >>> number_text(14), number_text(1e-05)
    ('14.0', '0.00001')
    """
    text = format(Decimal(repr(float(value))), "f")
    return text if "." in text else f"{text}.0"


class Translator:
    """An expression tree as SumoSlang text, given each leaf's symbol."""

    def __init__(self, symbol: Callable[[ASTNode], str]) -> None:
        self._symbol = symbol

    def render(self, node: ASTNode) -> Text:
        if isinstance(node, nodes.ConstantNode):
            text = number_text(node.value)
            return text, _SUM if text.startswith("-") else ATOM
        if isinstance(node, (nodes.SpeciesNode, nodes.ParamNode, nodes.ConditionNode)):
            return self._symbol(node), ATOM
        assert isinstance(node, nodes.RateFunction), "every node but a leaf is one"
        rule = _RULES.get(type(node))
        if rule is None:
            raise SumoExportError(
                f"the function {node.FUNCTION_NAME}() has no SumoSlang equivalent here"
            )
        operands = [self.render(child) for child in node.children()]
        for name in node.EXTRA_CONDITIONS:
            operands.append((self._symbol(nodes.ConditionNode(name)), ATOM))
        return rule(*operands)


def _within(operand: Text, level: int) -> str:
    text, binds = operand
    return text if binds >= level else f"({text})"


def _add(a: Text, b: Text) -> Text:
    return f"{a[0]} + {_within(b, _PRODUCT)}", _SUM


def _subtract(a: Text, b: Text) -> Text:
    return f"{a[0]} - {_within(b, _PRODUCT)}", _SUM


def multiply(a: Text, b: Text) -> Text:
    return f"{_within(a, _PRODUCT)} * {_within(b, ATOM)}", _PRODUCT


def _divide(a: Text, b: Text) -> Text:
    return f"{_within(a, _PRODUCT)} / {_within(b, ATOM)}", _PRODUCT


def _power(a: Text, b: Text) -> Text:
    return f"({_within(a, ATOM)}^{_within(b, ATOM)})", ATOM


def _negate(a: Text) -> Text:
    return f"-{_within(a, ATOM)}", _SUM


def _sum_of_products(a: Text, b: Text, c: Text) -> Text:
    """``a * b + c``."""
    return _add(multiply(a, b), c)


def _choose(relation: str) -> Callable[[Text, Text], Text]:
    """The larger or smaller of two, by the documented ``If(condition; a; b)``."""

    def rule(a: Text, b: Text) -> Text:
        return f"If(({a[0]}) {relation} ({b[0]}); {a[0]}; {b[0]})", ATOM

    return rule


def _call(name: str) -> Callable[[Text], Text]:
    return lambda x: (f"{name}({x[0]})", ATOM)


def number(value: float) -> Text:
    return number_text(value), ATOM


ONE, _TEN = number(1.0), number(10.0)


def _arrhenius(a: Text, ea: Text, temperature: Text) -> Text:
    rt = multiply(number(nodes.GAS_CONSTANT), temperature)
    return multiply(a, _call("exp")(_negate(_divide(ea, rt))))


def _arrhenius_celsius(a: Text, ea: Text, temperature: Text) -> Text:
    return _arrhenius(a, ea, _add(temperature, number(ZERO_CELSIUS)))


def _ph_switch(pka: Text, ph: Text) -> Text:
    return _divide(ONE, _add(ONE, _power(_TEN, _subtract(ph, pka))))


def _ph_inhibit(lower: Text, upper: Text, ph: Text) -> Text:
    width = _choose(">")(_subtract(upper, lower), number(nodes._PH_INHIBIT_MIN_WIDTH))
    slope = _divide(number(nodes._PH_INHIBIT_HILL_SLOPE), width)
    middle = multiply(number(0.5), _add(upper, lower))
    return _divide(ONE, _add(ONE, _power(_TEN, multiply(slope, _subtract(middle, ph)))))


# One rule per node type, taking its operands in the node's own order (children,
# then the conditions it reads). A type missing here is refused.
_RULES: dict[type, Callable[..., Text]] = {
    nodes.AddNode: _add,
    nodes.SubtractNode: _subtract,
    nodes.MultiplyNode: multiply,
    nodes.DivideNode: _divide,
    nodes.PowerNode: _power,
    nodes.NegateNode: _negate,
    nodes.SafeDivideNode: _divide,
    nodes.MonodNode: lambda x, k: _divide(x, _add(k, x)),
    nodes.MonodInhibitionNode: lambda x, k: _divide(k, _add(k, x)),
    nodes.MonodRatioNode: lambda a, b, k: _divide(a, _sum_of_products(k, b, a)),
    nodes.MonodInhibitionRatioNode: lambda a, b, k: _divide(
        multiply(k, b), _sum_of_products(k, b, a)
    ),
    nodes.ExpNode: _call("exp"),
    nodes.LogNode: _call("log"),
    nodes.SqrtNode: lambda x: _power(x, number(0.5)),
    nodes.MinNode: _choose("<"),
    nodes.MaxNode: _choose(">"),
    nodes.pHSwitchNode: _ph_switch,
    nodes.pHInhibitNode: _ph_inhibit,
    nodes.ArrheniusNode: _arrhenius,
    nodes.ArrheniusCelsiusNode: _arrhenius_celsius,
}


def to_sumoslang(node: ASTNode, symbol: Callable[[ASTNode], str]) -> str:
    """Write an expression tree as a SumoSlang expression.

    Parameters
    ----------
    node : ASTNode
        The expression.
    symbol : callable
        ``symbol(leaf) -> str``: the SumoSlang symbol of a species, parameter or
        condition node.

    Returns
    -------
    str
        The expression, with ``^`` for a power and ``;`` between a function's
        arguments.

    Raises
    ------
    SumoExportError
        If the tree calls a function with no equivalent (one a user registered).

    Examples
    --------
    >>> from aquakin.core.parser import parse_rate_expression
    >>> tree = parse_rate_expression("k * monod([S], K) * [X] ** 2")
    >>> to_sumoslang(tree, lambda leaf: leaf.name)
    'k * (S / (K + S)) * (X^2.0)'
    """
    return Translator(symbol).render(node)[0]
