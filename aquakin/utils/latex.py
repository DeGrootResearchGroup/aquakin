"""Render a rate-expression AST as a LaTeX string."""

from __future__ import annotations

from aquakin.core.nodes import (
    AddNode,
    ArrheniusCelsiusNode,
    ArrheniusNode,
    ASTNode,
    ConditionNode,
    ConstantNode,
    DivideNode,
    ExpNode,
    LogNode,
    MaxNode,
    MinNode,
    MonodInhibitionNode,
    MonodInhibitionRatioNode,
    MonodNode,
    MonodRatioNode,
    MultiplyNode,
    NegateNode,
    ParamNode,
    PowerNode,
    RateFunction,
    SafeDivideNode,
    SpeciesNode,
    SqrtNode,
    SubtractNode,
    pHInhibitNode,
    pHSwitchNode,
)
from aquakin.core.temperature import ZERO_CELSIUS

# LaTeX text-mode special characters that must be escaped when a species or
# condition name is rendered literally (e.g. the underscore in ``S_NO``, which
# would otherwise be read as a subscript operator and mis-render the name).
_LATEX_ESCAPES = {
    "_": r"\_",
    "#": r"\#",
    "%": r"\%",
    "&": r"\&",
    "$": r"\$",
    "{": r"\{",
    "}": r"\}",
}


def _escape_latex(name: str) -> str:
    """Escape LaTeX text-mode specials so an identifier renders literally."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in name)


def _species_latex(name: str) -> str:
    """Render a species name as ``[\\mathrm{...}]``.

    LaTeX specials (e.g. the underscore in ``S_NO``) are escaped so the name
    renders literally, and a trailing ionic charge (``+`` / ``-``) is raised to
    a superscript (e.g. ``Br-`` -> ``[\\mathrm{Br^{-}}]``).
    """
    escaped = _escape_latex(name).replace("+", "^{+}").replace("-", "^{-}")
    return r"[\mathrm{" + escaped + r"}]"


def _paren(inner: str) -> str:
    return rf"\left({inner}\right)"


def number_to_latex(value: float, digits: int = 6) -> str:
    r"""A number to ``digits`` significant figures, as LaTeX prints one.

    ``1e-05`` in math mode reads as *1 e* minus 5, so a power of ten is written
    as one.

    Examples
    --------
    >>> number_to_latex(0.25), number_to_latex(3e-05), number_to_latex(1e-12)
    ('0.25', '3 \\times 10^{-5}', '10^{-12}')
    """
    mantissa, _, exponent = f"{value:.{digits}g}".partition("e")
    if not exponent:
        return mantissa
    power = f"10^{{{int(exponent)}}}"
    return {"1": power, "-1": f"-{power}"}.get(mantissa, rf"{mantissa} \times {power}")


def to_latex(node: ASTNode) -> str:
    """Render a rate-expression AST node as a LaTeX math string.

    The result reads back, by ordinary notation, as the tree it came from: an
    operand that binds looser than the place it is printed in is parenthesized
    (:func:`_binds`).
    """
    if isinstance(node, ConstantNode):
        return number_to_latex(node.value)
    if isinstance(node, SpeciesNode):
        return _species_latex(node.name)
    if isinstance(node, ParamNode):
        return _escape_latex(node.name)
    if isinstance(node, ConditionNode):
        if node.field_name == "pH":
            return r"\mathrm{pH}"
        if node.field_name == "T":
            return "T"
        return rf"\mathit{{{_escape_latex(node.field_name)}}}"
    if isinstance(node, NegateNode):
        return f"-{_after_minus(node.operand)}"
    if isinstance(node, AddNode):
        return f"{to_latex(node.left)} + {_addend(node.right)}"
    if isinstance(node, SubtractNode):
        return f"{to_latex(node.left)} - {_after_minus(node.right)}"
    if isinstance(node, MultiplyNode):
        return rf"{_factor(node.left)} \cdot {_operand(node.right, _PRODUCT)}"
    if isinstance(node, DivideNode):
        return rf"\frac{{{to_latex(node.left)}}}{{{to_latex(node.right)}}}"
    if isinstance(node, SafeDivideNode):
        return rf"\frac{{{to_latex(node.num)}}}{{{to_latex(node.denom)}}}"
    if isinstance(node, MaxNode):
        return rf"\max\!\left({to_latex(node.a)}, {to_latex(node.b)}\right)"
    if isinstance(node, MinNode):
        return rf"\min\!\left({to_latex(node.a)}, {to_latex(node.b)}\right)"
    if isinstance(node, ExpNode):
        return rf"\exp\!\left({to_latex(node.x)}\right)"
    if isinstance(node, LogNode):
        return rf"\ln\!\left({to_latex(node.x)}\right)"
    if isinstance(node, SqrtNode):
        return rf"\sqrt{{{to_latex(node.x)}}}"
    if isinstance(node, PowerNode):
        return f"{_paren_pow_base(node.left)}^{{{to_latex(node.right)}}}"
    if isinstance(node, ArrheniusNode):
        A = _factor(node.A)
        Ea = to_latex(node.Ea)
        # A Celsius T is read in kelvin, and the formula shows the conversion.
        RT = rf"R\,(T + {ZERO_CELSIUS})" if isinstance(node, ArrheniusCelsiusNode) else r"R\,T"
        return rf"{A} \exp\!\left(-\frac{{{Ea}}}{{{RT}}}\right)"
    if isinstance(node, pHSwitchNode):
        pKa = _after_minus(node.pKa)
        return rf"\frac{{1}}{{1 + 10^{{\mathrm{{pH}} - {pKa}}}}}"
    if isinstance(node, pHInhibitNode):
        # Hill lower-pH inhibition in its stable sigmoid closed form:
        #   I = 1 / (1 + 10^{n (m - pH)}),  n = 3/(ul - ll),  m = (ul + ll)/2
        # -- 1 at high pH, 0 at low pH. Matches the implemented sigmoid exactly.
        ul = to_latex(node.pH_UL)
        n = rf"\frac{{3}}{{{ul} - {_after_minus(node.pH_LL)}}}"
        m = rf"\frac{{{ul} + {_addend(node.pH_LL)}}}{{2}}"
        exponent = rf"{n}\left({m} - \mathrm{{pH}}\right)"
        return rf"\frac{{1}}{{1 + 10^{{{exponent}}}}}"
    if isinstance(node, MonodNode):
        return rf"\frac{{{to_latex(node.X)}}}{{{to_latex(node.K)} + {_addend(node.X)}}}"
    if isinstance(node, MonodInhibitionNode):
        return rf"\frac{{{to_latex(node.K)}}}{{{to_latex(node.K)} + {_addend(node.X)}}}"
    if isinstance(node, MonodRatioNode):
        ratio = _ratio(node.A, node.B)
        return rf"\frac{{{ratio}}}{{{to_latex(node.K)} + {ratio}}}"
    if isinstance(node, MonodInhibitionRatioNode):
        ratio = _ratio(node.A, node.B)
        return rf"\frac{{{to_latex(node.K)}}}{{{to_latex(node.K)} + {ratio}}}"
    # Generic fallback: any operator node that declares a call spelling renders
    # as that call. This is what makes a user-registered rate function
    # (``aquakin.register_rate_function``) printable, and it also means a
    # future built-in added without a branch above renders plainly instead of
    # crashing export -- a rendering that is merely unpolished, rather than a
    # model that cannot be written up.
    name = getattr(node, "FUNCTION_NAME", None)
    if name and isinstance(node, RateFunction):
        args = ", ".join(to_latex(c) for c in node.children())
        return rf"\mathrm{{{_escape_latex(name)}}}\!\left({args}\right)"
    raise TypeError(f"No LaTeX renderer for node type {type(node).__name__}")


# How tightly a printed node holds together, loosest first: the levels of the
# grammar in ``aquakin.core.precedence`` (expression, term, primary). A sign is
# taken with the sums, since one straight after an operator needs parentheses.
_SUM, _PRODUCT, _POWER, _ATOM = range(4)


def _binds(node: ASTNode) -> int:
    """How tightly ``node`` holds together as :func:`to_latex` prints it."""
    if isinstance(node, (AddNode, SubtractNode, NegateNode)):
        return _SUM
    if isinstance(node, ConstantNode):
        printed = to_latex(node)
        return _PRODUCT if r"\times" in printed else _POWER if "^" in printed else _ATOM
    if isinstance(node, (MultiplyNode, ArrheniusNode)):
        return _PRODUCT
    # A quotient is printed as a \frac, which groups by itself.
    return _POWER if isinstance(node, PowerNode) else _ATOM


def _operand(node: ASTNode, at_least: int) -> str:
    """``node`` after an operator, in parentheses if it binds looser than
    ``at_least`` or starts with a sign (``a - -b`` reads as neither)."""
    rendered = to_latex(node)
    loose = _binds(node) < at_least or rendered.startswith("-")
    return _paren(rendered) if loose else rendered


def _factor(node: ASTNode) -> str:
    """The first factor of a product: a sign in front of it changes nothing."""
    rendered = to_latex(node)
    return _paren(rendered) if isinstance(node, (AddNode, SubtractNode)) else rendered


def _addend(node: ASTNode) -> str:
    """The second term of a sum: only one that starts with a sign is wrapped."""
    rendered = to_latex(node)
    return _paren(rendered) if rendered.startswith("-") else rendered


def _ratio(a: ASTNode, b: ASTNode) -> str:
    """``a/b`` on one line, as a surface ratio is printed inside a quotient."""
    return f"{_operand(a, _PRODUCT)}/{_operand(b, _POWER)}"


def _after_minus(node: ASTNode) -> str:
    """The operand after a minus sign, which must not distribute over it:
    ``a - (b + c)``, ``-(a + b)``, ``a - (-b)``."""
    return _operand(node, _PRODUCT)


def _paren_pow_base(node: ASTNode) -> str:
    """The base of a power, in parentheses unless the exponent can only bind to
    the whole of it: ``(k [A])^2``, ``(-x)^2``, a quotient's ``\\frac``."""
    atomic = isinstance(node, (SpeciesNode, ParamNode, ConditionNode, ConstantNode))
    return _operand(node, _ATOM) if atomic else _paren(to_latex(node))
