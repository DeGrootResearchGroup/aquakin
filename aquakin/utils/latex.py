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


def to_latex(node: ASTNode) -> str:
    """Render a rate-expression AST node as a LaTeX math string."""
    if isinstance(node, ConstantNode):
        return f"{node.value:g}"
    if isinstance(node, SpeciesNode):
        return _species_latex(node.name)
    if isinstance(node, ParamNode):
        return node.name
    if isinstance(node, ConditionNode):
        if node.field_name == "pH":
            return r"\mathrm{pH}"
        if node.field_name == "T":
            return "T"
        return rf"\mathit{{{_escape_latex(node.field_name)}}}"
    if isinstance(node, NegateNode):
        return f"-{_maybe_paren_signed(node.operand)}"
    if isinstance(node, AddNode):
        return f"{to_latex(node.left)} + {to_latex(node.right)}"
    if isinstance(node, SubtractNode):
        return f"{to_latex(node.left)} - {_maybe_paren_signed(node.right)}"
    if isinstance(node, MultiplyNode):
        return rf"{_maybe_paren_addsub(node.left)} \cdot {_maybe_paren_addsub(node.right)}"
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
        A = to_latex(node.A)
        Ea = to_latex(node.Ea)
        # A Celsius T is read in kelvin, and the formula shows the conversion.
        RT = rf"R\,(T + {ZERO_CELSIUS})" if isinstance(node, ArrheniusCelsiusNode) else r"R\,T"
        return rf"{A} \exp\!\left(-\frac{{{Ea}}}{{{RT}}}\right)"
    if isinstance(node, pHSwitchNode):
        pKa = to_latex(node.pKa)
        return rf"\frac{{1}}{{1 + 10^{{\mathrm{{pH}} - {pKa}}}}}"
    if isinstance(node, pHInhibitNode):
        # Hill lower-pH inhibition in its stable sigmoid closed form:
        #   I = 1 / (1 + 10^{n (m - pH)}),  n = 3/(ul - ll),  m = (ul + ll)/2
        # -- 1 at high pH, 0 at low pH. Matches the implemented sigmoid exactly.
        ll = to_latex(node.pH_LL)
        ul = to_latex(node.pH_UL)
        n = rf"\frac{{3}}{{{ul} - {ll}}}"
        m = rf"\frac{{{ul} + {ll}}}{{2}}"
        exponent = rf"{n}\left({m} - \mathrm{{pH}}\right)"
        return rf"\frac{{1}}{{1 + 10^{{{exponent}}}}}"
    if isinstance(node, MonodNode):
        return rf"\frac{{{to_latex(node.X)}}}{{{to_latex(node.K)} + {to_latex(node.X)}}}"
    if isinstance(node, MonodInhibitionNode):
        return rf"\frac{{{to_latex(node.K)}}}{{{to_latex(node.K)} + {to_latex(node.X)}}}"
    if isinstance(node, MonodRatioNode):
        ratio = rf"{to_latex(node.A)}/{to_latex(node.B)}"
        return rf"\frac{{{ratio}}}{{{to_latex(node.K)} + {ratio}}}"
    if isinstance(node, MonodInhibitionRatioNode):
        ratio = rf"{to_latex(node.A)}/{to_latex(node.B)}"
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


def _maybe_paren_addsub(node: ASTNode) -> str:
    """Wrap +/- subtrees in parentheses so multiplication renders correctly."""
    rendered = to_latex(node)
    if isinstance(node, (AddNode, SubtractNode)):
        return _paren(rendered)
    return rendered


def _maybe_paren_signed(node: ASTNode) -> str:
    """Wrap an operand that follows a minus sign when the sign would otherwise
    distribute wrongly.

    The right operand of a subtraction and the operand of a negation bind
    tighter than ``+`` / ``-``, so a sum or difference there must be
    parenthesized: ``a - (b + c)`` would otherwise render as ``a - b + c`` and
    ``-(a + b)`` as ``-a + b``. A nested negation or a negative constant is
    wrapped too, so no double minus sign appears.
    """
    rendered = to_latex(node)
    if isinstance(node, (AddNode, SubtractNode, NegateNode)) or (
        isinstance(node, ConstantNode) and node.value < 0
    ):
        return _paren(rendered)
    return rendered


def _paren_pow_base(node: ASTNode) -> str:
    """Parenthesise the base of a power unless it is a single self-delimiting
    atom, so the exponent binds to the whole base.

    Without this, ``(k * [A]) ** 2`` renders as ``k \\cdot [A]^{2}`` (the
    exponent binds only to ``[A]``) and ``(-x) ** 2`` as ``-x^{2}`` (i.e.
    ``-(x^2)``). Atoms that need no parentheses are species, parameters,
    conditions, and non-negative constants; everything else (products,
    quotients, sums, negations, nested powers, negative constants, ...) is
    wrapped.
    """
    rendered = to_latex(node)
    atomic = isinstance(node, (SpeciesNode, ParamNode, ConditionNode)) or (
        isinstance(node, ConstantNode) and node.value >= 0
    )
    return rendered if atomic else _paren(rendered)
