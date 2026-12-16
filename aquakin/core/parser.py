"""Recursive-descent parser for rate expressions.

Grammar (lowest to highest precedence)::

    expr      := term (('+' | '-') term)*
    term      := unary (('*' | '/') unary)*
    unary     := ('+' | '-') unary | power
    power     := primary ('**' unary)?         # right-associative
    primary   := number
               | '[' species_name ']'
               | '{' condition_name '}'
               | identifier ( '(' arglist ')' )?
               | '(' expr ')'
    arglist   := expr (',' expr)*

An identifier without parentheses is a rate-constant reference (``ParamNode``);
``[name]`` is a species and ``{name}`` a condition field. The built-in function
names ``arrhenius``, ``pH_switch``, ``pH_inhibit``, ``monod``, ``monod_inh``,
``monod_ratio``, ``monod_inh_ratio``, ``safe_div`` and ``max`` emit their
respective domain nodes. Any other identifier with parentheses is rejected.
"""

from __future__ import annotations

from dataclasses import fields
from functools import reduce

from aquakin.core.hints import did_you_mean
from aquakin.core.lexer import Token, located, spell
from aquakin.core.nodes import (
    AddNode,
    ASTNode,
    ConditionNode,
    ConstantNode,
    DivideNode,
    MultiplyNode,
    NegateNode,
    ParamNode,
    PowerNode,
    SpeciesNode,
    SubtractNode,
)
from aquakin.core.precedence import PrecedenceParser, accepts, spell_arity

#: The module a *built-in* node lives in. Discovery is restricted to it so a
#: stray subclass defined anywhere else cannot reach the grammar.
_NODES_MODULE = ASTNode.__module__

#: Rate functions registered from outside the package, name -> node class.
#: Populated **only** by :func:`aquakin.register_rate_function`; see there for
#: why this is an explicit table rather than more discovery.
_EXTRA_FUNCTIONS: dict[str, type] = {}


def _build_function_registry() -> dict:
    """Callable rate functions: name -> (node class, argument names).

    Built-ins are discovered by walking the AST node hierarchy for every node
    **defined in** :mod:`aquakin.core.nodes` that declares a ``FUNCTION_NAME``
    -- its call spelling -- with the argument names read straight off the
    node's dataclass fields (the constructor takes them positionally, in
    order). So a new built-in node registers its grammar, kernel and interning
    all from its own class body, with no edit here. Drives both
    ``_make_function_call`` (arity + argument-name errors) and the "unknown
    function" message, so neither can go stale.

    Nodes defined **elsewhere** are deliberately *not* discovered, and reach
    the grammar only through ``_EXTRA_FUNCTIONS``. Merely defining a class must
    not change what a rate expression means: discovery walks live subclasses,
    so without this restriction a class that was defined and never registered
    could take a built-in's name on the next rebuild -- silently, and depending
    on traversal order -- which would bypass the collision check that
    registration does.
    """
    registry: dict = {}
    stack = list(ASTNode.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if cls.__module__ != _NODES_MODULE:
            continue
        name = cls.__dict__.get("FUNCTION_NAME")
        if name is not None:
            registry[name] = (cls, tuple(f.name for f in fields(cls)))
    for name, cls in _EXTRA_FUNCTIONS.items():
        registry[name] = (cls, tuple(f.name for f in fields(cls)))
    return registry


_FUNCTIONS = _build_function_registry()


def refresh_function_registry() -> None:
    """Rebuild :data:`_FUNCTIONS` from the current node hierarchy.

    The registry is built once at import, so a node class defined *later* --
    a user-registered rate function (:func:`aquakin.register_rate_function`) --
    is invisible to the parser until it is rebuilt. Rebuilding is the whole
    mechanism: discovery is already generic, so nothing else about the parser
    knows or cares that a function came from outside the package.

    Rebinding the module global is enough because ``_make_function_call`` looks
    the registry up at call time.
    """
    global _FUNCTIONS
    _FUNCTIONS = _build_function_registry()


class ParseError(ValueError):
    """Raised when a rate expression cannot be parsed.

    Attributes
    ----------
    position : int or None
        The offset in the expression's text of the character the error is
        about, when there is one (the message says it too).
    """

    position: int | None = None


# --- Tokenizer ---------------------------------------------------------


# --- Parser ------------------------------------------------------------


class _Parser(PrecedenceParser):
    """The shared precedence, building the rate-expression AST.

    Only the leaves are this language's own: ``[species]``, ``{condition}``, a
    bare identifier as a rate constant, and the domain functions discovered from
    the AST node classes.
    """

    error = ParseError

    def __init__(self, text: str) -> None:
        super().__init__(text)

    def expected_message(self, kind: str, token: Token) -> str:
        return (
            f"Expected {spell(kind)} at position {token.pos}, got {self.describe(token)} "
            f"in expression {self.text!r}"
        )

    def trailing_message(self, token: Token) -> str:
        return (
            f"Unexpected token {self.describe(token)} at position {token.pos} "
            f"in expression {self.text!r}"
        )

    def primary_message(self, token: Token) -> str:
        """What a leaf may be, for a token that cannot start one.

        The text running out where a value is due (``"1 +"``, or nothing at
        all) is said as the time and control-law languages say it; any other
        token is unexpected where it stands, as a trailing one is.
        """
        if token.kind == "EOF":
            return (
                f"Expected a number, a name, '[species]', '{{condition}}' or '(' at position "
                f"{token.pos}, got {self.describe(token)} in expression {self.text!r}"
            )
        return self.trailing_message(token)

    # --- the arithmetic, as AST nodes -------------------------------------

    def add(self, left, right, token):
        return AddNode(left, right)

    def subtract(self, left, right, token):
        return SubtractNode(left, right)

    def multiply(self, left, right, token):
        return MultiplyNode(left, right)

    def divide(self, left, right, token):
        return DivideNode(left, right)

    def negate(self, operand, token):
        return NegateNode(operand)

    def power(self, base, exponent, token):
        return PowerNode(base, exponent)

    # --- its leaves -------------------------------------------------------

    def primary(self) -> ASTNode:
        tok = self.peek()
        if tok.kind == "NUMBER":
            self.expect("NUMBER")
            return ConstantNode(float(tok.value))
        if tok.kind == "LPAREN":
            self.expect("LPAREN")
            node = self.expression()
            self.expect("RPAREN")
            return node
        if tok.kind == "LBRACE":
            self.expect("LBRACE")
            name_tok = self.expect("IDENT")
            self.expect("RBRACE")
            return ConditionNode(name_tok.value)
        if tok.kind == "LBRACK":
            self.expect("LBRACK")
            name_tok = self.peek()
            if name_tok.kind != "IDENT":
                # A species name must START with an identifier token; its charge
                # suffixes ('Br-', 'BrO3-', 'Ca2+') are read by _read_species_name
                # below. A '[' followed by a non-identifier is malformed.
                raise located(
                    ParseError,
                    f"Expected species name after '[' at position {tok.pos}, "
                    f"got {self.describe(name_tok)}",
                    name_tok.pos,
                )
            name = self._read_species_name()
            self.expect("RBRACK")
            return SpeciesNode(name)
        if tok.kind == "IDENT":
            self.expect("IDENT")
            name = tok.value
            if self.peek().kind == "LPAREN":
                self.expect("LPAREN")
                args = self.arglist()
                self.expect("RPAREN")
                return self._make_function_call(name, args, tok.pos)
            return ParamNode(name)
        raise located(ParseError, self.primary_message(tok), tok.pos)

    def _read_species_name(self) -> str:
        """
        Read a species name inside ``[...]``.

        Species names can include charge suffixes such as ``Br-``, ``BrO3-``,
        ``H+``, ``Ca2+``. Adjacent tokens (no intervening whitespace) are
        concatenated. Whitespace inside the brackets ends the species name
        and any trailing non-``]`` content raises a ``ParseError``.
        """
        parts: list[str] = []
        # First piece must be an identifier (letters/digits/underscore).
        ident = self.expect("IDENT")
        parts.append(ident.value)
        prev_end = ident.pos + len(ident.value)
        # Then any number of adjacent '+', '-', integer, or ident tokens. Every
        # break below leaves a token that is not ']', which the caller's
        # expect("RBRACK") refuses, so returning there instead is not observable.
        while self.peek().kind in ("PLUS", "MINUS", "NUMBER", "IDENT"):
            tok = self.peek()
            if tok.pos != prev_end:
                # Whitespace separated the previous token from this one — stop.
                break  # pragma: no mutate - see the loop's comment
            if tok.kind == "PLUS":
                self.expect("PLUS")
                parts.append("+")
            elif tok.kind == "MINUS":
                self.expect("MINUS")
                parts.append("-")
            elif tok.kind == "NUMBER":
                # Only accept pure-integer numbers as part of a species name.
                if "." in tok.value or "e" in tok.value.lower():
                    break  # pragma: no mutate - see the loop's comment
                self.expect("NUMBER")
                parts.append(tok.value)
            elif tok.kind == "IDENT":
                self.expect("IDENT")
                parts.append(tok.value)
            else:  # pragma: no cover - the loop condition admits only the kinds above
                break  # pragma: no mutate - unreachable, as above
            prev_end = tok.pos + len(tok.value)
        return "".join(parts)

    def _make_function_call(self, name: str, args: list[ASTNode], pos: int) -> ASTNode:
        spec = _FUNCTIONS.get(name)
        if spec is None:
            available = ", ".join(sorted(_FUNCTIONS))
            raise located(
                ParseError,
                f"Unknown function '{name}'. Available functions are: {available}. "
                "A function defined outside aquakin has to be registered with "
                "aquakin.register_rate_function() before the model is loaded."
                f"{did_you_mean(name, _FUNCTIONS)}",
                pos,
            )
        node_cls, arg_names = spec
        arities = (len(arg_names),)
        if not accepts(name, arities, len(args)):
            raise located(
                ParseError,
                f"{name}() takes {spell_arity(name, arities)} argument(s) "
                f"({', '.join(arg_names)}), got {len(args)}",
                pos,
            )
        if len(args) > len(arg_names):
            # An associative built-in called on more than it is defined for:
            # fold left, so max(a, b, c) builds max(max(a, b), c). Exact, since
            # only associative functions reach here.
            return reduce(node_cls, args)
        return node_cls(*args)


def parse_rate_expression(text: str) -> ASTNode:
    """Parse a rate-expression string into an AST.

    Parameters
    ----------
    text : str
        Rate expression, e.g. ``"k1 * [O3] * [Br-]"``.

    Returns
    -------
    ASTNode
        Root of the parsed expression tree.

    Raises
    ------
    ParseError
        On syntax errors.
    """
    return _Parser(text).parse()
