"""The operator precedence every aquakin expression language shares.

Each language has its own tests; these pin the precedence itself, once, on a
throwaway language that records what it was asked to build. The three real
languages had this backwards until it lived in one place.
"""

import pytest

from aquakin.core.precedence import PrecedenceParser, spell_arity


class _Sexpr(PrecedenceParser):
    """A language whose leaves are numbers and names, building s-expressions."""

    def add(self, left, right, token):
        return f"(+ {left} {right})"

    def subtract(self, left, right, token):
        return f"(- {left} {right})"

    def multiply(self, left, right, token):
        return f"(* {left} {right})"

    def divide(self, left, right, token):
        return f"(/ {left} {right})"

    def negate(self, operand, token):
        return f"(neg {operand})"

    def power(self, base, exponent, token):
        return f"(** {base} {exponent})"

    def primary(self):
        token = self.peek()
        if token.kind in ("NUMBER", "IDENT"):
            self.advance()
            return token.value
        if token.kind == "LPAREN":
            self.advance()
            inner = self.expression()
            self.expect("RPAREN")
            return inner
        raise self.error(self.expected_message("NUMBER", token))


def read(text):
    return _Sexpr(text).parse()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # + and - are left-associative and bind loosest.
        ("a + b + c", "(+ (+ a b) c)"),
        ("a - b - c", "(- (- a b) c)"),
        ("a + b*c", "(+ a (* b c))"),
        # * and / are left-associative and bind tighter than + -.
        ("a/b/c", "(/ (/ a b) c)"),
        ("a*b + c", "(+ (* a b) c)"),
        # ** binds tighter than * /, and is right-associative.
        ("a*b**c", "(* a (** b c))"),
        ("a**b**c", "(** a (** b c))"),
        # A sign binds LOOSER than **, as in Python: -a**b is -(a**b).
        ("-a**b", "(neg (** a b))"),
        ("-a*b", "(* (neg a) b)"),
        ("-a + b", "(+ (neg a) b)"),
        # ...and an exponent may carry its own sign.
        ("a**-b", "(** a (neg b))"),
        ("a**-b**c", "(** a (neg (** b c)))"),
        # A leading + is a no-op, and signs stack.
        ("+a", "a"),
        ("--a", "(neg (neg a))"),
        # Brackets override all of it.
        ("(a + b)*c", "(* (+ a b) c)"),
        ("(-a)**b", "(** (neg a) b)"),
    ],
)
def test_precedence(text, expected):
    assert read(text) == expected


def test_a_trailing_token_is_refused():
    with pytest.raises(ValueError, match="unexpected"):
        read("a b")


def test_a_language_refuses_an_operation_by_raising_in_its_hook():
    """How a measure expression stays affine: not a grammar of its own, but a
    hook that says no."""

    class NoPowers(_Sexpr):
        def power(self, base, exponent, token):
            raise self.error(f"no powers here (at position {token.pos})")

    assert NoPowers("a*b").parse() == "(* a b)"
    with pytest.raises(ValueError, match=r"no powers here \(at position 1\)"):
        NoPowers("a**b").parse()


def test_the_error_class_is_the_language_s_own():
    class Mine(ValueError):
        pass

    class Lang(_Sexpr):
        error = Mine

    # Both tokenizing and parsing raise it, so one language means one error type.
    with pytest.raises(Mine, match="Unexpected character '@' at position 2"):
        Lang("a @ b").parse()
    with pytest.raises(Mine, match="unexpected 'b' at position 2"):
        Lang("a b").parse()


def test_positions_survive_an_offset():
    """A caller that has already taken a prefix off the text still gets
    positions pointing into what the user wrote."""

    class Lang(_Sexpr):
        def power(self, base, exponent, token):
            raise self.error(f"at {token.pos}")

    with pytest.raises(ValueError, match="at 13"):
        Lang("a**b", offset=12).parse()


def test_a_language_that_implements_no_hook_says_so():
    """The hooks are the contract: a subclass that forgets one fails loudly
    rather than building something wrong."""

    class Bare(PrecedenceParser):
        def primary(self):
            token = self.advance()
            return token.value

    for text in ("a + b", "a - b", "a*b", "a/b", "-a"):
        with pytest.raises(NotImplementedError):
            Bare(text).parse()
    # primary() is a hook too.
    with pytest.raises(NotImplementedError):
        PrecedenceParser("a").parse()


def test_powers_are_refused_by_default():
    """So a language gets a sensible refusal before it has thought about
    powers, rather than a NotImplementedError leaking to a user."""

    class Bare(PrecedenceParser):
        def primary(self):
            return self.advance().value

    with pytest.raises(ValueError, match=r"'\*\*' is not allowed here \(at position 1\)"):
        Bare("a**b").parse()


def test_the_end_of_the_text_is_named_in_words():
    with pytest.raises(ValueError, match="expected a number, got the end of the expression at position 3"):
        read("a +")


def test_a_refused_power_carries_its_position():
    class _NoPowers(_Sexpr):
        power = PrecedenceParser.power

    with pytest.raises(ValueError, match=r"'\*\*' is not allowed here \(at position 2\)") as excinfo:
        _NoPowers("a ** b").parse()
    assert excinfo.value.position == 2


@pytest.mark.parametrize(
    ("name", "arities", "spelled"),
    [
        ("f", (1,), "1"),
        ("f", (1, 3), "1 or 3"),
        ("max", (2,), "2 or more"),  # associative: folds over any further arguments
        ("f", (2,), "2"),
    ],
)
def test_spell_arity(name, arities, spelled):
    assert spell_arity(name, arities) == spelled


class _Located(_Sexpr):
    """Records which operator token each arithmetic hook was handed."""

    def add(self, left, right, token):
        return f"(+@{token.pos} {left} {right})"

    def subtract(self, left, right, token):
        return f"(-@{token.pos} {left} {right})"

    def negate(self, operand, token):
        return f"(neg@{token.pos} {operand})"


def test_each_hook_is_handed_its_operator_token():
    """A language reports a refused operation at its operator (as measures do
    for a product of two measured quantities), so the hook must get that token."""
    assert _Located("a + b - -c").parse() == "(-@6 (+@2 a b) (neg@8 c))"


def test_a_trailing_token_error_carries_its_position():
    with pytest.raises(ValueError, match="unexpected 'b' at position 2") as excinfo:
        read("a b")
    assert excinfo.value.position == 2


@pytest.mark.parametrize(
    ("text", "position"),
    [("a" + " + a" * 150, 400), ("a" + " * a" * 150, 400)],
    ids=["sum", "product"],
)
def test_a_chain_deeper_than_the_limit_is_refused_where_it_goes_too_deep(text, position):
    """Each reader of the tree recurses once per level, so a long flat chain,
    which the parser reads in a loop but builds as deep as it is long, raised a
    bare ``RecursionError`` once compiled (#1344). The language's own error
    names the operand at level 101."""
    from aquakin.core.precedence import MAX_DEPTH

    assert MAX_DEPTH == 100
    with pytest.raises(ValueError, match="nested too deeply: more than 100 levels") as info:
        read(text)
    assert info.value.position == position


@pytest.mark.parametrize(
    "text",
    ["(" * 150 + "a" + ")" * 150, "-" * 150 + "a", "a" + "**a" * 150, "(" * 5000 + "a" + ")" * 5000],
    ids=["brackets", "signs", "powers", "past-the-stack"],
)
def test_a_deep_nest_is_the_language_s_error_however_deep_the_stack(text):
    """A bracket, sign or power costs the parser several Python frames, so how
    deep it can go depends on the caller's stack (under mutation testing, about
    60 levels); past the limit, or past what the stack allows, it is the
    language's located error, never a ``RecursionError`` (#1344)."""
    with pytest.raises(ValueError, match="nested too deeply") as info:
        read(text)
    assert 0 < info.value.position <= 300


def test_side_by_side_nests_do_not_add_up_and_a_chain_reaches_the_limit():
    """Each rule restores the depth it entered at, so five 40-deep nests side by
    side parse; and a chain of 99 operators is exactly 100 levels."""
    deep = "(" * 40 + "a" + ")" * 40
    assert read(" + ".join([deep] * 5)) == "(+ (+ (+ (+ a a) a) a) a)"
    assert read("a" + " + a" * 99).count("+") == 99


@pytest.fixture
def shallow_stack():
    """Leave the parser about 150 frames, as a caller deep in its own stack
    would; restores the limit."""
    import inspect
    import sys

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack()) + 150)
    yield
    sys.setrecursionlimit(limit)


def test_a_nest_the_stack_cannot_hold_is_located_at_the_token_reached(shallow_stack):
    """Below MAX_DEPTH, but past what the caller's stack holds: the parse stops
    with the language's error at the bracket it reached, not ``RecursionError``."""
    text = "(" * 90 + "a" + ")" * 90
    with pytest.raises(ValueError, match="nested too deeply to read at position") as info:
        read(text)
    assert text[info.value.position] == "("
