"""The one tokenizer behind every aquakin expression language.

It was three near-identical copies until the languages were put on a single
lexer; these pin the behaviour all three relied on, in one place.
"""

import re

import pytest

from aquakin.core.lexer import SYMBOLS, Token, located, prefixed, spell, tokenize


def kinds(text):
    return [t.kind for t in tokenize(text)]


def test_every_symbol_is_read():
    """So a grammar that uses a symbol gets a token for it, and one that does
    not refuses it where it parses rather than here."""
    for char, kind in SYMBOLS.items():
        assert kinds(char) == [kind, "EOF"]
    assert kinds("**") == ["POW", "EOF"]
    # ** is taken before *, so a power is never two multiplications.
    assert kinds("a**b") == ["IDENT", "POW", "IDENT", "EOF"]
    assert tokenize("a**b")[1] == Token("POW", "**", 1)
    assert kinds("a*b") == ["IDENT", "STAR", "IDENT", "EOF"]


def test_a_stream_of_everything():
    assert kinds("2.5e-3*[SS] + {pH} / f(x, y)") == [
        "NUMBER", "STAR", "LBRACK", "IDENT", "RBRACK",
        "PLUS", "LBRACE", "IDENT", "RBRACE",
        "SLASH", "IDENT", "LPAREN", "IDENT", "COMMA", "IDENT", "RPAREN", "EOF",
    ]  # fmt: skip


@pytest.mark.parametrize("text", ["1", "1.5", ".5", "1e3", "1E3", "1e-3", "1e+3", "12.34e-5"])
def test_numbers_that_are_one_token(text):
    assert kinds(text) == ["NUMBER", "EOF"]
    assert float(tokenize(text)[0].value) == float(text)


@pytest.mark.parametrize("text", ["1e", "1e+", "1E-"])
def test_an_exponent_needs_a_digit(text):
    """The subtle rule, and the reason this lives in one place: "1e" is the
    number 1 followed by the name "e", so a caller reports a parse error naming
    the token instead of this raising on a malformed float."""
    assert kinds(text)[0] == "NUMBER"
    assert tokenize(text)[0].value == "1"
    assert "IDENT" in kinds(text)


def test_whitespace_is_skipped_and_positions_are_the_text_s():
    tokens = tokenize("  a +  b")
    assert [t.kind for t in tokens] == ["IDENT", "PLUS", "IDENT", "EOF"]
    assert [t.pos for t in tokens] == [2, 4, 7, 8]


def test_the_offset_shifts_every_position():
    """For a caller that has already taken a prefix off the text, so a position
    in a message points into what the user actually wrote."""
    plain = tokenize("a + b")
    shifted = tokenize("a + b", offset=10)
    assert [t.pos + 10 for t in plain] == [t.pos for t in shifted]


def test_each_language_raises_its_own_error():
    class Mine(ValueError):
        pass

    with pytest.raises(Mine, match=re.escape("Unexpected character '@' at position 2")) as excinfo:
        tokenize("a @ b", error=Mine)
    # The offset is also an attribute, for the editor to mark the character.
    assert excinfo.value.position == 2
    with pytest.raises(Mine, match=re.escape("'1.2.3' at position 0 is not a number")):
        tokenize("1.2.3", error=Mine)
    # The default keeps it a plain ValueError.
    with pytest.raises(ValueError, match="Unexpected character '@' at position 0"):
        tokenize("@")


def test_a_kind_is_spelled_as_a_message_should_name_it():
    """A kind is an internal name; a reader needs the character they typed."""
    assert spell("RPAREN") == "')'"
    assert spell("POW") == "'**'"
    assert spell("NUMBER") == "a number"
    assert spell("IDENT") == "a name"
    assert spell("EOF") == "the end of the expression"
    assert spell("WHATEVER") == "'WHATEVER'"


def test_a_token_carries_what_it_was_read_from():
    token = tokenize("abc")[0]
    assert token == Token("IDENT", "abc", 0)


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        # A leading-dot number needs a digit after the dot, not before it.
        ("x*.5", [("IDENT", "x"), ("STAR", "*"), ("NUMBER", ".5")]),
        # Underscores: a name may start with one; a number may group digits.
        ("_x1 + a_b", [("IDENT", "_x1"), ("PLUS", "+"), ("IDENT", "a_b")]),
        ("1_000", [("NUMBER", "1_000")]),
        ("1e1_0", [("NUMBER", "1e1_0")]),
        # A letter that is not e/E ends a number; one that is starts an
        # exponent only when a digit (after an optional sign) follows.
        ("2X5", [("NUMBER", "2"), ("IDENT", "X5")]),
        ("1eX5", [("NUMBER", "1"), ("IDENT", "eX5")]),
    ],
)
def test_where_a_number_or_a_name_ends(text, tokens):
    assert [(t.kind, t.value) for t in tokenize(text)] == [*tokens, ("EOF", "")]


def test_a_dot_with_no_digit_after_it_is_refused():
    """At the end of the text a dot has no digit to start a number with: it is
    an unexpected character, not an index past the end."""
    with pytest.raises(ValueError, match=re.escape("Unexpected character '.' at position 1")):
        tokenize("a.")


def test_every_position_includes_the_offset():
    """Tokens of every kind, and both lexer errors, report the position in the
    caller's text."""
    assert [t.pos for t in tokenize("a + 1", offset=5)] == [5, 7, 9, 10]
    for text, message, position in [
        ("@", "Unexpected character '@' at position 5", 5),
        ("1.2.3", "'1.2.3' at position 5 is not a number", 5),
    ]:
        with pytest.raises(ValueError, match=re.escape(message)) as excinfo:
            tokenize(text, offset=5)
        assert excinfo.value.position == position


class _LangError(ValueError):
    pass


def test_prefixed_keeps_the_class_and_the_position():
    exc = prefixed(located(_LangError, "bad", 7), "the flow")
    assert type(exc) is _LangError
    assert exc.args == ("the flow: bad",)
    assert exc.position == 7


def test_prefixed_leaves_an_error_without_a_position_without_one():
    exc = prefixed(_LangError("bad"), "the flow")
    assert type(exc) is _LangError
    assert exc.args == ("the flow: bad",)
    assert "position" not in vars(exc)
