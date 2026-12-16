"""Parser unit tests."""

import re

import jax.numpy as jnp
import pytest

from aquakin.core.context import CompileContext
from aquakin.core.nodes import (
    AddNode,
    ArrheniusNode,
    ConditionNode,
    ConstantNode,
    MultiplyNode,
    NegateNode,
    ParamNode,
    PowerNode,
    SpeciesNode,
    SubtractNode,
    pHSwitchNode,
)
from aquakin.core.parser import ParseError, parse_rate_expression


def test_number_literal():
    tree = parse_rate_expression("1.5")
    assert isinstance(tree, ConstantNode)
    assert tree.value == 1.5


def test_scientific_notation():
    tree = parse_rate_expression("1.6e2")
    assert isinstance(tree, ConstantNode)
    assert tree.value == 160.0


def test_species_with_charge():
    tree = parse_rate_expression("[Br-]")
    assert isinstance(tree, SpeciesNode)
    assert tree.name == "Br-"


def test_species_with_digits_and_charge():
    tree = parse_rate_expression("[BrO3-]")
    assert isinstance(tree, SpeciesNode)
    assert tree.name == "BrO3-"


def test_param_reference():
    tree = parse_rate_expression("k1")
    assert isinstance(tree, ParamNode)
    assert tree.name == "k1"


def test_simple_product():
    tree = parse_rate_expression("k1 * [O3] * [Br-]")
    assert isinstance(tree, MultiplyNode)
    # Left-associative: (k1 * [O3]) * [Br-].
    assert tree == MultiplyNode(
        MultiplyNode(ParamNode("k1"), SpeciesNode("O3")), SpeciesNode("Br-")
    )


def test_unary_minus():
    tree = parse_rate_expression("-k * [A]")
    assert isinstance(tree, MultiplyNode)
    assert isinstance(tree.left, NegateNode)
    # Unary minus binds tighter than *: (-k) * [A].
    assert tree == MultiplyNode(NegateNode(ParamNode("k")), SpeciesNode("A"))


def test_parenthesised_expression():
    tree = parse_rate_expression("(1 + 2) * 3")
    assert isinstance(tree, MultiplyNode)
    assert isinstance(tree.left, AddNode)
    assert tree == MultiplyNode(
        AddNode(ConstantNode(1.0), ConstantNode(2.0)), ConstantNode(3.0)
    )


def test_subtract():
    tree = parse_rate_expression("k - 1")
    assert isinstance(tree, SubtractNode)
    assert tree == SubtractNode(ParamNode("k"), ConstantNode(1.0))


def test_condition_reference_simple():
    tree = parse_rate_expression("{pH}")
    assert isinstance(tree, ConditionNode)
    assert tree.field_name == "pH"


def test_condition_reference_in_expression():
    tree = parse_rate_expression("k * [O3] * 10 ** ({pH} - 14)")
    assert isinstance(tree, MultiplyNode)
    # ** binds tighter than *, and the parenthesized exponent is one subtree.
    assert tree == MultiplyNode(
        MultiplyNode(ParamNode("k"), SpeciesNode("O3")),
        PowerNode(
            ConstantNode(10.0), SubtractNode(ConditionNode("pH"), ConstantNode(14.0))
        ),
    )


def test_condition_reference_underscore_name():
    tree = parse_rate_expression("{fluence_rate}")
    assert isinstance(tree, ConditionNode)
    assert tree.field_name == "fluence_rate"


def test_unclosed_condition_brace():
    with pytest.raises(ParseError, match=re.escape("Expected '}' at position 3")):
        parse_rate_expression("{pH")


def test_empty_condition_brace():
    with pytest.raises(ParseError, match=re.escape("Expected a name at position 1")):
        parse_rate_expression("{}")


@pytest.mark.parametrize("expr", ["1e3", "1.6e2", "1.5e-2", "2E+3"])
def test_valid_exponent_still_parses(expr):
    assert parse_rate_expression(expr) is not None


def test_arrhenius_function():
    tree = parse_rate_expression("arrhenius(A, Ea)")
    assert isinstance(tree, ArrheniusNode)
    assert tree == ArrheniusNode(ParamNode("A"), ParamNode("Ea"))


def test_pH_switch_function():
    tree = parse_rate_expression("pH_switch(pKa)")
    assert isinstance(tree, pHSwitchNode)
    assert tree == pHSwitchNode(ParamNode("pKa"))


def test_monod_function():
    from aquakin.core.nodes import MonodNode
    tree = parse_rate_expression("monod([SS], KS)")
    assert isinstance(tree, MonodNode)
    assert tree == MonodNode(SpeciesNode("SS"), ParamNode("KS"))


def test_monod_inh_function():
    from aquakin.core.nodes import MonodInhibitionNode
    tree = parse_rate_expression("monod_inh([SO], KOH)")
    assert isinstance(tree, MonodInhibitionNode)
    assert tree == MonodInhibitionNode(SpeciesNode("SO"), ParamNode("KOH"))


def test_monod_ratio_function():
    from aquakin.core.nodes import MonodRatioNode
    tree = parse_rate_expression("monod_ratio([XS], [XH], KX)")
    assert isinstance(tree, MonodRatioNode)
    # Arguments in order: monod_ratio(A, B, K).
    assert tree == MonodRatioNode(SpeciesNode("XS"), SpeciesNode("XH"), ParamNode("KX"))


def test_safe_div_function():
    from aquakin.core.nodes import SafeDivideNode, SpeciesNode

    tree = parse_rate_expression("safe_div([S_va], [S_va] + [S_bu])")
    assert isinstance(tree, SafeDivideNode)
    # Arguments in order: safe_div(num, denom), the denominator a whole sum.
    assert tree == SafeDivideNode(
        SpeciesNode("S_va"), AddNode(SpeciesNode("S_va"), SpeciesNode("S_bu"))
    )


def test_monod_wrong_arity():
    with pytest.raises(ParseError, match=re.escape("monod() takes 2 argument(s) (X, K), got 1")):
        parse_rate_expression("monod([SS])")
    with pytest.raises(ParseError, match=re.escape("monod_ratio() takes 3 argument(s)")):
        parse_rate_expression("monod_ratio([A], [B])")
    with pytest.raises(ParseError, match=re.escape("safe_div() takes 2 argument(s)")):
        parse_rate_expression("safe_div([A])")


def test_unknown_function_rejected():
    with pytest.raises(ParseError, match="Unknown function 'foo'"):
        parse_rate_expression("foo(1, 2)")


def test_unknown_function_message_lists_all_builtins():
    """The 'unknown function' message is derived from the registry, so it lists
    every built-in -- including pH_inhibit, which the old hand-written message
    omitted."""
    with pytest.raises(ParseError) as exc:
        parse_rate_expression("phinhibit(a)")
    msg = str(exc.value)
    for fn in ("arrhenius", "pH_switch", "pH_inhibit", "monod",
               "monod_inh", "monod_ratio", "monod_inh_ratio"):
        assert fn in msg


def test_function_registry_is_derived_from_the_nodes():
    """The built-in registry is discovered from the nodes: each entry's key is
    the node's own ``FUNCTION_NAME`` and its argument names are the node's
    dataclass fields. So a domain-function node registers its grammar from its
    own class body -- there is no separate table to keep in sync."""
    import dataclasses

    from aquakin.core.parser import _FUNCTIONS

    assert _FUNCTIONS  # non-empty
    for name, (node_cls, arg_names) in _FUNCTIONS.items():
        assert node_cls.__dict__["FUNCTION_NAME"] == name
        assert arg_names == tuple(f.name for f in dataclasses.fields(node_cls))


def test_pH_inhibit_wrong_arity():
    with pytest.raises(ParseError, match=r"pH_inhibit\(\) takes 2"):
        parse_rate_expression("pH_inhibit(a)")


def test_unexpected_character():
    with pytest.raises(ParseError, match="Unexpected character '@' at position 4"):
        parse_rate_expression("k * @")


def test_unbalanced_parens():
    with pytest.raises(ParseError, match=re.escape("Expected ')' at position 8, got the end of the expression")):
        parse_rate_expression("(k * [A]")


def test_trailing_tokens():
    with pytest.raises(ParseError, match="Unexpected token 'foo' at position 8"):
        parse_rate_expression("k * [A] foo")


@pytest.mark.parametrize("expr", ["", "   ", "\t \n"])
def test_empty_or_whitespace_expression_is_parse_error(expr):
    """An empty or whitespace-only expression has no primary, so the parser hits
    EOF in `_primary` and raises rather than returning None."""
    with pytest.raises(ParseError, match="got the end of the expression in expression"):
        parse_rate_expression(expr)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("[]", "Expected species name after '[' at position 0, got ']'"),
        ("[3A]", "Expected species name after '[' at position 0, got '3'"),
        ("[Br -]", "Expected ']' at position 4, got '-'"),
    ],
)
def test_malformed_species_bracket_is_parse_error(expr, message):
    """`[` must be followed by an identifier species name: empty brackets and a
    digit-leading name fail; whitespace splitting a charge suffix (`[Br -]`) ends
    the name early and leaves a stray `-]` that fails to close the bracket. (The
    `{}` counterpart is already covered.)"""
    with pytest.raises(ParseError, match=re.escape(message)):
        parse_rate_expression(expr)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("{3}", "Expected a name at position 1, got '3'"),
        ("{a b}", "Expected '}' at position 3, got 'b'"),
        ("{1pH}", "Expected a name at position 1, got '1'"),
    ],
)
def test_malformed_condition_brace_is_parse_error(expr, message):
    """`{` must wrap exactly one identifier: a number, two idents, or a digit-led
    name all fail."""
    with pytest.raises(ParseError, match=re.escape(message)):
        parse_rate_expression(expr)


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("max()", "Unexpected token ')' at position 4"),
        ("monod([SS],,KS)", "Unexpected token ',' at position 11"),
        ("max(1,)", "max() takes 2 or more argument(s) (a, b), got 1"),
    ],
)
def test_bad_arglist_is_parse_error(expr, message):
    """An empty argument list, or a doubled comma, leaves a primary with no
    expression to parse; `max(1,)` parses but then fails the arity check."""
    with pytest.raises(ParseError, match=re.escape(message)):
        parse_rate_expression(expr)


def test_a_trailing_comma_is_allowed_as_in_python():
    """`f(a, b,)` is legal Python, so a long call written across lines does not
    make its last argument special."""
    assert parse_rate_expression("monod([SS], KS,)") == parse_rate_expression("monod([SS], KS)")


def test_max_folds_when_given_more_than_two_arguments():
    """Python's `max` is variadic; `max(a, b, c)` reads as `max(max(a, b), c)`,
    which is exact because max is associative."""
    assert parse_rate_expression("max(k1, k2, k3)") == parse_rate_expression("max(max(k1, k2), k3)")


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("1 2", "Unexpected token '2' at position 2"),
        ("1.2.3", "'1.2.3' at position 0 is not a number"),
        ("[A] [B]", "Unexpected token '[' at position 4"),
        ("1e", "Unexpected token 'e' at position 1"),
        ("1e+", "Unexpected token 'e' at position 1"),
        ("2.5e", "Unexpected token 'e' at position 3"),
        ("3E-", "Unexpected token 'E' at position 1"),
    ],
)
def test_adjacent_primaries_without_operator_is_parse_error(expr, message):
    """Two primaries with no operator between them leave trailing tokens after the
    first expression parses, which `parse()` rejects. An exponent marker with no
    digits is one such case: the shared tokenizer reads "1e" as the number 1 and
    the name "e", so it is a ParseError, not a bare float() ValueError."""
    with pytest.raises(ParseError, match=re.escape(message)):
        parse_rate_expression(expr)


def test_max_function_parses():
    """`max(a, b)` is a built-in but had no parse test (only an eval test)."""
    from aquakin.core.nodes import MaxNode
    tree = parse_rate_expression("max(0, [A] - 3.0)")
    assert isinstance(tree, MaxNode)
    assert tree == MaxNode(
        ConstantNode(0.0), SubtractNode(SpeciesNode("A"), ConstantNode(3.0))
    )


def test_monod_inh_ratio_function_parses():
    """`monod_inh_ratio(A, B, K)` is a built-in but had no direct parse test."""
    from aquakin.core.nodes import MonodInhibitionRatioNode
    tree = parse_rate_expression("monod_inh_ratio([XPHA], [XPAO], KPHA)")
    assert isinstance(tree, MonodInhibitionRatioNode)
    assert tree == MonodInhibitionRatioNode(
        SpeciesNode("XPHA"), SpeciesNode("XPAO"), ParamNode("KPHA")
    )


def test_full_expression_compiles_and_evaluates():
    """End-to-end compile + evaluate of a parsed expression."""
    tree = parse_rate_expression("k1 * [A] + 2.0")
    ctx = CompileContext(
        species_index={"A": 0},
        param_index={"rxn.k1": 0},
        condition_fields=frozenset(),
        reaction_name="rxn",
    )
    fn = tree.compile(ctx)
    C = jnp.asarray([3.0])
    params = jnp.asarray([5.0])
    result = float(fn(C, params, {}, 0))
    assert result == pytest.approx(5.0 * 3.0 + 2.0)



# ---------------------------------------------------------------------------
# Species names with charges: adjacent tokens inside [...] join into one name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("[H+]", "H+"),
        ("[Br-]", "Br-"),
        ("[BrO3-]", "BrO3-"),
        ("[Ca2+]", "Ca2+"),
        ("[Fe+3]", "Fe+3"),  # an integer after the sign joins the name
        ("[SO4-2]", "SO4-2"),
        ("[e-aq]", "e-aq"),  # an identifier after the sign joins it too
        ("[H2O2]", "H2O2"),
    ],
)
def test_a_charged_species_name_is_read_whole(text, name):
    node = parse_rate_expression(text)
    assert isinstance(node, SpeciesNode)
    assert node.name == name


@pytest.mark.parametrize(
    ("text", "position"),
    [
        ("[Br -]", 4),  # whitespace ends the name; the sign is left over
        ("[A+1.5]", 3),  # a decimal is not part of a name
        ("[A+1e3]", 3),  # nor is a number with an exponent
        ("[A+1E3]", 3),
    ],
)
def test_a_species_name_stops_at_whitespace_or_a_non_integer(text, position):
    with pytest.raises(ParseError, match=rf"Expected '\]' at position {position}") as excinfo:
        parse_rate_expression(text)
    assert excinfo.value.position == position


@pytest.mark.parametrize(
    ("text", "message", "position"),
    [
        ("k * [3]", "Expected species name after '\\['", 5),
        ("k * foo(1)", "Unknown function 'foo'", 4),  # at the function's name
        ("k + monod(1)", "monod\\(\\) takes 2 argument", 4),
        ("k * )", "Unexpected token '\\)' at position 4", 4),
        ("(k", "Expected '\\)' at position 2", 2),
    ],
)
def test_a_parse_error_carries_its_position(text, message, position):
    """The flowsheet editor marks the character from ``.position``."""
    with pytest.raises(ParseError, match=message) as excinfo:
        parse_rate_expression(text)
    assert excinfo.value.position == position


def test_an_unknown_function_lists_the_known_ones_and_how_to_add_one():
    with pytest.raises(ParseError, match="Unknown function 'foo'") as excinfo:
        parse_rate_expression("foo(1)")
    message = str(excinfo.value)
    assert re.search(r"Available functions are: (\w+, )+\w+\.", message)
    assert "monod, " in message
    assert (
        "A function defined outside aquakin has to be registered with "
        "aquakin.register_rate_function() before the model is loaded."
    ) in message


def test_a_parse_error_quotes_the_whole_expression():
    with pytest.raises(
        ParseError, match=re.escape("Unexpected token ')' at position 4 in expression 'k * )'")
    ):
        parse_rate_expression("k * )")
    with pytest.raises(
        ParseError,
        match=re.escape("Expected ']' at position 6, got the end of the expression in expression 'k * [A'"),
    ):
        parse_rate_expression("k * [A")


@pytest.mark.parametrize(
    "text",
    ["(" * 250 + "k" + ")" * 250, " + ".join(["k * [A]"] * 1200)],
    ids=["brackets", "flat-sum"],
)
def test_a_too_deep_rate_expression_is_a_parse_error_with_a_position(text):
    """It raised a bare ``RecursionError`` (at parse, or for the flat sum when
    the model was compiled), which ``ParseError`` handlers missed (#1344)."""
    with pytest.raises(ParseError, match="nested too deeply") as info:
        parse_rate_expression(text)
    assert 0 < info.value.position < len(text)


@pytest.mark.parametrize(
    "text, position",
    [("1 +", 3), ("", 0), ("k * (", 5)],
)
def test_the_text_running_out_says_the_end_of_the_expression(text, position):
    """The rate language named the end-of-text token by its empty value
    (``Unexpected token ''``), where the time, control-law and measure languages
    say "the end of the expression" through the shared ``describe`` (#1423)."""
    with pytest.raises(ParseError) as info:
        parse_rate_expression(text)
    assert str(info.value) == (
        f"Expected a number, a name, '[species]', '{{condition}}' or '(' at position "
        f"{position}, got the end of the expression in expression {text!r}"
    )
    assert info.value.position == position


def test_an_unknown_rate_function_gets_the_shared_did_you_mean():
    """``sqrtt(1)`` got "Did you mean: sqrt?" in the time and control-law
    languages and no hint in the rate language (#1423)."""
    with pytest.raises(ParseError, match=r"loaded\. Did you mean: sqrt\?$"):
        parse_rate_expression("sqrtt(1)")
    with pytest.raises(ParseError) as info:
        parse_rate_expression("zzz(1)")
    assert "Did you mean" not in str(info.value)
