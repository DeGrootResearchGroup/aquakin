"""``core.constant_fold.constant_value``: a literal-only subtree folds to its
value by the nodes' own ``op``; anything that reads the state does not."""

import math

import pytest

from aquakin.core.constant_fold import constant_value
from aquakin.core.parser import parse_rate_expression


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("3", 3.0),
        ("-1", -1.0),
        ("1/2", 0.5),
        ("2 - 1", 1.0),
        ("2**-1", 0.5),
        ("exp(1)", math.e),
        ("max(1, 2, 3)", 3.0),
        ("monod(1, 1)", 0.5),
    ],
)
def test_a_literal_subtree_folds_to_its_value(text, value):
    assert constant_value(parse_rate_expression(text)) == pytest.approx(value, rel=1e-15, abs=0)


@pytest.mark.parametrize(
    "text",
    ["[A]", "k", "{T}", "1 + [A]", "2 * k", "arrhenius(1, 2)", "pH_switch(7)"],
)
def test_a_subtree_reading_a_state_parameter_or_condition_does_not_fold(text):
    """A species, a parameter, a condition, or a function that reads one (its
    ``EXTRA_CONDITIONS``) leaves the value unknown."""
    assert constant_value(parse_rate_expression(text)) is None
