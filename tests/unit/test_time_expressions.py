"""Expressions of time: the shared engine behind an operating value that varies
on a schedule (an influent's flow, a setpoint).

The reading needs no plant, so these are pure; that an influent actually follows
one is ``tests/integration``.
"""

import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.core.time_expr import (
    CONSTANTS,
    FUNCTIONS,
    TimeExpressionError,
    compile_time_expression,
    has_unlocated_switch,
    is_time_expression,
    time_expression_reads,
)


def value(text, t, **kw):
    return float(compile_time_expression(text, **kw)(t))


@pytest.mark.parametrize(
    ("text", "t", "expected"),
    [
        ("1", 0.0, 1.0),
        ("t", 3.5, 3.5),
        ("-t", 3.5, -3.5),
        ("+t", 3.5, 3.5),
        ("2*t + 1", 3.0, 7.0),
        ("t/4", 3.0, 0.75),
        ("(t + 1)*2", 3.0, 8.0),
        ("1e3*t", 2.0, 2000.0),
        # A signed exponent takes a different path through the scanner than an
        # unsigned one, so both are exercised.
        ("1e-3*t", 2.0, 0.002),
        ("1E+3*t", 2.0, 2000.0),
        # ** is right-associative, as in Python: 2**(3**2), not (2**3)**2.
        ("2**3**2", 0.0, 512.0),
        ("-2**2", 0.0, -4.0),
        ("2**-1", 0.0, 0.5),
        ("pi", 0.0, math.pi),
        ("e", 0.0, math.e),
    ],
)
def test_the_arithmetic(text, t, expected):
    assert value(text, t) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "t", "expected"),
    [
        ("sin(0)", 0.0, 0.0),
        ("cos(0)", 0.0, 1.0),
        ("exp(0)", 0.0, 1.0),
        ("log(e)", 0.0, 1.0),
        ("log10(100)", 0.0, 2.0),
        ("sqrt(9)", 0.0, 3.0),
        ("abs(0-3)", 0.0, 3.0),
        ("floor(2.7)", 0.0, 2.0),
        ("min(2, 5)", 0.0, 2.0),
        ("max(2, 5)", 0.0, 5.0),
        ("mod(7, 4)", 0.0, 3.0),
        ("clip(t, 0, 10)", 99.0, 10.0),
        ("clip(t, 0, 10)", -5.0, 0.0),
        # step is the AD-safe stand-in for an if: 1 from zero up, 0 below.
        ("step(t)", 1.0, 1.0),
        ("step(t)", 0.0, 1.0),
        ("step(t)", -1.0, 0.0),
    ],
)
def test_the_functions(text, t, expected):
    assert value(text, t) == pytest.approx(expected, rel=1e-6, abs=0)


def test_every_declared_function_and_constant_can_be_called():
    """So the tables and the parser cannot drift apart."""
    for name, (_, arities) in FUNCTIONS.items():
        args = ", ".join(["1"] * min(arities))
        assert np.isfinite(value(f"{name}({args})", 0.0))
    for name in CONSTANTS:
        assert value(name, 0.0) == pytest.approx(CONSTANTS[name])


def test_a_diurnal_flow():
    """The motivating case: a daily swing about a mean, on a plant on days."""
    f = compile_time_expression("18446 + 4000*sin(2*pi*t)")
    assert float(f(0.0)) == pytest.approx(18446.0)
    assert float(f(0.25)) == pytest.approx(22446.0)
    assert float(f(0.75)) == pytest.approx(14446.0)
    # A whole day later it is back where it started.
    assert float(f(1.0)) == pytest.approx(float(f(0.0)))


def test_a_number_is_a_constant_not_an_expression():
    """So a plain setting keeps costing nothing and reads the same either way."""
    assert not is_time_expression(2000.0)
    assert not is_time_expression("2000")
    assert not is_time_expression("1e4")
    assert is_time_expression("2000 + t")
    assert not is_time_expression(None)
    for given in (2000.0, "2000", 2000):
        assert value(given, 12345.0) == 2000.0


@pytest.mark.parametrize(
    ("text", "t", "expected"),
    [
        ("1 / t", 0.0, math.inf),  # a Python float for t
        ("1 / t", 0, math.inf),  # an int
        ("1 / 0", 5.0, math.inf),  # constants alone
        ("(0 - 1) ** 0.5", 5.0, math.nan),  # not Python's complex result
        ("t / 2", 3, 1.5),  # an int t still divides as a float
    ],
)
def test_the_arithmetic_is_jaxs_whatever_t_is(text, t, expected):
    """Every leaf is a float array, so the operators run as JAX arithmetic even
    when ``t`` is a Python number and when a sub-expression has no ``t`` at
    all: a division by zero gives ``inf``, as it does inside a solve, rather
    than raising ``ZeroDivisionError``."""
    got = float(compile_time_expression(text)(t))
    if math.isnan(expected):
        assert math.isnan(got)
    else:
        assert got == expected


def test_the_time_scale_puts_an_expression_on_the_callers_clock():
    """An expression written in days, read by a plant running on hours: six
    hours in is a quarter of the way through the day's cycle."""
    f = compile_time_expression("sin(2*pi*t)", time_scale=1 / 24)
    assert float(f(6.0)) == pytest.approx(1.0)
    assert float(f(24.0)) == pytest.approx(0.0, abs=1e-12)
    # A scale of exactly 1 is the identity, so the common case adds no work.
    assert value("t", 3.0, time_scale=1.0) == 3.0


def test_it_is_jit_grad_and_vmap_clean():
    """It is evaluated inside the solve, so it has to trace, differentiate and
    batch like any other term of the right-hand side."""
    f = compile_time_expression("100 + 10*t**2")
    assert float(jax.jit(f)(2.0)) == pytest.approx(140.0)
    assert float(jax.grad(f)(2.0)) == pytest.approx(40.0)
    np.testing.assert_allclose(
        np.asarray(jax.vmap(f)(jnp.array([0.0, 1.0, 2.0]))), [100.0, 110.0, 140.0]
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "the expression is empty"),
        ("   ", "the expression is empty"),
        ("t +", "expected a number, 't' or '('"),
        ("sin(", "expected a number, 't' or '('"),
        ("(t", "expected ')'"),
        ("t 2", "expected an operator"),
        ("t @ 2", "Unexpected character '@'"),
        ("1.2.3", "is not a number"),
        # "1e" is deliberately the number 1 followed by the name "e", so it
        # reads as a parse error rather than a bare float() failure.
        ("1e", "expected an operator"),
        ("1e+", "expected an operator"),
        # Arity is checked against the table, so a typo'd call is caught here.
        ("sin(t, 1)", "sin() takes 1 argument(s), got 2"),
        ("min(t)", "min() takes 2 or more argument(s), got 1"),
        ("clip(t, 1, 2, 3)", "clip() takes 3 argument(s), got 4"),
        ("clip(t, 1)", "clip() takes 3 argument(s), got 2"),
        # A bracket is a species in a control law, and nothing in time.
        ("[t] + 1", "expected a number, 't' or '(', got '[' at position 0"),
    ],
)
def test_what_is_refused(text, message):
    with pytest.raises(TimeExpressionError, match=re.escape(message)):
        compile_time_expression(text)


def test_an_unknown_name_is_hinted():
    with pytest.raises(TimeExpressionError, match="Did you mean: sin"):
        compile_time_expression("sinn(t)")
    with pytest.raises(TimeExpressionError, match="Did you mean: pi"):
        compile_time_expression("2*pii")


def test_an_unknown_name_says_what_it_could_have_been():
    with pytest.raises(TimeExpressionError, match=re.escape("is not a value an expression")):
        compile_time_expression("x + 1")
    with pytest.raises(TimeExpressionError, match=re.escape("is not a function an expression")):
        compile_time_expression("wobble(t)")


def test_an_error_names_what_was_being_read():
    """The message reaches a user who gave one field of one unit, so it has to
    say which."""
    with pytest.raises(TimeExpressionError, match=re.escape("the flow of influent 'feed':")):
        compile_time_expression("t +", what="the flow of influent 'feed'")


def test_a_syntax_error_is_a_value_error():
    assert issubclass(TimeExpressionError, ValueError)
    with pytest.raises(ValueError, match="empty"):
        compile_time_expression("")


def test_every_value_is_a_float_array_even_from_integers():
    """Every leaf returns a float array, so integer literals and an integer
    clock still give float arithmetic (``1/0`` is ``inf``, not an exception)."""
    for value, t, expected in [("2*3", 0.0, 6.0), ("t*3", 2, 6.0), ("t", 2, 2.0)]:
        out = compile_time_expression(value)(t)
        assert out.dtype == jnp.float64
        assert float(out) == expected


@pytest.mark.parametrize(
    ("value", "t", "expected"),
    [
        ("max(t, 1, 2)", 5.0, 5.0),  # the clock in the first, folded-left argument
        ("max(0, 1, t)", 5.0, 5.0),  # ... and in the last
        ("min(t, 9, 8)", 1.0, 1.0),
    ],
)
def test_an_associative_call_folds_every_argument(value, t, expected):
    assert float(compile_time_expression(value)(t)) == expected


def test_a_time_scale_converts_the_clock():
    """``time_scale`` is the factor from the caller's clock to the expression's."""
    assert float(compile_time_expression("t", time_scale=2.0)(3.0)) == 6.0
    assert float(compile_time_expression("t", time_scale=1.0)(3.0)) == 3.0


def test_an_unknown_name_lists_what_can_be_read():
    builtins = ", ".join(sorted(FUNCTIONS))
    with pytest.raises(
        TimeExpressionError,
        match=re.escape(
            "value: 'tt' at position 0 is not a value an expression of time can read. "
            f"Use 't', {', '.join(sorted(CONSTANTS))}, or one of {builtins}. Did you mean: t?"
        ),
    ):
        compile_time_expression("tt + 1")
    with pytest.raises(
        TimeExpressionError,
        match=re.escape(f"value: 'foo' at position 0 is not a function an expression of time can call. Built-ins are: {builtins}."),
    ):
        compile_time_expression("foo(t)")


# -- named constants --------------------------------------------------------


def test_constants_are_read_at_their_given_values_or_the_evaluations():
    f = compile_time_expression("Q0 + A*sin(2*pi*t)", constants={"Q0": 385.0, "A": 75.0})
    assert float(f(0.25)) == 460.0
    assert float(f(0.25, {"Q0": 400.0, "A": 10})) == 410.0  # an int is read as a float


def test_a_constant_is_differentiable():
    f = compile_time_expression("Q0*exp(-k*t)", constants={"Q0": 2.0, "k": 0.5})
    grad = jax.grad(lambda v: f(2.0, {"Q0": v[0], "k": v[1]}))(jnp.asarray([2.0, 0.5]))
    np.testing.assert_allclose(grad, [math.exp(-1.0), -2.0 * 2.0 * math.exp(-1.0)], rtol=1e-15)


def test_constants_are_not_rescaled_by_the_time_scale():
    f = compile_time_expression("A*t", constants={"A": 3.0}, time_scale=1 / 24)
    assert float(f(48.0)) == pytest.approx(6.0, rel=1e-15)


def test_the_names_an_expression_reads():
    assert time_expression_reads("Q0 + A*sin(2*pi*t) + Q0", ("Q0", "A", "B")) == ("Q0", "A", "t")
    assert time_expression_reads("2*pi") == ()
    assert time_expression_reads(5.0, ("A",)) == ()


@pytest.mark.parametrize("name", ["t", "e", "clip"])
def test_a_constant_cannot_take_a_name_the_expression_reads(name):
    message = (
        f"flow: the constant '{name}' takes a name the expression already gives a meaning "
        "(the clock 't', 'pi', 'e' or a function); rename it"
    )
    with pytest.raises(TimeExpressionError, match=f"^{re.escape(message)}$"):
        compile_time_expression("1 + t", constants={name: 1.0}, what="flow")


def test_an_unknown_name_lists_the_constants():
    with pytest.raises(TimeExpressionError, match=r"'Q1' at position 0 .* Use 't', 'Q0', 'A', e, pi"):
        compile_time_expression("Q1 + t", constants={"Q0": 1.0, "A": 2.0})


def test_reading_the_names_says_what_the_expression_is():
    with pytest.raises(TimeExpressionError, match=r"^value: 'Q1' at position 0"):
        time_expression_reads("Q1 + t")
    with pytest.raises(TimeExpressionError, match=r"^flow: 'Q1' at position 0"):
        time_expression_reads("Q1 + t", what="flow")


def test_a_constant_given_as_an_integer_is_read_as_a_float():
    """``2**40`` squared overflows a 64-bit integer, not a float."""
    f = compile_time_expression("Q0*Q0", constants={"Q0": 1.0})
    assert float(f(0.0, {"Q0": 2**40})) == 2.0**80


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "Infinity", "1e999"])
def test_a_non_finite_plain_number_is_refused(value):
    """Text that reads as a non-finite number is refused rather than compiled
    to a NaN or infinite constant, as the editor's form sends it (#1341)."""
    with pytest.raises(TimeExpressionError, match=r"the flow: .* is not a finite number"):
        compile_time_expression(value, what="the flow")
    with pytest.raises(TimeExpressionError, match=r"the flow: .* is not a finite number"):
        time_expression_reads(value, what="the flow")
    # A finite number stays a constant that reads nothing.
    assert float(compile_time_expression("1e3")(5.0)) == 1000.0
    assert time_expression_reads("1e3") == ()


@pytest.mark.parametrize(
    ("text", "position"),
    [
        ("t + ", 4),
        ("2 * foo(t)", 4),
        ("sin(t, t)", 0),
        ("t + q", 4),
        ("t $ 2", 2),
        ("", 0),
        ("t + [A]", 4),
    ],
    ids=["eof", "unknown-function", "arity", "unknown-name", "tokenizer", "empty", "bracket"],
)
def test_a_parse_error_carries_its_position_and_the_what_prefix(text, position):
    """Every error of the language is located, as the rate language's are, and
    the caller's ``what`` survives on a tokenizer error too (#1344)."""
    with pytest.raises(TimeExpressionError, match=r"^the flow: ") as info:
        compile_time_expression(text, what="the flow")
    assert info.value.position == position


@pytest.mark.parametrize(
    "text",
    ["(" * 250 + "t" + ")" * 250, " + ".join(["t"] * 1200), "-" * 300 + "t"],
    ids=["brackets", "flat-sum", "signs"],
)
def test_a_too_deep_expression_is_a_located_error_not_a_recursion_error(text):
    """About 200 nested brackets, or a flat sum of 1 200 terms (a chain as deep),
    raised a bare ``RecursionError`` that callers catching the language's error
    did not handle (#1344)."""
    with pytest.raises(TimeExpressionError, match=r"^the flow: .*nested too deeply") as info:
        compile_time_expression(text, what="the flow")
    assert text[info.value.position] in "(+-t"


def test_an_expression_at_the_depth_limit_still_compiles_and_differentiates():
    """A chain of 99 operators is the deepest tree allowed; it compiles, and its
    closures (one level each) evaluate and differentiate."""
    text = "t" + " + t" * 98 + " * t"
    f = compile_time_expression(text)
    assert float(f(3.0)) == 98 * 3.0 + 9.0
    assert float(jax.grad(f)(3.0)) == 98.0 + 6.0


def test_the_clock_is_a_float_array_for_an_integer_t_and_scale():
    """``t`` goes through the shared ``read`` leaf the control law uses too, so
    an integer clock reads as a float array (#1423)."""
    value = compile_time_expression("t", time_scale=24)(3)
    assert float(value) == 72.0
    assert jnp.asarray(value).dtype == jnp.float64


# --- where a step() switches ---------------------------------------------------


def test_switch_times_of_literal_steps():
    """Each ``step`` whose argument is affine in ``t`` switches where it
    crosses zero: ``a t + b`` at ``-b / a``, whatever the slope's sign."""
    f = compile_time_expression("step(t - 300) - step(2*t - 604) + step(10 - t)")
    np.testing.assert_allclose(np.asarray(f.switch_times()), [300.0, 302.0, 10.0], rtol=1e-12)


def test_switch_times_follow_a_named_constant():
    """A switch a constant sets is placed at the value the evaluation passes,
    and at the compiled value when it passes none."""
    f = compile_time_expression("A*step(t - t_on)", constants={"A": 2.0, "t_on": 5.0})
    np.testing.assert_allclose(np.asarray(f.switch_times()), [5.0], rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(f.switch_times({"A": 2.0, "t_on": 7.5})), [7.5], rtol=1e-12
    )


def test_switch_times_trace_with_their_constants():
    """Under ``jax.jit`` the constants are traced, and the switch follows them."""
    f = compile_time_expression("step(t - t_on)", constants={"t_on": 5.0})
    located = jax.jit(lambda v: f.switch_times({"t_on": v}))
    np.testing.assert_allclose(np.asarray(located(9.0)), [9.0], rtol=1e-12)


def test_switch_times_are_on_the_callers_clock():
    """An expression written in days, read by a plant on hours (``time_scale
    = 1/24``), switches at the plant's hour: ``step(t - 0.5)`` at 12 h."""
    f = compile_time_expression("step(t - 0.5)", time_scale=1 / 24)
    np.testing.assert_allclose(np.asarray(f.switch_times()), [12.0], rtol=1e-12)


@pytest.mark.parametrize(
    "text",
    ["step(sin(t))", "step(t**2 - 4)", "step(exp(t) - 3)", "step(3 - 1)", "step(t - t)"],
)
def test_a_step_not_affine_in_t_is_not_located(text):
    """Only an argument on one line in ``t`` is located: a curve, a constant
    and an argument that cancels to zero give no switch time."""
    assert compile_time_expression(text).switch_times().shape == (0,)


def test_a_curve_through_the_first_probes_is_not_taken_for_a_line():
    """``t (t - 1) (t - 2)`` is zero at the times 0, 1 and 2 and off the line
    later, so it is not located (the test samples more than two times)."""
    f = compile_time_expression("step(t*(t - 1)*(t - 2) + t - 3)")
    assert f.switch_times().shape == (0,)


def test_a_constant_that_flattens_a_step_puts_its_switch_before_any_solve():
    """A constant that makes the slope zero at evaluation leaves no finite
    root; the time is ``-inf``, which no solve steps onto."""
    f = compile_time_expression("step(a*t - 1)", constants={"a": 1.0})
    assert float(f.switch_times({"a": 0.0})[0]) == -math.inf


def test_a_number_and_an_expression_without_step_switch_nowhere():
    """Neither a plain number nor an expression without ``step`` has a switch,
    and each evaluates as before."""
    number = compile_time_expression(2000.0)
    smooth = compile_time_expression("1 + clip(t, 0, 1)")
    assert number.switch_times().shape == (0,) and smooth.switch_times().shape == (0,)
    assert float(number(3.0)) == 2000.0
    assert float(smooth(0.5)) == 1.5


def test_a_small_curve_is_not_taken_for_a_line():
    """The test is relative to the argument's own size: a curve of magnitude
    1e-12 (``step(1e-12*(t*t - 1))``) is off its line by far more than its
    rounding, so it is not located, as it would be by an absolute test."""
    assert compile_time_expression("step(1e-12*(t*t - 1))").switch_times().shape == (0,)


def test_a_large_line_with_rounding_is_located():
    """A line of magnitude 1e8 whose arithmetic rounds (``t/3``) is still a
    line to the test, which allows rounding in proportion to its size, and it
    switches at ``t = 300``."""
    f = compile_time_expression("step(1e6*t/3 - 1e8)")
    np.testing.assert_allclose(np.asarray(f.switch_times()), [300.0], rtol=1e-12)


def _occurrences(f, end, values=None):
    """Every time in ``[0, end]`` that ``f``'s repeating switches name."""
    found = set()
    for at, period in np.asarray(f.repeating_switches(values)):
        k = np.arange(np.ceil((-at) / period - 1e-9), np.floor((end - at) / period + 1e-9) + 1)
        found |= {round(float(t), 9) + 0.0 for t in at + k * period}
    return sorted(found)


@pytest.mark.parametrize(
    ("text", "times"),
    [
        ("step(0.75 - mod(t, 3))", [0, 0.75, 3, 3.75, 6]),
        ("step(mod(t, 3) - 2)", [0, 2, 3, 5, 6]),
        ("step(mod(t + 1, 3) - 2)", [1, 2, 4, 5]),
        ("step(0.3 - mod(-t, 2))", [0, 1.7, 2, 3.7, 4, 5.7, 6]),
        ("step(t - floor(t) - 0.4)", [0, 0.4, 1, 1.4, 2, 2.4, 3, 3.4, 4, 4.4, 5, 5.4, 6]),
        ("floor(t/2) - floor((t - 0.5)/2)", [0, 0.5, 2, 2.5, 4, 4.5, 6]),
        # Two calls of one period, and a step that never crosses zero in it.
        ("step(mod(t, 3) + mod(t + 1, 3) - 2)", [0, 0.5, 2, 3, 3.5, 5, 6]),
        ("step(mod(t, 3) + 1)", [0, 3, 6]),
        # Two calls that jump together.
        ("step(mod(t, 3) + mod(t, 3) - 2)", [0, 1, 3, 4, 6]),
        # A line until t = 27, which it was taken for: only t = 5 was found.
        ("step(mod(t, 27) - 5)", [0, 5]),
    ],
)
def test_the_switches_of_a_periodic_step_are_found_in_every_period(text, times):
    """A ``step`` over ``mod`` or ``floor`` switches where they jump and where its
    argument crosses zero between two jumps, each once a period (#2087)."""
    f = compile_time_expression(text)
    np.testing.assert_allclose(_occurrences(f, 6.0), times, atol=1e-9)
    assert f.switch_times().shape == (0,)


def test_a_periodic_switch_follows_its_constants_traced_or_not():
    f = compile_time_expression("step(on*P - mod(t, P))", constants={"on": 0.25, "P": 4.0})
    assert _occurrences(f, 9.0) == [0, 1, 4, 5, 8, 9]
    assert _occurrences(f, 5.0, {"on": 0.5, "P": 2.0}) == [0, 1, 2, 3, 4, 5]
    traced = jax.jit(lambda p: f.repeating_switches({"on": 0.5, "P": p}))(2.0)
    np.testing.assert_allclose(np.asarray(traced), [[0.0, 2.0], [1.0, 2.0]], atol=1e-12)


def test_a_periodic_switch_is_on_the_callers_clock():
    """An hour of every day, written in days and read on a clock in hours."""
    f = compile_time_expression("step(1/24 - mod(t, 1))", time_scale=1 / 24)
    np.testing.assert_allclose(_occurrences(f, 48.0), [0, 1, 24, 25, 48], atol=1e-9)


@pytest.mark.parametrize(
    ("text", "end", "times"),
    [
        ("step(0.03 - mod(t, 0.1))", 0.25, [0, 0.03, 0.1, 0.13, 0.2, 0.23]),  # short
        ("step(mod(t - 5, 13) - 3)", 20.0, [5, 8, 18]),  # shifted, long
        # Two calls of one period, with a crossing in each piece.
        ("step(mod(t, 3) + mod(t - 1, 3) - 3.5)", 5.0, [0, 0.75, 1, 2.25, 3, 3.75, 4]),
        ("step(mod(t, 3) + mod(t - 1, 3) - 2.5)", 5.0, [0, 0.25, 1, 1.75, 3, 3.25, 4, 4.75]),
        # Of a size where rounding is larger than 1e-9, and of one where it is not.
        ("step(1e9*(mod(t, 0.7) - 0.3))", 1.5, [0, 0.3, 0.7, 1.0, 1.4]),
        ("step(1e-9*(mod(t, 0.7) - 0.3))", 1.5, [0, 0.3, 0.7, 1.0, 1.4]),
    ],
)
def test_the_switches_of_a_period_are_placed_piece_by_piece(text, end, times):
    f = compile_time_expression(text)
    np.testing.assert_allclose(_occurrences(f, end), times, atol=1e-9)
    assert f.unlocated_switches == 0


def test_a_small_bend_or_drift_is_not_taken_for_a_straight_piece():
    """Against the size of the argument, not in absolute terms."""
    for text in (
        "step(1e-9*(mod(t, 1)**2 - 0.3))",
        "step(1e-9*(mod(t, 1) + t/100 - 0.3))",
        "step(mod(t, 1) - 0.3 + 1e-6*mod(t, 1)**2)",
    ):
        assert compile_time_expression(text).unlocated_switches == 1, text


@pytest.mark.parametrize("at", [0.03, 0.1, 0.9, 0.97])
def test_a_pulse_near_an_end_of_its_period_keeps_its_found_edge_and_says_so(at):
    """The bend of ``abs`` lies past the places where the line is drawn, so the edge
    on that line is found, and the one beyond the bend is not."""
    f = compile_time_expression(f"step(0.01 - abs(mod(t, 1) - {at}))")
    edge = at + 0.01 if at < 0.5 else at - 0.01
    np.testing.assert_allclose(_occurrences(f, 0.999), [0, edge], atol=1e-9)
    assert f.unlocated_switches == 1


def test_a_period_of_zero_hides_no_other_switch():
    f = compile_time_expression("step(1 - mod(t, P))*floor(t/4)", constants={"P": 2.0})
    rows = np.asarray(f.repeating_switches({"P": 0.0}))
    assert [period for at, period in rows if np.isfinite(at)] == [4.0]


def test_an_expression_without_repeats_gives_an_empty_table():
    assert compile_time_expression("step(t - 2)").repeating_switches().shape == (0, 2)


def test_a_malformed_expression_is_named_by_what_it_is():
    with pytest.raises(TimeExpressionError, match="the inlet of 'A'"):
        has_unlocated_switch("2*t +", what="the inlet of 'A'")


def test_a_period_of_zero_repeats_nowhere():
    f = compile_time_expression("step(1 - mod(t, P))", constants={"P": 2.0})
    rows = np.asarray(f.repeating_switches({"P": 0.0}))
    assert np.all(rows[:, 0] == -math.inf) and np.all(rows[:, 1] == math.inf)


@pytest.mark.parametrize(
    "text",
    [
        "step(mod(t, 3)**2 - 2)",  # curved between its jumps
        "step(mod(t, 3) + t/10 - 2)",  # not the same in every period
        "step(mod(t, 3) - 2*mod(t, 2))",  # two periods
        "step(mod(t*t, 3) - 1)",  # jumps at uneven times
        "step(mod(t, 3) - 1 - max(t - 9, 0))",  # the same in the first periods only
    ],
)
def test_a_step_that_does_not_repeat_in_straight_pieces_is_not_found(text):
    """Only the jumps of its ``mod`` calls are, where those are evenly spaced."""
    f = compile_time_expression(text)
    assert f._switches.repeating == () and f.unlocated_switches >= 1


@pytest.mark.parametrize(
    "text",
    [
        "step(1 - abs(t - 3))",
        "step(1 - abs(t - 30))",  # a line up to day 30, so its opening alone is found
        "step(t - 3 - 7*step(t - 6))",  # crosses again a week after its line does
        "step(min(t - 3, 5 - t))",
        "step(1 - max(t - 3, 3 - t))",
        "step((t - 3)*(t - 5))",
        "step(sin(2*pi*t) - 0.9)",  # a constant at whole days
        "step(exp(t) - 5)",
        "step(sqrt(t) - 1.5)",
        "step(0.2 - abs(mod(t, 1) - 0.5))",
        "step(0.1 - mod(t, 1) + 0.01*t)",
        "step(0.1 - mod(mod(t, 7), 1))",
        "step(0.1 - mod(t, 1))*step(sin(t))",  # one found, one not
        "floor(2 + sin(t))",
        "floor(mod(t, 3))",
    ],
)
def test_an_expression_that_switches_where_a_solve_cannot_find_says_so(text):
    assert compile_time_expression(text).unlocated_switches > 0
    assert has_unlocated_switch(text, what="a test")


@pytest.mark.parametrize(
    "text",
    [
        "step(t - 2)",
        "step(t - 300) - step(t - 302)",
        "step(0.1 - mod(t, 1))",
        "step(0.3 - mod(t - 0.25, 1))*step(t - 4)",
        "step(mod(t, 1) - 0.3)",
        "step(mod(floor(t), 7) - 4.5)",
        "step(floor(mod(t, 7)) - 4.5)",  # both calls jump at whole days
        "step(t - floor(t) - 0.5)",
        "step(mod(t, 3) - mod(t, 2))",  # flat between the jumps of its calls
        "step(step(t - 2) - 0.5)",  # switches where the inner one does
        "step(0.5)",  # never switches
        "mod(t, 0.7)",
        "18446 + 4000*sin(2*pi*t)",
        "clip((t - 3)/0.001, 0, 1)",  # a ramp, not a switch: said in the docs
    ],
)
def test_an_expression_whose_switches_are_all_found_says_nothing(text):
    assert compile_time_expression(text).unlocated_switches == 0
    assert not has_unlocated_switch(text, what="a test")


def test_the_located_switches_are_where_the_expression_jumps():
    """What :attr:`unlocated_switches` claims, against the jumps themselves."""
    t = np.arange(0.0005, 42.0, 0.001)
    for text, missed in (
        ("step(floor(mod(t, 7)) - 4.5)", False),
        ("floor(mod(t, 7))", False),
        ("floor(mod(t, 3))", True),
        ("step(1 - abs(t - 30))", True),
    ):
        f = compile_time_expression(text)
        jumps = t[np.nonzero(np.diff(np.asarray(f(jnp.asarray(t)))))[0]]
        known = np.concatenate([np.asarray(f.switch_times()), _occurrences(f, 43.0)])
        lost = [x for x in jumps if np.min(np.abs(known - x), initial=np.inf) > 0.002]
        assert jumps.size > 0 and bool(lost) == missed == (f.unlocated_switches > 0), text


def test_an_expression_compiled_inside_a_trace_still_locates_its_switches():
    """A reactor built inside a calibration objective compiles its expressions
    under ``jax.jit``: the test of which ``step`` arguments are affine is made
    on concrete values even there, and the switch is found."""

    def inside(x):
        f = compile_time_expression("step(t - 3)")
        return f(x), f.switch_times()

    value, times = jax.jit(inside)(4.0)
    assert float(value) == 1.0
    np.testing.assert_allclose(np.asarray(times), [3.0], rtol=1e-12)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1 + dA*step(t - ton)", {"ton"}),
        ("dA*(step(t - ton) - step(t - ton - w))", {"ton", "w"}),
        ("step(sin(2*pi*t) - c)*dA", {"c"}),  # not a line in t, so not located
        ("max(step(t), dA)", set()),
        ("dA*sin(w*t)", set()),
        ("step(step(t - ton) - c)", {"ton", "c"}),  # nested
        ("step(1 - t)*ton", set()),  # beside a step, not in one
        ("3", set()),
    ],
)
def test_the_constants_a_step_reads_are_known(text, expected):
    constants = dict.fromkeys(("dA", "ton", "w", "c"), 0.5)
    assert compile_time_expression(text, constants=constants).step_constants == expected


# --- where a floor or a mod makes the expression jump (#1967) -----------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mod(t, P)", {"P"}),
        ("mod(t - s, 3)", {"s"}),
        ("mod(t*s, P)", {"P", "s"}),
        ("floor(t/P)", {"P"}),
        ("sin(pi*floor(t/P)/2)", {"P"}),
        ("1e-10*mod(t, P)", {"P"}),  # small beside 1, not beside itself
        # Two calls: only the constants of the one that jumps.
        ("sin(2*pi*mod(t, P)/P) + mod(t, R)", {"R"}),
        ("mod(mod(t, P), R)", {"P", "R"}),
        # The sides agree at one value of the constants only.
        ("mod(t, P)*(P - 3)", {"P"}),
        ("mod(t, P)*(P - R)", {"P"}),
        ("sin(2*pi*mod(t, P)/R)", {"P"}),
        ("max(mod(t, P) - 5, 0)", {"P"}),  # no jump until P passes 5
        ("zero*mod(t, P)", {"P"}),
        # A jump inside a window of time.
        ("clip(t - 182, 0, 1)*clip(190 - t, 0, 1)*mod(t, P)", {"P"}),
        # It cannot be told: not a number somewhere.
        ("log(s - 10*P)*sin(2*pi*mod(t, P)/P)", {"P"}),
        # The jump cancels: the derivative is right.
        ("1 + sin(2*pi*mod(t, P)/P)", set()),
        ("1e-10*sin(2*pi*mod(t, P)/P)", set()),
        ("abs(mod(t, P) - P/2)", set()),
        ("sin(2*pi*(t/P - floor(t/P)))", set()),
        ("cos(2*pi*floor(t/P))", set()),
        ("sin(2*pi*mod(t, P)/P) + cos(2*pi*mod(t, R)/R)", set()),
        # No constant in the call, so nothing it sets moves.
        ("s*mod(t, 1) + floor(t)", set()),
        ("mod(t, 1) + mod(t, P)", {"P"}),
        ("mod(t, 1) + sin(2*pi*mod(t, P)/P)", set()),
        # Smooth, but refused: two calls that jump together and cancel.
        ("mod(t, P)*(P - mod(t, P))", {"P"}),
        ("floor(t/P)*P + mod(t, P)", {"P"}),
    ],
)
def test_the_constants_that_set_a_jump_are_known(text, expected):
    constants = {"P": 3.0, "R": 3.0, "s": 1.0, "zero": 0.0}
    fn = compile_time_expression(text, constants=constants)
    assert fn.jump_constants == fn.switch_constants == expected


def test_an_expressions_switch_constants_are_those_of_its_steps_and_its_jumps():
    fn = compile_time_expression("step(t - ton) + mod(t, P)", constants={"ton": 1.0, "P": 3.0})
    assert (fn.step_constants, fn.jump_constants) == ({"ton"}, {"P"})
    assert fn.switch_constants == {"ton", "P"}


@pytest.mark.parametrize("text", ["sin(2*pi*mod(t, P)/P)", "mod(t, P)", "floor(t/P)"])
def test_the_derivative_of_an_expressions_integral_is_right_only_without_a_jump(text):
    """What is refused is what is wrong: the integral over 0 to 10 at P = 3, by
    ``jax.grad`` and by a central difference."""
    fn = compile_time_expression(text, constants={"P": 3.0})
    t = (jnp.arange(200_000) + 0.5) * 5e-5

    def integral(P):
        return 10.0 * jnp.mean(fn(t, {"P": P}))

    difference = (integral(3.001) - integral(2.999)) / 0.002
    right = abs(float(jax.grad(integral)(3.0)) - float(difference)) < 0.01
    assert right == (not fn.switch_constants)
