"""Scalar expressions of time, for an operating value that varies on a schedule.

An influent flow, a feed concentration, a temperature -- anything the flowsheet
reads as a number -- may instead be written as an expression of the plant clock::

    "18446 + 4000*sin(2*pi*t)"      # a diurnal flow, on a plant running on days

The expression is read once, at load, into a callable evaluated inside the
solve. It compiles to plain JAX arithmetic with no Python control flow, so it is
``jit``-able and differentiable like any other term of the right-hand side, and
it stays a **string** in a flowsheet spec -- it fingerprints, diffs and round
trips, where a Python callable would make opening someone else's flowsheet
arbitrary code execution.

``t`` is the one variable. A caller may also name constants
(``compile_time_expression("Q0 + A*sin(2*pi*t)", constants={"Q0": 385.0, "A":
75.0})``) whose values it can pass at every evaluation, which is how a plant
makes them parameters. ``t`` is the plant's own clock, so an expression
written for a plant running on days means something different on one running on
hours; :func:`compile_time_expression` takes a ``time_scale`` for that, and the
callers that know both clocks (an influent's ``in_time_unit``) pass it.

The grammar is ordinary arithmetic -- ``+ - * / **``, brackets, and the
functions in :data:`FUNCTIONS` -- with no comparison or conditional. A value
that has to switch is written with ``clip`` or ``step``, which stay
differentiable, rather than an ``if`` that a traced value cannot take.

A solve ends a step on every switch of a ``step`` whose argument is affine in
``t`` (:meth:`TimeExpression.switch_times`), read at the constants' values,
so a short pulse between two such switches is not stepped over; and on every
jump of a ``floor`` or ``mod`` call and every switch of a ``step`` over one, once
a period (:meth:`TimeExpression.repeating_switches`). Other switches
(``step(sin(t))``) are not located, and an interval they open that is shorter
than the solver's step can be stepped over: what builds a plant or a reactor
warns of them (:data:`UNLOCATED_ADVICE`). A narrow ``clip`` ramp can be stepped
over too, with no warning. Write a short pulse as one of the forms above, a
measured record or a time event instead.

``sqrt`` and ``log`` are the guarded ones from :mod:`aquakin.core.kernels`, the
same definitions the rate language uses -- a name must not mean two things
depending on which language it was written in. A clock is where that guard
matters most: every solve starts at ``t = 0``, which is exactly where their
derivative is infinite, so an unguarded ``sqrt(t)`` breaks the gradient of every
run while leaving the forward solve looking correct. ``log``'s guard protects
the gradient only -- its value at zero is still ``-inf``, so write ``log(1 + t)``
rather than ``log(t)``.

Precedence follows Python and ordinary mathematical notation throughout,
including that a sign binds **looser** than a power: ``-2**t`` is ``-(2**t)``.
A rate expression reads the same way (:mod:`aquakin.core.parser` shares the
grammar), so the two languages never disagree about the same text.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial, reduce
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.jumps import jump_constants, one_side
from aquakin.core.kernels import safe_log, safe_pow, safe_sqrt
from aquakin.core.lexer import Token, located, prefixed
from aquakin.core.precedence import PrecedenceParser, accepts, spell_arity

__all__ = [
    "CONSTANTS",
    "FUNCTIONS",
    "RESERVED",
    "ClosureParser",
    "TimeExpression",
    "TimeExpressionError",
    "check_constant_names",
    "compile_time_expression",
    "constant",
    "held_parse",
    "is_time_expression",
    "read",
    "time_expression_reads",
]


class TimeExpressionError(ValueError):
    """Raised when an expression of time cannot be read.

    A :class:`ValueError`, so a caller validating user input with a plain
    ``except ValueError`` keeps working.
    """


def _step(x):
    """0 below zero, 1 from zero up. The AD-safe stand-in for an ``if``."""
    return jnp.heaviside(x, 1.0)


def _safe_log10(x):
    """``log10(x)``, guarded exactly as :func:`~aquakin.core.kernels.safe_log`.

    Written as the natural logarithm over ``ln(10)`` rather than ``jnp.log10``
    so there is one guarded logarithm rather than two, and the value off the
    domain stays ``-inf``.
    """
    return safe_log(x) / math.log(10.0)


#: The functions an expression may call, by name and arity.
FUNCTIONS: dict[str, tuple[Callable, tuple[int, ...]]] = {
    "sin": (jnp.sin, (1,)),
    "cos": (jnp.cos, (1,)),
    "tan": (jnp.tan, (1,)),
    "exp": (jnp.exp, (1,)),
    "log": (safe_log, (1,)),
    "log10": (_safe_log10, (1,)),
    "sqrt": (safe_sqrt, (1,)),
    "abs": (jnp.abs, (1,)),
    "floor": (jnp.floor, (1,)),
    "min": (jnp.minimum, (2,)),
    "max": (jnp.maximum, (2,)),
    "mod": (jnp.mod, (2,)),
    "clip": (jnp.clip, (3,)),
    "step": (_step, (1,)),
}

#: The named constants an expression may use.
CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

#: Names an expression of time gives a meaning, so a caller's constant cannot take them.
RESERVED = ("t", *CONSTANTS, *FUNCTIONS)


def check_constant_names(names, *, reserved, what: str, meaning: str, error) -> None:
    """Refuse a caller's constant that takes a name the language already reads.

    Parameters
    ----------
    names : iterable of str
        The constants' names.
    reserved : collection of str
        The names the language gives a meaning.
    what : str
        What the constants belong to, for the message.
    meaning : str
        What the reserved names are, for the message (``"the clock 't', 'pi',
        'e' or a function"``).
    error : type
        The language's error class.

    Raises
    ------
    error
        If a name is reserved.
    """
    for name in names:
        if name in reserved:
            raise error(f"{what}: the constant '{name}' takes a name the {meaning}; rename it")


def constant(value: float | int | str) -> Callable:
    """A leaf that ignores its argument and returns ``value`` as a float array.

    ``value`` is converted here, once, for every language: a number token's
    text, a named constant, or a number a caller supplied.

    An array, not a Python float: a sub-expression of constants alone (``1 / 0``)
    must run as JAX arithmetic, giving ``inf`` as it would with a variable in it,
    rather than as Python arithmetic, which raises ``ZeroDivisionError`` for a
    division by zero and returns a complex number for ``(-1) ** 0.5``.
    """
    v = jnp.asarray(float(value))
    return lambda x: v


def read(getter: Callable) -> Callable:
    """A leaf that reads a value from its argument and returns it as a float array.

    The counterpart of :func:`constant` for a value known only when the
    expression is evaluated (the clock ``t``, a control law's signal), so
    every language converts it the same way. A Python number read raw would
    run as Python arithmetic: ``t/t`` at ``t = 0`` would raise
    ``ZeroDivisionError`` instead of giving ``nan``.

    Parameters
    ----------
    getter : callable
        ``getter(x)`` gives the value from what the expression is evaluated on.

    Returns
    -------
    callable
        ``f(x) -> jnp.ndarray``, a float array.
    """
    return lambda x: jnp.asarray(getter(x), dtype=float)


class ClosureParser(PrecedenceParser):
    """The shared precedence and functions, building a callable of one argument.

    Each rule returns ``f(x) -> value``; the leaves close over their constants,
    so evaluating the result is plain JAX arithmetic. What ``x`` is belongs to
    the language: the clock for an expression of time, everything a control law
    reads for :mod:`aquakin.plant.control_law`. A language subclasses this and
    supplies :meth:`variable` (a bare name that is not a call or one of
    :data:`CONSTANTS`) and, if it has any, :meth:`bracket` (``[name]``); the
    arithmetic, the numbers and the function calls are written once, here.

    Attributes
    ----------
    language : str
        How a message names the language (``"an expression of time"``).
    """

    error = TimeExpressionError
    language = "an expression of time"

    def __init__(self, text: str) -> None:
        super().__init__(text)
        #: The argument of each ``step`` call that reads only the clock and the
        #: constants, in the order read: where each crosses zero the expression
        #: switches at a time known before the solve (:meth:`TimeExpression.switch_times`).
        self.step_arguments: list[Callable] = []
        #: What each ``floor`` or ``mod`` call of the clock and the constants
        #: takes the whole part of, in the order read: the call jumps where this
        #: crosses a whole number.
        self.jump_ratios: list[Callable] = []
        #: The ``jump_ratios`` inside each of ``step_arguments``.
        self.step_jumps: list[tuple[Callable, ...]] = []
        #: How many leaves read anything else (a control law's species, channels
        #: and signals): a language counts them in its :meth:`variable` and
        #: :meth:`bracket`, so a ``step`` of the state is not located in time.
        self.state_reads = 0  # pragma: no mutate - equivalent: only a change in it is read
        #: Each read of a named constant, in order; a language appends to it in
        #: its :meth:`variable`.
        self.constant_reads: list[str] = []
        #: The named constants a ``step`` argument reads, whatever else it reads:
        #: they set when the expression switches, and an expression's derivative
        #: by one leaves out the jump that moves with the switch.
        self.step_constants: set[str] = set()
        #: The named constants each ``floor`` or ``mod`` call reads in its
        #: arguments, in the order read (:func:`~aquakin.core.jumps.jump_constants`).
        self.jump_calls: list[frozenset[str]] = []
        #: The ``(place in jump_calls, side)`` of a call to hold on one side of
        #: its jump; ``None`` holds none.
        self.held: tuple[int | None, str] | None = None

    def parse(self) -> Callable:
        if self.peek().kind == "EOF":
            raise located(self.error, "the expression is empty", self.peek().pos)
        return super().parse()

    def trailing_message(self, token) -> str:
        return f"expected an operator, got {self.describe(token)} at position {token.pos}"

    # --- the arithmetic, as closures --------------------------------------

    def add(self, left, right, token):
        return lambda x, a=left, b=right: a(x) + b(x)

    def subtract(self, left, right, token):
        return lambda x, a=left, b=right: a(x) - b(x)

    def multiply(self, left, right, token):
        return lambda x, a=left, b=right: a(x) * b(x)

    def divide(self, left, right, token):
        return lambda x, a=left, b=right: a(x) / b(x)

    def negate(self, operand, token):
        return lambda x, a=operand: -a(x)

    def power(self, base, exponent, token):
        return lambda x, a=base, b=exponent: safe_pow(a(x), b(x))

    # --- its leaves -------------------------------------------------------

    def primary(self) -> Callable:
        token = self.peek()
        if token.kind == "NUMBER":
            self.advance()
            return constant(token.value)
        if token.kind == "LPAREN":
            self.advance()
            fn = self.expression()
            self.expect("RPAREN")
            return fn
        if token.kind == "IDENT":
            self.advance()
            if self.peek().kind == "LPAREN":
                return self._call(token)
            if token.value in CONSTANTS:
                return constant(CONSTANTS[token.value])
            return self.variable(token)
        if token.kind == "LBRACK":
            return self.bracket(token)
        raise located(self.error, self.primary_message(token), token.pos)

    def primary_message(self, token: Token) -> str:
        """What a leaf may be, for a token that cannot start one."""
        return f"expected a number, 't' or '(', got {self.describe(token)} at position {token.pos}"

    def variable(self, token: Token) -> Callable:
        """A bare name that is not a call or a constant; each language says what it is."""
        raise NotImplementedError(f"{type(self).__name__} does not say what a name reads")

    def bracket(self, token: Token) -> Callable:
        """A ``[name]``; a language without one refuses it as it refuses any token."""
        raise located(self.error, self.primary_message(token), token.pos)

    def _call(self, token: Token) -> Callable:
        name = token.value
        spec = FUNCTIONS.get(name)
        if spec is None:
            raise located(
                self.error,
                f"'{name}' at position {token.pos} is not a function {self.language} "
                f"can call. Built-ins are: {', '.join(sorted(FUNCTIONS))}."
                f"{_hint(name, list(FUNCTIONS))}",
                token.pos,
            )
        func, arities = spec
        self.expect("LPAREN")
        state_reads = self.state_reads
        constant_reads = len(self.constant_reads)
        jumps = len(self.jump_ratios)
        args = self.arglist()
        self.expect("RPAREN")
        if not accepts(name, arities, len(args)):
            raise located(
                self.error,
                f"{name}() takes {spell_arity(name, arities)} argument(s), got {len(args)} "
                f"(at position {token.pos})",
                token.pos,
            )
        if name == "step":
            self.step_constants.update(self.constant_reads[constant_reads:])
            if self.state_reads == state_reads:
                self.step_arguments.append(args[0])
                self.step_jumps.append(tuple(self.jump_ratios[jumps:]))
        if name in ("floor", "mod"):
            if self.state_reads == state_reads:
                of = args[0]
                if name == "mod":
                    of = self.divide(args[0], args[1], token)  # pragma: no mutate - token unread
                self.jump_ratios.append(of)
            if self.held is not None and self.held[0] == len(self.jump_calls):
                func = one_side(name, self.held[1])
            self.jump_calls.append(frozenset(self.constant_reads[constant_reads:]))
        if len(args) > max(arities):
            # An associative built-in called on more than it is defined for:
            # fold left, as max(a, b, c) means max(max(a, b), c).
            return reduce(lambda a, b, f=func: lambda x: f(a(x), b(x)), args)
        return lambda x, f=func, a=tuple(args): f(*(g(x) for g in a))


class _Inputs(NamedTuple):
    """What one evaluation of an expression of time reads."""

    t: object
    constants: Mapping


class _Parser(ClosureParser):
    """An expression of time: ``t`` is its one variable, beside the caller's constants."""

    def __init__(self, text: str, constants=()) -> None:
        super().__init__(text)
        self.constants = tuple(constants)
        #: The names read, ``t`` and the constants, in order of first use.
        self.reads: list[str] = []

    def variable(self, token: Token) -> Callable:
        name = token.value
        if name == "t" or name in self.constants:
            if name not in self.reads:
                self.reads.append(name)
            if name == "t":
                return read(lambda x: x.t)
            self.constant_reads.append(name)
            return lambda x, c=name: x.constants[c]
        known = ["t", *self.constants, *CONSTANTS, *FUNCTIONS]
        own = "".join(f"'{c}', " for c in self.constants)
        raise located(
            TimeExpressionError,
            f"'{name}' at position {token.pos} is not a value an expression of time can "
            f"read. Use 't', {own}{', '.join(sorted(CONSTANTS))}, or one of "
            f"{', '.join(sorted(FUNCTIONS))}.{_hint(name, known)}",
            token.pos,
        )


def _hint(name: str, known: list[str]) -> str:
    from aquakin.core.hints import did_you_mean

    return did_you_mean(name, known)


def is_time_expression(value) -> bool:
    """Whether a value is an expression rather than a plain number.

    A number -- or a string that is only a number -- is not an expression; it is
    a constant, and the caller can keep it as one.
    """
    if not isinstance(value, str):
        return False
    try:
        float(value)
    except ValueError:
        return True
    return False


def _finite_number(value, what: str) -> float:
    """A plain number's value; text that reads as one must be finite.

    The text ``"nan"``, ``"inf"`` or ``"1e999"`` reads as a number, not as an
    expression, so without this check it would become a NaN or infinite
    constant that every check passes and the right-hand side carries. A number
    given as a number is the caller's to check (the spec refuses a non-finite
    one, naming its field).
    """
    number = float(value)
    if isinstance(value, str) and not math.isfinite(number):
        raise TimeExpressionError(f"{what}: {value!r} is not a finite number")
    return number


def _read(value, constants, what: str) -> tuple[Callable, _Parser]:
    """Parse ``value`` with ``constants``' names: its closure, and the parser,
    which holds the names it reads and what its ``step`` calls read."""
    check_constant_names(
        constants,
        reserved=RESERVED,
        what=what,
        meaning="expression already gives a meaning (the clock 't', 'pi', 'e' or a function)",
        error=TimeExpressionError,
    )
    try:
        parser = _Parser(value, constants)
        fn = parser.parse()
    except TimeExpressionError as exc:
        raise prefixed(exc, what) from None
    return fn, parser


def time_expression_reads(value, constants=(), *, what: str = "value") -> tuple[str, ...]:
    """The names an expression of time reads: ``t`` and the constants it uses.

    Parameters
    ----------
    value : str or float
        The expression, or a plain number (which reads nothing).
    constants : collection of str, optional
        The names of the caller's constants.
    what : str, optional
        What the value is, for the error message.

    Returns
    -------
    tuple of str
        In order of first use.

    Raises
    ------
    TimeExpressionError
        If the expression cannot be read, or ``value`` is text that reads as
        a number that is not finite (``"nan"``, ``"inf"``, ``"1e999"``).

    Examples
    --------
    >>> time_expression_reads("Q0 + A*sin(2*pi*t)", ("Q0", "A", "B"))
    ('Q0', 'A', 't')
    """
    if not is_time_expression(value):
        _finite_number(value, what)
        return ()
    return tuple(_read(value, constants, what)[1].reads)


def compile_time_expression(
    value,
    *,
    time_scale: float = 1.0,
    what: str = "value",
    constants: Mapping[str, float] | None = None,
) -> Callable:
    """Read ``value`` as a function of time.

    Parameters
    ----------
    value : str or float
        The expression, or a plain number (which compiles to a constant).
    time_scale : float, optional
        What to multiply the caller's ``t`` by before the expression sees it --
        the factor from the caller's clock to the clock the expression was
        written on. An expression written in days, evaluated by a plant running
        on hours, takes ``time_scale = 1/24``.
    what : str, optional
        What the value is, for the error message (``"the flow of influent
        'feed'"``).
    constants : mapping of str to float, optional
        Named numbers the expression may read, beside ``t``; the values are
        the ones used when an evaluation passes none.

    Returns
    -------
    TimeExpression
        ``f(t, values=None) -> value``, JAX-traceable and differentiable.
        ``values`` maps each constant to the value this evaluation reads
        (``None``: the values given here), so the constants can be parameters.
        ``f.switch_times(values)`` gives where its ``step`` calls switch.

    Raises
    ------
    TimeExpressionError
        If the expression cannot be read, a constant takes a name the
        expression gives a meaning (``t``, ``pi``, ``e``, a function), or
        ``value`` is text that reads as a non-finite number (``"nan"``).

    Examples
    --------
    >>> f = compile_time_expression("18446 + 4000*sin(2*pi*t)")
    >>> float(f(0.0))
    18446.0
    >>> constant = compile_time_expression(2000.0)
    >>> float(constant(123.0))
    2000.0
    >>> g = compile_time_expression("Q0 + A*sin(2*pi*t)", constants={"Q0": 385.0, "A": 75.0})
    >>> float(g(0.25)), float(g(0.25, {"Q0": 400.0, "A": 75.0}))
    (460.0, 475.0)
    """
    if not is_time_expression(value):
        number = _finite_number(value, what)
        return TimeExpression(lambda inputs, v=number: v, {}, time_scale, ClockSwitches())
    constants = {} if constants is None else constants
    # Everything built here is a constant of the expression, so it is built
    # eagerly even when the expression is compiled inside a trace (a reactor
    # built inside a calibration objective): its leaves stay concrete, and the
    # affine test reads concrete values.
    with jax.ensure_compile_time_eval():
        fn, parser = _read(value, constants, what)
        # Each a float array, as every leaf of the language is.
        defaults = {k: jnp.asarray(float(v)) for k, v in constants.items()}
        switches = clock_switches(parser, lambda t: _Inputs(t, defaults))
    jumping = jump_constants(
        parser.jump_calls,
        lambda *held: held_parse(_Parser(value, constants), held),
        lambda draws: _Inputs(draws.times(), {k: draws.around(v) for k, v in constants.items()}),
    )
    return TimeExpression(
        fn, defaults, time_scale, switches, frozenset(parser.step_constants), jumping
    )


def held_parse(parser: ClosureParser, held: tuple[int | None, str]) -> Callable:
    """The expression of ``parser``, not yet parsed, with one ``floor`` or ``mod``
    call held on a side of its jump (:attr:`ClosureParser.held`)."""
    parser.held = held
    return parser.parse()


#: The times, on the expression's clock, at which a ``step`` argument is sampled to
#: tell whether it is affine in ``t`` (:func:`_affine_in_t`).
_AFFINE_PROBES = (0.0, 1.0, 2.0, 5.0)
#: Relative slack of that test, for the rounding of the argument's arithmetic.
_AFFINE_RTOL = 1e-9
#: The times at which every switch of an expression is checked to be a located one
#: (:func:`_stays_on_line`, :func:`_moves`): close together over the first weeks, then
#: further apart, and not whole, so a daily sine is not read at one phase only.
_CHECK_PROBES = np.concatenate([np.linspace(0.013, 40.0, 997), np.geomspace(40.0, 1e5, 499)])

#: What to say of an expression with a switch :class:`ClockSwitches` does not locate.
UNLOCATED_ADVICE = (
    "a solve cannot find the times at which some expressions switch, so it can pass "
    "over a short pulse of one, and the result is then wrong. Write it in a form whose "
    "times are found: a window as step(t - 2)*step(4 - t), a repeating pulse as "
    "step(0.1 - mod(t, 1)), days of the week as step(mod(floor(t), 7) - 4.5)."
)


@dataclass(frozen=True)
class ClockSwitches:
    """The switches of an expression whose times are known before a solve, in any
    language built on :class:`ClosureParser` (:func:`clock_switches`).

    Attributes
    ----------
    once : tuple of callable
        The ``step`` arguments that are straight lines in ``t``: each switches
        once (:func:`step_switch_times`).
    jumps : tuple of callable
        What each ``floor`` or ``mod`` call takes the whole part of, a straight
        line in ``t``: the call jumps at every whole number of it.
    repeating : tuple of (callable, tuple of callable)
        The ``step`` arguments that repeat, each with the ``jumps`` it holds:
        straight lines between their jumps, so each switches at the same places
        of every period (``step(c - mod(t, P))``).
    unlocated : int
        How many ``step``, ``floor`` and ``mod`` calls of the clock can switch
        at a time none of the above gives (``step(sin(t))``). One that changes
        only where another call jumps (``step(step(t - 2) - 0.5)``) or never
        (``step(0.5)``) is not counted.
    """

    once: tuple = ()
    jumps: tuple = ()
    repeating: tuple = ()
    unlocated: int = 0

    def times(self, inputs_at: Callable) -> jnp.ndarray:
        """The switches that happen once, as :func:`step_switch_times` gives them."""
        return step_switch_times(self.once, inputs_at)

    def repeats(self, inputs_at: Callable) -> jnp.ndarray:
        """The switches that repeat, on what ``inputs_at(t)`` gives.

        Returns
        -------
        jnp.ndarray
            Shape ``(n, 2)``: each row a time and a period, for a switch at that
            time and at every whole number of periods from it. A row that is not
            finite (a constant made the period zero or endless) is ``(-inf, inf)``.
        """
        rows = [jnp.stack(_jump_place(ratio, inputs_at))[None] for ratio in self.jumps]
        for arg, ratios in self.repeating:
            start, width, period = _pieces(ratios, inputs_at)
            # The argument is a straight line between two jumps, read at two places. One
            # that crosses zero outside its piece switches at no time in it: the piece's
            # start, a jump landed on already, takes its place.
            a, b = start + 0.25 * width, start + 0.75 * width
            at_a, at_b = arg(inputs_at(a)), arg(inputs_at(b))
            root = a - at_a * (b - a) / (at_b - at_a)
            # A root on either end is a jump landed on already, taken or not.
            inside = (root > start) & (root < start + width)  # pragma: no mutate - as above
            time = jnp.where(inside, root, start)
            rows.append(jnp.stack([time, jnp.broadcast_to(period, time.shape)], axis=1))
        table = jnp.concatenate([jnp.zeros((0, 2)), *rows])
        usable = jnp.all(jnp.isfinite(table), axis=1, keepdims=True)
        return jnp.where(usable, table, jnp.asarray([-jnp.inf, jnp.inf]))


def _jump_place(ratio: Callable, inputs_at: Callable) -> tuple:
    """``(time, period)`` of a ``floor`` or ``mod`` call: where the straight line
    ``ratio`` is zero, and how long it takes to grow by one."""
    at_zero = ratio(inputs_at(jnp.asarray(0.0)))
    slope = ratio(inputs_at(jnp.asarray(1.0))) - at_zero
    return -at_zero / slope, 1.0 / jnp.abs(slope)


def _pieces(ratios, inputs_at: Callable) -> tuple:
    """The pieces between the jumps of one period of calls that share it: ``(where
    each starts, ascending from the first at or after zero, how long each is, the
    period)``."""
    places = [_jump_place(ratio, inputs_at) for ratio in ratios]
    period = places[0][1]
    start = jnp.sort(jnp.stack([jnp.mod(t, period) for t, _ in places]))
    return start, jnp.diff(start, append=start[0] + period), period


#: Where in a piece between two jumps, and in how many periods, a ``step``
#: argument is sampled to tell whether it repeats (:func:`_repeats`).
_PIECE_PROBES = (0.2, 0.35, 0.8)
#: The same, from end to end of a piece, for a bend near an end: an argument with one
#: keeps the switches found on its lines, and is counted as not located.
_FINE_PIECE_PROBES = np.linspace(0.001, 0.999, 101)
_PERIOD_PROBES = (0, 1, 5)


def _repeats(arg: Callable, ratios, inputs_at: Callable, probes) -> bool:
    """Whether a ``step`` argument holding the calls of ``ratios`` is the same
    straight pieces in every period, at the constants' compiled values, sampled at
    the fractions ``probes`` of each piece."""
    if not all(_affine_in_t(ratio, inputs_at) for ratio in ratios):
        return False
    periods = [_jump_place(ratio, inputs_at)[1] for ratio in ratios]
    # Two periods that differ are found below too, but for a call that hardly counts.
    shared = np.allclose(periods, periods[0], _AFFINE_RTOL, 0.0)  # pragma: no mutate - as above
    if not shared:
        return False
    start, width, period = (np.asarray(x) for x in _pieces(ratios, inputs_at))
    part = np.asarray(probes)
    share = (part - part[0]) / (part[-1] - part[0])
    # Two calls that jump together leave a piece of no length but for rounding.
    real = width / period > _AFFINE_RTOL  # pragma: no mutate - as above
    pieces = zip(start[real], width[real], strict=True)  # pragma: no mutate - one mask
    for a, length in pieces:
        t = a + part * length + np.asarray(_PERIOD_PROBES)[:, None] * period
        at = np.asarray(arg(inputs_at(jnp.asarray(t))))
        # Every period's values on the one line between the mean ends.
        first, *_, last = at.mean(axis=0)
        off = np.abs(at - (first + share * (last - first)))
        slack = _AFFINE_RTOL * np.abs(at).max()
        # Not ``>``, which a NaN would pass; rounding never meets the slack exactly.
        if not off.max() <= slack:  # pragma: no mutate - as above
            return False
    return True


def clock_switches(parser: ClosureParser, inputs_at: Callable) -> ClockSwitches:
    """The switches of a parsed expression whose times are known before a solve.

    Parameters
    ----------
    parser : ClosureParser
        The parser, after it has read the expression.
    inputs_at : callable
        As :func:`affine_steps` takes it, the constants at their compiled values.

    Returns
    -------
    ClockSwitches
    """
    with jax.ensure_compile_time_eval():
        jumps = tuple(r for r in parser.jump_ratios if _affine_in_t(r, inputs_at))
        both = parser.step_arguments, parser.step_jumps
        steps = list(zip(*both, strict=True))  # pragma: no mutate - the parser fills both at once
        plain = [arg for arg, ratios in steps if not ratios]
        once = affine_steps(plain, inputs_at)
        repeating = tuple(
            (a, r) for a, r in steps if r and _repeats(a, r, inputs_at, _PIECE_PROBES)
        )
        known = {
            *(id(arg) for arg in once if _stays_on_line(arg, inputs_at)),
            *(id(ratio) for ratio in jumps if _stays_on_line(ratio, inputs_at, whole=True)),
            *(id(a) for a, r in repeating if _repeats(a, r, inputs_at, _FINE_PIECE_PROBES)),
        }
        unlocated = sum(
            id(arg) not in known and _moves(arg, inputs_at)
            for arg in (*parser.step_arguments, *parser.jump_ratios)
        )
    return ClockSwitches(once, jumps, repeating, unlocated)


def _moves(arg: Callable, inputs_at: Callable) -> bool:
    """Whether an argument changes with the clock other than in jumps, sampled at
    :data:`_CHECK_PROBES`: its slope in ``t`` is not zero at every one."""
    t = jnp.asarray(_CHECK_PROBES)
    _, slope = jax.jvp(lambda t: jnp.asarray(arg(inputs_at(t))), (t,), (jnp.ones_like(t),))
    return bool(jnp.any(slope != 0.0))


def _stays_on_line(arg: Callable, inputs_at: Callable, whole: bool = False) -> bool:
    """Whether an argument taken as a line from a few early times
    (:func:`_affine_in_t`) is that line at every one of :data:`_CHECK_PROBES`:
    ``step(1 - abs(t - 30))`` bends later, and its second switch is not located.

    With ``whole``, a whole number away from the line passes too. That is enough for
    what a ``floor`` or ``mod`` call takes the whole part of, which then jumps where
    the line does (``mod(t, 7)``, in ``floor(mod(t, 7))``)."""
    t = jnp.asarray(_CHECK_PROBES)
    at_zero, at_one = (arg(inputs_at(jnp.asarray(x))) for x in (0.0, 1.0))
    line = at_zero + (at_one - at_zero) * t
    away = arg(inputs_at(t)) - line
    if whole:
        away = away - jnp.round(away)
    # As in _affine_in_t, rounding never meets the boundary exactly.
    slack = _AFFINE_RTOL * jnp.max(jnp.abs(line))
    return bool(jnp.all(jnp.abs(away) <= slack))  # pragma: no mutate - as above


def has_unlocated_switch(value: str, *, what: str) -> bool:
    """Whether an expression of time has a switch a solve cannot find
    (:attr:`ClockSwitches.unlocated`), without compiling it for a solve."""
    _fn, parser = _read(value, {}, what)
    at = partial(_Inputs, constants={})  # pragma: no mutate - it reads none
    return clock_switches(parser, at).unlocated > 0


def affine_steps(steps, inputs_at: Callable) -> tuple:
    """The ``step`` arguments that are affine in ``t``: those whose switch
    :func:`step_switch_times` places, in any language built on
    :class:`ClosureParser`.

    Parameters
    ----------
    steps : sequence of callable
        A parser's ``step_arguments``.
    inputs_at : callable
        ``inputs_at(t)`` gives what an argument is evaluated on at the clock
        ``t`` (the expression's own), with the constants at their compiled
        values.

    Returns
    -------
    tuple of callable
    """
    with jax.ensure_compile_time_eval():
        return tuple(arg for arg in steps if _affine_in_t(arg, inputs_at))


def step_switch_times(steps, inputs_at: Callable) -> jnp.ndarray:
    """The times at which the affine ``step`` arguments ``steps`` cross zero.

    Each ``a t + b`` switches at ``t = -b / a``, read on what ``inputs_at(t)``
    gives, so a switch whose time a constant sets follows that constant,
    traced or not. A time that is not finite (a constant made the slope zero)
    is ``-inf``, before any solve.

    Parameters
    ----------
    steps : sequence of callable
        Arguments :func:`affine_steps` kept.
    inputs_at : callable
        ``inputs_at(t)`` gives what an argument is evaluated on at the
        caller's clock ``t``, with the constants' values of this evaluation.

    Returns
    -------
    jnp.ndarray
        One time per argument, shape ``(n,)``; not sorted.
    """
    times = []
    for arg in steps:
        at_zero = arg(inputs_at(jnp.asarray(0.0)))
        slope = arg(inputs_at(jnp.asarray(1.0))) - at_zero
        root = -at_zero / slope
        times.append(jnp.where(jnp.isfinite(root), root, -jnp.inf))
    return jnp.stack(times) if times else jnp.zeros((0,))


def _affine_in_t(arg: Callable, inputs_at: Callable) -> bool:
    """Whether a ``step`` argument is affine in ``t``, at the constants' compiled
    values: the arguments whose switch :func:`step_switch_times` places.

    Sampled at :data:`_AFFINE_PROBES` on the expression's own clock (a line on
    one clock is a line on any), it must have a slope and lie on its line to
    :data:`_AFFINE_RTOL` of its own magnitude. An argument
    such as ``sin(t)`` crosses zero where no line puts it; it is left out, and an
    interval it opens can still be stepped over.
    """
    h = [float(arg(inputs_at(t))) for t in _AFFINE_PROBES]
    slope = h[1] - h[0]
    tolerance = _AFFINE_RTOL * max(abs(v) for v in h)
    if slope == 0.0:
        return False
    off_line = [abs(h[i] - (h[0] + slope * t)) for i, t in enumerate(_AFFINE_PROBES)]
    # A residual of rounding never meets the boundary exactly, so ``<=`` and
    # ``<`` cannot be told apart.
    return max(off_line) <= tolerance  # pragma: no mutate - see the comment above


class TimeExpression:
    """A compiled expression of time: call it at ``t``, or ask where it switches.

    ``expression(t, values=None)`` is the value, as :func:`compile_time_expression`
    documents. :meth:`switch_times` gives the times at which its ``step`` calls
    switch, so a solve can end a step on each: the step controller sees the
    expression only at a step's stages, so once a solution is quiet a short
    interval between two switches (a two-second pulse) could fall inside one
    step and be stepped over.

    Parameters
    ----------
    fn : callable
        The parsed closure, called on the evaluation's inputs.
    defaults : dict of str to jnp.ndarray
        The constants' values when an evaluation passes none.
    time_scale : float
        The factor from the caller's clock to the expression's.
    switches : ClockSwitches
        The switches whose times are known before a solve.
    step_constants : frozenset of str
        The named constants any ``step`` call reads in its argument, located or
        not: those that set when the expression switches.
    jump_constants : frozenset of str
        The named constants a ``floor`` or ``mod`` call reads in its arguments,
        where the expression jumps when the call does
        (:func:`~aquakin.core.jumps.jump_constants`).
    """

    def __init__(
        self,
        fn: Callable,
        defaults: Mapping,
        time_scale: float,
        switches: ClockSwitches,
        step_constants: frozenset[str] = frozenset(),
        jump_constants: frozenset[str] = frozenset(),
    ) -> None:
        self._fn = fn
        self._defaults = defaults
        self._time_scale = time_scale
        self._switches = switches
        self.step_constants = step_constants
        self.jump_constants = jump_constants

    @property
    def switch_constants(self) -> frozenset[str]:
        """The named constants the expression has no right derivative by: those
        that set when a ``step`` switches, or where the expression jumps."""
        return self.step_constants | self.jump_constants

    def _inputs(self, t, values):
        given = self._defaults if values is None else values
        read_values = {k: jnp.asarray(v, dtype=float) for k, v in given.items()}
        return _Inputs(t * self._time_scale, read_values)

    def __call__(self, t, values=None):
        """The value at ``t`` (the caller's clock), reading ``values`` for the
        constants (``None``: the values the expression was compiled with)."""
        return self._fn(self._inputs(t, values))

    def switch_times(self, values=None) -> jnp.ndarray:
        """The times at which the expression's ``step`` calls switch.

        Each affine argument ``a t + b`` (on the caller's clock) switches at
        ``t = -b / a``, read at ``values`` -- so a switch whose time a constant
        sets follows that constant, traced or not. A time that is not finite
        (a constant made the slope zero) is ``-inf``, before any solve.

        Parameters
        ----------
        values : mapping of str to array-like, optional
            The constants' values (``None``: the compiled ones).

        Returns
        -------
        jnp.ndarray
            One time per affine ``step`` argument, shape ``(n,)``; not sorted.
        """
        return self._switches.times(lambda t: self._inputs(t, values))

    def repeating_switches(self, values=None) -> jnp.ndarray:
        """The switches of the expression that repeat: the jumps of its ``floor``
        and ``mod`` calls, and the ``step`` calls of one (``step(c - mod(t, P))``).

        Parameters
        ----------
        values : mapping of str to array-like, optional
            As for :meth:`switch_times`; a period a constant sets follows it.

        Returns
        -------
        jnp.ndarray
            Rows of a time and a period, on the caller's clock, shape ``(n, 2)``.
        """
        return self._switches.repeats(lambda t: self._inputs(t, values))

    @property
    def unlocated_switches(self) -> int:
        """How many of its calls switch at a time the two methods above do not give
        (:attr:`ClockSwitches.unlocated`), at the constants' compiled values."""
        return self._switches.unlocated
