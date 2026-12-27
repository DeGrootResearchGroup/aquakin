"""Control laws written as expressions, for :class:`~aquakin.plant.control.ExpressionController`.

A control law is a stateless output map: the value a controller publishes on
the signal bus, written as text over what the controller can see::

    "clip(offset + Kp*([SNH] - sp), 0, 240)"

The law reads

- ``[species]``, a species of the sensed stream's model;
- a measurement channel of :mod:`aquakin.plant.measures` by its bare name
  (``TSS``, ``COD``, ``TN``, ``TKN``, ``NOx``, ``TP``), with weights that
  follow the composition parameters of the run, as a calibration observable's
  do;
- the controller's ``constants`` by name;
- ``t``, the plant clock, and ``pi`` and ``e``;
- any other bare name as a **signal** another unit publishes, which lets one
  law cascade from another's output.

The grammar and the functions (``clip``, ``step``, ``min``, ``max``, the guarded
``sqrt`` and ``log``, ...) are those of an expression of time
(:mod:`aquakin.core.time_expr`), read by the same parser. The law compiles once
to plain JAX arithmetic with no Python control flow, so it runs inside the
jitted, differentiated right-hand side.

The sensed stream's flow is not readable: signals are computed before the
stream sweep, from the sensed unit's state, so no flow exists yet.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.core.jumps import jump_constants
from aquakin.core.lexer import Token, located, prefixed
from aquakin.core.time_expr import (
    RESERVED,
    ClockSwitches,
    ClosureParser,
    check_constant_names,
    clock_switches,
    held_parse,
    read,
)
from aquakin.plant.measures import KEYWORDS, measure_map, weights_at

__all__ = ["CHANNELS", "ControlLaw", "ControlLawError", "compile_law", "measured_law_text"]

#: The measurement channels a law reads by bare name. The flow ``Q`` and
#: temperature ``T`` are not among them: signals are computed before the stream
#: sweep, from the sensed unit's state, which carries neither.
CHANNELS = tuple(k for k in KEYWORDS if k not in ("Q", "T"))

#: Names a law gives a meaning of its own, so a constant cannot take them.
_RESERVED = (*RESERVED, *CHANNELS)


class ControlLawError(ValueError):
    """Raised when a control law cannot be read or does not fit its controller.

    A :class:`ValueError`, so a caller validating user input with a plain
    ``except ValueError`` keeps working.
    """


class _Inputs(NamedTuple):
    """What one evaluation of a law reads."""

    t: object
    C: object
    channels: object
    signals: Mapping
    constants: Mapping


class _LawParser(ClosureParser):
    """A control law: the shared grammar, with the law's own leaves."""

    error = ControlLawError
    language = "a control law"

    def __init__(self, text: str, constants: Mapping[str, float], species: Mapping[str, int]):
        super().__init__(text)
        self.constants = constants
        self.species_index = species
        self.species: list[str] = []
        self.channels: list[str] = []
        self.signals: list[str] = []

    def primary_message(self, token: Token) -> str:
        return (
            f"expected a number, a name, '[species]' or '(', got {self.describe(token)} "
            f"at position {token.pos}"
        )

    def variable(self, token: Token) -> Callable:
        name = token.value
        if name in self.constants:
            self.constant_reads.append(name)
            return lambda x, c=name: x.constants[c]
        if name == "t":
            return read(lambda x: x.t)
        if name in CHANNELS:
            self.state_reads += 1  # pragma: no mutate - any change in it is the same
            if name not in self.channels:
                self.channels.append(name)
            j = self.channels.index(name)
            return lambda x, j=j: x.channels[j]
        self.state_reads += 1  # pragma: no mutate - any change in it is the same
        if name not in self.signals:
            self.signals.append(name)
        return read(lambda x, s=name: x.signals[s])

    def bracket(self, token: Token) -> Callable:
        self.advance()
        name = self.expect("IDENT")
        self.expect("RBRACK")
        if self.species_index and name.value not in self.species_index:
            hint = did_you_mean(name.value, list(self.species_index))
            raise located(
                ControlLawError,
                f"'[{name.value}]' at position {token.pos} is not a species of the sensed "
                f"model.{hint}",
                token.pos,
            )
        self.state_reads += 1  # pragma: no mutate - any change in it is the same
        if name.value not in self.species:
            self.species.append(name.value)
        # The index is looked up when the law is evaluated: a law compiled with no
        # model is refused by compile_law before it is ever evaluated.
        return read(lambda x, n=name.value, index=self.species_index: x.C[index[n]])


@dataclass(frozen=True)
class ControlLaw:
    """A compiled control law.

    Attributes
    ----------
    text : str
        The law as written.
    species : tuple of str
        The species it reads, in brackets.
    channels : tuple of str
        The measurement channels it reads.
    signals : tuple of str
        The signals it reads from the bus.
    """

    text: str
    species: tuple[str, ...]
    channels: tuple[str, ...]
    signals: tuple[str, ...]
    _fn: Callable
    _weights: tuple | None
    _constants: Mapping
    #: Its switches by the clock alone, whose times are known before a solve.
    _switches: ClockSwitches = field(default_factory=ClockSwitches)
    #: The named constants a ``step`` argument reads, of the clock or of a
    #: measurement: those that set when the law switches.
    step_constants: frozenset[str] = frozenset()
    #: Those a ``floor`` or ``mod`` call reads, where the law jumps when the call
    #: does (:func:`~aquakin.core.jumps.jump_constants`).
    jump_constants: frozenset[str] = frozenset()

    @property
    def switch_constants(self) -> frozenset[str]:
        """The named constants the law has no right derivative by: those that set
        when a ``step`` switches, or where the law jumps."""
        return self.step_constants | self.jump_constants

    @property
    def reads_stream(self) -> bool:
        """Whether the law reads the sensed stream (a species or a channel)."""
        return bool(self.species or self.channels)

    def species_read(self, species: Sequence[str]) -> frozenset[str]:
        """The species of the sensed stream the law's value depends on: those it
        names in brackets, and every species a channel it reads weights, at any
        composition parameters.

        Parameters
        ----------
        species : sequence of str
            The sensed model's species, in order.

        Returns
        -------
        frozenset of str
        """
        read = set(self.species)
        if self._weights is not None:
            W, _idx, _theta0, dW = self._weights
            # dW is (n_composition, n_species, n_channels), empty when no
            # composition parameter moves a weight: its any() is then all False.
            weighted = np.any(np.asarray(W) != 0, axis=1) | np.any(np.asarray(dW) != 0, axis=(0, 2))
            read.update(sp for sp, w in zip(species, weighted, strict=True) if w)
        return frozenset(read)

    def switch_times(self, constants=None) -> jnp.ndarray:
        """The times at which the law's ``step`` calls of the clock switch, so
        a solve ends a step on each and a short pulse is not stepped over.

        Only a ``step`` whose argument reads nothing but ``t`` and the
        constants, and is affine in ``t``, has a time known before the solve
        (:func:`~aquakin.core.time_expr.step_switch_times`); one of a species,
        a channel or a signal switches where the solution puts it, which the
        step controller finds.

        Parameters
        ----------
        constants : mapping, optional
            The value of each named constant (its controller's parameters,
            possibly traced); ``None`` (default) uses the compiled values.

        Returns
        -------
        jnp.ndarray
            The switch times on the plant's clock, unsorted, shape ``(n,)``.
        """
        values = _float_values(self._constants if constants is None else constants)
        return self._switches.times(_clock_inputs(values))

    def repeating_switches(self, constants=None) -> jnp.ndarray:
        """The law's switches by the clock that repeat, as
        :meth:`TimeExpression.repeating_switches
        <aquakin.core.time_expr.TimeExpression.repeating_switches>` gives them.

        Parameters
        ----------
        constants : mapping, optional
            As for :meth:`switch_times`.

        Returns
        -------
        jnp.ndarray
            Rows of a time and a period on the plant's clock, shape ``(n, 2)``.
        """
        values = _float_values(self._constants if constants is None else constants)
        return self._switches.repeats(_clock_inputs(values))

    @property
    def unlocated_switches(self) -> int:
        """How many of its calls of the clock switch at a time the two methods above
        do not give (:attr:`~aquakin.core.time_expr.ClockSwitches.unlocated`)."""
        return self._switches.unlocated

    def __call__(self, t, C, signals: Mapping, params, constants=None) -> jnp.ndarray:
        """The law's value.

        Parameters
        ----------
        t : scalar
            The plant clock.
        C : jnp.ndarray or None
            The sensed stream's concentrations, ``(n_species,)``; ``None`` when
            the law reads nothing of it.
        signals : mapping
            The signals published so far.
        params : jnp.ndarray
            The sensed model's parameter vector, which the channel weights follow.
        constants : mapping, optional
            The value of each named constant (its controller's parameters);
            ``None`` (default) uses the values the law was compiled with.

        Returns
        -------
        jnp.ndarray
            A scalar.
        """
        # The value is never read when the law has no weights (it reads no channel).
        channels = None  # pragma: no mutate - equivalent: unread without weights
        if self._weights is not None:
            W, idx, theta0, dW = self._weights
            channels = C @ weights_at(W, idx, theta0, dW, params)
        values = _float_values(self._constants if constants is None else constants)
        return self._fn(_Inputs(t, C, channels, signals, values))


def _clock_inputs(values: Mapping) -> Callable:
    """``t -> inputs`` of a ``step`` argument that reads only the clock and the
    constants ``values``: no stream and no signal (those of the state are
    never located, :class:`~aquakin.core.time_expr.ClosureParser`)."""
    return lambda t: _Inputs(t, None, None, {}, values)  # pragma: no mutate - signals unread


def _float_values(constants: Mapping) -> dict:
    """Each constant a float array, as every leaf of the language is
    (``core/time_expr.py``), so the law's value is one too."""
    return {k: jnp.asarray(v, dtype=float) for k, v in constants.items()}


def compile_law(text: str, constants: Mapping[str, float], model=None, *, what: str) -> ControlLaw:
    """Read a control law.

    Parameters
    ----------
    text : str
        The law, e.g. ``"clip(offset + Kp*([SNH] - sp), 0, 240)"``.
    constants : mapping of str to float
        The named numbers the law uses.
    model : CompiledModel, optional
        The sensed stream's model; ``None`` when the controller senses nothing,
        and then the law may read no species or channel.
    what : str
        What the law belongs to, for messages (``"ExpressionController 'x'"``).

    Returns
    -------
    ControlLaw

    Raises
    ------
    ControlLawError
        If the law cannot be read, a constant takes a reserved name, or the law
        reads a species or channel the controller cannot sense.

    Examples
    --------
    >>> law = compile_law("0.5*kla_tank3 + offset", {"offset": 10.0}, what="tank4")
    >>> law.signals
    ('kla_tank3',)
    >>> float(law(0.0, None, {"kla_tank3": 100.0}, None))
    60.0
    """
    check_constant_names(
        constants,
        reserved=_RESERVED,
        what=what,
        meaning="law already gives a meaning (the clock 't', 'pi', 'e', a function or a "
        "measurement channel)",
        error=ControlLawError,
    )
    try:
        species = model.species_index if model is not None else {}
        parser = _LawParser(text, constants, species)
        fn = parser.parse()
    except ControlLawError as exc:
        raise prefixed(exc, what) from None
    read = [f"[{s}]" for s in parser.species] + parser.channels
    if read and model is None:
        raise ControlLawError(
            f"{what}: the law reads {', '.join(read)}, but the controller senses no "
            f"stream. Give it model= (the sensed stream's model) and connect the sensed "
            f"unit to its 'measured' port."
        )
    weights = _channel_weights(model, parser.channels, what) if parser.channels else None
    defaults = _float_values(constants)
    switches = clock_switches(parser, _clock_inputs(defaults))
    return ControlLaw(
        text,
        tuple(parser.species),
        tuple(parser.channels),
        tuple(parser.signals),
        fn,
        weights,
        dict(constants),
        switches,
        frozenset(parser.step_constants),
        jump_constants(
            parser.jump_calls,
            lambda *held: held_parse(_LawParser(text, constants, species), held),
            lambda draws: _Inputs(
                draws.times(),
                [draws.around() for _ in species],
                [draws.around() for _ in parser.channels],
                {name: draws.around() for name in parser.signals},
                {name: draws.around(v) for name, v in constants.items()},
            ),
        ),
    )


def measured_law_text(measured: str, model, what: str) -> str | None:
    """``measured`` written as a control law: what a sensor or a PI controller
    measures in its sensed stream.

    Parameters
    ----------
    measured : str
        A species of ``model`` (``"SO"``) or a measurement channel (``"NOx"``).
    model : CompiledModel
        The sensed stream's model.
    what : str
        What measures it, for messages (``"Sensor 'x'"``).

    Returns
    -------
    str or None
        ``"[species]"`` for a species, the channel's bare name for a channel,
        and ``None`` for a name that is neither (the caller says so, in its own
        terms).

    Raises
    ------
    ValueError
        If ``measured`` is both a species of ``model`` and a channel.

    Examples
    --------
    >>> from aquakin import load_model
    >>> asm1 = load_model("asm1")
    >>> measured_law_text("SO", asm1, "x"), measured_law_text("NOx", asm1, "x")
    ('[SO]', 'NOx')
    >>> measured_law_text("ABC", asm1, "x") is None
    True
    """
    is_species = measured in model.species_index
    if is_species and measured in CHANNELS:
        raise ValueError(
            f"{what}: '{measured}' is both a species of model '{model.name}' and a "
            f"measurement channel, so what it measures is ambiguous."
        )
    if is_species:
        return f"[{measured}]"
    return measured if measured in CHANNELS else None


def _channel_weights(model, channels: list[str], what: str) -> tuple:
    """``(W, idx, theta0, dW)`` of the channels in ``model``, for :func:`weights_at`.

    ``idx`` addresses the model's own parameter vector, which is what the plant
    hands a unit with that model.
    """
    try:
        mm = measure_map(model, channels)
    except KeyError as exc:
        raise ControlLawError(f"{what}: {exc.args[0]}") from None
    # The dtype is invisible to a test: asarray infers int for a non-empty index
    # list, and an empty one is never indexed (weights_at returns W unchanged).
    indices = [model.param_index[name] for name in mm.params]
    idx = np.asarray(indices, int)  # pragma: no mutate - the dtype, as said above
    return jnp.asarray(mm.W), idx, jnp.asarray(mm.theta0), jnp.asarray(mm.dW)
