"""AST node types for rate expressions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import Field, dataclass, fields, replace
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from aquakin.core.context import CompileContext, resolve_param_key
from aquakin.core.hints import did_you_mean
from aquakin.core.kernels import larger_amount, safe_log, safe_pow, safe_sqrt, smaller_amount
from aquakin.core.temperature import LN10, to_kelvin

RateCallable = Callable[
    [jnp.ndarray, jnp.ndarray, Mapping[str, jnp.ndarray], int | jnp.ndarray], jnp.ndarray
]

GAS_CONSTANT = 8.314462618  # J / (mol K)

# ADM1 lower-pH Hill inhibition: the Hill exponent is n = _PH_INHIBIT_HILL_SLOPE
# / (pH_UL - pH_LL), so the inhibition spans ~the [pH_LL, pH_UL] window
# (Batstone et al. 2002; Rosen & Jeppsson 2006).
_PH_INHIBIT_HILL_SLOPE = 3.0

# Floor on the (pH_UL - pH_LL) window so a degenerate or inverted window does not
# make the Hill exponent (and the rate) non-finite. A real window is ~1-2 pH
# units, far above this floor, so it is identity for any sane input; at the
# zero-width limit the inhibition becomes an (infinitely) steep but finite step
# at the midpoint, the physical limit of a vanishing window.
_PH_INHIBIT_MIN_WIDTH = 1.0e-6


def _safe_ratio(num, denom):
    """``num / denom`` that returns 0 (not NaN) where ``denom == 0``, with a
    finite gradient there.

    The Monod saturation / inhibition terms are all ``num / denom`` with a
    denominator that is zero only when the limiting quantity is fully depleted
    (``K + X`` with ``K = X = 0``, a saturation constant calibrated to its zero
    bound beside a depleted species). The physically safe limit is 0 (no
    substrate -> no rate). A bare ``num / denom`` is ``0/0 = NaN`` there, and the
    naive ``where(denom != 0, num/denom, 0)`` still back-propagates a NaN through
    the unused branch -- so the *denominator* is guarded too (the double-where):
    the live branch never divides by zero and the masked branch uses a finite
    stand-in, so both the value and its gradient stay clean. Identity for any
    nonzero denominator (the only change is exactly at the singularity).
    """
    nonzero = denom != 0.0
    safe = jnp.where(nonzero, denom, 1.0)
    return jnp.where(nonzero, num / safe, 0.0)


class ASTNode(ABC):
    """
    Base class for rate-expression AST nodes.

    Each subclass implements :meth:`compile`, which returns a closure with the
    canonical rate-callable signature ``(C, params, condition_arrays, loc_idx)
    -> scalar`` using only JAX operations.

    Operator nodes (everything but the four leaves) additionally declare the
    single source of truth for their arithmetic: a ``KIND`` string (the kernel
    key) and an ``op(operands)`` staticmethod evaluated by both the scalar
    closure here and the batched kernel in :mod:`aquakin.core.vector_kernel`.
    See :class:`RateFunction`.
    """

    # Operator nodes override these; leaves keep the defaults (KIND ``None``
    # means "not an operator" -- the kernel builder and interner skip it).
    KIND: ClassVar[str | None] = None
    #: Condition fields this node reads directly (beyond its AST children),
    #: appended as trailing operands -- e.g. the ``T`` an Arrhenius term needs
    #: or the ``pH`` a pH switch reads. Drives both the required-field check and
    #: :meth:`condition_names`.
    EXTRA_CONDITIONS: ClassVar[tuple[str, ...]] = ()
    #: Every concrete node is a frozen dataclass, so ``fields`` and ``replace``
    #: apply to ``self``. Declared without a value: ``ASTNode`` itself is not a
    #: dataclass (``is_dataclass`` stays false for an undecorated subclass,
    #: which :func:`~aquakin.core.registry.register_rate_function` refuses), but
    #: the type checker sees the dataclass shape every concrete node has.
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    __dataclass_params__: ClassVar[Any]

    @abstractmethod
    def compile(self, ctx: CompileContext) -> RateCallable:
        """Return a JAX-compatible callable for this node."""

    def children(self) -> tuple[ASTNode, ...]:
        """Direct child AST nodes, in field order.

        Generic over every concrete node (all are frozen dataclasses): returns
        each dataclass-field value that is itself an :class:`ASTNode`. Leaf
        nodes (no AST-valued fields) return ``()``. Generic AST traversals
        drive off this, so a new node type's children can never be silently
        skipped by a hand-enumerated walk.
        """
        return tuple(v for f in fields(self) if isinstance(v := getattr(self, f.name), ASTNode))

    def map_children(self, fn: Callable[[ASTNode], ASTNode]) -> ASTNode:
        """Return a copy with each direct child replaced by ``fn(child)``.

        Leaf nodes (no AST children) return ``self``. Reconstructs the
        frozen-dataclass node via :func:`dataclasses.replace`, and returns
        ``self`` unchanged when no child actually changed (so unaffected
        subtrees keep their identity).
        """
        replacements: dict[str, ASTNode] = {}
        changed = False
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, ASTNode):
                nv = fn(v)
                replacements[f.name] = nv
                changed = changed or nv is not v
        if not changed:
            return self
        return replace(self, **replacements)

    def species(self) -> set[str]:
        """Names of species referenced anywhere in this subtree.

        Generic: the union over :meth:`children`. Leaf nodes (no children) get
        the empty set; ``SpeciesNode`` overrides this to add its own name.
        Driving the three accessors off ``children()`` means a new node type is
        traversed automatically -- it cannot silently under-report.
        """
        return set().union(*(c.species() for c in self.children()))

    def param_names(self) -> set[str]:
        """Local (un-namespaced) rate-constant names in this subtree (union over
        :meth:`children`; ``ParamNode`` adds its own name)."""
        return set().union(*(c.param_names() for c in self.children()))

    def condition_names(self) -> set[str]:
        """Condition field names in this subtree (union over :meth:`children`,
        plus this node's own :attr:`EXTRA_CONDITIONS`; ``ConditionNode`` adds
        its own field). The temperature/pH nodes get ``T`` / ``pH`` for free
        via ``EXTRA_CONDITIONS``, so no per-node override is needed."""
        names = set(self.EXTRA_CONDITIONS)
        for c in self.children():
            names |= c.condition_names()
        return names


# --- Leaf nodes ---------------------------------------------------------


@dataclass(frozen=True)
class ConstantNode(ASTNode):
    """Literal numeric constant."""

    value: float

    def compile(self, ctx: CompileContext) -> RateCallable:
        v = jnp.asarray(self.value)

        def _eval(C, params, condition_arrays, loc_idx):
            return v

        return _eval


@dataclass(frozen=True)
class SpeciesNode(ASTNode):
    """Looks up a species concentration by index from ``C``."""

    name: str

    def compile(self, ctx: CompileContext) -> RateCallable:
        if self.name not in ctx.species_index:
            raise KeyError(
                f"Species '{self.name}' is referenced in a rate expression but "
                f"not declared.{did_you_mean(self.name, ctx.species_index)}"
            )
        idx = ctx.species_index[self.name]

        def _eval(C, params, condition_arrays, loc_idx):
            return C[idx]

        return _eval

    def species(self) -> set[str]:
        return {self.name}


@dataclass(frozen=True)
class ParamNode(ASTNode):
    """Looks up a rate constant by name from ``params``.

    Resolution order: reaction-local (``<reaction>.<name>``) first, then
    model-level (bare ``<name>``).
    """

    name: str  # local (un-namespaced) name

    def compile(self, ctx: CompileContext) -> RateCallable:
        key = resolve_param_key(self.name, ctx.reaction_name, ctx.param_index)
        if key is not None:
            idx = ctx.param_index[key]

            def _eval(C, params, condition_arrays, loc_idx):
                return params[idx]

            return _eval
        raise KeyError(
            f"Parameter '{self.name}' is referenced in a rate expression but "
            f"not declared (neither as a reaction-local parameter on "
            f"'{ctx.reaction_name}' nor as a model-level parameter)."
            f"{did_you_mean(self.name, ctx.param_index)}"
        )

    def param_names(self) -> set[str]:
        return {self.name}


@dataclass(frozen=True)
class ConditionNode(ASTNode):
    """Indexes into ``condition_arrays[field_name][loc_idx]``."""

    field_name: str

    def compile(self, ctx: CompileContext) -> RateCallable:
        if self.field_name not in ctx.condition_fields:
            raise KeyError(
                f"Condition field '{self.field_name}' is referenced in a rate "
                f"expression but not declared."
                f"{did_you_mean(self.field_name, ctx.condition_fields)}"
            )
        name = self.field_name

        def _eval(C, params, condition_arrays, loc_idx):
            return condition_arrays[name][loc_idx]

        return _eval

    def condition_names(self) -> set[str]:
        return {self.field_name}


# --- Operator nodes -----------------------------------------------------


class RateFunction(ASTNode):
    """
    Base class for a rate function: subclass it to add one of your own.

    Every function and operator in a rate expression is a ``RateFunction`` --
    the built-ins (``monod``, ``exp``, ``+``, ``**``, ...) and the ones a user
    adds with :func:`aquakin.register_rate_function` alike. A subclass is a
    frozen dataclass whose fields are its arguments (each holds a parsed
    sub-expression, an :class:`ASTNode`), and declares its arithmetic once, as
    ``op``. :meth:`compile` here is generic: it evaluates each operand -- the
    node's fields in order, then its ``EXTRA_CONDITIONS`` -- and applies
    ``op``. The **same** ``op`` is what :mod:`aquakin.core.vector_kernel`
    evaluates in batch, so the scalar and vectorized paths are identical by
    construction (bit-identical arithmetic, not two hand-aligned copies).

    Attributes
    ----------
    FUNCTION_NAME : str
        How the function is spelled in a rate expression. Required to register
        it.
    KIND : str
        The batched kernel's key for this node type; unique across all rate
        functions.
    op : callable
        A staticmethod ``op(operands) -> value`` taking ONE tuple of operand
        values -- scalars in the scalar closure, arrays in the batched kernel
        -- written with ``jax.numpy`` elementwise operations so it works on
        both and is differentiable.
    EXTRA_CONDITIONS : tuple of str, optional
        Condition fields the function reads beyond its arguments, appended to
        the operands in this order.
    DIMENSION : callable, optional
        A staticmethod ``DIMENSION(arg_dims)`` giving the result's dimension
        from the arguments' (each a ``Dimension`` or ``None``), so
        ``check_units`` can check expressions using it. Without it the
        dimension is unknown and the check is skipped.

    Notes
    -----
    **A custom** ``op`` **gets none of the built-in guards.** The built-ins
    keep their gradients finite at a depleted species; plain ``jax.numpy``
    arithmetic does not. A fractional power at zero has an infinite derivative
    (``d/dx x**0.5`` is ``inf`` at ``x = 0``), and an infinite derivative there
    poisons the whole parameter gradient of a solve. Use the guarded helpers
    in :mod:`aquakin.core.kernels` -- :func:`~aquakin.core.kernels.safe_pow`
    for ``**``, :func:`~aquakin.core.kernels.safe_sqrt` and
    :func:`~aquakin.core.kernels.safe_log` -- where your arithmetic can reach
    such a point.

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> import aquakin
    >>> from aquakin.core.kernels import safe_pow
    >>> from aquakin.core.nodes import ASTNode
    >>> @dataclass(frozen=True)
    ... class HillNode(aquakin.RateFunction):
    ...     X: ASTNode
    ...     K: ASTNode
    ...     n: ASTNode
    ...     KIND = "hill"
    ...     FUNCTION_NAME = "hill"
    ...     @staticmethod
    ...     def op(o):
    ...         x, k, n = o
    ...         return safe_pow(x, n) / (safe_pow(k, n) + safe_pow(x, n))
    >>> aquakin.register_rate_function(HillNode)  # doctest: +SKIP
    """

    #: How the function is spelled in a rate expression (declared, not set:
    #: :func:`~aquakin.core.registry.register_rate_function` refuses a class
    #: that leaves it out).
    FUNCTION_NAME: ClassVar[str]
    #: ``op(operands: tuple) -> value``. Operand order is the node's AST-child
    #: fields followed by its ``EXTRA_CONDITIONS``.
    op: ClassVar[Callable[[tuple], Any]]

    def compile(self, ctx: CompileContext) -> RateCallable:
        for field_name in self.EXTRA_CONDITIONS:
            if field_name not in ctx.condition_fields:
                raise KeyError(
                    f"{type(self).__name__} requires a condition field named '{field_name}'."
                )
        child_fns = tuple(c.compile(ctx) for c in self.children())
        extra = self.EXTRA_CONDITIONS
        op = type(self).op

        def _eval(C, params, condition_arrays, loc_idx):
            operands = tuple(f(C, params, condition_arrays, loc_idx) for f in child_fns)
            operands += tuple(condition_arrays[name][loc_idx] for name in extra)
            return op(operands)

        return _eval


@dataclass(frozen=True)
class _BinaryNode(RateFunction):
    """Shared field layout for binary arithmetic AST nodes."""

    left: ASTNode
    right: ASTNode


class AddNode(_BinaryNode):
    KIND = "add"
    op = staticmethod(lambda o: o[0] + o[1])


class SubtractNode(_BinaryNode):
    KIND = "sub"
    op = staticmethod(lambda o: o[0] - o[1])


class MultiplyNode(_BinaryNode):
    KIND = "mul"
    op = staticmethod(lambda o: o[0] * o[1])


class DivideNode(_BinaryNode):
    KIND = "div"
    op = staticmethod(lambda o: o[0] / o[1])


class PowerNode(_BinaryNode):
    """``base ** exponent``.

    Guarded by :func:`~aquakin.core.kernels.safe_pow`, so a fractional
    exponent over a zero base has a finite derivative. Values are unchanged;
    see that function for what it does and does not cover.
    """

    KIND = "pow"
    op = staticmethod(lambda o: safe_pow(o[0], o[1]))


@dataclass(frozen=True)
class NegateNode(RateFunction):
    """Unary minus."""

    operand: ASTNode

    KIND = "neg"
    op = staticmethod(lambda o: -o[0])


# --- Domain-specific function nodes ------------------------------------


@dataclass(frozen=True)
class ArrheniusNode(RateFunction):
    """
    Temperature-dependent rate factor: ``A * exp(-Ea / (R * T))``.

    Requires a condition field named ``T``, in kelvin unless the model
    declares its units as Celsius (then :class:`ArrheniusCelsiusNode` reads it).
    """

    A: ASTNode
    Ea: ASTNode

    KIND = "arrhenius"
    FUNCTION_NAME = "arrhenius"
    EXTRA_CONDITIONS = ("T",)

    @staticmethod
    def op(o):
        A, Ea, T = o
        return A * jnp.exp(-Ea / (GAS_CONSTANT * T))


@dataclass(frozen=True)
class ArrheniusCelsiusNode(ArrheniusNode):
    """
    ``arrhenius(A, Ea)`` in a model whose ``T`` condition is declared in
    Celsius: ``A * exp(-Ea / (R * T_K))``, ``T_K`` the condition in kelvin.

    Not written in a rate expression: the compiler puts it in place of each
    :class:`ArrheniusNode` when the model declares ``T``'s units as Celsius
    (:func:`arrhenius_on_celsius`), the scale being fixed at compile time from
    that declaration. ``T`` reaches the law through
    :func:`~aquakin.core.temperature.to_kelvin`, as it reaches the speciation,
    precipitation and gas blocks.
    """

    KIND = "arrhenius_celsius"

    @staticmethod
    def op(o):
        A, Ea, T = o
        return ArrheniusNode.op((A, Ea, to_kelvin(T, "celsius")))


def arrhenius_on_celsius(node: ASTNode) -> ASTNode:
    """``node`` with every :class:`ArrheniusNode` reading a Celsius ``T``.

    Parameters
    ----------
    node : ASTNode
        A rate expression of a model whose ``T`` condition is in Celsius.

    Returns
    -------
    ASTNode
        The same tree with each ``arrhenius`` call an
        :class:`ArrheniusCelsiusNode`; ``node`` itself when it calls none.
    """
    node = node.map_children(arrhenius_on_celsius)
    if type(node) is ArrheniusNode:
        return ArrheniusCelsiusNode(node.A, node.Ea)
    return node


@dataclass(frozen=True)
class MonodNode(RateFunction):
    """Saturation Monod term: ``X / (K + X)``.

    Standard in microbial kinetics: substrate-limited growth fraction.
    Equivalent to writing ``[X] / (K + [X])`` inline, but more compact.
    """

    X: ASTNode
    K: ASTNode

    KIND = "monod"
    FUNCTION_NAME = "monod"

    @staticmethod
    def op(o):
        x, k = o
        return _safe_ratio(x, k + x)


@dataclass(frozen=True)
class MonodInhibitionNode(RateFunction):
    """Inhibition Monod term: ``K / (K + X)``.

    Equal to ``1 - monod(X, K)``. Used as an aerobic-off / anoxic-on
    switch in ASM-family models.
    """

    X: ASTNode
    K: ASTNode

    KIND = "monod_inh"
    FUNCTION_NAME = "monod_inh"

    @staticmethod
    def op(o):
        x, k = o
        return _safe_ratio(k, k + x)


@dataclass(frozen=True)
class MonodRatioNode(RateFunction):
    """Surface-ratio Monod term: ``(A/B) / (K + A/B)``.

    The kinetic form used in ASM1/2/3 hydrolysis where the rate-limiting
    quantity is the substrate-to-biomass ratio (``XS/XH``) rather than
    bulk substrate concentration. Written mathematically equivalently as
    ``A / (K*B + A)`` to avoid the ``B=0`` singularity at startup; the
    remaining ``A = B = 0`` point (full depletion) evaluates to 0 via
    :func:`_safe_ratio` rather than ``NaN``.
    """

    A: ASTNode
    B: ASTNode
    K: ASTNode

    KIND = "monod_ratio"
    FUNCTION_NAME = "monod_ratio"

    @staticmethod
    def op(o):
        a, b, k = o
        return _safe_ratio(a, k * b + a)


@dataclass(frozen=True)
class MonodInhibitionRatioNode(RateFunction):
    """Inhibition ratio Monod term: ``K / (K + A/B)``.

    The inhibition counterpart of :class:`MonodRatioNode`. Appears in
    ASM-family bio-P models as a saturation gate on the storage-to-biomass
    ratio (e.g. PHA/PAO). Stable form: ``K*B / (K*B + A)``.
    """

    A: ASTNode
    B: ASTNode
    K: ASTNode

    KIND = "monod_inh_ratio"
    FUNCTION_NAME = "monod_inh_ratio"

    @staticmethod
    def op(o):
        a, b, k = o
        kb = k * b
        return _safe_ratio(kb, kb + a)


@dataclass(frozen=True)
class SafeDivideNode(RateFunction):
    """Division ``num / denom`` that returns 0 where ``denom == 0``.

    The ``safe_div(num, denom)`` rate function. Use it for a ratio whose
    denominator can legitimately reach exactly zero -- e.g. a substrate-
    competition fraction ``[A] / ([A] + [B])`` where both substrates can deplete
    to 0 -- so the rate takes its physical limit (0, with a finite gradient) at
    that point instead of ``inf`` / ``NaN``, without padding the denominator with
    a dimensionless epsilon. Built on the same double-where guard
    (:func:`_safe_ratio`) as the Monod nodes; identity for any nonzero
    denominator.
    """

    num: ASTNode
    denom: ASTNode

    KIND = "safediv"
    FUNCTION_NAME = "safe_div"

    @staticmethod
    def op(o):
        return _safe_ratio(o[0], o[1])


# --- General math function nodes ---------------------------------------
#
# The nodes above encode a domain idiom (a Monod saturation, a pH switch); the
# four below are plain mathematics, for rate laws the activated-sludge
# vocabulary does not cover -- an exponential attenuation, a free-energy or
# logarithmic term, half-order kinetics, a two-sided clip. ``exp`` and ``log``
# are the only way to write those inside a model file; without them the term
# has to be computed outside and injected as a condition field.


@dataclass(frozen=True)
class ExpNode(RateFunction):
    """Natural exponential ``exp(x)`` -- the ``exp(x)`` rate function.

    For a rate law with an exponential factor that is not an Arrhenius
    temperature correction (:class:`ArrheniusNode` already covers that): a
    Beer--Lambert attenuation ``exp(-a * z)``, a thermal-inactivation term, a
    sigmoid written explicitly. The argument must be dimensionless, which
    ``check_units`` enforces.

    No guard: ``exp`` is finite and smooth on the whole real line. A large
    argument overflows to ``inf``, which is an honest report of an
    ill-scaled model rather than something to paper over.
    """

    x: ASTNode

    KIND = "exp"
    FUNCTION_NAME = "exp"

    @staticmethod
    def op(o):
        return jnp.exp(o[0])


@dataclass(frozen=True)
class LogNode(RateFunction):
    """Natural logarithm ``log(x)`` -- the ``log(x)`` rate function.

    For a logarithmic driving force: a free-energy term ``R*T*log(Q/K)``, a
    logarithmic inhibition. The argument must be dimensionless (take the ratio
    first), which ``check_units`` enforces.

    Guarded by :func:`safe_log`, which keeps the *gradient* finite at and
    below zero but leaves the value at ``-inf`` there -- see that function for
    why no finite stand-in value is invented. For a base-10 logarithm divide by
    ``log(10)``.
    """

    x: ASTNode

    KIND = "log"
    FUNCTION_NAME = "log"

    @staticmethod
    def op(o):
        return safe_log(o[0])


@dataclass(frozen=True)
class SqrtNode(RateFunction):
    """Square root ``sqrt(x)`` -- the ``sqrt(x)`` rate function.

    Half-order kinetics, written as what it is rather than as ``[X] ** 0.5``.
    Dimensionally it halves the argument's units, so ``sqrt`` of a
    concentration is a valid (if unusual) rate factor and ``check_units``
    checks it as such.

    Guarded by :func:`safe_sqrt`, so the derivative at a fully depleted
    species is 0 rather than ``inf``.
    """

    x: ASTNode

    KIND = "sqrt"
    FUNCTION_NAME = "sqrt"

    @staticmethod
    def op(o):
        return safe_sqrt(o[0])


@dataclass(frozen=True)
class MinNode(RateFunction):
    """Elementwise minimum ``min(a, b)`` -- the ``min(a, b)`` rate function.

    The companion to :class:`MaxNode`: a ceiling rather than a floor, e.g. a
    transfer limited by the smaller of two driving terms, or the two-sided clip
    ``min(hi, max(lo, x))``. AD-safe (``jnp.minimum`` carries the active-branch
    subgradient at the kink); identity away from it.
    """

    a: ASTNode
    b: ASTNode

    KIND = "min"
    FUNCTION_NAME = "min"

    @staticmethod
    def op(o):
        return jnp.minimum(o[0], o[1])


@dataclass(frozen=True)
class MaxNode(RateFunction):
    """Elementwise maximum ``max(a, b)`` -- the ``max(a, b)`` rate function.

    Used to one-sidedly clip a quantity, e.g. ``max(0, P_gas - P_atm)`` so an
    overpressure-driven flux only ever leaves (never reverses) when the driving
    difference goes negative. AD-safe (``jnp.maximum`` carries the subgradient at
    the kink); identity away from it.
    """

    a: ASTNode
    b: ASTNode

    KIND = "max"
    FUNCTION_NAME = "max"

    @staticmethod
    def op(o):
        return jnp.maximum(o[0], o[1])


@dataclass(frozen=True)
class LargerAmountNode(MaxNode):
    """
    ``max`` of concentrations and zeros, with its derivative from above where both
    arguments are 0 (:func:`~aquakin.core.kernels.larger_amount`).

    Not written in a rate expression: the compiler puts it in place of a
    :class:`MaxNode` whose arguments are such amounts (:func:`compare_amounts`).
    """

    KIND = "larger_amount"

    @staticmethod
    def op(o):
        return larger_amount(o[0], o[1])


@dataclass(frozen=True)
class SmallerAmountNode(MinNode):
    """
    ``min`` of concentrations and zeros, with its derivative from above where both
    arguments are 0 (:func:`~aquakin.core.kernels.smaller_amount`).

    Put in place of a :class:`MinNode` as :class:`LargerAmountNode` is of a
    :class:`MaxNode`.
    """

    KIND = "smaller_amount"

    @staticmethod
    def op(o):
        return smaller_amount(o[0], o[1])


def _is_amount(node: ASTNode) -> bool:
    """Whether ``node`` is a concentration, a literal 0, or the larger or smaller
    of such: never below 0, and at 0 able only to rise."""
    if isinstance(node, ConstantNode):
        return node.value == 0.0
    return isinstance(node, (SpeciesNode, LargerAmountNode, SmallerAmountNode))


def compare_amounts(node: ASTNode) -> ASTNode:
    """``node`` with each ``max`` or ``min`` of amounts one that knows it.

    ``max([X], 0)`` and ``min([A], [B])`` have one right derivative where both
    arguments are 0, because a concentration can only rise from there. In a general
    ``max(x, y)`` the side depends on what ``x`` and ``y`` are, which this does not
    decide: it keeps :class:`MaxNode`, whose derivative at a tie is the mean of the
    two sides.

    Parameters
    ----------
    node : ASTNode
        A rate expression.

    Returns
    -------
    ASTNode
        The same tree with a :class:`LargerAmountNode` or
        :class:`SmallerAmountNode` wherever both arguments are concentrations,
        zeros or such nodes, and share no species; ``node`` itself when it has none.
    """
    node = node.map_children(compare_amounts)
    if type(node) not in (MaxNode, MinNode):
        return node
    assert isinstance(node, (MaxNode, MinNode))
    a, b = node.a, node.b
    if not (_is_amount(a) and _is_amount(b)) or a.species() & b.species():
        return node
    return LargerAmountNode(a, b) if isinstance(node, MaxNode) else SmallerAmountNode(a, b)


@dataclass(frozen=True)
class pHSwitchNode(RateFunction):
    """
    Acid/base speciation fraction: ``1 / (1 + 10^(pH - pKa))``.

    Returns the fraction of the conjugate-acid form. The deprotonated form is
    ``1 - pH_switch(pKa)``. Requires a condition field named ``pH``.

    Implemented as a sigmoid for numerical stability at extreme pH:
    ``sigmoid(-ln(10) * (pH - pKa))``.
    """

    pKa: ASTNode

    KIND = "phswitch"
    FUNCTION_NAME = "pH_switch"
    EXTRA_CONDITIONS = ("pH",)

    @staticmethod
    def op(o):
        pKa, pH = o
        return jax.nn.sigmoid(-LN10 * (pH - pKa))


@dataclass(frozen=True)
class pHInhibitNode(RateFunction):
    """
    ADM1 lower-pH (Hill) inhibition factor

        I_pH = pHLim^n / (S_H^n + pHLim^n),
        pHLim = 10^(-(pH_UL + pH_LL)/2),  n = 3/(pH_UL - pH_LL),  S_H = 10^(-pH)

    (Batstone et al. 2002; Rosen & Jeppsson 2006). Implemented in the equivalent,
    numerically stable sigmoid form
    ``I_pH = sigmoid(ln(10) * n * (pH - (pH_UL + pH_LL)/2))`` -- 1 at high pH (no
    inhibition), 0 at low pH (full inhibition). Requires a condition field named
    ``pH``. Arguments are the lower and upper pH limits (parameters or constants).
    """

    pH_LL: ASTNode
    pH_UL: ASTNode

    KIND = "phinhibit"
    FUNCTION_NAME = "pH_inhibit"
    EXTRA_CONDITIONS = ("pH",)

    @staticmethod
    def op(o):
        ll, ul, pH = o
        # Floor the window width so an equal/inverted (pH_LL, pH_UL) -- which a
        # calibration can drive into -- gives a finite (steep) factor instead
        # of a division by zero (NaN); identity for any real window.
        width = jnp.maximum(ul - ll, _PH_INHIBIT_MIN_WIDTH)
        n = _PH_INHIBIT_HILL_SLOPE / width
        return jax.nn.sigmoid(LN10 * n * (pH - 0.5 * (ul + ll)))


def swapped_ph_limits(node: ASTNode) -> list[tuple[float, float]]:
    """The ``(pH_LL, pH_UL)`` pairs of every ``pH_inhibit`` in ``node`` whose two
    limits are literal numbers in the wrong order (lower >= upper).

    Two such literals are a typing mistake, never a model: the factor becomes a
    hard step at the wrong pH. Limits written as parameters are not reported (a
    calibration may move them; :meth:`pHInhibitNode.op` floors the window width).
    """
    found: list[tuple[float, float]] = []
    if (
        isinstance(node, pHInhibitNode)
        and isinstance(node.pH_LL, ConstantNode)
        and isinstance(node.pH_UL, ConstantNode)
        and node.pH_LL.value >= node.pH_UL.value
    ):
        found.append((node.pH_LL.value, node.pH_UL.value))
    for child in node.children():
        found += swapped_ph_limits(child)
    return found
