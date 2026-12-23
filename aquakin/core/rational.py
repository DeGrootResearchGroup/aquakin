"""A model's reaction term as an exact rational system, for identifiability analysis.

:func:`rational_system` writes ``dC/dt = S(p)^T r(C, p)`` of a compiled model
at fixed operating conditions as exact rational functions of the states ``C``
and the parameters ``p`` (:mod:`aquakin.core.rational_expr`). Structural
identifiability of a rational ODE system can be decided exactly, so this is
the form such an analysis starts from.

How each part of a model is written:

- **Arithmetic and the Monod family** (``monod``, ``monod_inh``,
  ``monod_ratio``, ``monod_inh_ratio``, ``safe_div``) become the rational
  functions they denote. The guards that make these finite at an exactly-zero
  denominator act only on that set, which the export leaves out: the system is
  the model's vector field where every denominator is nonzero.
- **Anything else of a fixed value** (a condition such as ``{pH}``, a
  ``pH_switch(pKa)`` at that pH, an ``exp`` of constants, a function of a
  *known* parameter) is evaluated by the node's own ``op`` in float64 and
  written as the shortest decimal that rounds to that float, the same rule as
  every number in the model file. Which parameters are known is part of an
  identifiability question, so the caller says (``known_parameters``): a
  dissociation constant, for one, is usually known.
- **A temperature correction** ``theta^(T - ref_T)`` at the fixed ``T`` is a
  known factor on its rate constant, in the rates only (as in
  :meth:`~aquakin.core.model.CompiledModel.rates`).
- **``min`` and ``max`` of a state or a parameter** make a model piecewise.
  Given an operating point (``state``, ``params``), the export writes the
  argument that is active there, so the system equals the model on a
  neighbourhood of that point, which is what a local analysis needs. Without a
  point, or at a point where both arguments are equal, they are refused.
- **Anything else of a state or an unknown parameter** (``exp``, ``log``,
  ``sqrt``, a non-integer power, a calibrated ``theta`` away from its reference
  temperature, a state-derived pH, a precipitation equilibrium) is not
  rational, and :class:`NotRationalError` names it.

The model's ``clip_negative_states`` clamp and positivity limiter are both the
identity where every state is above the limiter's threshold (and above zero);
the exported system is the model's reaction term on that region, and an
operating point outside it is refused.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.core.constant_fold import constant_value
from aquakin.core.context import CompileContext, resolve_param_key
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel
from aquakin.core.nodes import (
    AddNode,
    ASTNode,
    ConstantNode,
    DivideNode,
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
)
from aquakin.core.param_expressions import ParamExpression, validate_param_expression
from aquakin.core.parser import ParseError, parse_rate_expression
from aquakin.core.positivity import limiter_thresholds
from aquakin.core.rational_expr import (
    Const,
    Expr,
    Symbol,
    add,
    divide,
    evaluate,
    mul,
    neg,
    rational_power,
    substitute,
    symbols,
    to_text,
)
from aquakin.core.temperature import arrhenius_factor


class NotRationalError(ValueError):
    """A model, or part of one, is not a rational function of its states and parameters."""


def exact(value: ArrayLike) -> Fraction:
    """The shortest decimal that rounds to ``value``, as an exact fraction.

    This is the number as written in a model file (``0.15`` is ``3/20``), not
    the binary float nearest to it; the two differ by less than one unit in the
    last place.

    Parameters
    ----------
    value : ArrayLike
        A finite number (a float or a 0-d array).

    Returns
    -------
    Fraction
        ``Fraction(repr(value))``.

    Raises
    ------
    NotRationalError
        If ``value`` is infinite or NaN.
    """
    number = float(np.asarray(value))
    if not np.isfinite(number):
        raise NotRationalError(f"{number} is not a finite number.")
    return Fraction(repr(number))


# The nodes written as the rational functions they denote, from their converted
# operands. Each must equal the node's ``op`` wherever no denominator is zero;
# tests/unit/test_rational.py checks every entry against ``op``.
_RATIONAL_NODES: dict[type, Callable[..., Expr]] = {
    AddNode: lambda a, b: add(a, b),
    SubtractNode: lambda a, b: add(a, neg(b)),
    MultiplyNode: lambda a, b: mul(a, b),
    DivideNode: lambda a, b: divide(a, b),
    NegateNode: lambda a: neg(a),
    MonodNode: lambda x, k: divide(x, add(k, x)),
    MonodInhibitionNode: lambda x, k: divide(k, add(k, x)),
    MonodRatioNode: lambda a, b, k: divide(a, add(mul(k, b), a)),
    MonodInhibitionRatioNode: lambda a, b, k: divide(mul(k, b), add(mul(k, b), a)),
    SafeDivideNode: lambda num, den: divide(num, den),
}


@dataclass(frozen=True)
class _Fixed:
    """What one export holds fixed.

    Attributes
    ----------
    model : CompiledModel
        The model.
    condition_arrays : dict[str, np.ndarray]
        The conditions, each of shape ``(1,)``.
    known : dict[str, float]
        The known parameters' values, by stored name.
    substitutions : dict[str, ASTNode]
        The parameters written as expressions of new parameters, by stored
        name.
    rate_factors : np.ndarray
        Each parameter's temperature factor in the rates (1 where none),
        shape ``(n_params,)``.
    exact_factors : dict[int, Fraction]
        The same factors, exactly, for the parameters that have one.
    state : np.ndarray or None
        The operating point's state, shape ``(n_species,)``.
    params : np.ndarray
        The operating point's raw parameters with the known values set, shape
        ``(n_params,)``; the defaults when no point was given.
    """

    model: CompiledModel
    condition_arrays: dict[str, np.ndarray]
    known: dict[str, float]
    substitutions: dict[str, ASTNode]
    rate_factors: np.ndarray
    exact_factors: dict[int, Fraction]
    state: np.ndarray | None
    params: np.ndarray

    def value(self, node: ASTNode, reaction: str, *, temperature: bool) -> float:
        """``node`` evaluated by its own ``op`` at the operating point.

        ``temperature`` reads the rate constants with their temperature
        factors, as :meth:`CompiledModel.rates` does.
        """
        folded = constant_value(node)
        if folded is not None:
            return folded
        ctx = CompileContext(
            species_index=self.model.species_index,
            param_index=self.model.param_index,
            condition_fields=frozenset(self.condition_arrays),
            reaction_name=reaction,
        )
        params = self.params * self.rate_factors if temperature else self.params
        state = np.zeros(self.model.n_species) if self.state is None else self.state
        conditions = {k: jnp.asarray(v) for k, v in self.condition_arrays.items()}
        fn = node.compile(ctx)
        return float(fn(jnp.asarray(state), jnp.asarray(params), conditions, 0))

    def varies(self, node: ASTNode, reaction: str) -> bool:
        """Whether ``node`` reads a state or a parameter that is not known."""
        if node.species():
            return True
        keys = (resolve_param_key(p, reaction, self.model.param_index) for p in node.param_names())
        return any(key not in self.known for key in keys)


@dataclass(frozen=True)
class RationalSystem:
    """A model's reaction term as exact rational functions.

    Attributes
    ----------
    model_name : str
        The model's name.
    states : tuple[str, ...]
        The species, in the model's order.
    parameters : tuple[str, ...]
        The unknown parameters the system contains: the model's, by stored
        name in the model's order, then the new parameters of any
        substitution, by name. A parameter the reaction term does not read,
        and one replaced by a substitution, is left out.
    reaction_names : tuple[str, ...]
        The reactions, in the model's order.
    rates : tuple[Expr, ...]
        Each reaction's rate, shape ``(n_reactions,)``.
    stoichiometry : tuple[tuple[Expr, ...], ...]
        The stoichiometric coefficients, shape ``(n_reactions, n_species)``.
    rhs : tuple[Expr, ...]
        ``dC/dt`` per species, ``sum_r stoichiometry[r][j] * rates[r]``.
    conditions : dict[str, Fraction]
        The fixed operating conditions the system was written at.
    known_parameters : dict[str, Fraction]
        The parameters held at known values, written into the system as
        constants.
    substitutions : dict[str, str]
        The parameters written as expressions of new parameters, as given.
    observables : dict[str, Expr]
        Named measured quantities that are not a single species (a soluble
        COD, a TKN), each a rational expression of the states and parameters.
        An output may name one wherever it may name a species.
    """

    model_name: str
    states: tuple[str, ...]
    parameters: tuple[str, ...]
    reaction_names: tuple[str, ...]
    rates: tuple[Expr, ...]
    stoichiometry: tuple[tuple[Expr, ...], ...]
    rhs: tuple[Expr, ...]
    conditions: dict[str, Fraction]
    known_parameters: dict[str, Fraction]
    substitutions: dict[str, str]
    observables: dict[str, Expr] = dataclasses.field(default_factory=dict)

    def output(self, name: str) -> Expr:
        """The measured quantity ``name``: a species, or one of :attr:`observables`.

        Parameters
        ----------
        name : str
            A species or an observable.

        Returns
        -------
        Expr
            The species' symbol, or the observable's expression.

        Raises
        ------
        KeyError
            If ``name`` is neither.
        """
        if name in self.states:
            return Symbol("state", name)
        if name in self.observables:
            return self.observables[name]
        raise KeyError(f"Output '{name}' is not a species or an observable of '{self.model_name}'.")

    def evaluate(
        self, states: Mapping[str, Fraction], parameters: Mapping[str, Fraction]
    ) -> dict[str, Fraction]:
        """``dC/dt`` at a state and a parameter vector, in exact arithmetic.

        Parameters
        ----------
        states : Mapping[str, Fraction]
            A value for every species.
        parameters : Mapping[str, Fraction]
            A value for every name in :attr:`parameters`; other names are
            ignored.

        Returns
        -------
        dict[str, Fraction]
            ``dC/dt`` per species.

        Raises
        ------
        KeyError
            If a species or a parameter of the system has no value.
        ZeroDivisionError
            If the point makes a denominator zero.
        """
        values: dict[Symbol, Fraction] = {Symbol("state", s): states[s] for s in self.states}
        values.update({Symbol("parameter", p): parameters[p] for p in self.parameters})
        return {s: evaluate(f, values) for s, f in zip(self.states, self.rhs, strict=True)}

    def to_text(self) -> str:
        """The system as text, one ``d[species]/dt = ...`` line per species.

        A species is written ``[name]`` and a parameter by its stored name.

        Returns
        -------
        str
            The equations, then the observables, then the fixed conditions and
            known parameters.
        """

        def name(symbol: Symbol) -> str:
            return f"[{symbol.name}]" if symbol.kind == "state" else symbol.name

        lines = [
            f"d[{s}]/dt = {to_text(f, name)}" for s, f in zip(self.states, self.rhs, strict=True)
        ]
        lines += [f"{o} = {to_text(h, name)}" for o, h in self.observables.items()]
        fixed = {**self.conditions, **self.known_parameters, **self.substitutions}
        lines += [f"{key} = {value}" for key, value in fixed.items()]
        return "\n".join(lines)


def rational_system(
    model: CompiledModel,
    conditions=None,
    *,
    known_parameters: Mapping[str, float] | None = None,
    substitutions: Mapping[str, str] | None = None,
    state: ArrayLike | None = None,
    params: ArrayLike | None = None,
    observables: Mapping[str, str] | None = None,
) -> RationalSystem:
    """Write a model's reaction term as an exact rational system.

    Parameters
    ----------
    model : CompiledModel
        The model.
    conditions : SpatialConditions, optional
        The fixed operating conditions, at one location; the model's defaults
        when omitted.
    known_parameters : Mapping[str, float], optional
        Parameters held at known values, by stored name; they enter the
        system as constants. For the defaults, pass
        ``{p: float(model.default_parameters()[model.param_index[p]]) for p in names}``.
    substitutions : Mapping[str, str], optional
        Parameters written as expressions of numbers, the model's other
        (model-level) parameters and new parameters, in the rate-expression
        language, by stored name; for an exact reparameterization, such as
        ``{"K": "r**2 * KI"}`` to make ``(K / KI) ** 0.5`` the rational ``r``.
        Fractional powers are taken on the positive domain, so a new
        parameter under a root is taken to be positive. A substitution may not
        name a known or another substituted parameter.
    state : ArrayLike, optional
        An operating point's state, shape ``(n_species,)``, every entry above
        zero and above the positivity limiter's threshold. A ``min`` or
        ``max`` is written as its argument active there.
    params : ArrayLike, optional
        The operating point's parameters, shape ``(n_params,)``; the defaults
        when omitted. Read only with ``state``; a known parameter takes its
        known value.
    observables : Mapping[str, str], optional
        Measured quantities that are not a single species, by name, in the
        rate-expression language: species, numbers and model-level parameters
        (``{"TKN": "[SNH4] + iN_SI*[SI] + iN_SS*[SS]"}``). A known parameter
        enters as its value; any other becomes a parameter of the system, even
        one the reaction term does not read. A parameter is read as stored, as
        a stoichiometric coefficient reads it, without the temperature factor
        a rate applies.

    Returns
    -------
    RationalSystem
        ``dC/dt = S(p)^T r(C, p)`` with the conditions fixed.

    Raises
    ------
    NotRationalError
        If the reaction term is not a rational function of the states and the
        unknown parameters at these conditions (near ``state``, when given);
        the message names the reaction and the function, or the model feature,
        that makes it so.
    KeyError
        If a known or substituted parameter is not a parameter of the model,
        or an observable reads a name that is not a model-level parameter.
    ValueError
        If a substitution or an observable cannot be parsed; if a substitution
        reads anything but numbers and parameters, or names a known or
        substituted parameter; if an observable is named like a species; if
        ``conditions`` has more than one location; or if ``state`` has the
        wrong shape or is not above zero and the limiter's threshold.

    Examples
    --------
    >>> import aquakin
    >>> from aquakin.core.rational import rational_system
    >>> system = rational_system(aquakin.load_model_from_file("tests/fixtures/simple_model.yaml"))
    >>> print(system.to_text().splitlines()[0])
    d[A]/dt = -A_to_B.k*[A]
    """
    _refuse_implicit(model)
    fixed = _fix(model, conditions, known_parameters or {}, substitutions or {}, state, params)
    rates = tuple(
        _convert(ast, name, fixed, temperature=True)
        for name, ast in zip(model.reaction_names, model.rate_asts, strict=True)
    )
    stoichiometry = _stoichiometry(fixed)
    rhs = _rhs(rates, stoichiometry, model.n_species)
    measured = {name: _observable(name, text, fixed) for name, text in (observables or {}).items()}
    used = [s.name for f in (*rhs, *measured.values()) for s in symbols(f) if s.kind == "parameter"]
    new = sorted(set(used) - set(model.parameters))
    return RationalSystem(
        model_name=model.name,
        states=tuple(model.species),
        parameters=tuple(p for p in model.parameters if p in set(used)) + tuple(new),
        reaction_names=tuple(model.reaction_names),
        rates=rates,
        stoichiometry=stoichiometry,
        rhs=rhs,
        conditions={k: exact(v[0]) for k, v in fixed.condition_arrays.items()},
        known_parameters={k: exact(v) for k, v in fixed.known.items()},
        substitutions=dict(substitutions or {}),
        observables=measured,
    )


def _rhs(
    rates: tuple[Expr, ...], stoichiometry: tuple[tuple[Expr, ...], ...], n_species: int
) -> tuple[Expr, ...]:
    """``dC/dt`` per species, ``sum_r stoichiometry[r][j] * rates[r]``."""
    return tuple(
        add(*(mul(row[j], rate) for row, rate in zip(stoichiometry, rates, strict=True)))
        for j in range(n_species)
    )


def fix_parameters(system: RationalSystem, values: Mapping[str, Fraction]) -> RationalSystem:
    """The same system with some unknown parameters held at known values.

    Parameters
    ----------
    system : RationalSystem
        The exported reaction term.
    values : Mapping[str, Fraction]
        A value for each parameter to fix, by name.

    Returns
    -------
    RationalSystem
        The system with those parameters written as constants, everywhere
        (rates, stoichiometry, observables), and added to
        ``known_parameters``.

    Raises
    ------
    KeyError
        If a name is not an unknown parameter of the system.

    Examples
    --------
    >>> import aquakin
    >>> from fractions import Fraction
    >>> system = rational_system(aquakin.load_model_from_file("tests/fixtures/simple_model.yaml"))
    >>> print(fix_parameters(system, {"A_to_B.k": Fraction(1, 2)}).to_text().splitlines()[0])
    d[A]/dt = (-1/2)*[A]
    """
    for name in values:
        if name not in system.parameters:
            raise KeyError(f"'{name}' is not an unknown parameter of '{system.model_name}'.")
    known = {Symbol("parameter", k): Const(Fraction(v)) for k, v in values.items()}
    rates = tuple(substitute(r, known) for r in system.rates)
    stoichiometry = tuple(tuple(substitute(e, known) for e in row) for row in system.stoichiometry)
    return dataclasses.replace(
        system,
        parameters=tuple(p for p in system.parameters if p not in values),
        rates=rates,
        stoichiometry=stoichiometry,
        rhs=_rhs(rates, stoichiometry, len(system.states)),
        known_parameters={**system.known_parameters, **{k: Fraction(v) for k, v in values.items()}},
        observables={k: substitute(h, known) for k, h in system.observables.items()},
    )


def _observable(name: str, text: str, fixed: _Fixed) -> Expr:
    """An observable's expression, its parameters model-level ones."""
    model = fixed.model
    if name in model.species:
        raise ValueError(f"Observable '{name}' has the name of a species.")
    try:
        ast = parse_rate_expression(text)
    except ParseError as exc:
        raise ValueError(f"Failed to parse observable '{name}': {exc}") from exc
    for p in sorted(ast.param_names()):
        if resolve_param_key(p, "", model.param_index) is None:
            raise KeyError(
                f"Observable '{name}' reads '{p}', which is not a model-level parameter of "
                f"'{model.name}'.{did_you_mean(p, model.param_index)}"
            )
    try:
        return _convert(ast, "", fixed, temperature=False)
    except NotRationalError as exc:
        raise NotRationalError(
            f"Observable '{name}' = {text!r} is not a rational function of the states and "
            "the unknown parameters."
        ) from exc


def _refuse_implicit(model: CompiledModel) -> None:
    """Refuse the model features defined by an algebraic solve rather than a formula.

    A charge-balance pH and a precipitation block (kinetic or equilibrium) each
    add derived condition fields, so they are all found there.
    """
    if model.derived_fields:
        raise NotRationalError(
            f"Model '{model.name}' computes {', '.join(model.derived_fields)} from the "
            "state by a charge-balance or precipitation solve, an implicit function "
            "of the state that is not rational. Fix it as a condition instead."
        )


def _fix(model, conditions, known, substitutions, state, params) -> _Fixed:
    """Gather what the export holds fixed, checking each piece."""
    for kind, names in (("Known", known), ("Substituted", substitutions)):
        for name in names:
            if name not in model.param_index:
                raise KeyError(
                    f"{kind} parameter '{name}' is not a parameter of model "
                    f"'{model.name}'.{did_you_mean(name, model.param_index)}"
                )
    known = {k: float(v) for k, v in known.items()}
    parsed = {k: _parse_substitution(k, v, known, substitutions) for k, v in substitutions.items()}
    if conditions is None:
        conditions = model.default_conditions()
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in conditions.fields.items()}
    if any(a.shape != (1,) for a in arrays.values()):
        raise ValueError(
            "rational_system takes the conditions of one location; got fields of "
            f"shapes {sorted({a.shape for a in arrays.values()})}."
        )
    raw = np.asarray(model.default_parameters() if params is None else params, dtype=np.float64)
    if raw.shape != (model.n_params,):
        raise ValueError(f"params has shape {raw.shape}; expected ({model.n_params},).")
    raw = raw.copy()
    for name, value in known.items():
        raw[model.param_index[name]] = value
    exact_factors = _temperature_factors(model, arrays, known, raw)
    factors = np.ones(model.n_params)
    for idx, factor in exact_factors.items():
        factors[idx] = float(factor)
    return _Fixed(
        model, arrays, known, parsed, factors, exact_factors, _check_state(model, state), raw
    )


def _parse_substitution(name: str, text: str, known, substitutions) -> ASTNode:
    """A substitution's expression, checked to read only numbers and free parameters."""
    what = f"substitution for '{name}'"
    if name in known:
        raise ValueError(f"Parameter '{name}' is both known and substituted.")
    try:
        ast = parse_rate_expression(text)
    except ParseError as exc:
        raise ValueError(f"Failed to parse the {what}: {exc}") from exc
    validate_param_expression(ast, what)
    clash = sorted(ast.param_names() & (set(known) | set(substitutions)))
    if clash:
        raise ValueError(
            f"The {what} names {', '.join(clash)}, which is known or itself "
            "substituted; write it in free parameters."
        )
    return ast


def _temperature_factors(model, arrays, known, raw) -> dict[int, Fraction]:
    """Each temperature-corrected rate constant's factor ``theta^(T - ref_T)``.

    A calibrated theta away from its reference temperature is not rational in
    theta, so it must be known; at the reference temperature its factor is 1.
    """
    names = {i: p for p, i in model.param_index.items()}
    factors: dict[int, Fraction] = {}
    for idx, ln_theta, ref_T, field in model.temperature_corrections:
        T = float(arrays[field][0])
        theta_idx = model.temperature_theta_params.get(idx)
        if theta_idx is not None:
            if ref_T == T:
                continue
            if names[theta_idx] not in known:
                raise NotRationalError(
                    f"Parameter '{names[idx]}' is corrected by theta^({field} - {ref_T}) "
                    f"with theta the parameter '{names[theta_idx]}'; at {field} = {T} that "
                    "is not a rational function of theta. Export at the reference "
                    "temperature, or pass theta in known_parameters."
                )
            ln_theta = np.log(raw[theta_idx])
        factors[idx] = exact(arrhenius_factor(T, ref_T, ln_theta))
    return factors


def _check_state(model: CompiledModel, state) -> np.ndarray | None:
    """The operating point's state, checked to lie where the clip and limiter are idle."""
    if state is None:
        return None
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (model.n_species,):
        raise ValueError(f"state has shape {state.shape}; expected ({model.n_species},).")
    floor = 0.0 if model.positivity_threshold is None else limiter_thresholds(model)
    floors = np.broadcast_to(floor, state.shape)
    low = [s for s, c, f in zip(model.species, state, floors, strict=True) if not c > f]
    if low:
        raise ValueError(
            f"The operating point must have every state above {model.positivity_threshold or 0.0} "
            "(zero, and the positivity limiter's threshold, or the species' own), where the model's clip and limiter "
            f"leave the reaction term unchanged; {', '.join(low)} are not."
        )
    return state


def _stoichiometry(fixed: _Fixed) -> tuple[tuple[Expr, ...], ...]:
    """The stoichiometric coefficients: the numbers as written, the expressions converted."""
    model = fixed.model
    rows: list[list[Expr]] = [
        [Const(exact(c)) for c in row] for row in np.asarray(model.stoich_matrix)
    ]
    for i, j, fn in model.stoich_dynamic:
        if not isinstance(fn, ParamExpression):
            raise TypeError(
                f"Stoichiometric coefficient ({model.reaction_names[i]}, "
                f"{model.species[j]}) has no expression to export."
            )
        rows[i][j] = _convert(fn.ast, fn.reaction_name, fixed, temperature=False)
    return tuple(tuple(row) for row in rows)


def _convert(node: ASTNode, reaction: str, fixed: _Fixed, *, temperature: bool) -> Expr:
    """``node`` as a rational expression.

    ``temperature`` applies the rate constants' temperature factors, which
    :meth:`CompiledModel.rates` applies and ``compute_stoich`` does not.
    """
    if isinstance(node, ConstantNode):
        return Const(exact(node.value))
    if isinstance(node, SpeciesNode):
        return Symbol("state", node.name)
    if isinstance(node, ParamNode):
        return _convert_param(node, reaction, fixed, temperature=temperature)
    rule = _RATIONAL_NODES.get(type(node))
    if rule is not None:
        return rule(
            *(_convert(c, reaction, fixed, temperature=temperature) for c in node.children())
        )
    if not fixed.varies(node, reaction):
        return Const(exact(fixed.value(node, reaction, temperature=temperature)))
    if isinstance(node, PowerNode):
        return _convert_power(node, reaction, fixed, temperature=temperature)
    if isinstance(node, SqrtNode):
        base = _convert(node.x, reaction, fixed, temperature=temperature)
        return _root(base, Fraction(1, 2), f"Reaction '{reaction}': sqrt(...)")
    if isinstance(node, (MinNode, MaxNode)):
        return _convert_extremum(node, reaction, fixed, temperature=temperature)
    raise NotRationalError(
        f"Reaction '{reaction}': {_spelling(node)} of a state or an unknown parameter "
        "is not a rational function."
    )


def _convert_param(node: ParamNode, reaction: str, fixed: _Fixed, *, temperature: bool) -> Expr:
    """A parameter: its symbol, known value or substitution, times its temperature factor."""
    key = resolve_param_key(node.name, reaction, fixed.model.param_index)
    assert key is not None, "the compiler resolved every parameter of the model"
    known = fixed.known.get(key)
    if key in fixed.substitutions:
        base = _convert_new(fixed.substitutions[key], fixed)
    elif known is not None:
        base = Const(exact(known))
    else:
        base = Symbol("parameter", key)
    factor = fixed.exact_factors.get(fixed.model.param_index[key]) if temperature else None
    return base if factor is None else mul(Const(factor), base)


def _convert_new(node: ASTNode, fixed: _Fixed) -> Expr:
    """A substitution's expression: a parameter in it is the model's model-level
    parameter of that name, or else a new one."""
    if isinstance(node, ConstantNode):
        return Const(exact(node.value))
    if isinstance(node, ParamNode):
        return Symbol("parameter", node.name)
    if isinstance(node, PowerNode):
        exponent = _convert_new(node.right, fixed)
        if not isinstance(exponent, Const):
            raise NotRationalError("A substitution's power must have a fixed exponent.")
        return _root(_convert_new(node.left, fixed), exponent.value, "A substitution's power")
    rule = _RATIONAL_NODES[type(node)]
    return rule(*(_convert_new(c, fixed) for c in node.children()))


def _convert_power(node: PowerNode, reaction: str, fixed: _Fixed, *, temperature: bool) -> Expr:
    """A power whose base or exponent varies: rational for a fixed rational
    exponent whose power of the base is rational."""
    exponent = _convert(node.right, reaction, fixed, temperature=temperature)
    if not isinstance(exponent, Const):
        raise NotRationalError(
            f"Reaction '{reaction}': a power whose exponent varies is not a rational function."
        )
    base = _convert(node.left, reaction, fixed, temperature=temperature)
    return _root(base, exponent.value, f"Reaction '{reaction}': a power")


def _root(base: Expr, exponent: Fraction, what: str) -> Expr:
    """``base ** exponent``, refused when it is not rational; ``what`` names it."""
    result = rational_power(base, exponent)
    if result is None:
        raise NotRationalError(
            f"{what} with exponent {exponent} is not a rational "
            "function of its states and unknown parameters. An exact reparameterization "
            "(substitutions=) can make it one."
        )
    return result


def _convert_extremum(
    node: MinNode | MaxNode, reaction: str, fixed: _Fixed, *, temperature: bool
) -> Expr:
    """A ``min`` or ``max`` that varies: the argument active at the operating point."""
    what = f"Reaction '{reaction}': {_spelling(node)} of a state or an unknown parameter"
    if fixed.state is None:
        raise NotRationalError(
            f"{what} is piecewise; pass an operating point (state=) to export the "
            "branch active there."
        )
    a = fixed.value(node.a, reaction, temperature=temperature)
    b = fixed.value(node.b, reaction, temperature=temperature)
    if a == b:
        raise NotRationalError(
            f"{what} has equal arguments ({a}) at the operating point, so no one "
            "branch holds on a neighbourhood of it; choose another point."
        )
    first = (a > b) == isinstance(node, MaxNode)
    return _convert(node.a if first else node.b, reaction, fixed, temperature=temperature)


def _spelling(node: ASTNode) -> str:
    """How a reader wrote ``node``: every node the export refuses is a named function."""
    if not isinstance(node, RateFunction):
        raise TypeError(f"{type(node).__name__} is neither a leaf nor a function.")
    return f"{type(node).FUNCTION_NAME}(...)"
