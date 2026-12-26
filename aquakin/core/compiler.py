"""Compile a model spec into a :class:`~aquakin.core.model.CompiledModel`.

The stages :func:`compile_model` runs in order: the optional speciation and
precipitation blocks, the flat parameter index, the named expressions, each
reaction's stoichiometry and rate, and the model's descriptive fields; and the
AST checks they share.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from aquakin.core.context import CompileContext, resolve_param_key
from aquakin.core.declared_composition import (
    compile_declared_composition,
    warn_undeclared_nitrogen_forms,
)
from aquakin.core.gases import compile_gases
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel, _merge_derived
from aquakin.core.nodes import (
    ASTNode,
    ConditionNode,
    ConstantNode,
    ParamNode,
    RateCallable,
    SpeciesNode,
    arrhenius_on_celsius,
    swapped_ph_limits,
)
from aquakin.core.param_expressions import _unresolved_params, compile_param_expression
from aquakin.core.parser import ParseError, parse_rate_expression
from aquakin.core.phases import phase_from_name
from aquakin.core.populations import compile_populations
from aquakin.core.precedence import MAX_DEPTH
from aquakin.core.stoich_resolve import resolve_auto_coefficients
from aquakin.core.units import prettify_units
from aquakin.utils.unit_convert import temperature_scale

# Used to detect references-to-other-expressions during AST inspection.
_LEAF_TYPES = (ConstantNode, SpeciesNode, ConditionNode, ParamNode)


def _collect_param_refs(node: ASTNode) -> set[str]:
    """Walk an AST and return every ParamNode name encountered.

    Driven by ``ASTNode.children()`` so it descends into *every* node type,
    including ones added later -- a hand-enumerated walk would silently treat an
    unrecognised node as a leaf and miss its parameter references.
    """
    if isinstance(node, ParamNode):
        return {node.name}
    refs: set[str] = set()
    for child in node.children():
        refs |= _collect_param_refs(child)
    return refs


def _substitute(node: ASTNode, expr_asts: dict[str, ASTNode]) -> ASTNode:
    """Return a new AST with ParamNode references to named expressions replaced
    by the corresponding (already-resolved) expression AST.

    Driven by ``ASTNode.map_children()``: every node type's children are
    rewritten generically (and identity is preserved where nothing changed), so
    a new node type cannot silently skip inlining.
    """
    if isinstance(node, ParamNode) and node.name in expr_asts:
        return expr_asts[node.name]
    return node.map_children(lambda child: _substitute(child, expr_asts))


def _inlined_depth(node: ASTNode, depths: dict[str, tuple[int, tuple[str, ...]]]):
    """The height of ``node`` once its named expressions are inlined, and the
    chain of expressions along its deepest path.

    A reference to a named expression stands for that expression's whole tree,
    so it counts the expression's own inlined height (from ``depths``) rather
    than one level. Only ``node``'s own tree is walked, never an inlined one,
    so a chain too deep to walk is still measured.

    Parameters
    ----------
    node : ASTNode
        An expression as parsed, before inlining.
    depths : dict of str to (int, tuple of str)
        Each already-resolved named expression's inlined height and chain.

    Returns
    -------
    tuple of (int, tuple of str)
        The height (a leaf is 1) and the names of the expressions, outermost
        first, that the deepest path runs through (empty if it inlines none).
    """
    if isinstance(node, ParamNode) and node.name in depths:
        return depths[node.name]
    height, chain = 0, ()
    for child in node.children():
        child_height, child_chain = _inlined_depth(child, depths)
        if child_height > height:
            height, chain = child_height, child_chain
    return height + 1, chain


@dataclass(frozen=True)
class _NamedExpressions:
    """A model's named expressions, inlined, with each one's inlined height.

    Attributes
    ----------
    asts : dict of str to ASTNode
        Each expression with the expressions it references inlined.
    depths : dict of str to (int, tuple of str)
        Each expression's inlined height and the chain along its deepest path
        (:func:`_inlined_depth`).
    """

    asts: dict[str, ASTNode]
    depths: dict[str, tuple[int, tuple[str, ...]]]

    def inline(self, node: ASTNode, what: str, name: str | None = None) -> ASTNode:
        """Inline the named expressions ``node`` references, and record ``node``
        as the named expression ``name`` if one is given.

        Each expression is parsed within :data:`~aquakin.core.precedence.MAX_DEPTH`,
        but a chain of them can inline to a deeper tree, which every reader of
        the tree would recurse through. Such a tree is refused here, with the
        same limit and the chain that builds it.

        Parameters
        ----------
        node : ASTNode
            The parsed expression.
        what : str
            What the expression is, for the message (``"named expression 'x'"``).
        name : str, optional
            The name ``node`` is defined under, when it is a named expression:
            its inlined tree and height are recorded for the expressions and
            rates that reference it, and the chain in a message starts with it.

        Returns
        -------
        ASTNode
            ``node`` with its named-expression references replaced.

        Raises
        ------
        ValueError
            If the inlined tree is deeper than ``MAX_DEPTH``.
        """
        height, chain = _inlined_depth(node, self.depths)
        if height > MAX_DEPTH and chain:
            path = chain if name is None else (name, *chain)
            raise ValueError(
                f"The {what} is nested too deeply once its named expressions are "
                f"inlined: {height} levels, more than {MAX_DEPTH}, through "
                f"{' -> '.join(path)}. Shorten that chain of named expressions."
            )
        inlined = _substitute(node, self.asts)
        if name is not None:
            self.asts[name] = inlined
            self.depths[name] = (height, (name, *chain))
        return inlined


def _topo_sort_expressions(
    expr_names: list[str],
    expr_deps: dict[str, set[str]],
) -> list[str]:
    """Topologically sort named expressions; raise on cycle."""
    visited: dict[str, str] = {}  # name -> "visiting" | "done"
    order: list[str] = []

    def _visit(name: str, stack: list[str]) -> None:
        state = visited.get(name)
        if state == "done":
            return
        if state == "visiting":
            cycle = stack[stack.index(name) :] + [name]
            raise ValueError(f"Cycle in named expressions: {' -> '.join(cycle)}")
        visited[name] = "visiting"
        for dep in expr_deps.get(name, set()):
            _visit(dep, stack + [name])
        visited[name] = "done"
        order.append(name)

    for name in expr_names:
        _visit(name, [])
    return order


# --- compile_model stages --------------------------------------------


def _check_temperature_conditions(index, condition_fields) -> None:
    """Refuse a ``temperature.condition`` the model does not declare.

    The correction reads the field on every rate evaluation, so an undeclared
    one would otherwise surface as a bare ``KeyError`` from the first ``dCdt``.
    """
    for idx, _, _, field in index.temperature_corrections:
        if field not in condition_fields:
            raise ValueError(
                f"parameter '{index.parameters[idx]}' has a temperature correction reading "
                f"the condition '{field}', which the model does not declare in its "
                f"'conditions:' block.{did_you_mean(field, condition_fields)}"
            )


def _compile_speciation(spec, species_index, declared_conditions):
    """Wire an optional ``speciation:`` block (state-derived pH).

    Returns ``(derived_condition_fn, derived_fields, condition_fields)`` where
    ``condition_fields`` is ``declared_conditions`` plus the produced field (so
    rate-expression validation sees it).
    """
    derived_condition_fn = None
    derived_fields: list[str] = []
    condition_fields = declared_conditions
    speciation_cfg = spec.speciation
    if speciation_cfg is None:
        return derived_condition_fn, derived_fields, condition_fields

    from aquakin.core.speciation import build_ph_derived_fn

    # Accept either a plain dict or a Pydantic model (duck-typed).
    cfg = speciation_cfg if isinstance(speciation_cfg, dict) else speciation_cfg.model_dump()
    derived_condition_fn, produced_fields, required_fields = build_ph_derived_fn(cfg, species_index)
    missing = sorted(required_fields - declared_conditions)
    if missing:
        raise ValueError(
            f"speciation block reads condition field(s) {missing} that are "
            f"not declared in the model's 'conditions:' block."
        )
    clash = sorted(set(produced_fields) & declared_conditions)
    if clash:
        raise ValueError(
            f"speciation produces condition field(s) {clash}, which must not "
            f"also be declared in 'conditions:' (they are computed, not supplied)."
        )
    derived_fields = list(produced_fields)
    condition_fields = declared_conditions | set(produced_fields)
    return derived_condition_fn, derived_fields, condition_fields


def _compose_derived(first, second):
    """Compose two derived-condition functions: run ``first``, inject its outputs
    into the condition arrays, then run ``second`` on the augmented conditions;
    return both outputs merged. This lets the precipitation saturation-index
    computation read the pH that the speciation block produced in the same RHS
    call (they share one ``derived_condition_fn`` slot)."""

    def composed(C, params, conditions, loc_idx):
        out1 = first(C, params, conditions, loc_idx)
        merged = _merge_derived(conditions, out1)
        out2 = second(C, params, merged, loc_idx)
        return {**out1, **out2}

    return composed


def _project_with_speciation(speciation_fn, project, plan):
    """An equilibrium projection whose pH comes from a ``speciation:`` block.

    The pH and the ionic strength are not declared conditions then, and forming
    a mineral moves them: ``project(C, conditions, loc_idx)`` is solved at the
    values the *projected* state has
    (:mod:`aquakin.core.closed_projection`). Fields the minerals do not read are
    left as the speciation gives them for the state passed in.
    """
    from aquakin.core.closed_projection import solve_closed_ph

    pH_field = plan.pH_field
    I_field = plan.ionic_strength_field if plan.activity_model != "none" else None

    def projected(C, conditions, loc_idx):
        given = speciation_fn(C, None, conditions, loc_idx)
        if pH_field not in given:  # the minerals read a pH that is a condition
            return project(C, _merge_derived(conditions, given), loc_idx)

        def at(pH, I):
            trial = {**given, pH_field: pH, **({I_field: I} if I_field in given else {})}
            return project(C, _merge_derived(conditions, trial), loc_idx)

        def respond(pH, I):
            out = speciation_fn(at(pH, I), None, conditions, loc_idx)
            return out[pH_field], out.get(I_field, no_I)

        # Without a shared ionic strength the second unknown is a constant 0.
        pH0, no_I = given[pH_field], jnp.zeros_like(given[pH_field])
        return at(*solve_closed_ph(respond, pH0, given.get(I_field, no_I)))

    return projected


def _compile_precipitation(spec, species_index, condition_fields, derived_fields, speciation_fn):
    """Wire an optional ``precipitation:`` block (SI-driven mineral precipitation).

    Composes after the speciation pH: the precipitation derived-fn needs the
    system pH, which may be a declared condition OR produced by ``speciation:``.
    Returns ``(derived_condition_fn, derived_fields, condition_fields)`` with the
    valid condition set extended by each mineral's ``SI_<name>`` / ``R_<name>`` and each
    declared ``activities:`` field.
    """
    precip_cfg = spec.precipitation
    if precip_cfg is None:
        return speciation_fn, derived_fields, condition_fields, None

    from aquakin.core.precipitation import (
        build_activity_derived_fn,
        build_precipitation_derived_fn,
    )
    from aquakin.core.precipitation_equilibrium import (
        build_precipitation_equilibrium_derived_fn,
    )
    from aquakin.core.precipitation_plan import plan_precipitation

    # The block is read once, from the schema-validated spec, and both engines
    # build from the one plan.
    plan = plan_precipitation(
        precip_cfg.model_dump(), species_index, {s.name: s.units for s in spec.species}
    )

    fn = speciation_fn
    new_fields = list(derived_fields)
    cond = condition_fields
    equilibrium_project = None

    def _add(stage_fn, produced, required, what):
        nonlocal fn, new_fields, cond
        missing = sorted(required - cond)
        if missing:
            raise ValueError(
                f"precipitation ({what}) reads condition field(s) {missing} that "
                f"are neither declared in 'conditions:' nor produced by "
                f"'speciation:'."
            )
        clash = sorted(set(produced) & cond)
        if clash:
            raise ValueError(
                f"precipitation ({what}) produces field(s) {clash} that collide "
                f"with declared conditions or other derived fields."
            )
        fn = stage_fn if fn is None else _compose_derived(fn, stage_fn)
        new_fields = new_fields + list(produced)
        cond = cond | set(produced)

    # Kinetic minerals -> SI_/R_ (skips equilibrium-mode minerals).
    kin_fn, kin_produced, kin_required = build_precipitation_derived_fn(plan)
    if kin_produced:
        _add(kin_fn, kin_produced, kin_required, "kinetic")

    # Declared free-ion activities -> their named fields (read-only probes).
    act_fn, act_produced, act_required = build_activity_derived_fn(plan)
    if act_produced:
        _add(act_fn, act_produced, act_required, "activities")

    # Equilibrium-mode minerals -> Xeq_ (the algebraic equilibrium amount), plus
    # a projection fn that snaps a composition onto the precipitation equilibrium.
    eq = build_precipitation_equilibrium_derived_fn(plan)
    if eq is not None:
        eq_fn, eq_produced, eq_required, equilibrium_project = eq
        _add(eq_fn, eq_produced, eq_required, "equilibrium")
        if speciation_fn is not None:
            equilibrium_project = _project_with_speciation(speciation_fn, equilibrium_project, plan)

    return fn, new_fields, cond, equilibrium_project


@dataclass(frozen=True)
class ParameterIndex:
    """The flat parameter index of a model and what it records per parameter.

    Attributes
    ----------
    parameters : list of str
        The parameter keys in index order (``<reaction>.<name>`` for a
        reaction-local parameter).
    param_index : dict[str, int]
        Key -> index.
    defaults : list of float
        Each parameter's default value.
    bounds, transforms, priors, units : dict
        Per key: the ``(low, high)`` bounds where declared, the transform, the
        resolved prior where declared, and the units.
    temperature_corrections : list of tuple
        ``(index, ln_theta, ref_T, condition)`` per temperature-corrected rate
        constant.
    temperature_theta_params : dict[int, int]
        The index of each rate constant whose ``theta`` names a model parameter
        -> that parameter's index (see :func:`_resolve_theta_params`).
    """

    parameters: list[str]
    param_index: dict[str, int]
    defaults: list[float]
    bounds: dict[str, tuple[float, float]]
    transforms: dict[str, str]
    priors: dict[str, tuple[float, float]]
    units: dict[str, str]
    temperature_corrections: list
    temperature_theta_params: dict[int, int]


def _build_param_index(spec) -> ParameterIndex:
    """Build the flat parameter index by walking model-level then
    reaction-local parameters in declaration order (so ordering is
    deterministic)."""
    parameters: list[str] = []
    param_index: dict[str, int] = {}
    defaults: list[float] = []
    bounds: dict[str, tuple[float, float]] = {}
    transforms: dict[str, str] = {}
    priors: dict[str, tuple[float, float]] = {}
    units: dict[str, str] = {}
    temperature: list = []
    # (corrected key, owning reaction or "", theta parameter name, tc spec)
    theta_refs: list[tuple[str, str, str, Any]] = []

    def record(key: str, pspec, reaction: str = "") -> None:
        idx = len(parameters)
        param_index[key] = idx
        parameters.append(key)
        defaults.append(float(pspec.value))
        if pspec.bounds is not None:
            bounds[key] = (float(pspec.bounds[0]), float(pspec.bounds[1]))
        transforms[key] = pspec.transform
        units[key] = pspec.units or ""
        prior = pspec.prior
        if prior is not None:
            priors[key] = prior.resolved()
        tc = pspec.temperature
        if tc is None:
            return
        if isinstance(tc.theta, str):
            # Resolved once every parameter is indexed; the ln_theta slot is
            # filled from the theta parameter's default value there.
            theta_refs.append((key, reaction, tc.theta.strip(), tc))
            temperature.append((idx, None, float(tc.ref_T), tc.condition))
        else:
            temperature.append((idx, math.log(float(tc.theta)), float(tc.ref_T), tc.condition))

    for local_name, pspec in spec.parameters.items():
        record(local_name, pspec)
    for rxn in spec.reactions:
        for local_name, pspec in rxn.parameters.items():
            record(f"{rxn.name}.{local_name}", pspec, rxn.name)
    theta_params = _resolve_theta_params(
        theta_refs, temperature, param_index, defaults, bounds, units
    )
    return ParameterIndex(
        parameters=parameters,
        param_index=param_index,
        defaults=defaults,
        bounds=bounds,
        transforms=transforms,
        priors=priors,
        units=units,
        temperature_corrections=temperature,
        temperature_theta_params=theta_params,
    )


# Default box for a theta parameter declared without ``bounds``: a rate that
# rises with temperature by at most 30 % per degree.
_DEFAULT_THETA_BOUNDS = (1.0, 1.3)


def _resolve_theta_params(theta_refs, temperature, param_index, defaults, bounds, units):
    """Resolve parameter-valued ``temperature.theta`` references.

    Each reference is looked up as ``<reaction>.<name>`` first (for a
    reaction-local rate constant), then as a model-level ``<name>``. The theta
    parameter must exist, have a positive value (and a positive lower bound, if
    bounded), and must not carry a temperature correction itself. A theta
    parameter without ``bounds`` gets :data:`_DEFAULT_THETA_BOUNDS` when its value
    lies inside them. The placeholder ``ln_theta`` of each referencing entry in
    ``temperature`` is replaced, in place, by the log of the theta default.

    Returns
    -------
    dict[int, int]
        ``{corrected_param_idx: theta_param_idx}``.
    """
    if not theta_refs:
        return {}
    corrected = {entry[0] for entry in temperature}
    out: dict[int, int] = {}
    for key, reaction, name, _tc in theta_refs:
        theta_key = resolve_param_key(name, reaction, param_index)
        if theta_key is None:
            hint = did_you_mean(name, list(param_index))
            raise ValueError(
                f"Parameter {key!r}: temperature.theta refers to parameter {name!r}, "
                f"which is not declared.{hint}"
            )
        t_idx = param_index[theta_key]
        if t_idx in corrected:
            raise ValueError(
                f"Parameter {key!r}: temperature.theta parameter {theta_key!r} "
                "carries a temperature correction itself; a theta parameter cannot "
                "be temperature-corrected."
            )
        value = defaults[t_idx]
        if not value > 0.0:
            raise ValueError(
                f"Parameter {key!r}: temperature.theta parameter {theta_key!r} must be "
                f"> 0; got {value}."
            )
        if theta_key in bounds:
            if not bounds[theta_key][0] > 0.0:
                raise ValueError(
                    f"Parameter {key!r}: temperature.theta parameter {theta_key!r} must "
                    f"have a positive lower bound; got bounds={bounds[theta_key]}."
                )
        elif _DEFAULT_THETA_BOUNDS[0] <= value <= _DEFAULT_THETA_BOUNDS[1]:
            bounds[theta_key] = _DEFAULT_THETA_BOUNDS
        if not units.get(theta_key):
            units[theta_key] = "-"
        idx = param_index[key]
        out[idx] = t_idx
        for i, entry in enumerate(temperature):
            if entry[0] == idx:
                temperature[i] = (idx, math.log(value), entry[2], entry[3])
    return out


def _resolve_expressions(spec) -> _NamedExpressions:
    """Parse the model's named expressions, topologically sort them by
    inter-expression references, and inline them so each resolved AST contains
    only leaf / parameter / species / condition references.
    """
    raw_expressions = spec.expressions
    expression_asts_raw: dict[str, ASTNode] = {}
    for name, formula in raw_expressions.items():
        try:
            expression_asts_raw[name] = parse_rate_expression(formula)
        except ParseError as exc:
            raise ValueError(f"Failed to parse named expression '{name}': {exc}") from exc

    # (An expression name colliding with a parameter name is already rejected by
    # the schema validator in schema/model_spec.py, so a collision never
    # reaches the silent ``_substitute`` shadowing path.)
    expr_names = list(expression_asts_raw.keys())
    expr_name_set = set(expr_names)
    expr_deps: dict[str, set[str]] = {}
    for name, ast in expression_asts_raw.items():
        refs = _collect_param_refs(ast) & expr_name_set
        refs.discard(name)  # self-loops caught below
        expr_deps[name] = refs

    resolved = _NamedExpressions({}, {})
    for name in _topo_sort_expressions(expr_names, expr_deps):
        raw = expression_asts_raw[name]
        if name in _collect_param_refs(raw):
            raise ValueError(f"Named expression '{name}' references itself.")
        resolved.inline(raw, f"named expression '{name}'", name)
    return resolved


def _collect_species_refs(node: ASTNode) -> set[str]:
    """Every ``SpeciesNode`` name in ``ast``, via ``children()`` (so a new node
    type cannot hide a species reference)."""
    if isinstance(node, SpeciesNode):
        return {node.name}
    refs: set[str] = set()
    for child in node.children():
        refs |= _collect_species_refs(child)
    return refs


def _validate_expression_refs(expression_asts, species_index, condition_fields):
    """Validate every named expression's species / condition references.

    A reaction's rate is validated against the species / condition / parameter
    indices when it is compiled, which also catches bad references inside the
    expressions it inlines -- but an expression that **no reaction consumes** is
    never compiled, so a typo in it would otherwise load silently. Check the
    species and condition references of *every* expression here.

    Parameter references are deliberately not checked: an expression's bare
    parameter resolves against the *consuming* reaction's namespace (reaction-
    local, then model-level), so it has no well-defined meaning standalone.
    """
    for name, ast in expression_asts.asts.items():
        for sp in sorted(_collect_species_refs(ast)):
            if sp not in species_index:
                raise KeyError(
                    f"Named expression '{name}' references undeclared species '{sp}'."
                    f"{did_you_mean(sp, species_index)}"
                )
        for cond in sorted(ast.condition_names()):
            if cond not in condition_fields:
                raise ValueError(
                    f"Named expression '{name}' references unknown condition field '{cond}'."
                    f"{did_you_mean(cond, condition_fields)}"
                )


def _compile_reaction(
    rxn, species_index, param_index, condition_fields, expression_asts, celsius_T=False
):
    """Compile one reaction.

    Returns ``(static_coeffs, dynamic_entries, rate_callable, rate_ast)`` where
    ``static_coeffs`` is ``[(species_col, coef)]`` and ``dynamic_entries`` is
    ``[(species_col, params_callable)]`` for parameter-expression coefficients.
    """
    static_coeffs: list[tuple[int, float]] = []
    dynamic_entries: list[tuple[int, Any]] = []

    for sp_name, coef in rxn.stoichiometry.items():
        if sp_name not in species_index:
            raise KeyError(
                f"Reaction '{rxn.name}' references undeclared species '{sp_name}' "
                f"in stoichiometry.{did_you_mean(sp_name, species_index)}"
            )
        j = species_index[sp_name]
        if isinstance(coef, (int, float)):
            static_coeffs.append((j, float(coef)))
            continue
        what = f"stoichiometric coefficient '{rxn.name}'/{sp_name!r}"
        dynamic_entries.append((j, compile_param_expression(coef, what, param_index, rxn.name)))

    # Rate expression: inline named-expression references, then validate refs.
    ast = expression_asts.inline(
        parse_rate_expression(rxn.rate), f"rate expression of reaction '{rxn.name}'"
    )
    for sp in ast.species():
        if sp not in species_index:
            raise KeyError(
                f"Reaction '{rxn.name}' rate expression references undeclared "
                f"species '{sp}'.{did_you_mean(sp, species_index)}"
            )
    for cf in ast.condition_names():
        if cf not in condition_fields:
            raise KeyError(
                f"Reaction '{rxn.name}' rate expression references undeclared "
                f"condition '{cf}'.{did_you_mean(cf, condition_fields)}"
            )
    if celsius_T:
        ast = arrhenius_on_celsius(ast)
    swapped = swapped_ph_limits(ast)
    if swapped:
        ll, ul = swapped[0]
        raise ValueError(
            f"Reaction '{rxn.name}' rate expression calls pH_inhibit({ll!r}, {ul!r}) "
            f"with its lower pH limit not below its upper one; the arguments are "
            f"(pH_LL, pH_UL), so write pH_inhibit({ul!r}, {ll!r})."
        )
    bad = _unresolved_params(ast, rxn.name, param_index)
    if bad:
        raise KeyError(
            f"Reaction '{rxn.name}' rate expression references identifier "
            f"'{bad[0]}' which is not a reaction-local parameter, a model-level "
            f"parameter, or a named expression.{did_you_mean(bad[0], param_index)}"
        )
    ctx = CompileContext(
        species_index=species_index,
        param_index=param_index,
        condition_fields=condition_fields,
        reaction_name=rxn.name,
    )
    return static_coeffs, dynamic_entries, ast.compile(ctx), ast


def _declares_celsius_T(spec) -> bool:
    """Whether the model declares its ``T`` condition's units as Celsius, read
    the way the loader's temperature audit reads a unit. An undeclared unit is
    kelvin, as :class:`~aquakin.core.nodes.ArrheniusNode` reads it."""
    T = next((c for c in spec.conditions if c.name == "T"), None)
    return T is not None and temperature_scale(T.units) == "celsius"


def _reaction_fields(
    spec, species_index, param_index, condition_fields, expression_asts
) -> dict[str, Any]:
    """Compile each reaction's stoichiometry and rate: the ``CompiledModel``
    fields for the stoichiometry matrix (and its parameter-dependent entries),
    the reaction names and the rate callables and ASTs."""
    celsius_T = _declares_celsius_T(spec)
    n_species = len(spec.species)
    n_reactions = len(spec.reactions)
    stoich_np = np.zeros((n_reactions, n_species), dtype=np.float64)
    stoich_dynamic: list[tuple[int, int, Any]] = []
    reaction_names: list[str] = []
    rate_callables: list[RateCallable] = []
    rate_asts: list[ASTNode] = []
    for i, rxn in enumerate(spec.reactions):
        reaction_names.append(rxn.name)
        static_coeffs, dynamic_entries, rate_callable, ast = _compile_reaction(
            rxn, species_index, param_index, condition_fields, expression_asts, celsius_T
        )
        for j, coef in static_coeffs:
            stoich_np[i, j] = coef
        for j, fn in dynamic_entries:
            stoich_dynamic.append((i, j, fn))
        rate_callables.append(rate_callable)
        rate_asts.append(ast)

    stoich = jnp.asarray(stoich_np)
    if stoich_dynamic:
        dyn_rows = jnp.asarray([i for (i, _, _) in stoich_dynamic])
        dyn_cols = jnp.asarray([j for (_, j, _) in stoich_dynamic])
    else:
        dyn_rows = None
        dyn_cols = None

    return dict(
        stoich_matrix=stoich,
        reaction_names=reaction_names,
        rate_callables=rate_callables,
        rate_asts=rate_asts,
        stoich_dynamic=stoich_dynamic,
        _stoich_dynamic_rows=dyn_rows,
        _stoich_dynamic_cols=dyn_cols,
    )


def _metadata_fields(spec) -> dict[str, Any]:
    """The ``CompiledModel`` fields that describe the model rather than compute
    with it: its name and references, the species' units and descriptions, and
    the declared conditions with their defaults and units."""
    return dict(
        name=spec.model.name,
        description=spec.model.description or "",
        references=list(spec.model.references or []),
        # Units are prettified for display (plain-ASCII ``m3`` -> ``m³``); the YAML
        # keeps the easy-to-type ASCII form.
        species_units={s.name: prettify_units(s.units) for s in spec.species},
        species_descriptions={s.name: s.description for s in spec.species},
        species_phases={s.name: s.phase or phase_from_name(s.name) for s in spec.species},
        lumped_tss=next((s.name for s in spec.species if s.lumped_tss), None),
        # The declared conditions; reactors validate runtime SpatialConditions
        # against this list.
        conditions_required=[c.name for c in spec.conditions],
        _condition_defaults={c.name: float(c.default) for c in spec.conditions},
        # Advisory units per condition field (blank when undeclared), for check_units.
        condition_units={c.name: c.units or "" for c in spec.conditions},
        units_acknowledged={
            r.name: r.units_acknowledged for r in spec.reactions if r.units_acknowledged
        },
        conservation_acknowledged={
            r.name: held
            for r in spec.reactions
            if (held := {q: why for q, why in r.conservation_acknowledged.items() if why})
        },
    )


def _written_fields(spec) -> dict[str, Any]:
    """Each reaction's coefficients and rate as the model file writes them,
    read before ``auto`` coefficients are resolved: a number in its shortest
    exact form (``1`` for ``1.0``), anything else as typed."""

    def text(coef) -> str:
        if isinstance(coef, str):
            return coef.strip()
        return f"{int(coef)}" if float(coef).is_integer() else repr(float(coef))

    return dict(
        stoichiometry_written={
            r.name: {sp: text(c) for sp, c in r.stoichiometry.items()} for r in spec.reactions
        },
        rates_written={r.name: r.rate.strip() for r in spec.reactions},
    )


def _positivity_limiter(spec, species_index: dict[str, int]) -> dict[str, Any]:
    """The optional positivity limiter's threshold (``None`` without one), the
    species with their own, and the indices of the species it excludes."""
    cfg = spec.positivity_limiter
    if cfg is None:
        return {"positivity_threshold": None}
    return {
        "positivity_threshold": float(cfg.threshold),
        "positivity_thresholds": tuple(
            sorted((species_index[sp], float(own)) for sp, own in cfg.thresholds.items())
        ),
        "positivity_excluded": tuple(sorted(species_index[sp] for sp in cfg.exclude)),
    }


def compile_model(spec: Any) -> CompiledModel:
    """
    Build a :class:`CompiledModel` from a validated :class:`ModelSpec`.

    Parameters
    ----------
    spec : ModelSpec
        A Pydantic-validated model specification.

    Returns
    -------
    CompiledModel
    """
    species_names = [s.name for s in spec.species]
    species_index = {name: i for i, name in enumerate(species_names)}
    declared_conditions = frozenset(c.name for c in spec.conditions)

    # Stage 1: optional state-derived-pH speciation (extends the valid
    # condition-field set with any produced field).
    derived_condition_fn, derived_fields, condition_fields = _compile_speciation(
        spec, species_index, declared_conditions
    )
    # Stage 1b: optional mineral precipitation, composed after the speciation pH
    # (it adds each mineral's SI_<name> / R_<name> to the valid condition set).
    (derived_condition_fn, derived_fields, condition_fields, precipitation_equilibrium_fn) = (
        _compile_precipitation(
            spec, species_index, condition_fields, derived_fields, derived_condition_fn
        )
    )

    # Stage 2: the flat parameter index (model-level then reaction-local).
    index = _build_param_index(spec)
    param_index = index.param_index
    _check_temperature_conditions(index, condition_fields)

    # Stage 3: parse + topo-sort + inline the named expressions, and validate the
    # species/condition references of every one (even those no reaction consumes).
    expression_asts = _resolve_expressions(spec)
    _validate_expression_refs(expression_asts, species_index, condition_fields)

    # Stage 3b: per-species conserved-quantity content (declared `composition:`),
    # then resolve any `auto`/`?` stoichiometric coefficients from the declared
    # conservation laws (issue #291), so the stoichiometry read in Stage 4 is fully
    # numeric. The caller's spec is left as written (`auto` stays `auto`): the
    # resolved reactions go on a shallow copy.
    declared_composition = compile_declared_composition(spec.species, param_index, index.units)
    if declared_composition is not None:
        warn_undeclared_nitrogen_forms(declared_composition, index.defaults)
    species_composition = {} if declared_composition is None else declared_composition.table
    written = _written_fields(spec)
    resolved = resolve_auto_coefficients(
        spec.reactions,
        species_composition,
        spec.conserved_for,
        {sp.name: sp.units for sp in spec.species},
    )
    spec = spec.model_copy(update={"reactions": resolved})

    # Stage 4: compile each reaction's stoichiometry + rate.
    reactions = _reaction_fields(
        spec, species_index, param_index, condition_fields, expression_asts
    )

    default_concentrations = jnp.asarray([float(s.default_concentration) for s in spec.species])
    default_parameters = jnp.asarray(index.defaults)

    metadata = _metadata_fields(spec)
    gases = compile_gases(spec, species_index, condition_fields)

    return CompiledModel(
        **metadata,
        **reactions,
        **written,
        species=species_names,
        parameters=index.parameters,
        param_index=param_index,
        species_index=species_index,
        _default_concentrations=default_concentrations,
        _default_parameters=default_parameters,
        species_composition=species_composition,
        declared_composition=declared_composition,
        parameter_units=index.units,
        parameter_bounds=index.bounds,
        parameter_transforms=index.transforms,
        parameter_priors=index.priors,
        derived_condition_fn=derived_condition_fn,
        derived_fields=derived_fields,
        precipitation_equilibrium_fn=precipitation_equilibrium_fn,
        gases=gases,
        populations=compile_populations(spec),
        **_positivity_limiter(spec, species_index),
        clip_negative_states=bool(spec.clip_negative_states),
        temperature_corrections=index.temperature_corrections,
        temperature_theta_params=index.temperature_theta_params,
    )
