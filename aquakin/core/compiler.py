"""Compile a model spec into a :class:`~aquakin.core.model.CompiledModel`.

The stages :func:`compile_model` runs in order: the optional speciation and
precipitation blocks, the flat parameter index, the named expressions, each
reaction's stoichiometry and rate, and the model's descriptive fields; and the
AST checks they share.
"""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
import numpy as np

from aquakin.core.context import CompileContext, resolve_param_key
from aquakin.core.gases import compile_gases
from aquakin.core.hints import did_you_mean
from aquakin.core.model import CompiledModel, _merge_derived
from aquakin.core.nodes import (
    ASTNode,
    ConditionNode,
    ConstantNode,
    NegateNode,
    ParamNode,
    RateCallable,
    SpeciesNode,
    _BinaryNode,
)
from aquakin.core.parser import parse_rate_expression
from aquakin.core.phases import phase_from_name
from aquakin.core.populations import compile_populations
from aquakin.core.stoich_resolve import resolve_auto_coefficients
from aquakin.core.units import prettify_units

# Used to detect references-to-other-expressions during AST inspection.
_LEAF_TYPES = (ConstantNode, SpeciesNode, ConditionNode, ParamNode)


# Stoichiometry-coefficient expressions may reference only constants,
# parameters, and arithmetic / negation. Species, conditions, named
# expressions, and domain functions are forbidden — stoichiometry must be
# state-independent so we can evaluate it once per ``solve`` call.
_ALLOWED_STOICH_NODES = (ConstantNode, ParamNode, NegateNode, _BinaryNode)


def validate_stoich_ast(ast: ASTNode, rxn_name: str, species: str) -> None:
    """Reject stoich ASTs that reference state, conditions, or functions.

    Generic over the AST via ``children()``: an allowed node's children are
    validated recursively, so a new node type cannot slip through unchecked.
    """
    if not isinstance(ast, _ALLOWED_STOICH_NODES):
        kind = type(ast).__name__
        raise ValueError(
            f"Stoichiometric coefficient for '{rxn_name}' / '{species}' uses an "
            f"unsupported expression element ({kind}). Stoich expressions may only "
            f"reference parameters, numeric constants, and arithmetic / negation; "
            f"species, conditions, named expressions, and domain functions "
            f"(arrhenius, pH_switch, monod, ...) are not allowed."
        )
    for child in ast.children():
        validate_stoich_ast(child, rxn_name, species)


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


# Shared empty state / condition placeholders for a dynamic stoichiometric
# coefficient's ``(params,)``-only callable: the coefficient reads only ``params``
# (no species, conditions or location), so it is evaluated with these dummies.
# Module-level constants rather than rebuilt each loop iteration.
_EMPTY_C = jnp.zeros(0)
_EMPTY_COND: dict[str, jnp.ndarray] = {}


def _params_only_callable(inner):
    """Adapt a full rate callable to a ``(params,)``-only callable.

    A dynamic stoichiometric coefficient is compiled as an ordinary rate AST but
    reads only ``params``; this wraps it to be called with just the parameter
    vector, supplying the shared empty state/conditions. A module-level factory
    (rather than a closure defined in the compile loop) so the captured ``inner``
    binds per call — no late-binding-over-loop-variable trap and no default-arg
    trick to work around one.
    """

    def _params_only(p):
        return inner(_EMPTY_C, p, _EMPTY_COND, 0)

    return _params_only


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


def _project_after_speciation(speciation_fn, project):
    """Run the speciation step before an equilibrium projection.

    When the pH (and the ionic strength) come from a ``speciation:`` block they
    are not declared conditions, so a projection called with the plain
    conditions would not find them. This wraps ``project(C, conditions,
    loc_idx)`` to first merge the speciation outputs computed from ``C`` into
    the conditions, as the rate evaluation does.
    """

    def projected(C, conditions, loc_idx):
        merged = _merge_derived(conditions, speciation_fn(C, None, conditions, loc_idx))
        return project(C, merged, loc_idx)

    return projected


def _compile_precipitation(spec, species_index, condition_fields, derived_fields, speciation_fn):
    """Wire an optional ``precipitation:`` block (SI-driven mineral precipitation).

    Composes after the speciation pH: the precipitation derived-fn needs the
    system pH, which may be a declared condition OR produced by ``speciation:``.
    Returns ``(derived_condition_fn, derived_fields, condition_fields)`` with the
    valid condition set extended by each mineral's ``SI_<name>`` / ``R_<name>``.
    """
    precip_cfg = spec.precipitation
    if precip_cfg is None:
        return speciation_fn, derived_fields, condition_fields, None

    from aquakin.core.precipitation import build_precipitation_derived_fn
    from aquakin.core.precipitation_equilibrium import (
        build_precipitation_equilibrium_derived_fn,
    )

    cfg = precip_cfg if isinstance(precip_cfg, dict) else precip_cfg.model_dump()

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
    kin_fn, kin_produced, kin_required = build_precipitation_derived_fn(cfg, species_index)
    if kin_produced:
        _add(kin_fn, kin_produced, kin_required, "kinetic")

    # Equilibrium-mode minerals -> Xeq_ (the algebraic equilibrium amount), plus
    # a projection fn that snaps a composition onto the precipitation equilibrium.
    eq = build_precipitation_equilibrium_derived_fn(cfg, species_index)
    if eq is not None:
        eq_fn, eq_produced, eq_required, equilibrium_project = eq
        _add(eq_fn, eq_produced, eq_required, "equilibrium")
        if speciation_fn is not None:
            equilibrium_project = _project_after_speciation(speciation_fn, equilibrium_project)

    return fn, new_fields, cond, equilibrium_project


def _build_param_index(spec):
    """Build the flat parameter index by walking model-level then
    reaction-local parameters in declaration order (so ordering is
    deterministic).

    Returns ``(parameters, param_index, defaults, bounds, transforms, priors,
    units, temperature_corrections, temperature_theta_params)``. The last maps
    the index of each rate constant whose ``theta`` names a model parameter to
    that parameter's index (see :func:`_resolve_theta_params`).
    """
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
    return (
        parameters,
        param_index,
        defaults,
        bounds,
        transforms,
        priors,
        units,
        temperature,
        theta_params,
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


def _resolve_expressions(spec) -> dict[str, ASTNode]:
    """Parse the model's named expressions, topologically sort them by
    inter-expression references, and inline them so each resolved AST contains
    only leaf / parameter / species / condition references.
    """
    raw_expressions = spec.expressions
    expression_asts_raw: dict[str, ASTNode] = {}
    for name, formula in raw_expressions.items():
        try:
            expression_asts_raw[name] = parse_rate_expression(formula)
        except Exception as exc:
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

    expression_asts: dict[str, ASTNode] = {}
    for name in _topo_sort_expressions(expr_names, expr_deps):
        raw = expression_asts_raw[name]
        if name in _collect_param_refs(raw):
            raise ValueError(f"Named expression '{name}' references itself.")
        expression_asts[name] = _substitute(raw, expression_asts)
    return expression_asts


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
    for name, ast in expression_asts.items():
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


def _unresolved_params(ast: ASTNode, rxn_name: str, param_index: dict) -> list[str]:
    """ParamNode names in ``ast`` resolving to neither a reaction-local
    (``<rxn>.<name>``) nor a model-level parameter."""
    return [
        p
        for p in ast.param_names()
        if f"{rxn_name}.{p}" not in param_index and p not in param_index
    ]


def _compile_reaction(rxn, species_index, param_index, condition_fields, expression_asts):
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
        # Coefficient is a parameter expression: parse, validate, resolve, compile.
        try:
            raw_stoich_ast = parse_rate_expression(coef)
        except Exception as exc:
            raise ValueError(
                f"Failed to parse stoichiometric coefficient '{rxn.name}'/{sp_name!r}: {exc}"
            ) from exc
        validate_stoich_ast(raw_stoich_ast, rxn.name, sp_name)
        bad = _unresolved_params(raw_stoich_ast, rxn.name, param_index)
        if bad:
            raise KeyError(
                f"Stoichiometric coefficient '{rxn.name}'/{sp_name!r} "
                f"references identifier '{bad[0]}' which is not a "
                f"reaction-local nor model-level parameter."
                f"{did_you_mean(bad[0], param_index)}"
            )
        stoich_ctx = CompileContext(
            species_index={},  # species not allowed
            param_index=param_index,
            condition_fields=frozenset(),  # conditions not allowed
            reaction_name=rxn.name,
        )
        inner = raw_stoich_ast.compile(stoich_ctx)
        dynamic_entries.append((j, _params_only_callable(inner)))

    # Rate expression: inline named-expression references, then validate refs.
    ast = _substitute(parse_rate_expression(rxn.rate), expression_asts)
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


def _reaction_fields(
    spec, species_index, param_index, condition_fields, expression_asts
) -> dict[str, Any]:
    """Compile each reaction's stoichiometry and rate: the ``CompiledModel``
    fields for the stoichiometry matrix (and its parameter-dependent entries),
    the reaction names and the rate callables and ASTs."""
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
            rxn, species_index, param_index, condition_fields, expression_asts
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
        # The declared conditions; reactors validate runtime SpatialConditions
        # against this list.
        conditions_required=[c.name for c in spec.conditions],
        _condition_defaults={c.name: float(c.default) for c in spec.conditions},
        # Advisory units per condition field (blank when undeclared), for check_units.
        condition_units={c.name: c.units or "" for c in spec.conditions},
        units_acknowledged={
            r.name: r.units_acknowledged for r in spec.reactions if r.units_acknowledged
        },
    )


def _positivity_limiter(spec, species_index: dict[str, int]) -> dict[str, Any]:
    """The optional positivity limiter's threshold (``None`` without one) and the
    indices of the species it excludes."""
    cfg = spec.positivity_limiter
    if cfg is None:
        return {"positivity_threshold": None, "positivity_excluded": ()}
    return {
        "positivity_threshold": float(cfg.threshold),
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
    (
        parameters,
        param_index,
        parameter_defaults,
        parameter_bounds,
        parameter_transforms,
        parameter_priors,
        parameter_units,
        temperature_corrections,
        temperature_theta_params,
    ) = _build_param_index(spec)

    # Stage 3: parse + topo-sort + inline the named expressions, and validate the
    # species/condition references of every one (even those no reaction consumes).
    expression_asts = _resolve_expressions(spec)
    _validate_expression_refs(expression_asts, species_index, condition_fields)

    # Stage 3b: per-species conserved-quantity content (declared `composition:`),
    # then resolve any `auto`/`?` stoichiometric coefficients from the declared
    # conservation laws (issue #291), so the stoichiometry read in Stage 4 is fully
    # numeric. Mutates spec.reactions in place; a no-op when no reaction uses `auto`.
    species_composition = {
        s.name: {q: float(v) for q, v in s.composition.items()}
        for s in spec.species
        if s.composition
    }
    resolve_auto_coefficients(spec.reactions, species_composition, spec.conserved_for)

    # Stage 4: compile each reaction's stoichiometry + rate.
    reactions = _reaction_fields(
        spec, species_index, param_index, condition_fields, expression_asts
    )

    default_concentrations = jnp.asarray([float(s.default_concentration) for s in spec.species])
    default_parameters = jnp.asarray(parameter_defaults)

    metadata = _metadata_fields(spec)
    gases = compile_gases(spec, species_index, condition_fields)

    return CompiledModel(
        **metadata,
        **reactions,
        species=species_names,
        parameters=parameters,
        param_index=param_index,
        species_index=species_index,
        _default_concentrations=default_concentrations,
        _default_parameters=default_parameters,
        species_composition=species_composition,
        parameter_units=parameter_units,
        parameter_bounds=parameter_bounds,
        parameter_transforms=parameter_transforms,
        parameter_priors=parameter_priors,
        derived_condition_fn=derived_condition_fn,
        derived_fields=derived_fields,
        precipitation_equilibrium_fn=precipitation_equilibrium_fn,
        gases=gases,
        populations=compile_populations(spec),
        **_positivity_limiter(spec, species_index),
        clip_negative_states=bool(spec.clip_negative_states),
        temperature_corrections=temperature_corrections,
        temperature_theta_params=temperature_theta_params,
    )
