"""Write aquakin models as SBML Level 3 Version 2, with reference values to check them.

A feasibility study, not a supported export: it shows which parts of the model
format SBML's core can state (``.claude/notes/sbml-feasibility.md`` has the
results). ``scripts/sbml_compare.py`` runs the files in two SBML simulators.

    pip install python-libsbml
    python scripts/sbml_export.py OUT [MODEL ...]      # every shipped model by default

A model whose chemistry is implicit (a charge-balance pH, ion pairs, equilibrium
minerals) is written in several forms, since few simulators solve an SBML
algebraic rule:

- ``algebraic``: each implicit equation is an algebraic rule.
- ``residual``: each unknown is a constant and each equation's residual a
  parameter, for a caller to solve from outside.
- ``differentiated``: the charge balance differentiated in time, so the pH is a
  state with a rate rule. It needs a consistent initial pH and a constant
  temperature, and is written for a pH without an activity model only.

A model without implicit chemistry has the one form ``explicit``.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import _checkout  # noqa: F401  (puts this checkout's aquakin first on sys.path)
import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.core import nodes
from aquakin.core.ph_solver import _PK_BASE
from aquakin.core.precipitation_plan import plan_precipitation
from aquakin.core.temperature import R_GAS, T_REF_THERMO, ZERO_CELSIUS
from aquakin.schema.loader import _validated, shipped_model_data, shipped_model_names

#: Annotation namespace of the species' composition, which SBML has no field for.
COMPOSITION_NS = "https://github.com/DeGrootResearchGroup/aquakin/composition"

#: The pH systems with one proton, by the key of their constant.
MONOPROTIC = {"acetate": "ac", "propionate": "pro", "butyrate": "bu", "valerate": "va"}


@dataclass
class Equations:
    """A model as the text of its equations, in SBML's infix syntax.

    Attributes
    ----------
    constants : dict[str, float]
        Parameters and conditions.
    initial : dict[str, float]
        Each species' initial concentration.
    rules : list of tuple[str, str]
        Assigned quantities, each after those it reads.
    unknowns : dict[str, float]
        The unknowns of the implicit equations, with a starting guess.
    residuals : list[str]
        The implicit equations, each zero at the solution.
    rate_rules : dict[str, tuple[str, float]]
        Extra states: the derivative and the initial value.
    reactions : list of tuple[str, str, dict[str, str]]
        Name, rate, and ``{species: coefficient}``.
    """

    constants: dict[str, float] = field(default_factory=dict)
    initial: dict[str, float] = field(default_factory=dict)
    rules: list[tuple[str, str]] = field(default_factory=list)
    unknowns: dict[str, float] = field(default_factory=dict)
    residuals: list[str] = field(default_factory=list)
    rate_rules: dict[str, tuple[str, float]] = field(default_factory=dict)
    reactions: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)

    def let(self, name: str, formula: str) -> str:
        """Add an assigned quantity and return its name."""
        self.rules.append((name, formula))
        return name


def sbml_id(prefix: str, name: str) -> str:
    """An SBML identifier for an aquakin name (``Br-`` is not one)."""
    return prefix + "_" + re.sub(r"\W", lambda m: f"_{ord(m.group()):x}_", name)


def species_id(name: str) -> str:
    return sbml_id("S", name)


def parameter_id(name: str) -> str:
    return sbml_id("p", name)


def condition_id(name: str) -> str:
    return sbml_id("c", name)


def number(x: float) -> str:
    return f"({float(x)!r})"


# --- rate expressions and coefficients ---------------------------------------


def _ratio(num: str, den: str) -> str:
    """``num / den``, 0 where ``den`` is 0, as the Monod functions are."""
    return f"piecewise(({num})/({den}),({den})!=0,0)"


def _extreme(args: list[str], compare: str) -> str:
    out = args[0]
    for other in args[1:]:
        out = f"piecewise({out},{out}{compare}{other},{other})"
    return out


def _arrhenius(a: str, ea: str, kelvin: str) -> str:
    return f"({a}*exp(-{ea}/({R_GAS}*{kelvin})))"


_PH = condition_id("pH")
_T = condition_id("T")
#: Each rate function's formula, from the formulas of its arguments.
FUNCTIONS = {
    "add": lambda a, b: f"({a}+{b})",
    "sub": lambda a, b: f"({a}-{b})",
    "mul": lambda a, b: f"({a}*{b})",
    "div": lambda a, b: f"({a}/{b})",
    "pow": lambda a, b: f"({a}^{b})",
    "neg": lambda a: f"(0-{a})",
    "monod": lambda x, k: _ratio(x, f"{k}+{x}"),
    "monod_inh": lambda x, k: _ratio(k, f"{k}+{x}"),
    "monod_ratio": lambda a, b, k: _ratio(a, f"{k}*{b}+{a}"),
    "monod_inh_ratio": lambda a, b, k: _ratio(f"{k}*{b}", f"{k}*{b}+{a}"),
    "safediv": _ratio,
    "exp": lambda x: f"exp({x})",
    "log": lambda x: f"ln({x})",
    "sqrt": lambda x: f"piecewise(({x})^0.5,{x}>0,0)",
    "min": lambda *a: _extreme(list(a), "<"),
    "max": lambda *a: _extreme(list(a), ">"),
    "max_with_zero": lambda *a: _extreme(list(a), ">"),
    "phswitch": lambda pka: f"(1/(1+10^({_PH}-{pka})))",
    "phinhibit": lambda lo, hi: f"(1/(1+10^((3/({hi}-{lo}))*(0.5*({hi}+{lo})-{_PH}))))",
    "arrhenius": lambda a, ea: _arrhenius(a, ea, _T),
    "arrhenius_celsius": lambda a, ea: _arrhenius(a, ea, f"({_T}+{ZERO_CELSIUS})"),
}


def rate_formula(node, model, reaction: str, corrected: set[int]) -> str:
    """A rate expression of ``reaction`` as an infix formula.

    ``corrected`` holds the indices of the temperature-corrected parameters,
    which are read through their corrected value.
    """
    if isinstance(node, nodes.ConstantNode):
        return number(node.value)
    if isinstance(node, nodes.SpeciesNode):
        prefix = "pos_" if model.clip_negative_states else ""
        return prefix + species_id(node.name)
    if isinstance(node, nodes.ConditionNode):
        return condition_id(node.field_name)
    if isinstance(node, nodes.ParamNode):
        local = f"{reaction}.{node.name}"
        name = local if local in model.param_index else node.name
        at_T = "at_T_" if model.param_index[name] in corrected else ""
        return at_T + parameter_id(name)
    if node.KIND not in FUNCTIONS:
        raise NotImplementedError(f"rate function {node.KIND!r} has no SBML formula here")
    args = [rate_formula(c, model, reaction, corrected) for c in node.children()]
    return FUNCTIONS[node.KIND](*args)


_OPERATORS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


def coefficient_formula(text: str, model, reaction: str) -> str:
    """A stoichiometric coefficient, as the model file writes it, as infix."""

    def convert(n) -> str:
        if isinstance(n, ast.Constant):
            return number(n.value)
        if isinstance(n, ast.Name):
            local = f"{reaction}.{n.id}"
            return parameter_id(local if local in model.param_index else n.id)
        if isinstance(n, ast.UnaryOp):
            inner = convert(n.operand)
            return f"(0-{inner})" if isinstance(n.op, ast.USub) else inner
        if isinstance(n, ast.BinOp):
            return f"({convert(n.left)}{_OPERATORS[type(n.op)]}{convert(n.right)})"
        raise NotImplementedError(f"coefficient {text!r} of {reaction}")

    return convert(ast.parse(text.strip(), mode="eval").body)


# --- aqueous chemistry -------------------------------------------------------


def _kelvin(field_name: str, units: str) -> str:
    offset = f"+{ZERO_CELSIUS}" if units == "celsius" else ""
    return condition_id(field_name) + offset


def _constants(eq: Equations, tag: str) -> None:
    """The dissociation constants ``{tag}K_*`` at the temperature ``{tag}T``."""
    for key, (pk, dh) in _PK_BASE.items():
        vant_hoff = f"{number(dh)}*(1/{T_REF_THERMO}-1/{tag}T)/{R_GAS}"
        eq.let(f"{tag}K_{key}", f"10^(-{pk})*exp({vant_hoff})")


def _activities(eq: Equations, tag: str, model: str) -> None:
    """Activity coefficients and concentration-based constants at ``{tag}I``."""
    t = f"({tag}T-{ZERO_CELSIUS})"
    dielectric = f"(87.74-0.4008*{t}+9.398e-4*{t}^2-1.410e-6*{t}^3)"
    eq.let(f"{tag}A", f"1.8246e6/({dielectric}*{tag}T)^1.5")
    linear = 0.3 if model == "davies" else 0.0
    root = f"{tag}I^0.5"
    for z in (0, 1, 2, 3):
        eq.let(f"{tag}g{z}", f"10^(0-{tag}A*{z * z}*({root}/(1+{root})-{linear}*{tag}I))")
    g1, g2, g3 = (f"{tag}g{z}" for z in (1, 2, 3))
    own = {
        "co3_2": f"/{g2}",
        "s_2": f"/{g2}",
        "po4_2": f"/{g2}",
        "po4_3": f"*{g2}/({g1}*{g3})",
        "nh": "",
    }
    for key in _PK_BASE:
        eq.let(f"{tag}Kc_{key}", f"{tag}K_{key}{own.get(key, f'/({g1}*{g1})')}")


def _ladder(system: str, h: str, k: str) -> tuple[list[str], list[str]]:
    """An acid's ions, most protonated first, as terms over their sum, and each
    term's derivative by ``h``. ``k`` prefixes the constants' names."""
    if system in MONOPROTIC or system == "ammonia":
        key = MONOPROTIC.get(system, "nh")
        return [h, f"{k}{key}"], ["1", "0"]
    if system in ("carbonate", "sulfide"):
        a, b = (
            f"{k}{n}" for n in (("co3_1", "co3_2") if system == "carbonate" else ("s_1", "s_2"))
        )
        return [f"{h}^2", f"{a}*{h}", f"{a}*{b}"], [f"2*{h}", a, "0"]
    a, b, c = (f"{k}po4_{i}" for i in (1, 2, 3))
    terms = [f"{h}^3", f"{a}*{h}^2", f"{a}*{b}*{h}", f"{a}*{b}*{c}"]
    return terms, [f"3*{h}^2", f"2*{a}*{h}", f"{a}*{b}", "0"]


def _weighted(terms: list[str], weights: list[int]) -> str:
    return "(" + "+".join(f"({w})*{t}" for w, t in zip(weights, terms, strict=True)) + ")"


def _charges(system: str) -> list[int]:
    """The net negative charge of each ion of :func:`_ladder`."""
    steps = {"ammonia": [-1, 0], "carbonate": [0, 1, 2], "sulfide": [0, 1, 2]}
    return steps.get(system, [0, 1, 2, 3] if system == "phosphate" else [0, 1])


def _mean(system: str, h: str, k: str, weights: list[int]) -> str:
    terms, _ = _ladder(system, h, k)
    return f"{_weighted(terms, weights)}/({'+'.join(terms)})"


def _mean_slope(system: str, h: str, k: str, weights: list[int]) -> str:
    """The derivative of :func:`_mean` by ``h``."""
    terms, slopes = _ladder(system, h, k)
    total = f"({'+'.join(terms)})"
    numerator = f"{_weighted(slopes, weights)}*{total}-{_weighted(terms, weights)}"
    return f"({numerator}*({'+'.join(slopes)}))/{total}^2"


#: Each free ion a mineral or a pair can name: its system and its place there.
FREE_IONS = {
    "carbonate": ("carbonate", 2),
    "bicarbonate": ("carbonate", 1),
    "phosphate": ("phosphate", 3),
    "hydrogen_phosphate": ("phosphate", 2),
    "dihydrogen_phosphate": ("phosphate", 1),
    "ammonia": ("ammonia", 0),
    "sulfide": ("sulfide", 2),
}


def _free_share(fraction: str | None, h: str, k: str) -> str:
    """The share of a total that is one free ion."""
    if fraction is None:
        return "1"
    system, place = FREE_IONS[fraction]
    terms, _ = _ladder(system, h, k)
    return f"{terms[place]}/({'+'.join(terms)})"


def add_speciation(eq: Equations, block, form: str) -> None:
    """The charge-balance pH of a ``speciation:`` block, in one of the forms."""
    if not isinstance(block.z_cation_eq, float):
        raise NotImplementedError("a cation charge read from a condition")
    active = block.activity_model != "none"
    eq.let("sT", _kelvin(block.temperature_field, block.temperature_units))
    _constants(eq, "s")
    eq.unknowns["pH_unknown"] = 7.0
    if active:
        eq.unknowns["sI_log"] = -3.0
        eq.let("sI", "exp(sI_log)")
        _activities(eq, "s", block.activity_model)
    k = "sKc_" if active else "sK_"

    def molar(entry) -> str:
        return f"pos_{species_id(entry.species)}/{number(entry.molar_mass)}"

    anions, cations = block.strong_anions, block.strong_cations
    fixed = "".join(f"+{number(q.charge)}*{molar(q)}" for q in anions)
    fixed += "".join(f"-{number(q.charge)}*{molar(q)}" for q in cations)
    eq.let("s_strong", f"0-{number(block.z_cation_eq)}{fixed}")
    for system, entry in block.totals.items():
        eq.let(f"s_total_{system}", molar(entry))
    eq.let("sh", "10^(-pH_unknown)" + ("/sg1" if active else ""))
    eq.let(condition_id(block.field), "pH_unknown")
    charge = f"{k}w/sh-sh+s_strong" + "".join(
        f"+s_total_{s}*{_mean(s, 'sh', k, _charges(s))}" for s in block.totals
    )
    if form == "differentiated":
        _differentiate_charge(eq, block, charge, active)
        return
    eq.residuals.append(charge)
    if active:
        ions = "".join(f"+{number(q.charge**2)}*{molar(q)}" for q in [*anions, *cations])
        ions += "".join(
            f"+s_total_{s}*{_mean(s, 'sh', k, [z * z for z in _charges(s)])}" for s in block.totals
        )
        offset = number(abs(block.z_cation_eq))
        eq.residuals.append(f"sI_log-ln(0.5*({offset}+sh+{k}w/sh{ions}))")


def _differentiate_charge(eq: Equations, block, charge: str, active: bool) -> None:
    """The pH as a state: ``dh/dt = -(d charge/dt at fixed h) / (d charge/dh)``."""
    if active:
        raise NotImplementedError("the differentiated form with an activity model")
    del eq.unknowns["pH_unknown"]
    eq.let("charge_balance", charge)
    by_state = [
        f"{_mean(s, 'sh', 'sK_', _charges(s))}*d_{species_id(t.species)}/{number(t.molar_mass)}"
        for s, t in block.totals.items()
    ]
    for sign, entries in ((1, block.strong_anions), (-1, block.strong_cations)):
        by_state += [
            f"{number(sign * q.charge / q.molar_mass)}*d_{species_id(q.species)}" for q in entries
        ]
    slope = "0-sK_w/sh^2-1" + "".join(
        f"+s_total_{s}*{_mean_slope(s, 'sh', 'sK_', _charges(s))}" for s in block.totals
    )
    rate = f"({'+'.join(by_state)})/(({slope})*sh*ln(10))"
    eq.rate_rules["pH_unknown"] = (rate, 7.0)


class Precipitation:
    """The equations of a ``precipitation:`` block, added to ``eq``."""

    def __init__(self, eq: Equations, plan, species: list[str]):
        if plan.activity_model == "none" or plan.ionic_strength_field is not None:
            raise NotImplementedError("a block without its own activity-based ionic strength")
        self.eq, self.plan, self.species = eq, plan, species
        #: The quantity that stands for a species' unpaired or dissolved total.
        self.free: dict[int, str] = {}

    def total(self, index: int, molar_mass: float) -> str:
        return f"(pos_{species_id(self.species[index])}/{number(molar_mass)})"

    def add(self) -> None:
        eq, plan = self.eq, self.plan
        eq.let("mT", _kelvin(plan.temperature_field, plan.temperature_units))
        _constants(eq, "m")
        eq.let("mh", f"10^(-{condition_id(plan.pH_field)})")
        equilibrium = plan.of_mode("equilibrium")
        if plan.pairing is not None:
            for name, index, _ in plan.pairing.components:
                eq.unknowns[f"free_{name}_log"] = math.log(1e-4)
                self.free[index] = eq.let(f"free_{name}", f"exp(free_{name}_log)")
            eq.unknowns["mI_log"] = math.log(0.1)
        for index in sorted({i.index for m in equilibrium for i in m.ions if i.index >= 0}):
            unknown = f"dissolved_{index}_log"
            eq.unknowns[unknown] = math.log(1e-8)
            self.free[index] = eq.let(f"dissolved_{index}", f"exp({unknown})")
        strength = self.ionic_strength()
        eq.let("mI", strength if plan.pairing is None else "exp(mI_log)")
        _activities(eq, "m", plan.activity_model)
        eq.let("mh_conc", "mh/mg1")
        if plan.pairing is not None:
            self.add_pairs(strength)
        for mineral in plan.minerals:
            self.add_saturation(mineral)
        if equilibrium:
            self.add_equilibrium(equilibrium)

    def ionic_strength(self) -> str:
        terms = [number(self.plan.ionic_strength_offset)]
        for index, mm, z2, fraction in self.plan.ionic_strength_ions:
            held = self.free.get(index) or self.total(index, mm)
            terms.append(f"0.5*{z2}*{held}*{_free_share(fraction, 'mh', 'mK_')}")
        return "+".join(terms)

    def per_total(self, z2: float, fraction: str | None) -> str:
        """The free ion's activity per unit of its total."""
        return f"mg{math.isqrt(int(z2))}*{_free_share(fraction, 'mh_conc', 'mKc_')}"

    def activity(self, ion) -> str:
        if ion.fraction == "hydroxide":
            return "(mK_w/mh)"
        if ion.fraction == "proton":
            return "mh"
        held = self.free.get(ion.index) or self.total(ion.index, ion.molar_mass)
        return f"({held}*{self.per_total(ion.z2, ion.fraction)})"

    def add_pairs(self, strength: str) -> None:
        """Mass balance of each paired total, and the ionic strength with the pairs."""
        eq, pairing = self.eq, self.plan.pairing
        names = [name for name, _, _ in pairing.components]
        bound: dict[str, list[str]] = {name: [] for name in names}
        for p in pairing.pairs:
            ligand = "(mK_w/mh)"
            if p.ligand >= 0:
                ligand = (
                    f"(free_{names[p.ligand]}*{self.per_total(p.ligand_z2, p.ligand_fraction)})"
                )
            constant = f"10^{p.log_K}*exp({number(p.dH)}*(1/{T_REF_THERMO}-1/mT)/{R_GAS})"
            activity = f"{constant}*free_{names[p.cation]}*mg2*{ligand}"
            eq.let(f"pair_{p.name}", f"{activity}/mg{math.isqrt(int(p.z2))}")
            bound[names[p.cation]].append(f"pair_{p.name}")
            if p.ligand >= 0:
                bound[names[p.ligand]].append(f"pair_{p.name}")
            strength += f"+0.5*{p.z2}*pair_{p.name}"
        for name, index, mm in pairing.components:
            held = "+".join([f"free_{name}", *bound[name]])
            eq.residuals.append(f"ln(({held})/max({self.total(index, mm)},1e-30))")
        eq.residuals.append(f"mI_log-ln({strength})")

    def add_saturation(self, mineral) -> None:
        """``SI`` of a mineral and, for a kinetic one, its rate factor ``R``."""
        eq, name = self.eq, mineral.name
        nu = sum(i.count for i in mineral.ions)
        product = "+".join(f"{i.count}*ln(max({self.activity(i)},1e-300))" for i in mineral.ions)
        vant_hoff = f"{number(mineral.dH_sp)}*(1/{T_REF_THERMO}-1/mT)/({R_GAS}*ln(10))"
        si = eq.let(condition_id(f"SI_{name}"), f"({product})/ln(10)+{mineral.pKsp}-{vant_hoff}")
        if mineral.mode != "kinetic":
            return
        factor = condition_id(f"R_{name}")
        if mineral.supersaturation_form == "bounded":
            eq.let(factor, f"tanh({si}*ln(10)/{2 * nu})")
            return
        sigma = eq.let(f"sigma_{name}", f"10^({si}/{nu})-1")
        eq.let(factor, f"piecewise(1,{sigma}>0,-1)*abs({sigma})^{mineral.order}")

    def add_equilibrium(self, minerals) -> None:
        """Mass balance of each ion, and for each mineral ``min(X, -SI) = 0``."""
        eq = self.eq
        held: dict[int, list[str]] = {}
        inventory: dict[int, list[str]] = {}
        for m in minerals:
            solid = f"amount_{m.name}"
            eq.unknowns[solid] = 1e-4
            eq.let(condition_id(f"Xeq_{m.name}"), f"{solid}*{number(m.solid_molar_mass)}")
            for i in (i for i in m.ions if i.index >= 0):
                inventory.setdefault(i.index, [self.total(i.index, i.molar_mass)])
                inventory[i.index].append(f"{i.count}*{self.total(m.solid, m.solid_molar_mass)}")
                held.setdefault(i.index, [self.free[i.index]]).append(f"{i.count}*{solid}")
        for index, terms in held.items():
            eq.residuals.append(f"({'+'.join(terms)})/({'+'.join(inventory[index])})-1")
        for m in minerals:
            eq.residuals.append(f"min(amount_{m.name}*1000,0-{condition_id(f'SI_{m.name}')})")


# --- the whole model ---------------------------------------------------------


def _coefficients(model) -> list[dict[str, str]]:
    """Each reaction's ``{species: formula}``; a parameter expression stays one."""
    values = np.asarray(model.compute_stoich(model.default_parameters()))
    symbolic = {(row, col) for row, col, _ in model.stoich_dynamic}
    out = []
    for j, reaction in enumerate(model.reaction_names):
        entries = {}
        for i, species in enumerate(model.species):
            if (j, i) in symbolic:
                written = model.stoichiometry_written[reaction][species]
                entries[species] = coefficient_formula(str(written), model, reaction)
            elif values[j, i] != 0.0:
                entries[species] = number(values[j, i])
        out.append(entries)
    return out


def _limited(eq: Equations, model, j: int, raw: str, entries: dict[str, str]) -> str:
    """A rate after the positivity limiter: slowed by the most depleted species
    the reaction consumes, which the sign of each coefficient decides, since a
    parameter can change it."""
    own = dict(model.positivity_thresholds)

    def factor(compare: str) -> str:
        out = "1"
        for species, coefficient in entries.items():
            index = model.species_index[species]
            if index not in model.positivity_excluded:
                level = number(own.get(index, model.positivity_threshold))
                share = f"min(1,max(0,{species_id(species)}/{level}))"
                out = f"min({out},piecewise({share},{coefficient}{compare}0,1))"
        return out

    eq.let(f"raw_{j}", raw)
    return f"raw_{j}*piecewise({factor('<')},raw_{j}>=0,{factor('>')})"


def model_equations(name: str, form: str, activity_model: str | None = None) -> Equations:
    """A shipped model's equations in one of its :func:`forms`."""
    options = {} if activity_model is None else {"activity_model": activity_model}
    model = aquakin.load_model(name, **options)
    spec = _validated(shipped_model_data(name), name)
    eq = Equations()
    defaults = np.asarray(model.default_concentrations()).tolist()
    eq.initial = dict(zip(map(species_id, model.species), defaults, strict=True))
    parameters = np.asarray(model.default_parameters()).tolist()
    eq.constants = dict(zip(map(parameter_id, model.parameters), parameters, strict=True))
    given = {k: v for k, v in model.condition_defaults().items() if k not in model.derived_fields}
    eq.constants.update({condition_id(k): float(v) for k, v in given.items()})

    for s in eq.initial:
        eq.let(f"pos_{s}", f"piecewise({s},{s}>0,0)")
    corrected = set()
    for index, ln_theta, ref_T, condition in model.temperature_corrections:
        corrected.add(index)
        theta = model.temperature_theta_params.get(index)
        log_theta = number(ln_theta)
        if theta is not None:
            log_theta = f"ln({parameter_id(model.parameters[theta])})"
        own = parameter_id(model.parameters[index])
        exponent = f"{log_theta}*({condition_id(condition)}-{number(ref_T)})"
        eq.let(f"at_T_{own}", f"{own}*exp({exponent})")

    if spec.speciation is not None:
        if activity_model is not None:
            spec.speciation.activity_model = activity_model
        add_speciation(eq, spec.speciation, form)
    if spec.precipitation is not None:
        block = spec.precipitation.model_dump()
        plan = plan_precipitation(block, model.species_index, model.species_units)
        Precipitation(eq, plan, model.species).add()

    for j, entries in enumerate(_coefficients(model)):
        reaction = model.reaction_names[j]
        rate = rate_formula(model.rate_asts[j], model, reaction, corrected)
        if model.positivity_threshold is not None:
            rate = _limited(eq, model, j, rate, entries)
        # An assigned quantity, since libRoadRunner 2.12 fails to compile some of
        # these formulas inside a kinetic law.
        eq.let(f"rate_{j}", rate)
        by_id = {species_id(s): c for s, c in entries.items()}
        eq.reactions.append((reaction, f"rate_{j}", by_id))
    if form == "differentiated":
        for s in eq.initial:
            terms = [f"{c[s]}*{rate}" for _, rate, c in eq.reactions if s in c]
            eq.let(f"d_{s}", "+".join(terms) or "0")
    return eq


def forms(name: str) -> list[str]:
    """The forms a shipped model is written in (see the module docstring)."""
    spec = _validated(shipped_model_data(name), name)
    if spec.speciation is not None:
        return ["algebraic", "residual", "differentiated"]
    block = spec.precipitation
    if block is not None and (
        block.ion_pairs is not None or any(m.mode == "equilibrium" for m in block.minerals)
    ):
        return ["algebraic", "residual"]
    return ["explicit"]


def _with_unknowns(eq: Equations, formula: str) -> str:
    """``formula`` with each quantity that is a function of one unknown written
    out: an algebraic rule must name the unknown it determines, or SBML's check
    counts the system as overdetermined."""
    direct = {n: f for n, f in eq.rules if any(u in f for u in eq.unknowns) and len(f) < 60}
    return re.sub(r"\w+", lambda m: f"({direct[m[0]]})" if m[0] in direct else m[0], formula)


def write_sbml(eq: Equations, form: str, name: str, path: Path, composition: dict) -> None:
    """Write the equations as an SBML file."""
    import libsbml

    document = libsbml.SBMLDocument(3, 2)
    model = document.createModel()
    model.setId(re.sub(r"\W", "_", name))

    def set_math(element, formula: str) -> None:
        tree = libsbml.parseL3Formula(formula)
        if tree is None:
            raise ValueError(f"{libsbml.getLastParseL3Error()} in {formula[:200]}")
        element.setMath(tree)

    def parameter(name: str, value: float | None, constant: bool) -> None:
        p = model.createParameter()
        p.setId(name)
        p.setConstant(constant)
        if value is not None:
            p.setValue(value)

    def assign(name: str, formula: str, declare: bool = True) -> None:
        if declare:
            parameter(name, None, False)
        rule = model.createAssignmentRule()
        rule.setVariable(name)
        set_math(rule, formula)

    volume = model.createCompartment()
    volume.setId("V")
    volume.setSize(1.0)
    volume.setSpatialDimensions(3)
    volume.setConstant(True)
    for s, value in eq.initial.items():
        species = model.createSpecies()
        species.setId(s)
        species.setCompartment("V")
        species.setInitialConcentration(value)
        species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(False)
        species.setConstant(False)
        if composition.get(s):
            held = " ".join(f'{q}="{v}"' for q, v in composition[s].items())
            note = f'<annotation><a:composition xmlns:a="{COMPOSITION_NS}" {held}/></annotation>'
            species.setAnnotation(note)
    for p, value in eq.constants.items():
        parameter(p, value, True)
    for unknown, guess in eq.unknowns.items():
        parameter(unknown, guess, form == "residual")
    for state, (rate, value) in eq.rate_rules.items():
        parameter(state, value, False)
        rule = model.createRateRule()
        rule.setVariable(state)
        set_math(rule, rate)
    for target, formula in eq.rules:
        assign(target, formula)
    for k, residual in enumerate(eq.residuals):
        if form == "residual":
            assign(f"residual_{k}", residual)
        else:
            set_math(model.createAlgebraicRule(), _with_unknowns(eq, residual))
    for j, (reaction_name, rate, coefficients) in enumerate(eq.reactions):
        reaction = model.createReaction()
        reaction.setId(f"r_{j}")
        reaction.setName(reaction_name)
        reaction.setReversible(False)
        for s, coefficient in coefficients.items():
            reference = reaction.createProduct()
            reference.setSpecies(s)
            reference.setId(f"n_{j}_{s}")
            reference.setConstant(False)
            assign(f"n_{j}_{s}", coefficient, declare=False)
        set_math(reaction.createKineticLaw(), rate)
    if not libsbml.writeSBMLToFile(document, str(path)):
        raise OSError(f"could not write {path}")


# --- reference values --------------------------------------------------------


def reference_cases(model, seed: int = 0) -> list[dict]:
    """States to compare at, with aquakin's ``dC/dt`` and pH at each.

    The defaults; then random states with every parameter moved by up to 7 %, the
    temperature raised by 4 and the other conditions by 3 %, the first with a
    third of its species slightly negative and the next with a third nearly gone.
    """
    rng = np.random.default_rng(seed)
    default = np.asarray(model.default_concentrations())
    parameters = np.asarray(model.default_parameters())
    conditions = model.condition_defaults()
    moved_p = parameters * rng.uniform(0.93, 1.07, parameters.size)
    moved_c = {k: v + 4.0 if k == "T" else v * 1.03 for k, v in conditions.items()}
    states = [default * np.exp(rng.normal(0.0, 0.7, default.size)) for _ in range(4)]
    states[0][::3] *= -1e-4
    states[1][1::3] *= 1e-6
    cases = []
    runs = [(default, parameters, conditions), *((s, moved_p, moved_c) for s in states)]
    for state, p, c in runs:
        fields = model.default_conditions().with_(**c).fields
        C, p = jnp.asarray(state), jnp.asarray(p)
        derived = model.derived_condition_fn
        produced = {} if derived is None else derived(jnp.maximum(C, 0.0), p, fields, 0)
        constants = dict(zip(map(parameter_id, model.parameters), p.tolist(), strict=True))
        constants.update(
            {condition_id(k): float(v) for k, v in c.items() if k not in model.derived_fields}
        )
        cases.append(
            {
                "constants": constants,
                "state": C.tolist(),
                "dCdt": np.asarray(model.dCdt(C, p, fields, 0)).tolist(),
                "pH": float(produced["pH"]) if "pH" in produced else None,
            }
        )
    return cases


def reference_run(model, end: float) -> dict:
    """A batch run from the defaults, for a trajectory comparison."""
    conditions = model.default_conditions()
    times = np.linspace(0.0, end, 11)
    settings = aquakin.SolverSettings(rtol=1e-9, atol=1e-11)
    reactor = aquakin.BatchReactor(model, conditions, settings=settings)
    run = reactor.solve(model.default_concentrations(), (0.0, end), times)
    return {"end": end, "states": np.asarray(run.C).tolist()}


#: The models also compared over a batch run, and its length in their time unit.
RUNS = {"asm1": 2.0, "asm2d_chemp": 1.0, "adm1": 20.0, "wats_sewer": 1.0}
#: The models with a state-derived pH, also written with each activity model.
ACTIVITY_VARIANTS = {"adm1": ("davies", "debye_huckel"), "wats_sewer": ("davies", "debye_huckel")}


def export(name: str, out: Path, activity_model: str | None = None) -> None:
    """Write one model's SBML files and its reference values to ``out``."""
    options = {} if activity_model is None else {"activity_model": activity_model}
    model = aquakin.load_model(name, **options)
    label = name if activity_model is None else f"{name}-{activity_model}"
    written = [f for f in forms(name) if activity_model is None or f != "differentiated"]
    composition = {species_id(s): held for s, held in model.species_composition.items()}
    unknowns: dict[str, float] = {}
    for form in written:
        eq = model_equations(name, form, activity_model)
        if form == "residual":
            unknowns = eq.unknowns
        write_sbml(eq, form, label, out / f"{label}.{form}.xml", composition)
    reference = {
        "forms": written,
        "species": [species_id(s) for s in model.species],
        "unknowns": unknowns,
        "cases": reference_cases(model),
    }
    if activity_model is None and name in RUNS:
        reference["run"] = reference_run(model, RUNS[name])
    (out / f"{label}.json").write_text(json.dumps(reference))
    print(f"{label}: {', '.join(written)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models or shipped_model_names():
        export(name, args.out)
        for activity_model in ACTIVITY_VARIANTS.get(name, ()):
            export(name, args.out, activity_model)


if __name__ == "__main__":
    main()
