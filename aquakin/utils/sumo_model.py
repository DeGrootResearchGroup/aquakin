"""Export a kinetic model as a SumoSlang model workbook for Dynamita's SUMO.

SUMO reads a model from an Excel workbook of tables (*The Book of SumoSlang*,
chapters 2 to 5, https://wiki.dynamita.com/en/boss): ``Components`` lists the
state variables, ``Parameters`` the constants, ``Calculated variables`` the
quantities worked out from them, and ``Model`` the Gujer matrix with each
process's rate. :func:`sumo_model` lays a compiled model out as those tables and
:func:`write_sumo_model` writes them.

Every expression is translated from the model's own expression tree
(:func:`~aquakin.utils.sumoslang.to_sumoslang`), the tree its rates are compiled from. What the workbook
cannot carry is refused with :class:`SumoExportError`; what it carries with a
difference worth knowing is listed in :attr:`SumoModel.notes`. The layout and
where each part of it is documented are in ``.claude/notes/sumo-export-design.md``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.core import nodes
from aquakin.core.context import resolve_param_key
from aquakin.core.nodes import ASTNode
from aquakin.core.param_expressions import ParamExpression
from aquakin.utils.sumoslang import (
    ATOM,
    ONE,
    SumoExportError,
    Text,
    Translator,
    multiply,
    number,
    number_text,
    to_sumoslang,
)
from aquakin.utils.unit_convert import conversion_factor
from aquakin.utils.xlsx import Cell, Header, Rows, write_xlsx

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from aquakin.core.model import CompiledModel

# --- symbols ----------------------------------------------------------------

# Names SumoSlang reads as something else, and the ones the process units of
# :mod:`aquakin.utils.sumo_units` use for their own quantities.
_RESERVED = frozenset(
    "SV PAR CVAR SPC MODEL Time Now Mode InSteady IsReset Parent Root Q L V T pH n i j "
    "If exp log Max Min kLa".split()
)
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)*")
_MATRIX_SYMBOL = re.compile(r"[rv]\d+.*|lim_r\d+.*")


def _spelled(name: str) -> str:
    """``name`` in the characters a SumoSlang symbol may have."""
    name = name.replace("+", "p")
    name = re.sub(r"-(?=$|_)", "m", name)
    name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return name if name[:1].isalpha() else f"n{name}"


class _Symbols:
    """The one-to-one map from the model's names to SumoSlang symbols."""

    def __init__(self) -> None:
        self._taken: dict[str, str] = {}
        self._derived: set[str] = set()

    def add(self, name: str, *, species: bool = False) -> str:
        symbol = _spelled(name)
        if symbol in _RESERVED or symbol in self._derived or _MATRIX_SYMBOL.fullmatch(symbol):
            symbol = f"aq_{symbol}"
        if symbol in self._taken:
            raise SumoExportError(
                f"'{name}' and '{self._taken[symbol]}' are both '{symbol}' in the letters, "
                "digits and underscores a SumoSlang symbol may have; rename one of them"
            )
        assert _SYMBOL.fullmatch(symbol), symbol
        self._taken[symbol] = name
        if species:
            # Symbols the process units build from a component's.
            forms = ("{}_0", "{}_inf", "{}_sat", "rate_{}", "d{}_dt", "lim_{}", "pos_{}")
            self._derived |= {form.format(symbol) for form in forms}
        return symbol


# --- the workbook's tables ----------------------------------------------------


@dataclass(frozen=True)
class SumoComponent:
    """A row of the ``Components`` worksheet: a state variable.

    Attributes
    ----------
    symbol, name : str
        Its SumoSlang symbol and its description.
    initial : float
        Its concentration where a tank starts.
    influent : float
        Its concentration in the influent.
    unit : str
        Its concentration unit.
    particulate : bool
        Whether it is a particulate (``X``) or dissolved (``S``) component.
    """

    symbol: str
    name: str
    initial: float
    influent: float
    unit: str
    particulate: bool


@dataclass(frozen=True)
class SumoParameter:
    """A row of the ``Parameters`` worksheet: a constant.

    Attributes
    ----------
    symbol, name : str
        Its SumoSlang symbol and the name it has in the aquakin model.
    value : float
        Its value.
    low, high : float or None
        Its bounds, where the model gives them.
    unit : str
        Its unit.
    group : str
        ``"Kinetic"`` or ``"Stoichiometric"``, the ``Type(...)`` of its table.
    """

    symbol: str
    name: str
    value: float
    low: float | None
    high: float | None
    unit: str
    group: str


@dataclass(frozen=True)
class SumoVariable:
    """A row of the ``Calculated variables`` worksheet: an equation.

    Attributes
    ----------
    symbol, name, expression, unit : str
        Its SumoSlang symbol, description, equation and unit.
    """

    symbol: str
    name: str
    expression: str
    unit: str


@dataclass(frozen=True)
class SumoProcess:
    """A row of the ``Model`` worksheet: a process.

    Attributes
    ----------
    name : str
        The reaction's name.
    coefficients : mapping of str to (float or str)
        Each component symbol it changes and its stoichiometric coefficient: a
        number, or an expression of the parameters.
    rate : str
        The rate, per day.
    """

    name: str
    coefficients: Mapping[str, float | str]
    rate: str


_COMPONENT_VALUES = (
    "Influent",
    "Initial concentration",
    "Primary effluent",
    "Activated sludge",
    "Digester",
)
_NO_LIMIT = 1.0e12

# A default below this is not resolved by a solver tolerance set for g/m3.
_SMALL_CONCENTRATION = 1.0e-4


def sumo_table(
    name: str, tag: str, header: Iterable[str], body: Iterable[list], kind: str = ""
) -> list[list]:
    """A SumoSlang table as worksheet rows, from column B, with a blank row after it.

    Parameters
    ----------
    name, tag, kind : str
        Its descriptor: the table's name, its tag (``Type(Kinetic)``) and its type
        (``Port``); ``""`` for none.
    header : iterable of str
        The column names, the first of them ``Symbol`` or its equivalent.
    body : iterable of list
        The rows of cells.

    Returns
    -------
    list of list
        The rows.
    """
    return [
        [None, kind or None, Header(name), tag or None],
        [None, *map(Header, header)],
        *([None, *row] for row in body),
        [],
    ]


def _matrix_cell(coefficient: float | str | None) -> Cell:
    """A coefficient as a cell. SUMO puts the cell's text into an equation, so a
    number a workbook would hold as ``7.1e-05`` is written out as text."""
    if isinstance(coefficient, float) and "e" in repr(coefficient):
        return number_text(coefficient)
    return coefficient


@dataclass(frozen=True)
class SumoModel:
    """A kinetic model laid out as the tables of a SumoSlang model workbook.

    Attributes
    ----------
    source : str
        The aquakin model's name.
    components : tuple of SumoComponent
        The state variables, in the model's species order.
    parameters : tuple of SumoParameter
        The constants, the conditions the rates read among them.
    variables : tuple of SumoVariable
        The equations the rates use: temperature-corrected constants,
        concentrations clipped at zero and the positivity limiter's factors.
    processes : tuple of SumoProcess
        The processes, in the model's reaction order.
    notes : tuple of str
        Where the workbook differs from the aquakin model.
    """

    source: str
    components: tuple[SumoComponent, ...]
    parameters: tuple[SumoParameter, ...]
    variables: tuple[SumoVariable, ...]
    processes: tuple[SumoProcess, ...]
    notes: tuple[str, ...]

    def sheets(self) -> dict[str, Rows]:
        """The workbook's worksheets by name, each as rows of cells."""
        return {
            "Help": self._help_rows(),
            "Parameters": self._parameter_rows(),
            "Model": self._model_rows(),
            "Components": self._component_rows(),
            "Calculated variables": self._variable_rows(),
        }

    def _help_rows(self) -> Rows:
        lines = [f"{self.source}, exported from aquakin", "", *self.notes]
        return [[line] for line in lines]

    def _parameter_rows(self) -> Rows:
        header = ("Symbol", "Name", "Default", "Low limit", "High limit", "Unit", "Decimals")
        header += ("Rule", "Principle/comment")
        rows: list[list] = [[]]
        for group in ("Kinetic", "Stoichiometric"):
            body = [
                [p.symbol, p.name, p.value]
                + [-_NO_LIMIT if p.low is None else p.low]
                + [_NO_LIMIT if p.high is None else p.high]
                + [p.unit, 4]
                for p in self.parameters
                if p.group == group
            ]
            if body:
                name = f"{group} parameters"
                rows += sumo_table(name, f"Type({group})", header, body)
        return rows

    def _model_rows(self) -> Rows:
        symbols = [c.symbol for c in self.components]
        header = ["j", "Symbol", "Name", *symbols, "Rate", "Unit", "Reaction"]
        rows: list[list] = [[], [None, None, None, Header("Gujer kinetic matrix")]]
        rows.append([None, *map(Header, header)])
        for j, process in enumerate(self.processes, start=1):
            coefficients = [_matrix_cell(process.coefficients.get(s)) for s in symbols]
            rows.append([None, j, f"r{j}", process.name, *coefficients, process.rate, "g.m-3.d-1"])
        return rows

    def _component_rows(self) -> Rows:
        header = ("Symbol", "Name", *_COMPONENT_VALUES, "Low limit", "High limit", "Unit")
        header += ("Decimals", "Phase", "Particle size", "Handling", "SV group")
        body = [
            [c.symbol, c.name, c.influent, *[c.initial] * 4, 0, _NO_LIMIT, c.unit]
            + [4, "L", "X" if c.particulate else "S", "Integrated"]
            for c in self.components
        ]
        return [[], *sumo_table("Components", "", header, body)]

    def _variable_rows(self) -> Rows:
        header = ("Symbol", "Name", "Expression", "Value", "Unit", "Decimals", "Rule")
        header += ("Principle/comment",)
        body = [[v.symbol, v.name, v.expression, None, v.unit, 4] for v in self.variables]
        return [[], *sumo_table("Kinetic calculated variables", "Type(Kinetic)", header, body)]


# --- building it --------------------------------------------------------------


def _unit_text(unit: str) -> str:
    """A unit in SUMO's spelling where it is a plain one (``g COD.m-3``, ``d-1``)."""
    unit = unit.replace("³", "3").strip()
    if unit in ("", "-"):
        return "unitless"
    per_volume = re.fullmatch(r"([A-Za-z0-9_]+)/(m3|L)", unit)
    if per_volume:
        amount, volume = per_volume.groups()
        return f"{amount.replace('_', ' ')}.{'m-3' if volume == 'm3' else 'L-1'}"
    return {"1/d": "d-1", "1/s": "s-1"}.get(unit, unit)


class _Exporter:
    """One model's export: the symbols, then each table in turn."""

    def __init__(self, model: CompiledModel, params, conditions: Mapping[str, float]) -> None:
        self.model = model
        self.params = params
        self.stoich = np.asarray(model.compute_stoich(jnp.asarray(params)), dtype=float)
        self.day = self._rates_per_day()
        self.read = self._conditions_read()
        self.conditions = self._condition_values(conditions)
        self.symbols = _Symbols()
        self.species = {s: self.symbols.add(s, species=True) for s in model.species}
        self.parameter = {p: self.symbols.add(p) for p in model.parameters}
        self.condition = {c: self.symbols.add(f"cond_{c}") for c in self.read}
        self.variables: list[SumoVariable] = []
        self.corrected = self._temperature_corrections()
        self.clipped = self._clipped_concentrations()

    def _rates_per_day(self) -> float:
        unit = self.model.time_unit
        if unit is None:
            raise SumoExportError(
                "the units of its rate constants name no single time unit, and SUMO's rates "
                "are per day"
            )
        factor = conversion_factor(f"1/{unit}", "1/d")
        assert factor is not None, "a time unit parses"
        return factor

    def _conditions_read(self) -> tuple[str, ...]:
        """The conditions the rates read; refuses one worked out from the state."""
        model = self.model
        read = set().union(*(tree.condition_names() for tree in model.rate_asts))
        derived = sorted(read & set(model.derived_fields))
        if derived:
            raise SumoExportError(
                f"its rates read {', '.join(derived)}, which aquakin solves from the state at "
                "every step (a speciation: or precipitation: block); a workbook of explicit "
                "equations cannot carry that solve"
            )
        read |= {field for _, _, _, field in model.temperature_corrections}
        return tuple(sorted(read))

    def _condition_values(self, given: Mapping[str, float]) -> dict[str, float]:
        unknown = sorted(set(given) - set(self.read))
        if unknown:
            raise ValueError(
                f"conditions names {', '.join(unknown)}, which the rates of "
                f"'{self.model.name}' do not read; they read {', '.join(self.read) or 'none'}."
            )
        values = {**self.model.condition_defaults(), **given}
        return {c: float(values[c]) for c in self.read}

    def _temperature_corrections(self) -> dict[str, str]:
        """Each corrected constant's calculated variable, ``k * theta^(T - ref_T)``."""
        model, corrected = self.model, {}
        for index, ln_theta, reference, field in model.temperature_corrections:
            name = model.parameters[index]
            theta_index = model.temperature_theta_params.get(index)
            theta = (
                number_text(float(np.exp(float(ln_theta))))
                if theta_index is None
                else self.parameter[model.parameters[theta_index]]
            )
            symbol = self.symbols.add(f"{self.parameter[name]}_T")
            power = f"({theta}^({self.condition[field]} - {number_text(float(reference))}))"
            unit = _unit_text(model.parameter_units.get(name, ""))
            text = f"{self.parameter[name]} * {power}"
            self.variables.append(
                SumoVariable(symbol, f"{name} at the temperature of the unit", text, unit)
            )
            corrected[name] = symbol
        return corrected

    def _clipped_concentrations(self) -> dict[str, str]:
        """The calculated variable each rate reads a species by, ``max(C, 0)``,
        for a model that clips negative states; empty for one that does not."""
        model = self.model
        if not model.clip_negative_states:
            return {}
        read = set().union(*(tree.species() for tree in model.rate_asts))
        clipped = {}
        for species in filter(read.__contains__, model.species):
            c, symbol = self.species[species], f"pos_{self.species[species]}"
            name = f"{species}, no less than zero"
            unit = _unit_text(model.species_units.get(species, ""))
            self.variables.append(SumoVariable(symbol, name, f"If({c} > 0.0; {c}; 0.0)", unit))
            clipped[species] = symbol
        return clipped

    def _leaf(self, reaction: str, *, in_rate: bool) -> Callable[[ASTNode], str]:
        """The symbol of each leaf in an expression of ``reaction``. A rate reads
        a constant corrected for temperature and a clipped concentration, the
        stoichiometry the raw constant."""

        def symbol(node: ASTNode) -> str:
            if isinstance(node, nodes.SpeciesNode):
                return self.clipped.get(node.name, self.species[node.name])
            if isinstance(node, nodes.ConditionNode):
                return self.condition[node.field_name]
            assert isinstance(node, nodes.ParamNode)
            key = resolve_param_key(node.name, reaction, self.parameter)
            assert key is not None, "the compiler resolved every parameter"
            return self.corrected.get(key, self.parameter[key]) if in_rate else self.parameter[key]

        return symbol

    def components(self, influent: np.ndarray, initial: np.ndarray) -> tuple[SumoComponent, ...]:
        model = self.model
        return tuple(
            SumoComponent(
                symbol=self.species[s],
                name=" ".join(model.species_descriptions.get(s, "").split()) or s,
                initial=float(value),
                influent=float(fed),
                unit=_unit_text(model.species_units.get(s, "")),
                particulate=model.species_phases.get(s) == "particulate",
            )
            for s, value, fed in zip(model.species, initial, influent, strict=True)
        )

    def parameters(self, in_stoichiometry: set[str]) -> tuple[SumoParameter, ...]:
        model = self.model
        constants = [
            SumoParameter(
                symbol=self.parameter[name],
                name=name,
                value=float(value),
                low=model.parameter_bounds.get(name, (None, None))[0],
                high=model.parameter_bounds.get(name, (None, None))[1],
                unit=_unit_text(model.parameter_units.get(name, "")),
                group="Stoichiometric" if name in in_stoichiometry else "Kinetic",
            )
            for name, value in zip(model.parameters, self.params, strict=True)
        ]
        conditions = [
            SumoParameter(
                symbol=self.condition[name],
                name=f"Condition {name} of the reactor",
                value=value,
                low=None,
                high=None,
                unit=_unit_text(model.condition_units.get(name, "")),
                group="Kinetic",
            )
            for name, value in self.conditions.items()
        ]
        return tuple(conditions + constants)

    def coefficients(self) -> tuple[list[dict[str, float | str]], set[str]]:
        """Each process's coefficients, and the parameters they are written in."""
        rows: list[dict[str, float | str]] = [
            {self.species[self.model.species[j]]: float(row[j]) for j in np.flatnonzero(row)}
            for row in np.asarray(self.model.stoich_matrix, dtype=float)
        ]
        used: set[str] = set()
        for i, j, expression in self.model.stoich_dynamic:
            assert isinstance(expression, ParamExpression)
            reaction = expression.reaction_name
            text = to_sumoslang(expression.ast, self._leaf(reaction, in_rate=False))
            rows[i][self.species[self.model.species[j]]] = text
            for name in expression.ast.param_names():
                key = resolve_param_key(name, reaction, self.parameter)
                assert key is not None, "the compiler resolved every parameter"
                used.add(key)
        return rows, used

    def rates(self) -> list[str]:
        """Each process's rate per day, throttled as the positivity limiter does."""
        model, rates = self.model, []
        for i, (reaction, tree) in enumerate(
            zip(model.reaction_names, model.rate_asts, strict=True)
        ):
            rate = Translator(self._leaf(reaction, in_rate=True)).render(tree)
            if self.day != 1.0:
                rate = multiply(number(self.day), rate)
            if model.positivity_threshold is not None:
                rate = self._limited(i, reaction, tree, rate)
            rates.append(rate[0])
        return rates

    def _limited(self, i: int, reaction: str, tree: ASTNode, rate: Text) -> Text:
        """The rate of process ``i`` times the positivity limiter's factor. A rate
        that can change sign is limited by what it consumes in each direction."""
        forward = self._limiter(i, reaction, self.stoich[i] < 0.0, "f")
        if self._never_negative(tree, reaction):
            return multiply(rate, forward)
        backward = self._limiter(i, reaction, self.stoich[i] > 0.0, "b")
        symbol = f"lim_r{i + 1}_rate"
        name = f"Rate of {reaction} before the positivity limiter"
        self.variables.append(SumoVariable(symbol, name, rate[0], "g.m-3.d-1"))
        factor = f"If({symbol} < 0.0; {backward[0]}; {forward[0]})"
        return multiply((symbol, ATOM), (factor, ATOM))

    def _limiter(self, i: int, reaction: str, consumed: np.ndarray, way: str) -> Text:
        """The smallest ``C / max(C, threshold)`` over the species ``consumed`` marks."""
        factor = None
        for count, j in enumerate(np.flatnonzero(consumed)):
            if j in self.model.positivity_excluded:
                continue
            depletion = self._depletion(int(j))
            if factor is None:
                factor = depletion
                continue
            symbol = f"lim_r{i + 1}_{way}{count}"
            smaller = f"If({factor} < {depletion}; {factor}; {depletion})"
            name = f"Positivity limiter of {reaction}"
            self.variables.append(SumoVariable(symbol, name, smaller, "unitless"))
            factor = symbol
        return (factor, ATOM) if factor else ONE

    def _depletion(self, j: int) -> str:
        """The calculated variable ``C / max(C, threshold)`` of species ``j``."""
        species = self.model.species[j]
        c, symbol = self.species[species], f"lim_{self.species[species]}"
        if all(v.symbol != symbol for v in self.variables):
            own = dict(self.model.positivity_thresholds)
            shared = self.model.positivity_threshold
            assert shared is not None, "called only when the model has a limiter"
            threshold = number_text(own.get(j, shared))
            text = f"If({c} > {threshold}; 1.0; If({c} > 0.0; {c} / {threshold}; 0.0))"
            name = f"Depletion factor of {species}"
            self.variables.append(SumoVariable(symbol, name, text, "unitless"))
        return symbol

    def _never_negative(self, node: ASTNode, reaction: str) -> bool:
        """Whether an expression is at least zero at any state with no negative
        concentration, from its form alone."""
        if isinstance(node, nodes.ConstantNode):
            return node.value >= 0.0
        if isinstance(node, nodes.SpeciesNode):
            return True
        if isinstance(node, nodes.ConditionNode):
            return self.conditions[node.field_name] >= 0.0
        if isinstance(node, nodes.ParamNode):
            key = resolve_param_key(node.name, reaction, self.parameter)
            assert key is not None, "the compiler resolved every parameter"
            return bool(self.params[self.model.param_index[key]] >= 0.0)
        if isinstance(node, (nodes.ExpNode, nodes.pHSwitchNode, nodes.pHInhibitNode)):
            return True
        if isinstance(node, (nodes.SubtractNode, nodes.NegateNode, nodes.LogNode)):
            return False
        signs = [self._never_negative(child, reaction) for child in node.children()]
        if isinstance(node, (nodes.PowerNode, nodes.ArrheniusNode)):
            return signs[0]
        return any(signs) if isinstance(node, nodes.MaxNode) else all(signs)

    def notes(self) -> tuple[str, ...]:
        model = self.model
        notes = [
            "SUMO adds a very small number to every quotient; aquakin returns exactly 0 for "
            "0 / 0 in a saturation term."
        ]
        if self.conditions:
            fields = ", ".join(f"{self.condition[c]} ({c})" for c in self.conditions)
            notes.append(
                f"The reactor's conditions are parameters here: {fields}. SUMO's own temperature "
                "and pH do not reach them."
            )
        if self.clipped:
            notes.append(
                "The rates read each concentration as its pos_ calculated variable, which is 0 "
                "where the concentration is negative, as aquakin does."
            )
        if model.positivity_threshold is not None:
            notes.append(
                "The positivity limiter is carried as the lim_ calculated variables, with each "
                "process's reactants fixed at the parameter values exported."
            )
        defaults = np.asarray(model.default_concentrations(), dtype=float)
        if np.any((defaults > 0.0) & (defaults < _SMALL_CONCENTRATION)):
            notes.append(
                "Some concentrations are far below 1 in this model's units: tighten SUMO's "
                "absolute solver tolerance, a fixed small concentration, to suit them."
            )
        if self.day != 1.0:
            notes.append(
                f"The model's rates are per {model.time_unit}; here each is multiplied by "
                f"{number_text(self.day)} to be per day, SUMO's unit of time."
            )
        renamed = {**self.species, **self.parameter}
        changed = [f"{old} is {new}" for old, new in renamed.items() if old != new]
        if changed:
            notes.append(f"Names respelled as SumoSlang symbols: {'; '.join(changed)}.")
        return tuple(notes)

    def build(self, influent: np.ndarray, initial: np.ndarray) -> SumoModel:
        coefficients, in_stoichiometry = self.coefficients()
        rates = self.rates()
        if not self.variables:
            # A process unit reads the Calculated variables sheet of any model.
            unused = SumoVariable("aq_unused", "Not used by this model", "1.0", "unitless")
            self.variables.append(unused)
        return SumoModel(
            source=self.model.name,
            components=self.components(influent, initial),
            parameters=self.parameters(in_stoichiometry),
            variables=tuple(self.variables),
            processes=tuple(
                SumoProcess(name, row, rate)
                for name, row, rate in zip(
                    self.model.reaction_names, coefficients, rates, strict=True
                )
            ),
            notes=self.notes(),
        )


def _vector(name: str, given: ArrayLike | None, default: jnp.ndarray, model: str) -> np.ndarray:
    values = np.asarray(default if given is None else given, dtype=float)
    if values.shape != default.shape:
        raise ValueError(f"{name} has shape {values.shape}; model '{model}' takes {default.shape}.")
    return values


def sumo_model(
    model: CompiledModel,
    params: ArrayLike | None = None,
    conditions: Mapping[str, float] | None = None,
    influent: ArrayLike | None = None,
    initial: ArrayLike | None = None,
) -> SumoModel:
    """Lay a kinetic model out as the tables of a SumoSlang model workbook.

    Parameters
    ----------
    model : CompiledModel
        The model.
    params : ArrayLike, optional
        Shape ``(n_params,)``: the parameter values to export; the model's
        defaults when omitted.
    conditions : mapping of str to float, optional
        Values of conditions the rates read (``{"T": 288.15}``), in place of the
        model's defaults.
    influent, initial : ArrayLike, optional
        Shape ``(n_species,)``: the concentrations a feed and a tank start with in
        SUMO; the model's default concentrations when omitted.

    Returns
    -------
    SumoModel
        The tables, and :attr:`~SumoModel.notes` on what differs.

    Raises
    ------
    SumoExportError
        If the model holds something the workbook cannot carry: a pH, mineral
        saturation or other condition solved from the state, a rate function
        registered by a user, rate constants with no one time unit, or two names
        that become one symbol.
    ValueError
        If a vector has the wrong shape, or ``conditions`` names one the rates
        do not read.

    Examples
    --------
    >>> import aquakin
    >>> sheet = sumo_model(aquakin.load_model("asm1"))
    >>> sheet.processes[0].coefficients["SS"]
    '(-1.0) / Y_H'
    >>> sheet.variables[0].expression
    'muH * (1.059224^(cond_T - 293.15))'
    """
    values = _vector("params", params, model.default_parameters(), model.name)
    defaults = model.default_concentrations()
    fed = _vector("influent", influent, defaults, model.name)
    start = _vector("initial", initial, defaults, model.name)
    try:
        return _Exporter(model, values, conditions or {}).build(fed, start)
    except SumoExportError as error:
        raise SumoExportError(f"Cannot export '{model.name}' to SUMO: {error}.") from None


def write_sumo_model(
    model: CompiledModel,
    path: str | PathLike,
    params: ArrayLike | None = None,
    conditions: Mapping[str, float] | None = None,
    influent: ArrayLike | None = None,
    initial: ArrayLike | None = None,
) -> SumoModel:
    """Write a kinetic model as a SumoSlang model workbook.

    Parameters
    ----------
    model : CompiledModel
        The model.
    path : str or path-like
        The ``.xlsx`` file to write, replacing any there. SUMO names the model by
        the file, so use letters, digits, underscores and spaces only.
    params, conditions, influent, initial
        As :func:`sumo_model`.

    Returns
    -------
    SumoModel
        What was written; read its :attr:`~SumoModel.notes`.

    Raises
    ------
    SumoExportError, ValueError
        As :func:`sumo_model`; also if ``path`` is not a name SUMO accepts.
    """
    check_file_name(path)
    sheet = sumo_model(model, params, conditions, influent, initial)
    write_xlsx(path, sheet.sheets())
    return sheet


def check_file_name(path: str | PathLike) -> None:
    """Refuse a workbook name SUMO does not accept.

    Raises
    ------
    ValueError
        If the file is not an ``.xlsx`` named with letters, digits, underscores
        and spaces, starting with a letter.
    """
    path = Path(path)
    if path.suffix != ".xlsx" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_ ]*", path.stem):
        raise ValueError(
            f"'{path.name}' is not a name for a SUMO file: use an .xlsx named with letters, "
            "digits, underscores and spaces, starting with a letter."
        )
