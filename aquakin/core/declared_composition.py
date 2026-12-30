"""A model's declared per-species composition, compiled once and evaluated at a parameter vector.

A species' ``composition:`` gives its content of each conserved quantity
(``COD``, ``N``, ``P``, ...) per unit of its own measure. A content is a number
or an expression of parameters and numbers (``i_XB``, ``"1 / fMeP_PO4_MW"``),
so a calibrated fraction moves the table. :class:`DeclaredComposition` holds
the table as written and evaluates it; every consumer (the conservation check,
measured channels, the mass balance) reads it through
:meth:`CompiledModel.composition <aquakin.core.model.CompiledModel.composition>`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.nodes import ConstantNode, DivideNode, MultiplyNode, ParamNode
from aquakin.core.param_expressions import compile_param_expression
from aquakin.core.parser import parse_rate_expression
from aquakin.utils.unit_convert import concentration_scale, conversion_factor_from
from aquakin.utils.units import expression_dimension


@dataclass(frozen=True)
class DeclaredComposition:
    """The ``composition:`` a model's species declare.

    Attributes
    ----------
    table : dict[str, dict[str, float or str]]
        ``{species: {quantity: content}}`` as written: a number, or the text of
        an expression of parameters and numbers.
    excluded_from_lab_cod : frozenset[str]
        The species whose COD the lab-COD convention leaves out.
    nitrogen_forms : dict[str, str]
        ``{species: form}`` for the species that declare a ``nitrogen_form``
        (``"oxidized"``, ``"gas"`` or ``"kjeldahl"``).
    dissolved_gases : frozenset[str]
        The species declared ``dissolved_gas``: gases dissolved in the liquid,
        which a measured COD leaves out.
    """

    table: dict[str, dict[str, float | str]]
    excluded_from_lab_cod: frozenset[str] = frozenset()
    nitrogen_forms: dict[str, str] = field(default_factory=dict)
    dissolved_gases: frozenset[str] = frozenset()
    # The expression entries, in order, and one function giving all their
    # values from a parameter vector (``None`` when every entry is a number).
    _keys: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    _values: Callable | None = field(default=None, repr=False, compare=False)

    def evaluate(
        self, params, *, electron_acceptor_cod: bool = True
    ) -> dict[str, dict[str, float]]:
        """The table at a parameter vector, in a COD convention.

        Parameters
        ----------
        params : array-like
            The model's parameter vector.
        electron_acceptor_cod : bool, optional
            ``True`` (default) keeps every declared COD; ``False`` (the lab-COD
            convention) leaves out the COD of the species flagged
            ``excluded_from_lab_cod``.

        Returns
        -------
        dict
            ``{species: {quantity: content}}`` with every content a float.
        """
        values = {}
        if self._values is not None:
            # Concrete at concrete parameters, inside a caller's trace too.
            with jax.ensure_compile_time_eval():
                contents = np.asarray(self._values(params))
            values = dict(zip(self._keys, contents, strict=True))
        out: dict[str, dict[str, float]] = {}
        for sp, contents in self.table.items():
            out[sp] = {
                q: float(values[(sp, q)] if isinstance(v, str) else v)
                for q, v in contents.items()
                if electron_acceptor_cod or q != "COD" or sp not in self.excluded_from_lab_cod
            }
        return out


def content_unit_factor(content, species_unit: str, parameter_units: dict[str, str]) -> float:
    """The factor that brings a content written with parameters to a content
    per gram (or per mole) of the species' own measure.

    A content is grams of its quantity per gram of the species' measure (per
    mole, for a species in an amount of substance per volume): ``g/g`` or
    ``g/mol``. A content written with parameters has the unit they declare, as
    the units audit infers a coefficient's
    (:func:`~aquakin.utils.units.expression_dimension`), so ``i_XB`` in
    ``g_N/kg_COD``, or ``2 * i_XB``, gives a factor of 1e-3.

    Parameters
    ----------
    content : float, str or ASTNode
        The content as written, or its parsed expression.
    species_unit : str
        The unit the species is declared in.
    parameter_units : dict[str, str]
        The model's parameter units, by name.

    Returns
    -------
    float
        1.0 for a number, and for a content whose unit cannot be derived (a
        parameter with no readable unit), whose species' unit cannot be read,
        or whose unit is not a ratio of that kind: those are read as written
        (:func:`content_unit_issue` says which).
    """
    return _content_unit(content, species_unit, parameter_units)[0]


def content_unit_issue(content, species_unit: str, parameter_units: dict[str, str]) -> str | None:
    """Why a content written with parameters is read as written, or ``None``.

    Parameters
    ----------
    content : float, str or ASTNode
        The content as written, or its parsed expression.
    species_unit : str
        The unit the species is declared in.
    parameter_units : dict[str, str]
        The model's parameter units, by name.

    Returns
    -------
    str or None
        A phrase naming the unit found and the unit expected, when the
        content's unit cannot be derived or is not the expected ratio; ``None``
        when the content converts (:func:`content_unit_factor`), is a number,
        or belongs to a species whose unit is not a readable concentration.
        A number times a content per mole of the measure (``12 * C_su``, a
        molar mass times ``kmol C/kg COD``) is the molar-mass form, read as
        grams, and gives ``None`` when the content is in exactly ``mol/g``
        (``kmol/kg``); in another unit the number's own unit is not known, and
        the phrase says so.
    """
    return _content_unit(content, species_unit, parameter_units)[1]


def _content_unit(content, species_unit: str, parameter_units: dict[str, str]):
    """``(factor, issue)``: :func:`content_unit_factor` and :func:`content_unit_issue`."""
    if isinstance(content, (int, float)):
        return 1.0, None
    try:
        scale = concentration_scale(species_unit)
    except ValueError:
        return 1.0, None
    if scale is None:
        return 1.0, None
    expected = "g/g" if scale[0] == "g/m3" else "g/mol"
    tree = parse_rate_expression(content) if isinstance(content, str) else content
    dimension = expression_dimension(tree, parameter_units)
    if dimension is None:
        return 1.0, (
            f"whose unit cannot be derived (a parameter in it declares no readable unit), "
            f"where {expected} is expected"
        )
    try:
        factor = conversion_factor_from(dimension, expected)
    except ValueError:
        number = _number_of(tree)
        if number is not None and _is_per_mole(dimension, expected):
            issue = _molar_mass_issue(dimension, expected)
            if issue is not None or not 0.0 < number < 1.0:
                return 1.0, issue
            # No molar mass is below 1 g/mol, so numbers that come to less hold a
            # mistake (``C_su / 12``, ``0.012 * C_su``) or a fraction beside the
            # molar mass (``0.05 * 12 * C_su``), and nothing tells which.
            return 1.0, (
                f"whose unit is {dimension}, where {expected} is expected, and whose numbers "
                f"come to {number:.3g}, less than any molar mass in g/mol"
            )
        return 1.0, f"whose unit is {dimension}, where {expected} is expected"
    return (1.0 if factor is None else float(factor)), None


def _per_mole(expected: str) -> str:
    """The content per mole a molar mass in g/mol turns into ``expected``."""
    return "mol/g" if expected == "g/g" else "mol/mol"


def _is_per_mole(dimension, expected: str) -> bool:
    """Whether ``dimension`` is a content per mole of the measure (``kmol/kg``),
    which a molar mass, a number with no unit, turns into the ``expected`` one."""
    try:
        conversion_factor_from(dimension, _per_mole(expected))
    except ValueError:
        return False
    return True


def _molar_mass_issue(dimension, expected: str) -> str | None:
    """What is wrong with a molar-mass-form content in ``dimension``.

    A number states no unit, so the product is read as written: grams only when
    the content is in exactly ``mol/g`` (``kmol/kg``; ``mol/mol`` for a species
    in moles). In ``mmol/g`` the same number may be a molar mass in g/mol (then
    1000 times too large) or in g/mmol (right), and nothing tells which (#2061).

    Returns
    -------
    str or None
        ``None`` in exactly the expected unit per mole, else the phrase the
        load warning gives.
    """
    per_mole = _per_mole(expected)
    factor = conversion_factor_from(dimension, per_mole)
    if factor is None or float(factor) == 1.0:
        return None
    return (
        f"a number times a content in {dimension}, where a molar mass in g/mol times a "
        f"content in {per_mole} is expected (a number states no unit, so its own is not known: "
        f"state the content in {per_mole}, or the molar mass as a parameter in g/mol)"
    )


def _number_of(tree) -> float | None:
    """What the numbers of a product or quotient of numbers and parameters come
    to (``12 * C_su / 1000`` gives 0.012).

    Returns
    -------
    float or None
        ``None`` when ``tree`` holds no number, is no such product, or divides
        by zero.
    """
    numbers: list[float] = []

    def collect(node, power: int) -> bool:
        if isinstance(node, ConstantNode):
            value = float(node.value)
            if power < 0 and value == 0.0:
                return False
            numbers.append(value**power)
            return True
        if isinstance(node, MultiplyNode):
            return all(collect(c, power) for c in node.children())
        if isinstance(node, DivideNode):
            over, under = node.children()
            return collect(over, power) and collect(under, -power)
        return isinstance(node, ParamNode)

    return math.prod(numbers) if collect(tree, 1) and numbers else None


def compile_declared_composition(
    species, param_index: dict[str, int], parameter_units: dict[str, str] | None = None
) -> DeclaredComposition | None:
    """Compile the species' declared ``composition:``, or ``None`` when none declares one.

    Parameters
    ----------
    species : list of SpeciesSpec
        The validated species (each with ``name``, ``composition``,
        ``excluded_from_lab_cod``, ``nitrogen_form`` and ``dissolved_gas``).
    param_index : dict[str, int]
        The model's parameter index, which an expression's names resolve
        against as model-level parameters.
    parameter_units : dict[str, str], optional
        The model's parameter units, by name: a content written with
        parameters is converted from their units (:func:`content_unit_factor`).

    Returns
    -------
    DeclaredComposition or None

    Raises
    ------
    ValueError
        If an expression cannot be parsed or reads anything but numbers and
        parameters.
    KeyError
        If an expression names something that is not a model-level parameter.
    """
    declared = [s for s in species if s.composition is not None]
    if not declared:
        return None
    return compile_composition_table(
        {s.name: dict(s.composition) for s in declared},
        frozenset(s.name for s in declared if s.excluded_from_lab_cod),
        param_index,
        nitrogen_forms={s.name: f for s in declared if (f := s.nitrogen_form) is not None},
        dissolved_gases=frozenset(s.name for s in declared if s.dissolved_gas),
        species_units={s.name: s.units or "" for s in declared},
        parameter_units=parameter_units,
    )


@jax.ensure_compile_time_eval()
def compile_composition_table(
    table: dict[str, dict[str, float | str]],
    excluded_from_lab_cod: frozenset[str],
    param_index: dict[str, int],
    *,
    nitrogen_forms: dict[str, str],
    dissolved_gases: frozenset[str] = frozenset(),
    species_units: dict[str, str] | None = None,
    parameter_units: dict[str, str] | None = None,
) -> DeclaredComposition:
    """Compile a composition table as written against a parameter index.

    Parameters
    ----------
    table : dict[str, dict[str, float or str]]
        ``{species: {quantity: content}}``, each content a number or the text
        of an expression of parameters and numbers.
    excluded_from_lab_cod : frozenset[str]
        The species whose COD the lab-COD convention leaves out.
    param_index : dict[str, int]
        The parameter index the expressions' names resolve against, as
        model-level parameters.
    nitrogen_forms : dict[str, str]
        ``{species: form}`` of the species that declare a ``nitrogen_form``.
    dissolved_gases : frozenset[str], optional
        The species declared ``dissolved_gas``.
    species_units, parameter_units : dict[str, str], optional
        The species' and the parameters' declared units, by name. Given both,
        each expression content is read in the unit its parameters declare
        (:func:`content_unit_factor`); otherwise as written.

    Returns
    -------
    DeclaredComposition

    Raises
    ------
    ValueError
        If an expression cannot be parsed or reads anything but numbers and
        parameters.
    KeyError
        If an expression names something that is not in ``param_index``.
    """
    keys = tuple((sp, q) for sp, c in table.items() for q, v in c.items() if isinstance(v, str))
    fns = [
        compile_param_expression(str(table[sp][q]), f"composition of '{sp}' [{q!r}]", param_index)
        for sp, q in keys
    ]

    # One compiled program gives every expression's value, so evaluating the
    # table (once per parameter probed by a measured channel's slope) is one call.
    factors = [
        1.0
        if species_units is None or parameter_units is None
        else content_unit_factor(fn.ast, species_units.get(sp, ""), parameter_units)
        for (sp, _), fn in zip(keys, fns, strict=True)
    ]

    @jax.jit
    def values(params):
        p = jnp.asarray(params)
        return jnp.stack(
            [
                jnp.asarray(f(p) if c == 1.0 else f(p) * c, dtype=p.dtype)
                for f, c in zip(fns, factors, strict=True)
            ]
        )

    return DeclaredComposition(
        table=table,
        excluded_from_lab_cod=excluded_from_lab_cod,
        nitrogen_forms=dict(nitrogen_forms),
        dissolved_gases=dissolved_gases,
        _keys=keys,
        _values=values if fns else None,
    )


#: Species names that aquakin 0.6.0 knew, before a model file declared what its
#: species are: the oxidized nitrogen and the nitrogen gases of a nitrogen
#: measurement or balance, and the gases left out of a measured COD.
#: They only word the load warning for an older file: nothing classifies by name.
OXIDIZED_NITROGEN_NAMES = frozenset(
    ("SNO", "SNO2", "SNO3", "SNOX", "S_NO", "S_NO3", "S_NOX"),
)
NITROGEN_GAS_NAMES = frozenset(("SN2", "SN2O", "S_N2", "N2"))
COD_GAS_NAMES = frozenset(("S_h2", "S_ch4", "SH2", "SCH4"))


def nitrogen_form_by_name(name: str, species) -> str | None:
    """The ``nitrogen_form`` that aquakin 0.6.0 took from a species' name.

    ``SNO`` is nitrate, but nitric oxide in a model that names nitrate
    ``SNO3`` (and ``S_NO`` likewise beside ``S_NO3``).

    Parameters
    ----------
    name : str
        The species.
    species : collection of str
        Every species of its model.

    Returns
    -------
    str or None
        ``"oxidized"``, ``"gas"``, or ``None`` for a name it did not know.
    """
    if name in NITROGEN_GAS_NAMES or (name in ("SNO", "S_NO") and f"{name}3" in species):
        return "gas"
    return "oxidized" if name in OXIDIZED_NITROGEN_NAMES else None


def warn_undeclared_forms(species, declared: DeclaredComposition, params) -> None:
    """Warn of the species that look like nitrate or a dissolved gas but do not say so.

    A measurement and a nitrogen balance read what a species is from its
    ``nitrogen_form`` and ``dissolved_gas``, and count one that declares neither
    as Kjeldahl nitrogen and as measured COD. Two things give one away: nitrogen
    with a negative COD at ``params``, as an electron acceptor carries (nitrate,
    nitrite, a nitrogen gas); or a name that aquakin 0.6.0 knew, when a file
    could not declare either.

    Parameters
    ----------
    species : list of SpeciesSpec
        The model's species.
    declared : DeclaredComposition
    params : array-like
        The model's parameter vector (its defaults, at load).

    Warns
    -----
    UserWarning
        Naming the species and what each can declare.
    """
    table = declared.evaluate(params)
    acceptors, by_name, gases = [], [], []
    for sp in species:
        content = table.get(sp.name, {})
        nitrogen, cod = content.get("N", 0.0), content.get("COD", 0.0)
        if sp.phase == "gas":
            continue  # a headspace state is in no measurement of the liquid
        if nitrogen != 0.0 and sp.nitrogen_form is None:
            form = nitrogen_form_by_name(sp.name, table)
            if cod < 0.0:
                acceptors.append(sp.name)
            elif form is not None:
                by_name.append(f"{sp.name} (`nitrogen_form: {form}`)")
        if cod != 0.0 and sp.name in COD_GAS_NAMES and "dissolved_gas" not in sp.model_fields_set:
            gases.append(sp.name)
    said = []
    if acceptors:
        said.append(
            f"species {sorted(acceptors)} carry nitrogen and a negative COD, as oxidized nitrogen "
            "does, but declare no nitrogen_form, so TKN counts them as Kjeldahl nitrogen. "
            "Give each `nitrogen_form: oxidized` (nitrate, nitrite), `gas` (dissolved N2, "
            "N2O, NO) or `kjeldahl` (Kjeldahl nitrogen, such as hydroxylamine)."
        )
    if by_name:
        said.append(
            "aquakin 0.6.0 knew these species as oxidized nitrogen or a nitrogen gas by their "
            "names; they declare no nitrogen_form, so TKN now counts them as Kjeldahl nitrogen. "
            f"Give each the form it had: {', '.join(by_name)}; or `nitrogen_form: kjeldahl`."
        )
    if gases:
        said.append(
            f"aquakin 0.6.0 knew species {sorted(gases)} as dissolved gases by their names and "
            "left them out of a measured COD, which now counts them. Give each "
            "`dissolved_gas: true`, or `dissolved_gas: false` if it is no gas."
        )
    if said:
        warnings.warn(" Also, ".join(said), UserWarning, stacklevel=2)
