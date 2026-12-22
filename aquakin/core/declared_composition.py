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

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.param_expressions import compile_param_expression
from aquakin.utils.unit_convert import conversion_factor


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
        values = (
            {}
            if self._values is None
            else dict(zip(self._keys, np.asarray(self._values(params)), strict=True))
        )
        out: dict[str, dict[str, float]] = {}
        for sp, contents in self.table.items():
            out[sp] = {
                q: float(values[(sp, q)] if isinstance(v, str) else v)
                for q, v in contents.items()
                if electron_acceptor_cod or q != "COD" or sp not in self.excluded_from_lab_cod
            }
        return out


def parameter_content_factor(content, species_unit: str, parameter_units: dict[str, str]) -> float:
    """The factor that brings a content written as one parameter to a content
    per gram (or per mole) of the species' own measure.

    A content is grams of its quantity per gram of the species' measure (per
    mole, for a species in an amount of substance per volume): ``g/g`` or
    ``g/mol``. A content that is a parameter's name is read in the unit the
    parameter declares, so ``i_XB`` in ``g_N/kg_COD`` gives a factor of 1e-3.

    Parameters
    ----------
    content : float or str
        The content as written.
    species_unit : str
        The unit the species is declared in.
    parameter_units : dict[str, str]
        The model's parameter units, by name.

    Returns
    -------
    float
        1.0 when the content is a number or an expression of several names,
        when the parameter or the species declares no unit the factor can be
        read from, or when the parameter's unit is not a ratio of that kind:
        those contents are read as written.
    """
    unit = parameter_units.get(content.strip(), "") if isinstance(content, str) else ""
    if not unit:
        return 1.0
    for reference, expected in (("g/m3", "g/g"), ("mol/m3", "g/mol")):
        try:
            if conversion_factor(species_unit, reference) is None:
                return 1.0
            factor = conversion_factor(unit, expected)
        except ValueError:
            continue
        return 1.0 if factor is None else float(factor)
    return 1.0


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
        The model's parameter units, by name: a content written as one
        parameter is converted from its unit (:func:`parameter_content_factor`).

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
    units = parameter_units or {}
    factors = {
        (s.name, q): factor
        for s in declared
        for q, v in s.composition.items()
        if (factor := parameter_content_factor(v, s.units or "", units)) != 1.0
    }
    return compile_composition_table(
        {s.name: dict(s.composition) for s in declared},
        frozenset(s.name for s in declared if s.excluded_from_lab_cod),
        param_index,
        nitrogen_forms={s.name: f for s in declared if (f := s.nitrogen_form) is not None},
        dissolved_gases=frozenset(s.name for s in declared if s.dissolved_gas),
        content_factors=factors,
    )


def compile_composition_table(
    table: dict[str, dict[str, float | str]],
    excluded_from_lab_cod: frozenset[str],
    param_index: dict[str, int],
    *,
    nitrogen_forms: dict[str, str],
    dissolved_gases: frozenset[str] = frozenset(),
    content_factors: dict[tuple[str, str], float] | None = None,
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
    content_factors : dict[tuple[str, str], float], optional
        ``{(species, quantity): factor}`` multiplying an expression content's
        value (:func:`parameter_content_factor`); 1 for the rest.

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
    factors = [(content_factors or {}).get(key, 1.0) for key in keys]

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


def warn_undeclared_nitrogen_forms(declared: DeclaredComposition, params) -> None:
    """Warn of the species that look like oxidized nitrogen but say nothing of it.

    A species that carries nitrogen and a negative COD at ``params`` is an
    electron acceptor: nitrate, nitrite or a nitrogen gas. A nitrogen
    measurement reads a species' ``nitrogen_form`` to tell those from Kjeldahl
    nitrogen, and counts one that declares none in TKN.

    Parameters
    ----------
    declared : DeclaredComposition
    params : array-like
        The model's parameter vector (its defaults, at load).

    Warns
    -----
    UserWarning
        Naming the species and the three forms it can declare.
    """
    table = declared.evaluate(params)
    undeclared = sorted(
        sp
        for sp, content in table.items()
        if content.get("N", 0.0) != 0.0
        and content.get("COD", 0.0) < 0.0
        and sp not in declared.nitrogen_forms
    )
    if undeclared:
        warnings.warn(
            f"species {undeclared} carry nitrogen and a negative COD, as oxidized nitrogen "
            "does, but declare no nitrogen_form, so TKN counts them as Kjeldahl nitrogen. "
            "Give each `nitrogen_form: oxidized` (nitrate, nitrite), `gas` (dissolved N2, "
            "N2O, NO) or `kjeldahl` (Kjeldahl nitrogen, such as hydroxylamine).",
            UserWarning,
            stacklevel=2,
        )
