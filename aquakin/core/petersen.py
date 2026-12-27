"""A model as a Petersen (Gujer) matrix: reactions by species, and each rate.

The Petersen matrix is how activated-sludge and digestion models are published:
one row per process, one column per state variable, the stoichiometric
coefficient where a process changes a species (blank where it does not), and the
process rate beside the row. The rate of change of a species is its column
dotted with the rates, which is what :meth:`~aquakin.core.model.CompiledModel.dCdt`
computes as ``stoich.T @ rates``.

:func:`petersen_matrix` reads a compiled model into a :class:`PetersenMatrix`,
which keeps each coefficient both as the model file writes it (``-1 / Y_H``,
``auto``) and as a number at a parameter vector, and renders as Markdown or
LaTeX. It is bound onto ``CompiledModel`` as ``petersen_matrix``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from aquakin.core.model import CompiledModel


@dataclass(frozen=True)
class PetersenMatrix:
    """A model's stoichiometry and rates, laid out as a Petersen matrix.

    Attributes
    ----------
    model : str
        The model's name.
    reactions : tuple of str
        The rows, in the model's reaction order.
    species : tuple of str
        The columns, in the model's species order.
    units : tuple of str
        Each species' concentration units (``""`` where undeclared).
    written : tuple of tuple of str
        ``written[i][j]``: the coefficient of species ``j`` in reaction ``i`` as
        the model file writes it, a number or an expression of the parameters
        (``"-1 / Y_H"``, ``"auto"``); ``""`` where the reaction does not name
        the species.
    coefficients : numpy.ndarray
        Shape ``(n_reactions, n_species)``: every coefficient as a number at the
        parameters the matrix was read at (an ``auto`` one as conservation
        resolved it); 0 where ``written`` is ``""``.
    rates : tuple of str
        Each reaction's rate expression as the model file writes it (a named
        expression is left as its name).
    rate_latex : tuple of str
        Each reaction's rate as LaTeX, named expressions written out.
    """

    model: str
    reactions: tuple[str, ...]
    species: tuple[str, ...]
    units: tuple[str, ...]
    written: tuple[tuple[str, ...], ...]
    coefficients: np.ndarray
    rates: tuple[str, ...]
    rate_latex: tuple[str, ...]

    def _cells(self, values: bool, render) -> list[list[str]]:
        """Each row's cells: the written text through ``render``, or the number."""
        rows = []
        for i, written in enumerate(self.written):
            row = []
            for j, text in enumerate(written):
                number = f"{float(self.coefficients[i, j]):.4g}"
                if not text:
                    row.append("")
                elif values:
                    row.append(render(number))
                elif text.strip() in ("auto", "?"):
                    row.append(render(f"auto = {number}"))
                else:
                    row.append(render(text))
            rows.append(row)
        return rows

    def to_markdown(self, values: bool = False) -> str:
        """The matrix as a Markdown table.

        Parameters
        ----------
        values : bool, default False
            Write every coefficient as its number instead of as written. As
            written, an ``auto`` coefficient reads ``auto = <number>``.

        Returns
        -------
        str
            A header row of species (units in brackets), one row per reaction,
            and the rate as written in the last column.
        """

        def head(name: str, units: str) -> str:
            return f"{name} [{units}]" if units else name

        header = ["reaction", *map(head, self.species, self.units), "rate"]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for name, cells, rate in zip(
            self.reactions, self._cells(values, _markdown_cell), self.rates, strict=True
        ):
            lines.append("| " + " | ".join([name, *cells, f"`{rate}`"]) + " |")
        return "\n".join(lines)

    def to_latex(self, values: bool = False) -> str:
        r"""The matrix as a LaTeX ``tabular``, every cell in math mode.

        Parameters
        ----------
        values : bool, default False
            Write every coefficient as its number instead of as written.

        Returns
        -------
        str
            A ``tabular`` environment: a column of reaction names, one per
            species and one for the rate, with named expressions written out.
        """
        from aquakin.utils.latex import _escape_latex

        def text(name: str) -> str:
            return rf"\mathrm{{{_escape_latex(name)}}}"

        spec = "l" + "c" * len(self.species) + "l"
        header = [""] + [f"${text(s)}$" for s in self.species] + ["rate"]
        lines = [rf"\begin{{tabular}}{{{spec}}}", " & ".join(header) + r" \\", r"\hline"]
        for name, cells, rate in zip(
            self.reactions, self._cells(values, _latex_cell), self.rate_latex, strict=True
        ):
            row = [_escape_latex(name), *cells, f"${rate}$"]
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\end{tabular}")
        return "\n".join(lines)


def _markdown_cell(text: str) -> str:
    return text.replace("|", r"\|")


def _latex_cell(text: str) -> str:
    """A coefficient as LaTeX: an expression through the rate language's
    renderer, ``auto = <number>`` as text and a number."""
    from aquakin.core.parser import parse_rate_expression
    from aquakin.utils.latex import number_to_latex, to_latex

    if text.startswith("auto = "):
        number = number_to_latex(float(text.removeprefix("auto = ")))
        return rf"$\text{{auto}} = {number}$"
    return f"${to_latex(parse_rate_expression(text))}$"


def petersen_matrix(model: CompiledModel, params: ArrayLike | None = None) -> PetersenMatrix:
    """Read ``model`` as a Petersen (Gujer) matrix.

    Parameters
    ----------
    model : CompiledModel
        The model.
    params : ArrayLike, optional
        Shape ``(n_params,)``: the parameters the coefficients are evaluated
        at; the model's defaults when omitted.

    Returns
    -------
    PetersenMatrix
        Reactions by species, each coefficient as written and as a number, and
        each reaction's rate.

    Raises
    ------
    ValueError
        If ``params`` is not of shape ``(n_params,)``.

    Examples
    --------
    >>> import aquakin
    >>> m = aquakin.load_model("asm1").petersen_matrix()
    >>> m.written[0][m.species.index("SS")]
    '-1 / Y_H'
    >>> round(float(m.coefficients[0, m.species.index("SS")]), 4)
    -1.4925
    """
    from aquakin.core import introspect

    p = model.default_parameters() if params is None else jnp.asarray(params, dtype=float)
    if p.shape != (len(model.parameters),):
        raise ValueError(
            f"params has shape {p.shape}; model '{model.name}' takes "
            f"({len(model.parameters)},), one value per parameter in model.parameters."
        )
    written = tuple(
        tuple(model.stoichiometry_written[r].get(s, "") for s in model.species)
        for r in model.reaction_names
    )
    latex = introspect.model_to_latex(model)
    return PetersenMatrix(
        model=model.name,
        reactions=tuple(model.reaction_names),
        species=tuple(model.species),
        units=tuple(model.species_units.get(s, "") for s in model.species),
        written=written,
        coefficients=np.asarray(model.compute_stoich(p), dtype=float),
        rates=tuple(model.rates_written[r] for r in model.reaction_names),
        rate_latex=tuple(latex[r] for r in model.reaction_names),
    )
