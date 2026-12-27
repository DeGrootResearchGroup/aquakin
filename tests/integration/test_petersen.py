"""A model as a Petersen matrix (``CompiledModel.petersen_matrix``).

The matrix is checked against what the model file writes and against the
coefficients worked out by hand: each cell as written and as a number, blank
where a reaction does not name a species, ``auto`` coefficients as conservation
resolves them, parameters other than the defaults, and the Markdown and LaTeX
renderings.
"""

import textwrap

import numpy as np
import pytest

import aquakin

# Growth on S with a yield Y: COD balance gives the oxygen demand 1 - 1/Y, which
# the file leaves to conservation (``auto``). The rate is a named expression.
_YIELD_MODEL = """
    model: {name: petersen_yield}
    conserved_for: [COD]
    species:
      - {name: S,   units: g_COD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
      - {name: S_O, units: g_O2/m3,  default_concentration: 8.0, composition: {COD: -1.0}}
      - {name: X,   units: g_COD/m3, default_concentration: 1.0, composition: {COD: 1.0}}
      - {name: P,   default_concentration: 0.0, composition: {}}
    parameters:
      Y:  {value: 0.5}
      mu: {value: 2.0}
      b:  {value: 0.1}
    expressions:
      growth_rate: "mu * [S] * [X]"
    reactions:
      - name: growth
        rate: "growth_rate"
        stoichiometry: {S: "-1 / Y", S_O: auto, X: 1.0}
      - name: decay
        rate: "b * [X]"
        stoichiometry: {X: -1, P: 0.25, S: "?"}
    """


@pytest.fixture(scope="module")
def yield_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("petersen") / "yield.yaml"
    path.write_text(textwrap.dedent(_YIELD_MODEL))
    return aquakin.load_model_from_file(path)


def test_each_cell_is_the_coefficient_as_written_and_blank_where_absent(yield_model):
    m = yield_model.petersen_matrix()
    assert m.model == "petersen_yield"
    assert m.reactions == ("growth", "decay")
    assert m.species == ("S", "S_O", "X", "P")
    # P declares no units, so it takes the default.
    assert m.units == ("g_COD/m³", "g_O2/m³", "g_COD/m³", "mol/L")
    assert m.written == (("-1 / Y", "auto", "1", ""), ("?", "", "-1", "0.25"))
    assert m.rates == ("growth_rate", "b * [X]")


def test_the_numbers_are_the_coefficients_worked_out_by_hand(yield_model):
    # growth: S = -1/Y = -2, S_O = 1 - 1/Y = -1 (COD balance), X = 1.
    # decay: X -1 and P 0.25 (no COD) leave S to carry the COD back: S = 1.
    m = yield_model.petersen_matrix()
    np.testing.assert_allclose(
        m.coefficients, [[-2.0, -1.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.25]], rtol=1e-12, atol=0
    )


def test_the_numbers_follow_the_parameters_given(yield_model):
    params = yield_model.default_parameters().at[yield_model.param_index["Y"]].set(0.25)
    m = yield_model.petersen_matrix(params)
    # S = -1/0.25 = -4 and S_O = 1 - 4 = -3; the defaults are not used.
    np.testing.assert_allclose(m.coefficients[0], [-4.0, -3.0, 1.0, 0.0], rtol=1e-12, atol=0)


def test_wrongly_shaped_parameters_are_refused(yield_model):
    with pytest.raises(ValueError, match=r"params has shape \(2,\); model 'petersen_yield' takes"):
        yield_model.petersen_matrix([0.5, 2.0])


def test_the_markdown_table_writes_each_cell_as_written(yield_model):
    assert yield_model.petersen_matrix().to_markdown() == (
        "| reaction | S [g_COD/m³] | S_O [g_O2/m³] | X [g_COD/m³] | P [mol/L] | rate |\n"
        "|---|---|---|---|---|---|\n"
        "| growth | -1 / Y | auto = -1 | 1 |  | `growth_rate` |\n"
        "| decay | auto = 1 |  | -1 | 0.25 | `b * [X]` |"
    )


def test_the_markdown_table_of_values_writes_numbers(yield_model):
    rows = yield_model.petersen_matrix().to_markdown(values=True).splitlines()
    assert rows[2] == "| growth | -2 | -1 | 1 |  | `growth_rate` |"
    assert rows[3] == "| decay | 1 |  | -1 | 0.25 | `b * [X]` |"


def test_the_latex_table_renders_coefficients_and_expanded_rates(yield_model):
    assert yield_model.petersen_matrix().to_latex() == "\n".join(
        [
            r"\begin{tabular}{lccccl}",
            r" & $\mathrm{S}$ & $\mathrm{S\_O}$ & $\mathrm{X}$ & $\mathrm{P}$ & rate \\",
            r"\hline",
            r"growth & $\frac{-1}{Y}$ & $\text{auto} = -1$ & $1$ &  & "
            r"$mu \cdot [\mathrm{S}] \cdot [\mathrm{X}]$ \\",
            r"decay & $\text{auto} = 1$ &  & $-1$ & $0.25$ & $b \cdot [\mathrm{X}]$ \\",
            r"\end{tabular}",
        ]
    )
    values = yield_model.petersen_matrix().to_latex(values=True).splitlines()
    assert values[3].startswith(r"growth & $-2$ & $-1$ & $1$ &  & ")


def test_asm1_reads_as_its_published_matrix(asm1):
    m = asm1.petersen_matrix()
    growth = m.reactions.index("aerobic_growth_heterotrophs")
    ss, so = m.species.index("SS"), m.species.index("SO")
    assert m.written[growth][ss] == "-1 / Y_H"
    assert m.written[growth][so] == "-(1 - Y_H) / Y_H"
    y_h = float(asm1.default_parameters()[asm1.param_index["Y_H"]])
    assert m.coefficients[growth, ss] == pytest.approx(-1 / y_h, rel=1e-12)
    assert m.coefficients[growth, so] == pytest.approx(-(1 - y_h) / y_h, rel=1e-12)
    # The matrix is the one the model integrates.
    np.testing.assert_array_equal(
        m.coefficients, np.asarray(asm1.compute_stoich(asm1.default_parameters()))
    )


def test_a_small_resolved_coefficient_is_printed_as_a_power_of_ten():
    from aquakin.core.petersen import _latex_cell

    assert _latex_cell("auto = 7.143e-05") == r"$\text{auto} = 7.143 \times 10^{-5}$"
    assert _latex_cell("auto = 0.5") == r"$\text{auto} = 0.5$"
