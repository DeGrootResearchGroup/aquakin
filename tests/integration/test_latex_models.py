"""The equations a model prints are the ones it runs.

``to_latex()`` is offered for a paper, so each printed rate is read back by an
independent reader of the notation (``tests/latex_reader.py``) and must have the
compiled rate's value. ``tests/integration/test_petersen.py`` covers the table
the rates are printed in.
"""

from importlib.resources import files

import numpy as np
import pytest
from matplotlib.mathtext import MathTextParser

import aquakin
from aquakin.core.context import resolve_param_key
from aquakin.core.nodes import GAS_CONSTANT
from tests.latex_reader import LatexReader

_SHIPPED_MODELS = sorted(
    p.name.removesuffix(".yaml")
    for p in files("aquakin.models").iterdir()
    if p.name.endswith(".yaml")
)


def _printed_and_run(model, seed):
    """``{reaction: (value of the printed rate, compiled rate)}`` at a random state.

    The printed rates leave out the temperature corrections, so each corrected
    constant is given its value at the conditions.
    """
    rng = np.random.default_rng(seed)
    C = np.asarray(model.default_concentrations(), dtype=float)
    C = np.where(C > 0, C, np.median(C[C > 0])) * rng.uniform(0.5, 2.0, C.size)
    params = model.default_parameters()
    conditions = dict(model.default_conditions().fields)
    compiled = np.asarray(model.rates(C, params, conditions, 0))
    at_T = np.array(params)
    for index, ln_theta, ref_T, field in model.temperature_corrections:
        at_T[index] *= np.exp(ln_theta * (float(conditions[field][0]) - ref_T))
    derived = model.derived_condition_fn
    if derived is not None:
        conditions |= derived(C, params, conditions, 0)
    shared = {f"[{s}]": c for s, c in zip(model.species, C, strict=True)}
    shared |= {name: float(np.ravel(v)[0]) for name, v in conditions.items()}
    shared["R"] = GAS_CONSTANT
    out = {}
    for reaction, tree, rate in zip(model.reaction_names, model.rate_asts, compiled, strict=True):
        index = model.param_index
        own = {
            name: float(at_T[index[resolve_param_key(name, reaction, index)]])
            for name in tree.param_names()
        }
        out[reaction] = (LatexReader(shared | own).value(model.to_latex()[reaction]), float(rate))
    return out


@pytest.mark.parametrize("name", _SHIPPED_MODELS)
def test_a_printed_rate_has_the_value_of_the_rate_that_runs(name):
    model = aquakin.load_model(name)
    ran = set()
    for seed in range(3):
        for reaction, (printed, run) in _printed_and_run(model, seed).items():
            # A constant is printed to six figures, and one in an exponent of ten
            # moves the rate by more than its own rounding.
            assert printed == pytest.approx(run, rel=1e-3, abs=0), reaction
            if run != 0.0:
                ran.add(reaction)
    assert ran == set(model.reaction_names)


@pytest.mark.parametrize("name", _SHIPPED_MODELS)
def test_shipped_model_renders_latex(name):
    model = aquakin.load_model(name)
    rendered = model.to_latex()
    assert set(rendered) == set(model.reaction_names)
    for reaction, latex in rendered.items():
        assert isinstance(latex, str) and latex, f"{name}.{reaction} rendered empty"


def test_adm1_ph_inhibit_renders():
    """ADM1 inlines pH_inhibit into reaction ASTs; regression for the missing
    renderer that made adm1.to_latex() raise."""
    rendered = aquakin.load_model("adm1").to_latex()
    assert any(r"10^{" in latex for latex in rendered.values())


@pytest.mark.parametrize("name", _SHIPPED_MODELS)
def test_a_model_prints_in_matplotlib(name):
    """Every rate and coefficient is a formula matplotlib's TeX reader accepts."""
    model = aquakin.load_model(name)
    parser = MathTextParser("agg")
    matrix = model.petersen_matrix()
    cells = set(model.to_latex().values())
    for values in (False, True):
        for line in matrix.to_latex(values).splitlines()[3:-1]:
            cells |= {c.strip().strip("$") for c in line.removesuffix(r" \\").split(" & ")[1:]}
    for cell in cells - {""}:
        parser.parse(f"${cell}$")
