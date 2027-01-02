"""The equations ``scripts/sbml_export.py`` writes give aquakin's own rates.

The formulas are evaluated here as Python, so the test needs no SBML package. A
file's validity and its run in two simulators are checked by hand with
``scripts/sbml_compare.py``.
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import aquakin

SCRIPTS = Path(__file__).parents[2] / "scripts"


@pytest.fixture(scope="module")
def sbml_export():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("sbml_export", SCRIPTS / "sbml_export.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["sbml_export"] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(SCRIPTS))
        sys.modules.pop("sbml_export", None)


#: SBML's functions. Both branches of ``piecewise`` are evaluated, so the values are
#: NumPy floats, which divide by zero without raising.
FUNCTIONS = {
    "piecewise": lambda a, condition, b: a if condition else b,
    "ln": np.log,
    "exp": np.exp,
    "tanh": np.tanh,
    "abs": abs,
    "min": min,
    "max": max,
}


def _evaluate(eq, case, species, unknowns):
    """``dC/dt`` and the residuals of the equations at one reference case."""
    names = dict(FUNCTIONS)
    names.update({k: np.float64(v) for k, v in case["constants"].items()})
    names.update({s: np.float64(v) for s, v in zip(species, case["state"], strict=True)})
    names.update({k: np.float64(v) for k, v in unknowns.items()})

    def value(formula):
        return eval(formula.replace("^", "**"), {"__builtins__": {}}, names)

    with np.errstate(all="ignore"):
        for target, formula in eq.rules:
            names[target] = np.float64(value(formula))
        rates = dict.fromkeys(species, 0.0)
        for _, rate, coefficients in eq.reactions:
            for s, coefficient in coefficients.items():
                rates[s] += value(coefficient) * names[rate]
        return np.array([rates[s] for s in species]), [value(r) for r in eq.residuals]


@pytest.mark.parametrize(
    "name", ["asm1", "precipitation_metal_phosphate", "precipitation_metal_phosphate_bounded"]
)
def test_explicit_equations_give_the_models_rates(sbml_export, name):
    model = aquakin.load_model(name)
    eq = sbml_export.model_equations(name, "explicit")
    for case in sbml_export.reference_cases(model):
        rates, residuals = _evaluate(eq, case, list(eq.initial), {})
        expected = np.array(case["dCdt"])
        assert residuals == []
        assert np.abs(expected).max() > 0.0
        np.testing.assert_allclose(rates, expected, rtol=1e-9, atol=1e-12 * np.abs(expected).max())


def test_charge_balance_is_zero_at_the_models_ph_and_gives_its_rates(sbml_export):
    """The sewer model has the charge balance, the positivity limiter and a
    coefficient whose sign the moved parameters change."""
    model = aquakin.load_model("wats_sewer")
    eq = sbml_export.model_equations("wats_sewer", "residual")
    for case in sbml_export.reference_cases(model):
        rates, (charge,) = _evaluate(eq, case, list(eq.initial), {"pH_unknown": case["pH"]})
        expected = np.array(case["dCdt"])
        assert abs(charge) < 1e-12
        scale = max(np.abs(expected).max(), 1.0)
        np.testing.assert_allclose(rates, expected, rtol=1e-8, atol=1e-12 * scale)
        _, (moved,) = _evaluate(eq, case, list(eq.initial), {"pH_unknown": case["pH"] + 0.1})
        assert abs(moved) > 1e-6


def test_slope_of_a_charge_fraction_is_its_derivative(sbml_export):
    """``_mean_slope`` carries the differentiated pH."""
    K = {"co3_1": 4.5e-7, "co3_2": 4.7e-11, "po4_1": 6.9e-3, "po4_2": 6.2e-8, "po4_3": 4.8e-13}
    K |= {"nh": 5.6e-10, "ac": 1.7e-5, "s_1": 1e-7, "s_2": 1.3e-14}
    names = {f"K_{k}": v for k, v in K.items()}
    for system in ("carbonate", "phosphate", "ammonia", "acetate", "sulfide"):
        charges = sbml_export._charges(system)

        def at(maker, h, system=system, charges=charges):
            return eval(maker(system, "h", "K_", charges).replace("^", "**"), {}, names | {"h": h})

        h = 10**-7.3
        step = 1e-4 * h
        central = (at(sbml_export._mean, h + step) - at(sbml_export._mean, h - step)) / (2 * step)
        assert math.isclose(at(sbml_export._mean_slope, h), central, rel_tol=1e-6)
