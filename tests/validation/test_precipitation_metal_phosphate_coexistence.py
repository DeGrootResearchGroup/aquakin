"""Validation: the metal-phosphate models' thermodynamics on the strengite-Fe(OH)3 line.

With more ferric than phosphate, strengite (FePO4) and ferric hydroxide
(Fe(OH)3) coexist at equilibrium. Both solubility products then hold at once,
so the free ferric cancels and the phosphate activity depends on pH alone:

    a_PO4 = Ksp_FePO4 / a_Fe = Ksp_FePO4 * a_OH^3 / Ksp_FeOH3
          = Ksp_FePO4 * Kw^3 / (Ksp_FeOH3 * a_H^3).

This test checks the three shipped metal-phosphate models against that line,
computed in closed form at 25 degC and pH 4-7 by ``tests/precipitation_reference.py``
(the constants and their sources are there): the equilibrium model through
``precipitation_equilibrium``, and the kinetic and bounded models at the end of
a batch solve.

What this does and does not validate. It checks the models' thermodynamics:
the phosphate speciation, the activity corrections, the water constant and the
equilibrium solve. It is **close to a tautology for the two solubility
products**, which the closed form shares with the models: strengite's pKsp 26.4
and Fe(OH)3's 37.4 are those of the held sources (Batstone & Flores-Alsina 2022,
Table 3.3). It does not validate chemical phosphorus removal: measured residual phosphate at
neutral pH is set by adsorption onto hydrous ferric oxide, which these models
do not have (see the model catalogue).
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate import StepBudgetError
from tests.precipitation_reference import T_25C, coexistence_log10_p

pytestmark = pytest.mark.validation

PH_VALUES = (4.0, 5.0, 6.0, 7.0)

# Tolerance in log10 of dissolved P. The models carry their own acid constants
# (pK1 2.16, pK2 7.21, pK3 12.32, pKw 14.0); at pH 4-6 the dissolved total
# scales as 10^(pK2 + pK3) and Kw^3, so they shift the line by about
# |(7.198 + 12.375) - (7.21 + 12.32)| + 3 * 0.003 = 0.05. The model's ionic
# strength adds its own dissolved ions to the 0.02 M background, under 0.001 M
# here (0.01 log at pH 7). Computed exactly, the acid constants shift the line
# by 0.052-0.058 at pH 4-7; the margin above that is for the ionic strength and
# the solves.
LOG_P_TOLERANCE = 0.07

# Totals, mol/m3: ferric well in excess of phosphate, so both solids are present
# at every pH tested (at pH 7 about 1.9 mM P stays dissolved, so the phosphate
# total must exceed it).
FE_TOTAL, P_TOTAL = 6.0, 4.0


@pytest.fixture(scope="module")
def equilibrium_model():
    return aquakin.load_model("precipitation_metal_phosphate_equilibrium")


@pytest.fixture(scope="module")
def bounded_model():
    return aquakin.load_model("precipitation_metal_phosphate_bounded")


def start_state(model):
    """Ferric and phosphate totals with both solids able to form; no aluminium."""
    return model.concentrations({"S_Fe3": FE_TOTAL, "S_PO4": P_TOTAL, "S_Al": 0.0})


def equilibrium_state(model, ph):
    """The equilibrium model's algebraic equilibrium at ``ph`` and 25 degC."""
    conditions = model.default_conditions().with_(pH=ph, T=T_25C)
    return jnp.ravel(model.precipitation_equilibrium(start_state(model), conditions))


def relaxed_state(model, ph, days):
    """The end of a ``days``-long batch solve of a kinetic or bounded model."""
    reactor = aquakin.BatchReactor(model, model.default_conditions().with_(pH=ph, T=T_25C))
    return reactor.solve(start_state(model), (0.0, days)).C[-1]


def _on_the_line(model, C, ph):
    """Dissolved P of state ``C`` as log10 mol/L, after checking both solids are present."""
    species = list(model.species)
    assert float(C[species.index("X_FePO4")]) > 1e-3, f"pH {ph}: no strengite"
    assert float(C[species.index("X_FeOH3")]) > 1e-3, f"pH {ph}: no Fe(OH)3"
    return float(np.log10(C[species.index("S_PO4")] * 1e-3))


@pytest.mark.validates("precipitation_metal_phosphate_equilibrium", source="the strengite and Fe(OH)3 solubility products the module cites", against="closed_form", parameters="shipped")
@pytest.mark.parametrize("ph", PH_VALUES)
def test_equilibrium_model_on_the_coexistence_line(equilibrium_model, ph):
    """``precipitation_equilibrium`` gives the closed-form dissolved P at pH 4-7."""
    C = equilibrium_state(equilibrium_model, ph)
    assert _on_the_line(equilibrium_model, C, ph) == pytest.approx(
        coexistence_log10_p(ph), abs=LOG_P_TOLERANCE
    )


# The kinetic power-law model approaches the line slowly near saturation: its
# driver goes as sigma^2, so the residual decays algebraically, not
# exponentially (at pH 7 it is still 0.014 log short at 30 days and 0.001 at
# 300). It runs 300 days; the bounded driver is on the line within 5.
#
# The bounded model's solve at pH 5 can stop with a StepBudgetError, on some
# machines and not others, and with persistent_newton as well as without it: the
# dosed ferric falls far below its solve tolerance, where the bounded driver's
# Jacobian grows like 1/S (#1660). Only that error is expected, and not required:
# when the solve converges its values are asserted, and any other error fails.
# The solver work of #1687 removes this mark.
_BOUNDED_MAY_STALL = pytest.mark.xfail(
    strict=False,
    raises=StepBudgetError,
    reason="#1660 / #1687: the bounded driver's solve can stall at pH 5 with Fe(OH)3 pKsp 37.4",
)


@pytest.mark.parametrize(
    ("ph", "which", "days"),
    [
        (5.0, "metal_phosphate", 300.0),
        pytest.param(5.0, "bounded_model", 5.0, marks=_BOUNDED_MAY_STALL),
        (7.0, "metal_phosphate", 300.0),
        (7.0, "bounded_model", 5.0),
    ],
)
def test_dynamic_models_relax_onto_the_coexistence_line(request, which, days, ph):
    """A batch solve of the kinetic and bounded models ends on the closed-form line."""
    model = request.getfixturevalue(which)
    C = relaxed_state(model, ph, days)
    assert _on_the_line(model, C, ph) == pytest.approx(
        coexistence_log10_p(ph), abs=LOG_P_TOLERANCE
    )
