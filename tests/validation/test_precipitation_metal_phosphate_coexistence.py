"""Validation: the metal-phosphate models' thermodynamics on the strengite-Fe(OH)3 line.

With more ferric than phosphate, strengite (FePO4) and ferric hydroxide
(Fe(OH)3) coexist at equilibrium. Both solubility products then hold at once,
so the free ferric cancels and the phosphate activity depends on pH alone:

    a_PO4 = Ksp_FePO4 / a_Fe = Ksp_FePO4 * a_OH^3 / Ksp_FeOH3
          = Ksp_FePO4 * Kw^3 / (Ksp_FeOH3 * a_H^3).

The dissolved total follows from the phosphoric-acid speciation and the Davies
activity coefficients at the solution's ionic strength. This test computes that
line in closed form, at 25 degC and pH 4-7, from published constants, and checks
the three shipped metal-phosphate models against it: the equilibrium model
through ``precipitation_equilibrium``, and the kinetic and bounded models at
the end of a batch solve.

What this does and does not validate. It checks the models' thermodynamics:
the phosphate speciation, the activity corrections, the water constant and the
equilibrium solve. It is **close to a tautology for the two solubility
products**, which the closed form shares with the models: strengite's pKsp 26.4
agrees with the held sources (Batstone & Flores-Alsina 2022, Table 3.3, p. 32;
Hauduc et al. 2015, Appendix table, from Smith et al. 2008 at I = 0.02 M), but
the Fe(OH)3 pKsp 38.8 the models cite to Lindsay (1979) could not be checked
against it, and Batstone & Flores-Alsina (2022, Table 3.3) give 37.4, which
would put the line 1.4 log units lower. It does not validate chemical
phosphorus removal: measured residual phosphate at neutral pH is set by
adsorption onto hydrous ferric oxide, which these models do not have (see the
model catalogue).

The phosphoric-acid constants and Kw are the NIST values at 25 degC tabulated by
Hauduc et al. (2015), Appendix table: pK 2.148, 7.198, 12.375 and pKw 13.997.

References
----------
Batstone, D. & Flores-Alsina, X. (2022). The PCM report. IWA Publishing.
doi:10.2166/9781780409832
Hauduc, H., Takacs, I., Smith, S., Szabo, A., Murthy, S., Daigger, G.T. &
Sperandio, M. (2015). A dynamic physicochemical model for chemical phosphorus
removal. Water Research 73, 157-170.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin

pytestmark = pytest.mark.validation

T_25C = 298.15  # K
PH_VALUES = (4.0, 5.0, 6.0, 7.0)

PKSP_FEPO4 = 26.4  # strengite: Batstone & Flores-Alsina 2022 Table 3.3; Hauduc 2015
PKSP_FEOH3 = 38.8  # the models' value (Lindsay 1979, not held); see the docstring
PK_H3PO4, PK_H2PO4, PK_HPO4 = 2.148, 7.198, 12.375  # Hauduc 2015, Appendix (NIST)
PK_W = 13.997  # Hauduc 2015, Appendix (NIST)
DAVIES_A_25C = 0.509  # Debye-Hueckel A for water at 25 degC
IONIC_STRENGTH = 0.02  # mol/L: the models' background, Smith et al.'s conditions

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


def _log10_gamma(z):
    s = np.sqrt(IONIC_STRENGTH)
    return -DAVIES_A_25C * z * z * (s / (1.0 + s) - 0.3 * IONIC_STRENGTH)


def coexistence_log10_p(ph):
    """log10 of total dissolved P (mol/L) on the strengite-Fe(OH)3 line."""
    a_h = 10.0**-ph
    log_a_po4 = -PKSP_FEPO4 + 3.0 * (-PK_W) + PKSP_FEOH3 + 3.0 * ph
    a_po4 = 10.0**log_a_po4
    k1, k2, k3 = 10.0**-PK_H3PO4, 10.0**-PK_H2PO4, 10.0**-PK_HPO4
    g1, g2, g3 = (10.0 ** _log10_gamma(z) for z in (1, 2, 3))
    # Each acid form from mass action in activities, converted to concentration.
    po4 = a_po4 / g3
    hpo4 = a_h * a_po4 / k3 / g2
    h2po4 = a_h * a_h * a_po4 / (k2 * k3) / g1
    h3po4 = a_h**3 * a_po4 / (k1 * k2 * k3)
    return float(np.log10(po4 + hpo4 + h2po4 + h3po4))


@pytest.fixture(scope="module")
def equilibrium_model():
    return aquakin.load_model("precipitation_metal_phosphate_equilibrium")


@pytest.fixture(scope="module")
def bounded_model():
    return aquakin.load_model("precipitation_metal_phosphate_bounded")


def _start(model):
    return model.concentrations({"S_Fe3": FE_TOTAL, "S_PO4": P_TOTAL, "S_Al": 0.0})


def _on_the_line(model, C, ph):
    """Dissolved P of state ``C`` as log10 mol/L, after checking both solids are present."""
    species = list(model.species)
    assert float(C[species.index("X_FePO4")]) > 1e-3, f"pH {ph}: no strengite"
    assert float(C[species.index("X_FeOH3")]) > 1e-3, f"pH {ph}: no Fe(OH)3"
    return float(np.log10(C[species.index("S_PO4")] * 1e-3))


@pytest.mark.parametrize("ph", PH_VALUES)
def test_equilibrium_model_on_the_coexistence_line(equilibrium_model, ph):
    """``precipitation_equilibrium`` gives the closed-form dissolved P at pH 4-7."""
    conditions = equilibrium_model.default_conditions().with_(pH=ph, T=T_25C)
    C = jnp.ravel(equilibrium_model.precipitation_equilibrium(_start(equilibrium_model), conditions))
    assert _on_the_line(equilibrium_model, C, ph) == pytest.approx(
        coexistence_log10_p(ph), abs=LOG_P_TOLERANCE
    )


# The kinetic power-law model approaches the line slowly near saturation: its
# driver goes as sigma^2, so the residual decays algebraically, not
# exponentially (at pH 7 it is still 0.014 log short at 30 days and 0.001 at
# 300). It runs 300 days; the bounded driver is on the line within 5.
@pytest.mark.parametrize(
    ("which", "days"), [("metal_phosphate", 300.0), ("bounded_model", 5.0)]
)
@pytest.mark.parametrize("ph", (5.0, 7.0))
def test_dynamic_models_relax_onto_the_coexistence_line(request, which, days, ph):
    """A batch solve of the kinetic and bounded models ends on the closed-form line."""
    model = request.getfixturevalue(which)
    reactor = aquakin.BatchReactor(model, model.default_conditions().with_(pH=ph, T=T_25C))
    C = reactor.solve(_start(model), (0.0, days)).C[-1]
    assert _on_the_line(model, C, ph) == pytest.approx(
        coexistence_log10_p(ph), abs=LOG_P_TOLERANCE
    )
