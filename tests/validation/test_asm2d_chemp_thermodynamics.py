"""Validation: ``asm2d_chemp``'s precipitation thermodynamics on the
strengite-Fe(OH)3 coexistence line.

``asm2d_chemp`` precipitates dosed ferric as strengite (FePO4) and ferric
hydroxide (Fe(OH)3), the two minerals of the metal-phosphate models, with the
same solubility products, Davies activities and 0.02 M ionic-strength offset.
Where both solids are present the free ferric cancels from their two
solubility products, and the dissolved phosphate depends on pH alone; the shared
closed form (``tests/precipitation_reference.py``) gives that line at 25 degC
from published constants. A state on the line, with the free ferric of the
Fe(OH)3 solubility, must be saturated in both minerals: the model's saturation
indices, the quantities its precipitation rates are driven by, must both be
zero there. No solve is involved, so ASM2d's biology plays no part. This checks
the model's phosphate speciation, activity corrections, water constant and the
g P/m3 to mol/L conversion of its phosphate (``molar_mass`` 31000).

The tolerance, 0.07 in SI, is the shift the model's own acid constants (pK1
2.16, pK2 7.21, pK3 12.32, pKw 14.0) give against the published ones the line
uses: 0.052-0.058 in log P at pH 4-7, which splits here into +0.040 to +0.045
for strengite and -0.012 for Fe(OH)3 (three times the 0.003 in pKw, and the
activity of the model's own dissolved ions).

What this does and does not validate. It is **close to a tautology for the two
solubility products**, which the closed form shares with the model:
strengite's pKsp 26.4 agrees with the held sources (Batstone & Flores-Alsina
2022, Table 3.3, p. 32; Hauduc et al. 2015, Appendix table, from Smith et al.
2008 at I = 0.02 M), and Fe(OH)3's 37.4 is Batstone & Flores-Alsina's (2022,
Table 3.3). It does not validate
chemical phosphorus removal: measured residual phosphate at neutral pH is set
by adsorption onto hydrous ferric oxide, which the model does not have (see the
model catalogue).

References
----------
Batstone, D. & Flores-Alsina, X. (2022). The PCM report. IWA Publishing.
doi:10.2166/9781780409832
Hauduc, H., Takacs, I., Smith, S., Szabo, A., Murthy, S., Daigger, G.T. &
Sperandio, M. (2015). A dynamic physicochemical model for chemical phosphorus
removal. Water Research 73, 157-170.
"""

import jax.numpy as jnp
import pytest

from tests.precipitation_reference import (
    PK_W,
    PKSP_FEOH3,
    T_25C,
    coexistence_log10_p,
    log10_gamma,
)

pytestmark = pytest.mark.validation

#: g P/m3 per mol P/L: the ``molar_mass`` of asm2d_chemp's SPO4.
SPO4_PER_MOL_PER_L = 31000.0
#: The model's acid constants against the published ones (module docstring).
SI_TOLERANCE = 0.07


def coexistence_state(model, ph):
    """The state on the coexistence line at ``ph``: its dissolved phosphate
    from the closed form, its free ferric from the Fe(OH)3 solubility."""
    log_a_oh = ph - PK_W
    a_fe = 10.0 ** (-PKSP_FEOH3 - 3.0 * log_a_oh)
    fe_mol_per_m3 = a_fe / 10.0 ** log10_gamma(3) * 1e3
    return model.concentrations(
        {
            **dict.fromkeys(model.species, 0.0),
            "S_Fe3": fe_mol_per_m3,
            "SPO4": 10.0 ** coexistence_log10_p(ph) * SPO4_PER_MOL_PER_L,
        }
    )


def saturation_indices(model, ph):
    """The strengite and Fe(OH)3 saturation indices of ``coexistence_state``
    at ``ph`` and 25 degC."""
    conditions = {"T": jnp.asarray([T_25C]), "pH": jnp.asarray([ph])}
    derived = model.derived_condition_fn(coexistence_state(model, ph), model.default_parameters(), conditions, 0)
    return float(derived["SI_FePO4"]), float(derived["SI_FeOH3"])


@pytest.mark.validates(
    "asm2d_chemp",
    source="the strengite and Fe(OH)3 solubility products the module cites",
    against="closed_form",
    parameters="shipped",
)
@pytest.mark.parametrize("ph", (4.0, 5.0, 6.0, 7.0))
def test_both_minerals_are_saturated_on_the_coexistence_line(asm2d_chemp, ph):
    """On the published line the strengite and Fe(OH)3 saturation indices are
    both within 0.07 of zero (pH 4-7, 25 degC)."""
    si_fepo4, si_feoh3 = saturation_indices(asm2d_chemp, ph)
    assert si_fepo4 == pytest.approx(0.0, abs=SI_TOLERANCE)
    assert si_feoh3 == pytest.approx(0.0, abs=SI_TOLERANCE)
