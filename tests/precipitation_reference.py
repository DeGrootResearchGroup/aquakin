"""The strengite-Fe(OH)3 coexistence line in closed form, from published constants.

With more ferric than phosphate, strengite (FePO4) and ferric hydroxide
(Fe(OH)3) coexist at equilibrium. Both solubility products then hold at once,
so the free ferric cancels and the phosphate activity depends on pH alone:

    a_PO4 = Ksp_FePO4 / a_Fe = Ksp_FePO4 * a_OH^3 / Ksp_FeOH3
          = Ksp_FePO4 * Kw^3 / (Ksp_FeOH3 * a_H^3).

The dissolved total follows from the phosphoric-acid speciation and the Davies
activity coefficients at the solution's ionic strength, at 25 degC.

The constants and their sources:

- strengite pKsp 26.4: Batstone & Flores-Alsina (2022, Table 3.3, p. 32) and
  Hauduc et al. (2015, Appendix table, from Smith et al. 2008 at I = 0.02 M);
- Fe(OH)3 pKsp 38.8: the value the shipped models cite to Lindsay (1979), which
  is not held. Batstone & Flores-Alsina (2022, Table 3.3) give 37.4, which would
  put the line 1.4 log units lower; so a check against this line is close to a
  tautology for the two solubility products;
- the phosphoric-acid pK 2.148, 7.198, 12.375 and pKw 13.997: the NIST values at
  25 degC tabulated by Hauduc et al. (2015, Appendix table);
- I = 0.02 M: the shipped models' background, and Smith et al.'s conditions.

References
----------
Batstone, D. & Flores-Alsina, X. (2022). The PCM report. IWA Publishing.
doi:10.2166/9781780409832
Hauduc, H., Takacs, I., Smith, S., Szabo, A., Murthy, S., Daigger, G.T. &
Sperandio, M. (2015). A dynamic physicochemical model for chemical phosphorus
removal. Water Research 73, 157-170.
"""

import numpy as np

T_25C = 298.15  # K

PKSP_FEPO4 = 26.4  # strengite: Batstone & Flores-Alsina 2022 Table 3.3; Hauduc 2015
PKSP_FEOH3 = 38.8  # the models' value (Lindsay 1979, not held); see the docstring
PK_H3PO4, PK_H2PO4, PK_HPO4 = 2.148, 7.198, 12.375  # Hauduc 2015, Appendix (NIST)
PK_W = 13.997  # Hauduc 2015, Appendix (NIST)
DAVIES_A_25C = 0.509  # Debye-Hueckel A for water at 25 degC
IONIC_STRENGTH = 0.02  # mol/L


def log10_gamma(z):
    """Davies ``log10`` activity coefficient of an ion of charge ``z`` at ``IONIC_STRENGTH``."""
    s = np.sqrt(IONIC_STRENGTH)
    return -DAVIES_A_25C * z * z * (s / (1.0 + s) - 0.3 * IONIC_STRENGTH)


def coexistence_log10_p(ph):
    """log10 of total dissolved P (mol/L) on the strengite-Fe(OH)3 line at ``ph``."""
    a_h = 10.0**-ph
    log_a_po4 = -PKSP_FEPO4 + 3.0 * (-PK_W) + PKSP_FEOH3 + 3.0 * ph
    a_po4 = 10.0**log_a_po4
    k1, k2, k3 = 10.0**-PK_H3PO4, 10.0**-PK_H2PO4, 10.0**-PK_HPO4
    g1, g2, g3 = (10.0 ** log10_gamma(z) for z in (1, 2, 3))
    # Each acid form from mass action in activities, converted to concentration.
    po4 = a_po4 / g3
    hpo4 = a_h * a_po4 / k3 / g2
    h2po4 = a_h * a_h * a_po4 / (k2 * k3) / g1
    h3po4 = a_h**3 * a_po4 / (k1 * k2 * k3)
    return float(np.log10(po4 + hpo4 + h2po4 + h3po4))
