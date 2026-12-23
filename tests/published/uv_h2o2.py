"""UV/H2O2 oxidation with radical and carbonate reactions as published, in
plain NumPy.

Transcribed from Liao & Gurol (1995), Environmental Science & Technology
29(12), 3007-3014: reactions 1-12 (pp. 3008-3009), Eqs 20-23 (rates) and Table 1
(rate constants and pKa values), read from page images before the model file
was opened. (The model's entry in the user docs, which names its sources, had
been read.)

Its hydroxyl constants are checked against their source, Buxton et al. (1988),
J. Phys. Chem. Ref. Data 17(2), 513-886, Table 8 (entries 18, 19, 159 and 160).
Audenaert et al. (2011), Chem. Eng. J. 171, 113-126, Table 3, is a second
published list of the constants of the same reactions.

How the printed equations are read:

- **The pH-dependent constants** are printed as sums, k2 = 2.7e7 + 7.5e9 x
  10^(pH - 11.8): the ion's constant times its ratio to the undissociated form.
  They multiply [H2O2] and [HCO3-] themselves, not the totals.
- **Reactions 4 and 5** make half an H2O2 per radical: the radicals are lost at
  k_4,5 S^2 and H2O2 returns at k_4,5 S^2 / 2 (Eq. 21), with S = [HO2] + [O2-] and
  k_4,5 = (k4 + 2 k5 10^(pH-4.8)) (1 + 10^(pH-4.8))^-2 (Eq. 23). Reaction 4 so
  removes k4 [HO2]^2 of radicals. Audenaert et al. (2011, Table 2) write it as
  two radicals at k [HO2]^2, twice as much for nearly the same constant:
  ``two_radicals_at_k4``.
- **Reaction 10** is of the ions CO3.- and O2.-, and the paper writes no rate
  for it. O2.- is S's part by pKa 4.8; the carbonate radical is taken whole, as
  reaction 8's pKa of 7.9 is not used in any printed rate.
"""

import numpy as np

SPECIES = ("H2O2", "OH", "M", "HO2_T", "CO3_rad")

PROCESSES = (
    "photolysis",  # 1: H2O2 + hv -> 2 OH
    "OH_H2O2",  # 2: OH + H2O2/HO2- -> HO2/O2-
    "HO2_H2O2",  # 3: HO2 + H2O2 -> OH + H2O + O2
    "disproportionation",  # 4 and 5
    "OH_carbonate",  # 7: OH + HCO3-/CO3-- -> HCO3./CO3.-
    "CO3_H2O2",  # 9: HCO3./CO3.- + H2O2/HO2- -> HO2/O2- + HCO3-/CO3--
    "CO3_O2",  # 10: CO3.- + O2.- -> CO3-- + O2
    "OH_M",  # 11: M + OH -> M_oxi
)

#: Table 1, M^-1 s^-1.
CONSTANTS = {
    "k2_H2O2": 2.7e7, "k2_HO2": 7.5e9, "k3": 3.7, "k4": 8.3e5, "k5": 9.7e7,
    "k7_HCO3": 8.5e6, "k7_CO3": 3.9e8, "k9_H2O2": 4.3e5, "k9_HO2": 3.0e7, "k10": 6.5e8,
    "kM": 3.0e9,
}
#: Table 1's footnote and reactions 6 and 8.
PKA = {"H2O2": 11.8, "H2CO3": 6.3, "HCO3": 10.3, "HO2": 4.8}

#: Buxton et al. (1988) Table 8, by entry.
BUXTON = {"k2_H2O2": 2.7e7, "k2_HO2": 7.5e9, "k7_HCO3": 8.5e6, "k7_CO3": 3.9e8}

#: Audenaert et al. (2011) Table 3, for the reactions above (its k1, k2, k13,
#: k12, k17, k15, k5, k6 and k11) and its equilibrium constants.
AUDENAERT = {"k2_H2O2": 2.7e7, "k2_HO2": 7.5e9, "k4": 8.6e5, "k5": 9.7e7, "k7_HCO3": 8.5e6,
             "k7_CO3": 3.9e8, "k9_H2O2": 8e5, "k9_HO2": 3e7, "k10": 6.5e8}
AUDENAERT_PKA = {"H2O2": 11.6, "H2CO3": 6.3, "HCO3": 10.3, "HO2": 4.8}

STOICHIOMETRY = {
    "photolysis": {"H2O2": -1.0, "OH": 2.0},
    "OH_H2O2": {"OH": -1.0, "H2O2": -1.0, "HO2_T": 1.0},
    "HO2_H2O2": {"HO2_T": -1.0, "H2O2": -1.0, "OH": 1.0},
    "disproportionation": {"HO2_T": -1.0, "H2O2": 0.5},
    "OH_carbonate": {"OH": -1.0, "CO3_rad": 1.0},
    "CO3_H2O2": {"CO3_rad": -1.0, "H2O2": -1.0, "HO2_T": 1.0},
    "CO3_O2": {"CO3_rad": -1.0, "HO2_T": -1.0},
    "OH_M": {"OH": -1.0, "M": -1.0},
}


def bicarbonate(C_T, pH, pKa=None) -> float:
    """[HCO3-] of the total carbonate C_T."""
    p = pKa or PKA
    return C_T / (1.0 + 10.0 ** (p["H2CO3"] - pH) + 10.0 ** (pH - p["HCO3"]))


def rates(c, pH, C_T, k1, constants=None, pKa=None, peroxide_total=False,
          two_radicals_at_k4=False, independent_carbonate_splits=False) -> dict:
    """The process rates (M s^-1), ``k1`` (s^-1) being Eq. 22's photolysis
    constant 2.303 Phi_p eps b I_0.

    ``peroxide_total`` reads ``c["H2O2"]`` as [H2O2] + [HO2-] and takes the
    undissociated part of it in reactions 2, 3 and 9. ``independent_carbonate_
    splits`` takes [HCO3-] as C_T times the product of the two acid-base
    splits, which leaves out H2CO3 and CO3-- meeting in one balance.
    """
    k, p = {**CONSTANTS, **(constants or {})}, pKa or PKA
    HO2_ratio = 10.0 ** (pH - p["H2O2"])  # [HO2-] / [H2O2]
    O2_ratio = 10.0 ** (pH - p["HO2"])  # [O2.-] / [HO2]
    peroxide = c["H2O2"] / (1.0 + HO2_ratio) if peroxide_total else c["H2O2"]
    S = c["HO2_T"]
    k4 = k["k4"] * (2.0 if two_radicals_at_k4 else 1.0)
    k45 = (k4 + 2.0 * k["k5"] * O2_ratio) / (1.0 + O2_ratio) ** 2
    HCO3 = bicarbonate(C_T, pH, p)
    if independent_carbonate_splits:
        HCO3 = C_T / ((1.0 + 10.0 ** (p["H2CO3"] - pH)) * (1.0 + 10.0 ** (pH - p["HCO3"])))
    return {
        "photolysis": k1 * c["H2O2"],
        "OH_H2O2": (k["k2_H2O2"] + k["k2_HO2"] * HO2_ratio) * c["OH"] * peroxide,
        "HO2_H2O2": k["k3"] * S / (1.0 + O2_ratio) * peroxide,
        "disproportionation": k45 * S**2,
        "OH_carbonate": (k["k7_HCO3"] + k["k7_CO3"] * 10.0 ** (pH - p["HCO3"])) * c["OH"] * HCO3,
        "CO3_H2O2": (k["k9_H2O2"] + k["k9_HO2"] * HO2_ratio) * c["CO3_rad"] * peroxide,
        "CO3_O2": k["k10"] * c["CO3_rad"] * S * O2_ratio / (1.0 + O2_ratio),
        "OH_M": k["kM"] * c["OH"] * c["M"],
    }


def dcdt(r: dict) -> np.ndarray:
    """Each of :data:`SPECIES`' net rate from the process rates ``r``."""
    return np.array([
        sum(STOICHIOMETRY[p].get(s, 0.0) * r[p] for p in PROCESSES) for s in SPECIES
    ])
