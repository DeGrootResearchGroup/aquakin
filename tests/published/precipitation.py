"""Mineral precipitation as published by Kazadi Mbamba et al., in plain NumPy.

- **2015a**: Water Research 68, 342-353: Eq. 3 (activities), Eq. 6 (saturation
  index), Eqs 7 and 8 (rate law and supersaturation), calcite's Ksp and fitted
  rate constant (Fig. 1).
- **2015b**: Water Research 85, 359-370: Eqs 1 and 2, Table 1 (minerals, orders
  and solubility products).
- **2019**: Water Research 155, 12-25: ferric phosphate follows the same
  rate law ("using supersaturation as the chemical driving force ... Kazadi
  Mbamba et al., 2015a; b"); it prints no solubility product or rate
  constant.

The ferric and aluminium solubility products are Table 3.3 of Batstone &
Flores-Alsina (2022), Generalised Physicochemical Model (PCM) for Wastewater
Processes, IWA Publishing, which also gives the Davies equation (Table 2.3).

Read from the PDFs' text layers and Table 1 of 2015b from the page image,
before the model files were opened. (Their entries in the user docs had been
read, which name a few of the constants.)

How the printed equations are read:

- **The rate below saturation.** r = k X sigma^n with an even n is positive for
  sigma < 0 too, so it would precipitate an undersaturated mineral, while both
  papers let one dissolve (2015a, below Eq. 6). The magnitude keeps the power
  and the sign follows sigma.
- **CCM's K_sp** (2015b, Table 1) prints K_sp,DCPD in the rate; its own row
  gives 7.144.
- **k's unit** is per minute under 2015b's Table 1 and per hour in its Eq. 1,
  text and Table 3; 2015a's calcite constant is per minute.
"""

import numpy as np

#: ``{mineral: (ions and their numbers in the ion activity product, order n,
#: pKsp)}``. Calcite: 2015a; struvite: 2015b Table 1; the metals: Batstone &
#: Flores-Alsina (2022) Table 3.3, with the general rate law's n = 2 ("equal
#: to 3 for struvite and equal to 2 for other minerals").
MINERALS = {
    "calcite": ({"Ca": 1, "CO3": 1}, 2, 8.48),
    "struvite": ({"Mg": 1, "NH4": 1, "PO4": 1}, 3, 13.26),
    "ferric_phosphate_crystalline": ({"Fe": 1, "PO4": 1}, 2, 26.4),
    "ferric_phosphate_amorphous": ({"Fe": 1, "PO4": 1}, 2, 21.8),
    "ferric_hydroxide": ({"Fe": 1, "OH": 3}, 2, 37.4),
    "aluminium_phosphate": ({"Al": 1, "PO4": 1}, 2, 21.0),
    "aluminium_hydroxide": ({"Al": 1, "OH": 3}, 2, 32.9),
}

#: Charges of the free ions.
CHARGE = {"Ca": 2, "CO3": -2, "Mg": 2, "NH4": 1, "PO4": -3, "Fe": 3, "Al": 3, "OH": -1}

#: 2015a's fitted calcite constant, per minute.
K_CALCITE_PER_MIN = 0.0025


def davies(z, I, A=0.5):
    """Davies activity coefficient (PCM Table 2.3): log10 g = -A z^2
    (sqrt(I) / (1 + sqrt(I)) - 0.3 I), with "A about 0.5 for water"."""
    root = np.sqrt(I)
    return 10.0 ** (-A * z**2 * (root / (1 + root) - 0.3 * I))


def ion_activity_product(mineral, activity: dict) -> float:
    """IAP: the product of the ions' activities (mol/L), each to its number."""
    ions, _, _ = MINERALS[mineral]
    return float(np.prod([activity[ion] ** nu for ion, nu in ions.items()]))


def saturation_index(mineral, activity: dict, pKsp=None) -> float:
    """2015a Eq. 6: SI = log10(IAP / Ksp)."""
    pKsp = MINERALS[mineral][2] if pKsp is None else pKsp
    return float(np.log10(ion_activity_product(mineral, activity)) + pKsp)


def supersaturation(mineral, activity: dict, pKsp=None) -> float:
    """2015a Eq. 8, 2015b Eq. 2: sigma = (IAP / Ksp)^(1/nu) - 1, nu the number
    of ions in the formula."""
    ions, _, _ = MINERALS[mineral]
    return float(10.0 ** (saturation_index(mineral, activity, pKsp) / sum(ions.values())) - 1.0)


def rate(mineral, k, X, activity: dict, pKsp=None, n=None) -> float:
    """2015a Eq. 7, 2015b Eq. 1: r = k X sigma^n (mol/L per ``k``'s time),
    negative (dissolution) below saturation."""
    sigma = supersaturation(mineral, activity, pKsp)
    n = MINERALS[mineral][1] if n is None else n
    return float(k * X * np.sign(sigma) * np.abs(sigma) ** n)
