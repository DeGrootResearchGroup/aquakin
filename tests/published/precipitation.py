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
Flores-Alsina (2022), the PCM report, IWA Publishing,
doi:10.2166/9781780409832, which also gives the Davies equation (Table 2.3).

The acid-base constants at 25 degC are the ones the held papers print: carbonate,
the PCM's Table 2.1; water, its Eq. 2.6; phosphate, Table 1 of Ohlinger et al. (1998),
Water Research 32(12), 3607-3614, whose struvite constant 2015b uses; ammonia,
2015b section 2.5. The Kazadi Mbamba papers take theirs from Visual MINTEQ
without printing them, nor the enthalpies of their van't Hoff corrections.

The ion pairs of 2015a (section 2.5.1: mass action for each pair, Eqs 2 and 3,
and a balance for each total, Eq. 4) take the constants held papers print: the
calcium ones, Table D.2 of Hauduc et al. (2015), Water Research 73, 157-170; the
magnesium ones, Ohlinger's Table 1. 2015a also pairs magnesium with carbonate
and has sodium and potassium pairs, for which no held paper prints a constant.
(The pairing was added after the model files had been read.)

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
- **Water's constant** is 10^-14 (PCM Eqs 2.6 and 2.16); the PCM's Table 2.1
  prints 14.18.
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


#: pKa at 25 degC, acid by acid: each system from its most protonated form.
PKA_25 = {
    "carbonate": (16.68 - 10.33, 10.33),  # PCM Table 2.1: log K 16.68 and 10.33 from CO3--
    "phosphate": (2.15, 7.20, 12.35),
    "ammonia": (9.244,),
    "water": (14.0,),
}
#: The charge of each system's most protonated form.
TOP_CHARGE = {"carbonate": 0, "phosphate": 0, "ammonia": 1}


def debye_huckel_A(T_celsius=25.0, dielectric=78.3, coefficient=1.82e6):
    """PCM Table 2.3, footnote: A = 1.82e6 (eps T)^(-3/2), eps = 78.3."""
    return coefficient * (dielectric * (273.15 + T_celsius)) ** -1.5


def free_ion_activity(system, charge, total, pH, I, A, pKa=None) -> float:
    """The activity (mol/L) of a system's ion of ``charge`` for a ``total``
    concentration: mass action in activities (2015a Eq. 2), the balance over
    the system's forms in concentrations (Eqs 3 and 4)."""
    pKs = PKA_25[system] if pKa is None else pKa[system]
    activities = {TOP_CHARGE[system]: 1.0}  # relative to the most protonated form
    a, z = 1.0, TOP_CHARGE[system]
    for pK in pKs:
        a, z = a * 10.0 ** (pH - pK), z - 1
        activities[z] = a
    per_total = sum(a / davies(z, I, A) for z, a in activities.items())
    return total * activities[charge] / per_total


def davies(z, I, A=0.5):
    """Davies activity coefficient (PCM Table 2.3): log10 g = -A z^2
    (sqrt(I) / (1 + sqrt(I)) - 0.3 I)."""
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


#: log10 of the formation constant at 25 degC and the pair's partner ion:
#: Hauduc et al. (2015) Table D.2 (calcium), Ohlinger et al. (1998) Table 1
#: (magnesium).
ION_PAIRS = {
    ("Ca", "carbonate", -2): 3.2, ("Ca", "carbonate", -1): 1.27, ("Ca", None, -1): 1.3,
    ("Ca", "phosphate", -2): 2.66, ("Ca", "phosphate", -1): 1.35, ("Ca", "phosphate", -3): 6.46,
    ("Mg", "phosphate", -3): 4.80, ("Mg", "phosphate", -2): 2.91, ("Mg", "phosphate", -1): 0.45,
    ("Mg", None, -1): 2.56,
}


def pair_ions(totals, pH, I, A, pKa=None):
    """The part of each total no pair holds, and the pairs' concentrations.

    ``totals`` (mol/L) has the cations "Ca" and "Mg" and the ligand systems
    "carbonate" and "phosphate". Each pair is ``g_p [p] = K a_M a_L``; each
    balance is solved for its own total in turn until none moves.

    Returns
    -------
    (dict, dict)
        ``{component: unpaired mol/L}`` and ``{pair: mol/L}``.
    """
    free = dict(totals)
    hydroxide = 10.0 ** (pH - PKA_25["water"][0])

    def concentrations():
        out = {}
        for (cation, system, z), log_K in ION_PAIRS.items():
            a_M = free[cation] * davies(2, I, A)
            a_L = hydroxide if system is None else free_ion_activity(
                system, z, free[system], pH, I, A, pKa)
            out[cation, system, z] = 10.0**log_K * a_M * a_L / davies(2 + z, I, A)
        return out

    for _ in range(2000):
        before = dict(free)
        for name, total in totals.items():
            held = sum(c for pair, c in concentrations().items() if name in pair)
            free[name] *= total / (free[name] + held)
        if all(abs(free[n] - before[n]) <= 1e-15 * totals[n] for n in totals):
            return free, concentrations()
    raise RuntimeError("the ion pairs did not converge")
