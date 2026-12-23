"""Activated Sludge Model No. 2d as published, in plain NumPy.

Transcribed from Henze et al. (2000), Activated Sludge Models ASM1, ASM2,
ASM2d and ASM3, IWA Scientific and Technical Report 9, pp. 83-94: Table 3.1
(conservation factors), Tables 3.2 to 3.6 (process matrix), Table 3.7 (rate
equations), Table 4.2 (stoichiometric coefficients) and Table 4.3 (kinetic
parameters at 20 and 10 degC). The same tables are in Henze et al. (1999),
Water Science and Technology 39(1), 165-182. Read from the PDF's text layer
and checked against page images, before the model file was opened.

The typing errors Hauduc et al. (2010) list (their Table 4) are corrected:

- processes 6 and 7 switch on nitrate, S_NO3 / (K_NO3 + S_NO3) (printed
  K_NO3 / (K_NO3 + S_NO3));
- process 7 gains (1 - Y_H) / (2.86 Y_H) of S_N2 (printed with a minus sign);
- process 8, fermentation, saturates with K_fe (printed K_F);
- process 11's inhibition by stored poly-phosphate is with K_IPP (printed
  K_PP);
- processes 13 and 14 take up 1 / Y_PAO of X_PHA (printed 1 / Y_H).

How the rest is read:

- **Open coefficients** (S_O2, S_NH4, S_PO4, S_ALK, S_NO3 and X_TSS where the
  tables leave them to "conservation") close Table 3.1's balances. The
  nitrogen coefficients so close with 40/14 and 64/14, which Tables 3.3 and
  3.5 print as 2.86 and 4.57. Table 4.4's worked matrix checks the result.
- **Processes 12 and 14** are printed as processes 11 and 13 times eta_NO3
  K_O2/S_O2 S_NO3/(K_NO3 + S_NO3): the oxygen switch becomes K_O2/(K_O2 + S_O2).
- **Between and beyond 10 and 20 degC** a rate follows k(T) = k(20)
  theta^(T - 20) through Table 4.3's two values; the report prints the values
  only.
- **One symbol, one constant per organism group.** Table 4.3 lists K_O2, K_NO3
  and the rest separately under hydrolysis, heterotrophs, PAO, nitrifiers and
  precipitation; a suffix (_h, _H, _P, _A, _pre) tells them apart.
"""

import numpy as np

from tests.published_rhs import balanced_matrix
from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = (
    "S_O2", "S_F", "S_A", "S_NH4", "S_NO3", "S_PO4", "S_I", "S_ALK", "S_N2",
    "X_I", "X_S", "X_H", "X_PAO", "X_PP", "X_PHA", "X_AUT", "X_TSS", "X_MeOH", "X_MeP",
)

PROCESSES = (
    "aerobic_hydrolysis", "anoxic_hydrolysis", "anaerobic_hydrolysis",
    "aerobic_growth_SF", "aerobic_growth_SA", "anoxic_growth_SF", "anoxic_growth_SA",
    "fermentation", "lysis_H",
    "storage_PHA", "aerobic_storage_PP", "anoxic_storage_PP", "aerobic_growth_PAO",
    "anoxic_growth_PAO", "lysis_PAO", "lysis_PP", "lysis_PHA",
    "growth_AUT", "lysis_AUT", "precipitation", "redissolution",
)

#: Table 4.3's temperature-dependent constants, at 20 and at 10 degC, per day.
RATES_20_10 = {
    "K_h": (3.00, 2.00), "mu_H": (6.00, 3.00), "q_fe": (3.00, 1.50), "b_H": (0.40, 0.20),
    "q_PHA": (3.00, 2.00), "q_PP": (1.50, 1.00), "mu_PAO": (1.00, 0.67), "b_PAO": (0.20, 0.10),
    "b_PP": (0.20, 0.10), "b_PHA": (0.20, 0.10), "mu_AUT": (1.00, 0.35), "b_AUT": (0.15, 0.05),
    "k_PRE": (1.00, 1.00), "k_RED": (0.60, 0.60),
}

#: Table 4.3's other constants, the same at both temperatures.
CONSTANTS = {
    "eta_NO3_h": 0.60, "eta_fe": 0.40, "K_O2_h": 0.20, "K_NO3_h": 0.50, "K_X": 0.10,
    "eta_NO3_H": 0.80, "K_O2_H": 0.20, "K_F": 4.00, "K_fe": 4.00, "K_A_H": 4.00, "K_NO3_H": 0.50,
    "K_NH4_H": 0.05, "K_P_H": 0.01, "K_ALK_H": 0.10,
    "eta_NO3_P": 0.60, "K_O2_P": 0.20, "K_NO3_P": 0.50, "K_A_P": 4.00, "K_NH4_P": 0.05,
    "K_PS": 0.20, "K_P_P": 0.01, "K_ALK_P": 0.10, "K_PP": 0.01, "K_MAX": 0.34, "K_IPP": 0.02,
    "K_PHA": 0.01,
    "K_O2_A": 0.50, "K_NH4_A": 1.00, "K_ALK_A": 0.50, "K_P_A": 0.01,
    "K_ALK_pre": 0.50,
}

#: Table 4.2, and Table 3.1's absolute TSS factors of X_PP and X_PHA.
STOICHIOMETRIC = {
    "i_N_SI": 0.01, "i_N_SF": 0.03, "i_N_XI": 0.02, "i_N_XS": 0.04, "i_N_BM": 0.07,
    "i_P_SI": 0.00, "i_P_SF": 0.01, "i_P_XI": 0.01, "i_P_XS": 0.01, "i_P_BM": 0.02,
    "i_TSS_XI": 0.75, "i_TSS_XS": 0.75, "i_TSS_BM": 0.90, "i_TSS_PP": 3.23, "i_TSS_PHA": 0.60,
    "f_SI": 0.0, "Y_H": 0.625, "f_XI_H": 0.10,
    "Y_PAO": 0.625, "Y_PO4": 0.40, "Y_PHA": 0.20, "f_XI_P": 0.10,
    "Y_A": 0.24, "f_XI_A": 0.10,
}


def _with(table: dict, scale, shared) -> dict:
    """``table`` with the ``scale`` factors applied, then each ``shared``
    ``{constant: other}`` given the value of the other."""
    k = {name: value * (scale or {}).get(name, 1.0) for name, value in table.items()}
    for name, other in (shared or {}).items():
        if name in k:
            k[name] = k[other]
    return k


def kinetic_constants(T_celsius, scale=None, shared=None, theta=None) -> dict:
    """Table 4.3 at ``T_celsius``; ``theta`` ``{constant: value}`` replaces the
    temperature factor its two values give."""
    rates_T = {
        name: k20 * (theta or {}).get(name, (k20 / k10) ** 0.1) ** (T_celsius - 20.0)
        for name, (k20, k10) in RATES_20_10.items()
    }
    return _with({**rates_T, **CONSTANTS}, scale, shared)


def stoichiometry(scale=None, shared=None, exact_metal=False, **_) -> np.ndarray:
    """Tables 3.2 to 3.6, with the open coefficients closing Table 3.1.

    ``exact_metal`` takes the ferric hydroxide and phosphate per g P from their
    molar masses (106.8 and 150.8 g/mol) where Table 3.6 prints 3.45 and 4.87.
    """
    MeOH, MeP = (106.8 / 31, 150.8 / 31) if exact_metal else (3.45, 4.87)
    p = _with(STOICHIOMETRIC, scale, shared)
    YH, YP, YA = p["Y_H"], p["Y_PAO"], p["Y_A"]
    biomass = ("X_H", "X_PAO", "X_AUT")
    rows = {
        "COD": {"S_O2": -1.0, "S_F": 1.0, "S_A": 1.0, "S_NO3": -64 / 14, "S_I": 1.0,
                "S_N2": -24 / 14, "X_I": 1.0, "X_S": 1.0, "X_PHA": 1.0, **dict.fromkeys(biomass, 1.0)},
        "N": {"S_F": p["i_N_SF"], "S_NH4": 1.0, "S_NO3": 1.0, "S_I": p["i_N_SI"], "S_N2": 1.0,
              "X_I": p["i_N_XI"], "X_S": p["i_N_XS"], **dict.fromkeys(biomass, p["i_N_BM"])},
        "P": {"S_F": p["i_P_SF"], "S_PO4": 1.0, "S_I": p["i_P_SI"], "X_I": p["i_P_XI"],
              "X_S": p["i_P_XS"], "X_PP": 1.0, **dict.fromkeys(biomass, p["i_P_BM"])},
        "charge": {"S_A": -1 / 64, "S_NH4": 1 / 14, "S_NO3": -1 / 14, "S_PO4": -1.5 / 31,
                   "S_ALK": -1.0, "X_PP": -1 / 31},
    }
    tss = {"X_I": p["i_TSS_XI"], "X_S": p["i_TSS_XS"], "X_PP": p["i_TSS_PP"],
           "X_PHA": p["i_TSS_PHA"], "X_MeOH": 1.0, "X_MeP": 1.0,
           **dict.fromkeys(biomass, p["i_TSS_BM"])}
    hydrolysis = {"S_F": 1 - p["f_SI"], "S_I": p["f_SI"], "X_S": -1.0}

    def lysis(organism, f_XI):
        return {"X_I": f_XI, "X_S": 1 - f_XI, organism: -1.0}

    given = {
        **dict.fromkeys(PROCESSES[:3], hydrolysis),
        "aerobic_growth_SF": {"S_F": -1 / YH, "X_H": 1.0},
        "aerobic_growth_SA": {"S_A": -1 / YH, "X_H": 1.0},
        "anoxic_growth_SF": {"S_F": -1 / YH, "X_H": 1.0},
        "anoxic_growth_SA": {"S_A": -1 / YH, "X_H": 1.0},
        "fermentation": {"S_F": -1.0, "S_A": 1.0},
        "lysis_H": lysis("X_H", p["f_XI_H"]),
        "storage_PHA": {"S_A": -1.0, "X_PP": -p["Y_PO4"], "X_PHA": 1.0},
        "aerobic_storage_PP": {"X_PP": 1.0, "X_PHA": -p["Y_PHA"]},
        "anoxic_storage_PP": {"X_PP": 1.0, "X_PHA": -p["Y_PHA"]},
        "aerobic_growth_PAO": {"X_PAO": 1.0, "X_PHA": -1 / YP},
        "anoxic_growth_PAO": {"X_PAO": 1.0, "X_PHA": -1 / YP},
        "lysis_PAO": lysis("X_PAO", p["f_XI_P"]),
        "lysis_PP": {"X_PP": -1.0},
        "lysis_PHA": {"S_A": 1.0, "X_PHA": -1.0},
        "growth_AUT": {"S_NO3": 1 / YA, "X_AUT": 1.0},
        "lysis_AUT": lysis("X_AUT", p["f_XI_A"]),
        "precipitation": {"S_PO4": -1.0, "X_MeOH": -MeOH, "X_MeP": MeP},
        "redissolution": {"S_PO4": 1.0, "X_MeOH": MeOH, "X_MeP": -MeP},
    }
    nutrients = ("S_NH4", "S_PO4", "S_ALK")
    unknowns = dict.fromkeys(PROCESSES, nutrients)
    unknowns |= dict.fromkeys(("precipitation", "redissolution"), ("S_ALK",))
    for process in ("aerobic_growth_SF", "aerobic_growth_SA", "aerobic_storage_PP",
                    "aerobic_growth_PAO", "growth_AUT"):
        unknowns[process] = ("S_O2", *nutrients)
    for process in ("anoxic_growth_SF", "anoxic_growth_SA", "anoxic_storage_PP",
                    "anoxic_growth_PAO"):
        unknowns[process] = ("denitrified", *nutrients)
    balances = {
        "rows": rows,
        "solves": {"S_O2": "COD", "denitrified": "COD", "S_NH4": "N", "S_PO4": "P",
                   "S_ALK": "charge"},
        "pairs": {"denitrified": ("S_NO3", "S_N2")},
    }
    return balanced_matrix(SPECIES, PROCESSES, given, unknowns, balances,
                           observable={"species": "X_TSS", "content": tss})


def rates(c, T_celsius, scale=None, shared=None, theta=None, **_) -> np.ndarray:
    """Table 3.7's 21 process rates, with Hauduc's corrections."""
    k = kinetic_constants(T_celsius, scale, shared, theta)
    so, sf, sa, nh, no, po, alk = (c[s] for s in (
        "S_O2", "S_F", "S_A", "S_NH4", "S_NO3", "S_PO4", "S_ALK"))
    xh, xp, xa = c["X_H"], c["X_PAO"], c["X_AUT"]
    hyd = k["K_h"] * _m(c["X_S"] / xh, k["K_X"]) * xh
    grow_H = (k["mu_H"] * _m(nh, k["K_NH4_H"]) * _m(po, k["K_P_H"]) * _m(alk, k["K_ALK_H"]) * xh)
    on_f = _m(sf, k["K_F"]) * sf / (sf + sa)
    on_a = _m(sa, k["K_A_H"]) * sa / (sf + sa)
    aer_H = _m(so, k["K_O2_H"])
    anox_H = k["eta_NO3_H"] * _i(so, k["K_O2_H"]) * _m(no, k["K_NO3_H"])
    alk_P = _m(alk, k["K_ALK_P"])
    pha = _m(c["X_PHA"] / xp, k["K_PHA"])
    room = k["K_MAX"] - c["X_PP"] / xp
    aer_P = _m(so, k["K_O2_P"])
    anox_P = k["eta_NO3_P"] * _i(so, k["K_O2_P"]) * _m(no, k["K_NO3_P"])
    store_PP = k["q_PP"] * _m(po, k["K_PS"]) * alk_P * pha * room / (k["K_IPP"] + room) * xp
    grow_P = k["mu_PAO"] * _m(nh, k["K_NH4_P"]) * _m(po, k["K_P_P"]) * alk_P * pha * xp
    return np.array([
        hyd * _m(so, k["K_O2_h"]),
        hyd * k["eta_NO3_h"] * _i(so, k["K_O2_h"]) * _m(no, k["K_NO3_h"]),
        hyd * k["eta_fe"] * _i(so, k["K_O2_h"]) * _i(no, k["K_NO3_h"]),
        grow_H * on_f * aer_H,
        grow_H * on_a * aer_H,
        grow_H * on_f * anox_H,
        grow_H * on_a * anox_H,
        k["q_fe"] * _i(so, k["K_O2_H"]) * _i(no, k["K_NO3_H"]) * _m(sf, k["K_fe"])
        * _m(alk, k["K_ALK_H"]) * xh,
        k["b_H"] * xh,
        k["q_PHA"] * _m(sa, k["K_A_P"]) * alk_P * _m(c["X_PP"] / xp, k["K_PP"]) * xp,
        store_PP * aer_P,
        store_PP * anox_P,
        grow_P * aer_P,
        grow_P * anox_P,
        k["b_PAO"] * xp * alk_P,
        k["b_PP"] * c["X_PP"] * alk_P,
        k["b_PHA"] * c["X_PHA"] * alk_P,
        k["mu_AUT"] * _m(so, k["K_O2_A"]) * _m(nh, k["K_NH4_A"]) * _m(po, k["K_P_A"])
        * _m(alk, k["K_ALK_A"]) * xa,
        k["b_AUT"] * xa,
        k["k_PRE"] * po * c["X_MeOH"],
        k["k_RED"] * c["X_MeP"] * _m(alk, k["K_ALK_pre"]),
    ])
