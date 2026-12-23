"""ASM3 with the EAWAG Bio-P module as published, in plain NumPy.

Transcribed from Rieger et al. (2001), The EAWAG Bio-P module for activated
sludge model No. 3, Water Res. 35(16), 3887-3903: Tables 1 and 2 (process
matrix), 3 and 7 (rate expressions), 4 and 8 (constants at 20 degC with their
exponential temperature coefficients). Written from the paper before reading
the model file. The typing errors Hauduc et al. (2010) list in their Table 5
are corrected:

- hydrolysis releases f_SI of S_I (no coefficient printed) and its phosphate
  is -(1 - f_SI) i_P,SS - f_SI i_P,SI + i_P,XS (here from the P balance);
- the respiration of X_STO (8, 9) runs at b_STO, not b_H;
- the nitrifiers' endogenous respiration (11, 12) switches on oxygen with
  K_O,A, not K_O,H;
- the anoxic lysis of X_PP (P9) and respiration of X_PHA (P11) switch on
  nitrate with S_NO / (K_NO,PAO + S_NO), not S_NO / K_NO,PAO.

Two values the paper leaves open:

- **mu_A** is given as the range 0.9-1.8 d-1 (Table 8); the reference takes
  it as an argument, and the test checks the model's value lies in the range.
- **K_NO,A** is missing (Hauduc 2010): process 12 uses K_NO,H, as printed.

eta_NO,H is the 0.8 the Bio-P calibration set (Table 8, footnote a). The
phosphorus half-saturations are Table 8's, K_PO4,H = 0.011 and K_PO4,A = 0.01
g P/m3; the text (p. 3892) gives both as 0.01. (This transcription first took
the text's 0.01 for K_PO4,H; the comparison found the model at 0.011, and the
table, the source of every other constant here, does print 0.011.)
The open coefficients (oxygen or nitrate, ammonium, phosphate, alkalinity)
close COD, nitrogen, phosphorus and charge (the composition rows of Tables 1
and 2); the printed "/2.86" is the exact 40/14 those rows imply.
"""

import numpy as np

from tests.published_rhs import balanced_matrix
from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = (
    "S_O", "S_S", "S_I", "S_NH", "S_NO", "S_N2", "S_PO4", "S_HCO",
    "X_I", "X_S", "X_H", "X_STO", "X_PAO", "X_PP", "X_PHA", "X_A", "X_TSS",
)

PROCESSES = (
    "hydrolysis",
    "aerobic_storage_STO", "anoxic_storage_STO", "aerobic_growth_H", "anoxic_growth_H",
    "aerobic_endogenous_H", "anoxic_endogenous_H",
    "aerobic_respiration_STO", "anoxic_respiration_STO",
    "growth_A", "aerobic_endogenous_A", "anoxic_endogenous_A",
    "storage_PHA", "aerobic_storage_PP", "anoxic_storage_PP",
    "aerobic_growth_PAO", "anoxic_growth_PAO",
    "aerobic_endogenous_PAO", "anoxic_endogenous_PAO",
    "aerobic_lysis_PP", "anoxic_lysis_PP",
    "aerobic_respiration_PHA", "anoxic_respiration_PHA",
)

#: Rate constants at 20 degC and their temperature coefficient theta_T
#: (1/degC): k(T) = k(20) exp(theta_T (T - 20)). Tables 8 (ASM3, the
#: calibrated column) and 4 (Bio-P module, the EAWAG column).
RATES_20 = {
    "k_H": (9.0, 0.04),
    "k_STO": (12.5, 0.07),
    "mu_H": (3.0, 0.07),
    "b_H": (0.3, 0.07),
    "b_STO": (0.3, 0.07),
    "b_A": (0.2, 0.105),
    "q_PHA": (6.0, 0.04),
    "q_PP": (1.5, 0.04),
    "mu_PAO": (1.0, 0.07),
    "b_PAO": (0.2, 0.07),
    "b_PP": (0.2, 0.07),
    "b_PHA": (0.2, 0.07),
}

#: mu_A's temperature coefficient; its 20 degC value is a range (module
#: docstring).
THETA_MU_A = 0.105
MU_A_RANGE = (0.9, 1.8)

#: Constants without a temperature dependence (Tables 8 and 4).
CONSTANTS = {
    "K_X": 1.0,
    "eta_NO_H": 0.8,
    "K_O_H": 0.2,
    "K_NO_H": 0.5,
    "K_SS_H": 10.0,
    "K_STO": 0.10,
    "K_NH_H": 0.01,
    "K_PO4_H": 0.011,
    "K_HCO_H": 0.1,
    "eta_NO_end_H": 0.33,
    "K_NH_A": 1.0,
    "K_O_A": 0.5,
    "K_HCO_A": 0.5,
    "K_PO4_A": 0.01,
    "eta_NO_end_A": 0.50,
    "eta_NO_PAO": 0.6,
    "eta_NO_end_PAO": 0.33,
    "eta_NO_lys_PP": 0.33,
    "eta_NO_resp_PHA": 0.33,
    "K_SS_PAO": 10.0,
    "K_HCO_PAO": 0.1,
    "K_PP_PAO": 0.05,
    "K_O_PAO": 0.2,
    "K_PHA": 0.1,
    "K_max_PAO": 0.2,
    "K_iPP_PAO": 0.05,
    "K_NO_PAO": 0.5,
    "K_PO4_PP": 0.2,
    "K_PO4_PAO": 0.01,
    "K_NH_PAO": 0.05,
}

#: Tables 8 and 4: yields, fractions and composition.
STOICHIOMETRIC = {
    "f_XI": 0.20, "f_SI": 0.0,
    "Y_STO_O2": 0.80, "Y_STO_NO": 0.70, "Y_H_O2": 0.80, "Y_H_NO": 0.65, "Y_A": 0.24,
    "Y_PAO_O2": 0.6, "Y_PAO_NO": 0.5, "Y_PHA": 0.2, "Y_PO4": 0.35,
    "i_N_SI": 0.01, "i_N_SS": 0.03, "i_N_XI": 0.04, "i_N_XS": 0.03, "i_N_BM": 0.07,
    "i_P_SS": 0.0, "i_P_SI": 0.0, "i_P_XI": 0.01, "i_P_XS": 0.005, "i_P_BM": 0.014,
    "i_TSS_XI": 0.75, "i_TSS_XS": 0.75, "i_TSS_STO": 0.6, "i_TSS_BM": 0.9,
    "i_TSS_PP": 3.23,
}


def _factor(theta: float, decimals: int | None) -> float:
    factor = float(np.exp(theta))
    return factor if decimals is None else round(factor, decimals)


def kinetic_constants(
    T_celsius: float, mu_A: float, theta_decimals: int | None = None, scale: dict | None = None
) -> dict:
    """Every kinetic constant at ``T_celsius``, with ``mu_A`` (at 20 degC).
    ``theta_decimals`` rounds each factor exp(theta_T) as a model that writes
    it as a number does; ``scale`` multiplies a constant at every
    temperature."""
    dT = T_celsius - 20.0
    k = {name: k20 * _factor(theta, theta_decimals) ** dT
         for name, (k20, theta) in RATES_20.items()}
    k["mu_A"] = mu_A * _factor(THETA_MU_A, theta_decimals) ** dT
    out = {**CONSTANTS, **k}
    return {name: v * (scale or {}).get(name, 1.0) for name, v in out.items()}


def _balances(p) -> dict:
    """The composition rows of Tables 1 and 2 (ThOD, N, P, charge)."""
    return {
        "rows": {
            "COD": {"S_O": -1.0, "S_S": 1.0, "S_I": 1.0, "S_NO": -64.0 / 14.0,
                    "S_N2": -24.0 / 14.0, "X_I": 1.0, "X_S": 1.0, "X_H": 1.0, "X_STO": 1.0,
                    "X_PAO": 1.0, "X_PHA": 1.0, "X_A": 1.0},
            "N": {"S_S": p["i_N_SS"], "S_I": p["i_N_SI"], "S_NH": 1.0, "S_NO": 1.0,
                  "S_N2": 1.0, "X_I": p["i_N_XI"], "X_S": p["i_N_XS"], "X_H": p["i_N_BM"],
                  "X_PAO": p["i_N_BM"], "X_A": p["i_N_BM"]},
            "P": {"S_S": p["i_P_SS"], "S_I": p["i_P_SI"], "S_PO4": 1.0, "X_I": p["i_P_XI"],
                  "X_S": p["i_P_XS"], "X_H": p["i_P_BM"], "X_PAO": p["i_P_BM"], "X_PP": 1.0,
                  "X_A": p["i_P_BM"]},
            "charge": {"S_NH": 1.0 / 14.0, "S_NO": -1.0 / 14.0, "S_PO4": -1.5 / 31.0,
                       "S_HCO": -1.0, "X_PP": -1.0 / 31.0},
        },
        "solves": {"S_O": "COD", "S_S": "COD", "NO": "COD", "S_NH": "N", "S_PO4": "P",
                   "S_HCO": "charge"},
        "pairs": {"NO": ("S_N2", "S_NO")},
    }


_O, _NO, _NH, _PO4, _HCO = "S_O", "NO", "S_NH", "S_PO4", "S_HCO"


def _rows(p) -> dict:
    """Each process's printed coefficients that no balance fixes (Tables 1 and
    2) and its open ones."""
    f, y = p["f_XI"], p
    endo = {"X_I": f}
    return {
        "hydrolysis": ({"S_I": p["f_SI"], "X_S": -1.0}, ("S_S", _NH, _PO4, _HCO)),
        "aerobic_storage_STO": ({"S_S": -1.0, "X_STO": y["Y_STO_O2"]}, (_O, _NH, _PO4, _HCO)),
        "anoxic_storage_STO": ({"S_S": -1.0, "X_STO": y["Y_STO_NO"]}, (_NO, _NH, _PO4, _HCO)),
        "aerobic_growth_H": ({"X_H": 1.0, "X_STO": -1.0 / y["Y_H_O2"]}, (_O, _NH, _PO4, _HCO)),
        "anoxic_growth_H": ({"X_H": 1.0, "X_STO": -1.0 / y["Y_H_NO"]}, (_NO, _NH, _PO4, _HCO)),
        "aerobic_endogenous_H": ({**endo, "X_H": -1.0}, (_O, _NH, _PO4, _HCO)),
        "anoxic_endogenous_H": ({**endo, "X_H": -1.0}, (_NO, _NH, _PO4, _HCO)),
        "aerobic_respiration_STO": ({"X_STO": -1.0}, (_O,)),
        "anoxic_respiration_STO": ({"X_STO": -1.0}, (_NO, _HCO)),
        "growth_A": ({"S_NO": 1.0 / y["Y_A"], "X_A": 1.0}, (_O, _NH, _PO4, _HCO)),
        "aerobic_endogenous_A": ({**endo, "X_A": -1.0}, (_O, _NH, _PO4, _HCO)),
        "anoxic_endogenous_A": ({**endo, "X_A": -1.0}, (_NO, _NH, _PO4, _HCO)),
        "storage_PHA": ({"S_S": -1.0, "X_PP": -y["Y_PO4"], "X_PHA": 1.0}, (_NH, _PO4, _HCO)),
        "aerobic_storage_PP": ({"X_PP": 1.0, "X_PHA": -y["Y_PHA"]}, (_O, _PO4, _HCO)),
        "anoxic_storage_PP": ({"X_PP": 1.0, "X_PHA": -y["Y_PHA"]}, (_NO, _PO4, _HCO)),
        "aerobic_growth_PAO": ({"X_PAO": 1.0, "X_PHA": -1.0 / y["Y_PAO_O2"]},
                               (_O, _NH, _PO4, _HCO)),
        "anoxic_growth_PAO": ({"X_PAO": 1.0, "X_PHA": -1.0 / y["Y_PAO_NO"]},
                              (_NO, _NH, _PO4, _HCO)),
        "aerobic_endogenous_PAO": ({**endo, "X_PAO": -1.0}, (_O, _NH, _PO4, _HCO)),
        "anoxic_endogenous_PAO": ({**endo, "X_PAO": -1.0}, (_NO, _NH, _PO4, _HCO)),
        "aerobic_lysis_PP": ({"X_PP": -1.0}, (_PO4, _HCO)),
        "anoxic_lysis_PP": ({"X_PP": -1.0}, (_PO4, _HCO)),
        "aerobic_respiration_PHA": ({"X_PHA": -1.0}, (_O,)),
        "anoxic_respiration_PHA": ({"X_PHA": -1.0}, (_NO, _HCO)),
    }


def stoichiometry(scale: dict | None = None) -> np.ndarray:
    """Tables 1 and 2 with the constants of Tables 4 and 8 (each multiplied by
    its ``scale`` factor), shape (23, 17): open coefficients from the
    balances, X_TSS from the TSS row."""
    p = {k: v * (scale or {}).get(k, 1.0) for k, v in STOICHIOMETRIC.items()}
    rows = _rows(p)
    solids = {"X_I": p["i_TSS_XI"], "X_S": p["i_TSS_XS"], "X_H": p["i_TSS_BM"],
              "X_STO": p["i_TSS_STO"], "X_PAO": p["i_TSS_BM"], "X_PP": p["i_TSS_PP"],
              "X_PHA": p["i_TSS_STO"], "X_A": p["i_TSS_BM"]}
    return balanced_matrix(
        SPECIES, PROCESSES, {j: r[0] for j, r in rows.items()},
        {j: r[1] for j, r in rows.items()}, _balances(p),
        {"species": "X_TSS", "content": solids},
    )


def rates(
    c: dict, T_celsius: float, mu_A: float, theta_decimals: int | None = None,
    scale: dict | None = None,
) -> np.ndarray:
    """Tables 7 and 3's 23 process rates (Hauduc's corrections applied)."""
    k = kinetic_constants(T_celsius, mu_A, theta_decimals, scale)
    so, ss, snh, sno, spo, shco = c["S_O"], c["S_S"], c["S_NH"], c["S_NO"], c["S_PO4"], c["S_HCO"]
    xh, xs, xsto, xa = c["X_H"], c["X_S"], c["X_STO"], c["X_A"]
    xpao, xpp, xpha = c["X_PAO"], c["X_PP"], c["X_PHA"]
    aer_H, anox_H = _m(so, k["K_O_H"]), _i(so, k["K_O_H"]) * _m(sno, k["K_NO_H"])
    nut_H = _m(snh, k["K_NH_H"]) * _m(spo, k["K_PO4_H"]) * _m(shco, k["K_HCO_H"])
    sto = (xsto / xh) / (k["K_STO"] + xsto / xh)
    aer_P = _m(so, k["K_O_PAO"])
    anox_P = _i(so, k["K_O_PAO"]) * _m(sno, k["K_NO_PAO"])
    pha = (xpha / xpao) / (k["K_PHA"] + xpha / xpao)
    room = k["K_max_PAO"] - xpp / xpao
    pp_inh = room / (k["K_iPP_PAO"] + room)
    pp_store = _m(spo, k["K_PO4_PP"]) * _m(shco, k["K_HCO_PAO"]) * pha * pp_inh * xpao
    growth_P = (_m(snh, k["K_NH_PAO"]) * _m(spo, k["K_PO4_PAO"]) * _m(shco, k["K_HCO_PAO"])
                * pha * xpao)
    return np.array([
        k["k_H"] * (xs / xh) / (k["K_X"] + xs / xh) * xh,
        k["k_STO"] * aer_H * _m(ss, k["K_SS_H"]) * xh,
        k["k_STO"] * k["eta_NO_H"] * anox_H * _m(ss, k["K_SS_H"]) * xh,
        k["mu_H"] * aer_H * nut_H * sto * xh,
        k["mu_H"] * k["eta_NO_H"] * anox_H * nut_H * sto * xh,
        k["b_H"] * aer_H * xh,
        k["b_H"] * k["eta_NO_end_H"] * anox_H * xh,
        k["b_STO"] * aer_H * xsto,
        k["b_STO"] * k["eta_NO_end_H"] * anox_H * xsto,
        k["mu_A"] * _m(so, k["K_O_A"]) * _m(snh, k["K_NH_A"]) * _m(spo, k["K_PO4_A"])
        * _m(shco, k["K_HCO_A"]) * xa,
        k["b_A"] * _m(so, k["K_O_A"]) * xa,
        k["b_A"] * k["eta_NO_end_A"] * _i(so, k["K_O_A"]) * _m(sno, k["K_NO_H"]) * xa,
        k["q_PHA"] * _m(ss, k["K_SS_PAO"]) * _m(shco, k["K_HCO_PAO"])
        * (xpp / xpao) / (k["K_PP_PAO"] + xpp / xpao) * xpao,
        k["q_PP"] * aer_P * pp_store,
        k["q_PP"] * k["eta_NO_PAO"] * anox_P * pp_store,
        k["mu_PAO"] * aer_P * growth_P,
        k["mu_PAO"] * k["eta_NO_PAO"] * anox_P * growth_P,
        k["b_PAO"] * aer_P * xpao,
        k["b_PAO"] * k["eta_NO_end_PAO"] * anox_P * xpao,
        k["b_PP"] * aer_P * xpp,
        k["b_PP"] * k["eta_NO_lys_PP"] * anox_P * xpp,
        k["b_PHA"] * aer_P * xpha,
        k["b_PHA"] * k["eta_NO_resp_PHA"] * anox_P * xpha,
    ])
