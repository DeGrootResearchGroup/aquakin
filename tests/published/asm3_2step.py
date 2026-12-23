"""ASM3 with two-step nitrification and denitrification as published, in
plain NumPy.

Transcribed from Kaelin et al. (2009), Extension of ASM3 for two-step
nitrification and denitrification and its calibration and validation with
batch tests and pilot scale data, Water Res. 43(6), 1680-1692: Table 1 (rate
expressions), Table 2 (constants at 20 degC with their temperature
coefficients), Table 3 (process matrix), Tables 5 and 7 (the autotrophs'
temperature coefficients and the values selected in calibration). Written
from the paper before reading the model file.

Readings of the printed tables (each a choice the text supports):

- **p9(b)**, anoxic respiration of X_STO on nitrite, prints the nitrate
  switch's constant and concentration; it is read as nitrite with K_H,NO2,
  as p7(b).
- **p10(a)**, AOB growth, prints the heterotrophs' K_H,NH4; the text defines
  a new autotrophic constant for it (K_AOB,NH4 = 0.14, Table 2), used here.
- **p12(a) and p19**, anoxic endogenous respiration of AOB and NOB: the
  reduction factor is eta_N,end, the nitrate switch's constant K_H,NO3 and
  the oxygen inhibition K_H,O2,inh (text, section 2.2.2).
- **Values given as calibration ranges in Table 2** take Table 7's selected
  values (both periods): mu_AOB 0.9, eta_H,NO3 0.15, eta_H,NO2 0.25,
  eta_H,end,NO3 0.25, eta_H,end,NO2 0.70. mu_NOB differs between the periods
  (0.6, 0.7) and Table 2's range is 0.5-1.0: it is an argument, and the test
  checks the model's value lies in the range.
- **b_STO,O2** has no temperature coefficient in Table 2; none is applied.
- Temperature: mu(T) = mu(20) exp(theta (T - 20)), theta from Table 2 and,
  for AOB and NOB, Table 5 (0.120, 0.078).

The open coefficients close COD, nitrogen and charge; Table 3's 1.14, 1.72
and 2.86 are the exact 16/14, 24/14 and 40/14 the COD of nitrite (-48/14),
nitrate (-64/14) and N2 (-24/14) imply.
"""

import numpy as np

from tests.published_rhs import balanced_matrix
from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = (
    "S_O", "S_S", "S_I", "S_NH", "S_NO2", "S_NO3", "S_N2", "S_ALK",
    "X_I", "X_S", "X_H", "X_STO", "X_AOB", "X_NOB", "X_TSS",
)

PROCESSES = (
    "hydrolysis", "aerobic_storage", "anoxic_storage_NO3", "anoxic_storage_NO2",
    "aerobic_growth_H", "anoxic_growth_H_NO3", "anoxic_growth_H_NO2",
    "aerobic_endogenous_H", "anoxic_endogenous_H_NO3", "anoxic_endogenous_H_NO2",
    "aerobic_respiration_STO", "anoxic_respiration_STO_NO3", "anoxic_respiration_STO_NO2",
    "growth_AOB", "aerobic_endogenous_AOB", "anoxic_endogenous_AOB",
    "growth_NOB", "aerobic_endogenous_NOB", "anoxic_endogenous_NOB",
)

#: Rate constants at 20 degC with theta (1/degC); Tables 2, 5 and 7.
RATES_20 = {
    "k_H": (9.0, 0.04),
    "k_STO": (12.0, 0.07),
    "mu_H": (3.0, 0.07),
    "b_H_O2": (0.3, 0.07),
    "b_STO_O2": (0.3, 0.0),
    "mu_AOB": (0.9, 0.120),
    "b_AOB": (0.15, 0.120),
    "b_NOB": (0.22, 0.078),
}
THETA_MU_NOB = 0.078
MU_NOB_RANGE = (0.5, 1.0)

CONSTANTS = {
    "eta_H_NO3": 0.15, "eta_H_NO2": 0.25, "eta_H_end_NO3": 0.25, "eta_H_end_NO2": 0.70,
    "eta_N_end": 0.1,
    "K_X": 1.0, "K_H_O2": 0.2, "K_H_O2_inh": 0.2, "K_H_SS": 10.0, "K_H_NH4": 0.01,
    "K_H_NO3": 0.5, "K_H_NO2": 0.5, "K_H_ALK": 0.1, "K_H_STO": 0.1,
    "K_AOB_O2": 0.8, "K_NOB_O2": 0.8, "K_AOB_NH4": 0.14, "K_NOB_NO2": 0.28, "K_N_ALK": 0.5,
}

STOICHIOMETRIC = {
    "i_N_SI": 0.01, "i_N_SS": 0.03, "i_N_XI": 0.04, "i_N_XS": 0.03, "i_N_BM": 0.07,
    "i_TSS_XI": 0.75, "i_TSS_XS": 0.75, "i_TSS_STO": 0.6, "i_TSS_BM": 0.9,
    "f_SI": 0.0, "f_XI": 0.2,
    "Y_H_O2": 0.8, "Y_H_NO3": 0.65, "Y_H_NO2": 0.65,
    "Y_STO_O2": 0.8, "Y_STO_NO3": 0.7, "Y_STO_NO2": 0.7,
    "Y_AOB": 0.18, "Y_NOB": 0.06,
}


def _factor(theta, decimals):
    f = float(np.exp(theta))
    return f if decimals is None or theta == 0.0 else round(f, decimals)


def kinetic_constants(
    T_celsius, mu_NOB, theta_decimals=None, scale=None, theta=None
) -> dict:
    """Every kinetic constant at ``T_celsius`` with ``mu_NOB`` at 20 degC;
    ``theta_decimals`` rounds each exp(theta) as a model written with numbers
    does, ``scale`` multiplies a constant at every temperature, and ``theta``
    replaces a constant's printed temperature coefficient (a model's listed
    difference)."""
    dT = T_celsius - 20.0
    rates20 = {n: (k20, (theta or {}).get(n, th)) for n, (k20, th) in RATES_20.items()}
    k = {n: k20 * _factor(th, theta_decimals) ** dT for n, (k20, th) in rates20.items()}
    k["mu_NOB"] = mu_NOB * _factor(THETA_MU_NOB, theta_decimals) ** dT
    out = {**CONSTANTS, **k}
    return {n: v * (scale or {}).get(n, 1.0) for n, v in out.items()}


def _balances(p) -> dict:
    cod = {"S_O": -1.0, "S_S": 1.0, "S_I": 1.0, "S_NO2": -48.0 / 14.0, "S_NO3": -64.0 / 14.0,
           "S_N2": -24.0 / 14.0, "X_I": 1.0, "X_S": 1.0, "X_H": 1.0, "X_STO": 1.0,
           "X_AOB": 1.0, "X_NOB": 1.0}
    n = {"S_S": p["i_N_SS"], "S_I": p["i_N_SI"], "S_NH": 1.0, "S_NO2": 1.0, "S_NO3": 1.0,
         "S_N2": 1.0, "X_I": p["i_N_XI"], "X_S": p["i_N_XS"], "X_H": p["i_N_BM"],
         "X_AOB": p["i_N_BM"], "X_NOB": p["i_N_BM"]}
    charge = {"S_NH": 1.0 / 14.0, "S_NO2": -1.0 / 14.0, "S_NO3": -1.0 / 14.0, "S_ALK": -1.0}
    return {
        "rows": {"COD": cod, "N": n, "charge": charge},
        "solves": {"S_O": "COD", "S_S": "COD", "NO3>NO2": "COD", "NO2>N2": "COD",
                   "NO3>N2": "COD", "S_NH": "N", "S_ALK": "charge"},
        "pairs": {"NO3>NO2": ("S_NO3", "S_NO2"), "NO2>N2": ("S_NO2", "S_N2"),
                  "NO3>N2": ("S_NO3", "S_N2")},
    }


def _rows(p):
    a, b, c = "NO3>NO2", "NO2>N2", "NO3>N2"
    nh, alk, o = "S_NH", "S_ALK", "S_O"
    f = p["f_XI"]
    return {
        "hydrolysis": ({"S_I": p["f_SI"], "X_S": -1.0}, ("S_S", nh, alk)),
        "aerobic_storage": ({"S_S": -1.0, "X_STO": p["Y_STO_O2"]}, (o, nh, alk)),
        "anoxic_storage_NO3": ({"S_S": -1.0, "X_STO": p["Y_STO_NO3"]}, (a, nh, alk)),
        "anoxic_storage_NO2": ({"S_S": -1.0, "X_STO": p["Y_STO_NO2"]}, (b, nh, alk)),
        "aerobic_growth_H": ({"X_H": 1.0, "X_STO": -1.0 / p["Y_H_O2"]}, (o, nh, alk)),
        "anoxic_growth_H_NO3": ({"X_H": 1.0, "X_STO": -1.0 / p["Y_H_NO3"]}, (a, nh, alk)),
        "anoxic_growth_H_NO2": ({"X_H": 1.0, "X_STO": -1.0 / p["Y_H_NO2"]}, (b, nh, alk)),
        "aerobic_endogenous_H": ({"X_I": f, "X_H": -1.0}, (o, nh, alk)),
        "anoxic_endogenous_H_NO3": ({"X_I": f, "X_H": -1.0}, (a, nh, alk)),
        "anoxic_endogenous_H_NO2": ({"X_I": f, "X_H": -1.0}, (b, nh, alk)),
        "aerobic_respiration_STO": ({"X_STO": -1.0}, (o,)),
        "anoxic_respiration_STO_NO3": ({"X_STO": -1.0}, (a,)),
        "anoxic_respiration_STO_NO2": ({"X_STO": -1.0}, (b, alk)),
        "growth_AOB": ({"S_NO2": 1.0 / p["Y_AOB"], "X_AOB": 1.0}, (o, nh, alk)),
        "aerobic_endogenous_AOB": ({"X_I": f, "X_AOB": -1.0}, (o, nh, alk)),
        "anoxic_endogenous_AOB": ({"X_I": f, "X_AOB": -1.0}, (c, nh, alk)),
        "growth_NOB": ({"S_NO2": -1.0 / p["Y_NOB"], "S_NO3": 1.0 / p["Y_NOB"],
                        "X_NOB": 1.0}, (o, nh, alk)),
        "aerobic_endogenous_NOB": ({"X_I": f, "X_NOB": -1.0}, (o, nh, alk)),
        "anoxic_endogenous_NOB": ({"X_I": f, "X_NOB": -1.0}, (c, nh, alk)),
    }


def stoichiometry(scale=None) -> np.ndarray:
    """Table 3 with Table 2's constants (each times its ``scale`` factor),
    shape (19, 15)."""
    p = {k: v * (scale or {}).get(k, 1.0) for k, v in STOICHIOMETRIC.items()}
    rows = _rows(p)
    solids = {"X_I": p["i_TSS_XI"], "X_S": p["i_TSS_XS"], "X_H": p["i_TSS_BM"],
              "X_STO": p["i_TSS_STO"], "X_AOB": p["i_TSS_BM"], "X_NOB": p["i_TSS_BM"]}
    return balanced_matrix(SPECIES, PROCESSES, {j: r[0] for j, r in rows.items()},
                           {j: r[1] for j, r in rows.items()}, _balances(p),
                           {"species": "X_TSS", "content": solids})


def rates(c, T_celsius, mu_NOB, theta_decimals=None, scale=None, theta=None) -> np.ndarray:
    """Table 1's 19 process rates (the readings in the module docstring)."""
    k = kinetic_constants(T_celsius, mu_NOB, theta_decimals, scale, theta)
    so, ss, snh, sno2, sno3, salk = (c["S_O"], c["S_S"], c["S_NH"], c["S_NO2"], c["S_NO3"],
                                     c["S_ALK"])
    xh, xs, xsto, xaob, xnob = c["X_H"], c["X_S"], c["X_STO"], c["X_AOB"], c["X_NOB"]
    aer, inh = _m(so, k["K_H_O2"]), _i(so, k["K_H_O2_inh"])
    no3, no2 = _m(sno3, k["K_H_NO3"]), _m(sno2, k["K_H_NO2"])
    sub = _m(ss, k["K_H_SS"])
    grow = (_m(snh, k["K_H_NH4"]) * _m(salk, k["K_H_ALK"])
            * (xsto / xh) / (k["K_H_STO"] + xsto / xh) * xh)
    return np.array([
        k["k_H"] * (xs / xh) / (k["K_X"] + xs / xh) * xh,
        k["k_STO"] * aer * sub * xh,
        k["k_STO"] * k["eta_H_NO3"] * inh * sub * no3 * xh,
        k["k_STO"] * k["eta_H_NO2"] * inh * sub * no2 * xh,
        k["mu_H"] * aer * grow,
        k["mu_H"] * k["eta_H_NO3"] * inh * grow * no3,
        k["mu_H"] * k["eta_H_NO2"] * inh * grow * no2,
        k["b_H_O2"] * aer * xh,
        k["b_H_O2"] * k["eta_H_end_NO3"] * inh * no3 * xh,
        k["b_H_O2"] * k["eta_H_end_NO2"] * inh * no2 * xh,
        k["b_STO_O2"] * aer * xsto,
        k["b_STO_O2"] * k["eta_H_end_NO3"] * inh * no3 * xsto,
        k["b_STO_O2"] * k["eta_H_end_NO2"] * inh * no2 * xsto,
        k["mu_AOB"] * _m(so, k["K_AOB_O2"]) * _m(snh, k["K_AOB_NH4"])
        * _m(salk, k["K_N_ALK"]) * xaob,
        k["b_AOB"] * aer * xaob,
        k["b_AOB"] * k["eta_N_end"] * no3 * inh * xaob,
        k["mu_NOB"] * _m(so, k["K_NOB_O2"]) * _m(sno2, k["K_NOB_NO2"])
        * _m(salk, k["K_N_ALK"]) * _m(snh, k["K_H_NH4"]) * xnob,
        k["b_NOB"] * aer * xnob,
        k["b_NOB"] * k["eta_N_end"] * no3 * inh * xnob,
    ])
