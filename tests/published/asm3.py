"""ASM3 as published: its process matrix, rate expressions and typical
constants, in plain NumPy.

Transcribed from Gujer et al. (1999), Activated Sludge Model No. 3, Water
Sci. Technol. 39(1), 183-193, Tables 1-4, in the corrected form of Henze et
al. (2000), Scientific and Technical Report No. 9, Tables 5.1, 6.1, 8.1 and
8.2, which Hauduc et al. (2010) say supersedes the 1999 tables. Written from
the papers only, before reading the model file, so that the two are
independent. Where the two printings differ, the 2000 one is taken:

- **Autotroph endogenous respiration** (processes 11 and 12) switches on
  oxygen with the nitrifiers' K_A,O2 (2000) rather than the heterotrophs'
  K_O2 (1999).
- **f_XI = 0.20**, the inert fraction of endogenous respiration, is in the
  2000 Table 8.2 and missing from the 1999 Table 4 (its Table 6 uses 0.20).
- **K_A,NOX** in process 12 has no value in either table; the heterotrophs'
  K_NOX is used in its place.

The unknown coefficients x_j, y_j, z_j (oxygen or nitrate, ammonium,
alkalinity) are what the tables say they are: the values that close COD,
nitrogen and charge for each process (Table 5.1's composition matrix). The
COD of nitrate and of dinitrogen is the exact -64/14 and -24/14 g COD/g N the
table prints rounded as -4.57 and -1.71.
"""

import numpy as np

from tests.published_rhs import balanced_matrix
from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

#: The thirteen compounds of Table 5.1, in its order (X_SS, the suspended
#: solids, is the observable row 4 and has no rate of its own here).
SPECIES = (
    "S_O2", "S_I", "S_S", "S_NH4", "S_N2", "S_NOX", "S_ALK",
    "X_I", "X_S", "X_H", "X_STO", "X_A", "X_SS",
)

#: The twelve processes of Table 5.1, in its order.
PROCESSES = (
    "hydrolysis",
    "aerobic_storage",
    "anoxic_storage",
    "aerobic_growth_H",
    "anoxic_growth_H",
    "aerobic_endogenous_H",
    "anoxic_endogenous_H",
    "aerobic_respiration_STO",
    "anoxic_respiration_STO",
    "aerobic_growth_A",
    "aerobic_endogenous_A",
    "anoxic_endogenous_A",
)

#: Table 8.1, the kinetic constants at 10 and 20 degC.
KINETIC = {
    "k_H": (2.0, 3.0),
    "K_X": (1.0, 1.0),
    "k_STO": (2.5, 5.0),
    "eta_NOX": (0.6, 0.6),
    "K_O2": (0.2, 0.2),
    "K_NOX": (0.5, 0.5),
    "K_S": (2.0, 2.0),
    "K_STO": (1.0, 1.0),
    "mu_H": (1.0, 2.0),
    "K_NH4": (0.01, 0.01),
    "K_ALK": (0.1, 0.1),
    "b_H_O2": (0.1, 0.2),
    "b_H_NOX": (0.05, 0.1),
    "b_STO_O2": (0.1, 0.2),
    "b_STO_NOX": (0.05, 0.1),
    "mu_A": (0.35, 1.0),
    "K_A_NH4": (1.0, 1.0),
    "K_A_O2": (0.5, 0.5),
    "K_A_ALK": (0.5, 0.5),
    "b_A_O2": (0.05, 0.15),
    "b_A_NOX": (0.02, 0.05),
}

#: Table 8.2, the stoichiometric and composition constants (TSS basis).
STOICHIOMETRIC = {
    "f_SI": 0.0,
    "Y_STO_O2": 0.85,
    "Y_STO_NOX": 0.80,
    "Y_H_O2": 0.63,
    "Y_H_NOX": 0.54,
    "Y_A": 0.24,
    "f_XI": 0.20,
    "i_N_SI": 0.01,
    "i_N_SS": 0.03,
    "i_N_XI": 0.02,
    "i_N_XS": 0.04,
    "i_N_BM": 0.07,
    "i_SS_XI": 0.75,
    "i_SS_XS": 0.75,
    "i_SS_BM": 0.90,
    "i_SS_STO": 0.60,  # Table 5.1's composition matrix
}

COD_NO3 = -64.0 / 14.0
COD_N2 = -24.0 / 14.0


def kinetic_constants(
    T_celsius: float, theta_decimals: int | None = None, scale: dict | None = None
) -> dict:
    """Table 8.1's constants at ``T_celsius``: at 10 or 20 degC the table's
    values, elsewhere Equation 6.1 through the two (exp(theta (T - 20)), with
    theta from Equation 6.2).

    ``theta_decimals`` rounds each factor exp(theta) to that many decimals, as
    a model that writes it as a number does (the paper's values are then
    reproduced only to that rounding). ``scale`` multiplies a constant at
    both temperatures."""
    scale = scale or {}
    out = {}
    for name, (k10, k20) in KINETIC.items():
        factor = np.exp(np.log(k10 / k20) / (10.0 - 20.0))
        if theta_decimals is not None and k10 != k20:
            factor = round(float(factor), theta_decimals)
        out[name] = scale.get(name, 1.0) * k20 * factor ** (T_celsius - 20.0)
    return out


def _balances(p) -> dict:
    """Table 5.1's conservative rows (ThOD, nitrogen, charge), which balance
    each kind of open coefficient closes, and the N2 / nitrate pair x_j."""
    return {
        "rows": {
            "COD": {"S_O2": -1.0, "S_I": 1.0, "S_S": 1.0, "S_N2": COD_N2, "S_NOX": COD_NO3,
                    "X_I": 1.0, "X_S": 1.0, "X_H": 1.0, "X_STO": 1.0, "X_A": 1.0},
            "N": {"S_I": p["i_N_SI"], "S_S": p["i_N_SS"], "S_NH4": 1.0, "S_N2": 1.0,
                  "S_NOX": 1.0, "X_I": p["i_N_XI"], "X_S": p["i_N_XS"], "X_H": p["i_N_BM"],
                  "X_A": p["i_N_BM"]},
            "charge": {"S_NH4": 1.0 / 14.0, "S_NOX": -1.0 / 14.0, "S_ALK": -1.0},
        },
        "solves": {"S_O2": "COD", "S_S": "COD", "NOX": "COD", "S_NH4": "N", "S_ALK": "charge"},
        "pairs": {"NOX": ("S_N2", "S_NOX")},
    }


#: Each process's printed entries in Table 5.1 (a constant's name, ``-1/`` or
#: ``1/`` before one, or a number) and its open coefficients: x_j on oxygen,
#: on S_S, or as the N2 / nitrate pair ``"NOX"``; y_j on ammonium; z_j on
#: alkalinity.
_ROWS = {
    "hydrolysis": ({"S_I": "f_SI", "X_S": -1.0}, ("S_S", "S_NH4", "S_ALK")),
    "aerobic_storage": ({"S_S": -1.0, "X_STO": "Y_STO_O2"}, ("S_O2", "S_NH4", "S_ALK")),
    "anoxic_storage": ({"S_S": -1.0, "X_STO": "Y_STO_NOX"}, ("NOX", "S_NH4", "S_ALK")),
    "aerobic_growth_H": ({"X_H": 1.0, "X_STO": "-1/Y_H_O2"}, ("S_O2", "S_NH4", "S_ALK")),
    "anoxic_growth_H": ({"X_H": 1.0, "X_STO": "-1/Y_H_NOX"}, ("NOX", "S_NH4", "S_ALK")),
    "aerobic_endogenous_H": ({"X_I": "f_XI", "X_H": -1.0}, ("S_O2", "S_NH4", "S_ALK")),
    "anoxic_endogenous_H": ({"X_I": "f_XI", "X_H": -1.0}, ("NOX", "S_NH4", "S_ALK")),
    "aerobic_respiration_STO": ({"X_STO": -1.0}, ("S_O2",)),
    "anoxic_respiration_STO": ({"X_STO": -1.0}, ("NOX", "S_ALK")),
    "aerobic_growth_A": ({"S_NOX": "1/Y_A", "X_A": 1.0}, ("S_O2", "S_NH4", "S_ALK")),
    "aerobic_endogenous_A": ({"X_I": "f_XI", "X_A": -1.0}, ("S_O2", "S_NH4", "S_ALK")),
    "anoxic_endogenous_A": ({"X_I": "f_XI", "X_A": -1.0}, ("NOX", "S_NH4", "S_ALK")),
}


def _value(entry, p) -> float:
    if not isinstance(entry, str):
        return float(entry)
    if entry.startswith("-1/"):
        return -1.0 / p[entry[3:]]
    if entry.startswith("1/"):
        return 1.0 / p[entry[2:]]
    return p[entry]


def stoichiometry(scale: dict | None = None) -> np.ndarray:
    """Table 5.1 with Table 8.2's constants (each multiplied by its ``scale``
    factor), shape ``(12, 13)``: each row's open coefficients solved from its
    COD, nitrogen and charge balances, and its suspended solids (t_j) from row
    4's composition."""
    p = {k: v * (scale or {}).get(k, 1.0) for k, v in STOICHIOMETRIC.items()}
    given = {j: {s: _value(v, p) for s, v in row.items()} for j, (row, _) in _ROWS.items()}
    unknowns = {j: open_ for j, (_, open_) in _ROWS.items()}
    solids = {"X_I": p["i_SS_XI"], "X_S": p["i_SS_XS"], "X_H": p["i_SS_BM"],
              "X_STO": p["i_SS_STO"], "X_A": p["i_SS_BM"]}
    return balanced_matrix(SPECIES, PROCESSES, given, unknowns, _balances(p),
                           {"species": "X_SS", "content": solids})


def rates(
    c: dict, T_celsius: float, theta_decimals: int | None = None, scale: dict | None = None
) -> np.ndarray:
    """Table 6.1's twelve process rates at concentrations ``c`` (by
    SPECIES name) and ``T_celsius`` (``theta_decimals``, ``scale``: see
    :func:`kinetic_constants`)."""
    k = kinetic_constants(T_celsius, theta_decimals, scale)
    so, snox, ss, snh, salk = c["S_O2"], c["S_NOX"], c["S_S"], c["S_NH4"], c["S_ALK"]
    xh, xs, xsto, xa = c["X_H"], c["X_S"], c["X_STO"], c["X_A"]
    sto = xsto / xh
    growth_H = _m(snh, k["K_NH4"]) * _m(salk, k["K_ALK"]) * sto / (k["K_STO"] + sto) * xh
    return np.array([
        k["k_H"] * (xs / xh) / (k["K_X"] + xs / xh) * xh,
        k["k_STO"] * _m(so, k["K_O2"]) * _m(ss, k["K_S"]) * xh,
        k["k_STO"] * k["eta_NOX"] * _i(so, k["K_O2"]) * _m(snox, k["K_NOX"])
        * _m(ss, k["K_S"]) * xh,
        k["mu_H"] * _m(so, k["K_O2"]) * growth_H,
        k["mu_H"] * k["eta_NOX"] * _i(so, k["K_O2"]) * _m(snox, k["K_NOX"]) * growth_H,
        k["b_H_O2"] * _m(so, k["K_O2"]) * xh,
        k["b_H_NOX"] * _i(so, k["K_O2"]) * _m(snox, k["K_NOX"]) * xh,
        k["b_STO_O2"] * _m(so, k["K_O2"]) * xsto,
        k["b_STO_NOX"] * _i(so, k["K_O2"]) * _m(snox, k["K_NOX"]) * xsto,
        k["mu_A"] * _m(so, k["K_A_O2"]) * _m(snh, k["K_A_NH4"]) * _m(salk, k["K_A_ALK"]) * xa,
        k["b_A_O2"] * _m(so, k["K_A_O2"]) * xa,
        k["b_A_NOX"] * _i(so, k["K_A_O2"]) * _m(snox, k["K_NOX"]) * xa,  # K_A,NOX: no value
    ])
