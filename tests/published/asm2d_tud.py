"""The TUD activated sludge model (ASM2d with the TUD PAO metabolism) as
published, in plain NumPy.

Transcribed from Meijer (2004), Theoretical and practical aspects of
modelling activated sludge processes, PhD thesis, TU Delft, Appendix III:
Table 1 (process matrix), Tables 3a and 3b (its ammonium, phosphate,
alkalinity and TSS coefficients, printed as formulas), Table 4 (composition),
Table 5 (stoichiometric parameters), Tables 6a and 6b (kinetic parameters and
their temperature dependence) and Tables 7a and 7b (rate equations), read
from the PDF's text layer. Written from the thesis before reading the model
file (this session had seen only ``tests/unit/test_asm2d_tud_reference_rates.py``,
a few of whose constants it names).

The typing errors and inconsistencies Hauduc et al. (2010) list for this
publication (their Tables 6 and 7) are corrected:

- processes 5, 7, 10 and 12 saturate on acetate with K_Ac (printed K_A);
- process 21, autotrophic growth: its TSS coefficient is +i_TSS,BM (printed
  -i_TSS,BM), its oxygen switch K_A,O (printed K_O), and its phosphate switch
  S_PO / (K_P + S_PO) (printed K_PO / (K_P + S_PO));
- process 1, aerobic hydrolysis, switches on oxygen, S_O / (K_O + S_O).

How the printed values are read:

- **q_Ac^NO** prints as "1.5 . q_Ac x e^(0.090 (T - 20))": 1.5 times q_Ac's
  20 degC value (8.0), so 12 d-1, with the temperature factor once.
- **m_O, m_NO** are the formulas 3 delta m_OC / (3.2 + delta/alpha) and
  6 delta m_OC / (6.3 + delta/alpha), each times e^(0.069 (T - 20)); with
  delta = 1.85 and alpha = 0.334 they give the printed ~0.06 and ~0.09.
- **The PAO yields** are Table 5's formulas in delta and alpha (each gives its
  printed rounded value: the test checks it); ``rounded_yields`` takes the
  printed values instead, as a model written with them does.
- **Y_PO^AN** = 0.184 pH - 0.94; at pH 7 the printed ~0.35 (``pH``).
- **Nitrate and N2** carry the printed 2.86 (and 4.57) in the matrix and its
  charge column; ``exact_nitrogen`` uses 40/14 (64/14) instead.
"""

import numpy as np

from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = (
    "S_O", "S_F", "S_A", "S_NH", "S_NO", "S_N2", "S_PO", "S_I", "S_HCO",
    "X_I", "X_S", "X_H", "X_PAO", "X_PP", "X_PHA", "X_GLY", "X_A", "X_TSS",
)

PROCESSES = (
    "aerobic_hydrolysis", "anoxic_hydrolysis", "anaerobic_hydrolysis",
    "aerobic_growth_SF", "aerobic_growth_SA", "anoxic_growth_SF", "anoxic_growth_SA",
    "fermentation", "lysis_H",
    "anaerobic_storage_SA", "anaerobic_maintenance", "anoxic_storage_SA",
    "anoxic_PHA_consumption", "anoxic_storage_PP", "anoxic_glycogen_formation",
    "anoxic_maintenance", "aerobic_PHA_consumption", "aerobic_storage_PP",
    "aerobic_glycogen_formation", "aerobic_maintenance",
    "autotrophic_growth", "autotrophic_lysis",
)

#: Rate constants at 20 degC and the exponent of e^(c (T - 20)) (Tables 6a,
#: 6b). q_Ac_NO is 1.5 q_Ac; m_O and m_NO's 20 degC values are formulas.
RATES_20 = {
    "k_h": (3.0, 0.0406), "K_X": (0.1, -0.110),
    "mu_H": (6.0, 0.069), "q_fe": (3.0, 0.069), "b_H": (0.4, 0.069),
    "mu_A": (1.0, 0.105), "b_A": (0.15, 0.110),
    "q_Ac": (8.0, 0.090), "m_AN": (0.05, 0.069), "q_Ac_NO": (1.5 * 8.0, 0.090),
    "k_PHA": (5.51, 0.121), "k_GLY": (0.93, 0.118), "k_PP": (0.10, 0.031),
    "m_O": (None, 0.069), "m_NO": (None, 0.069),
}

CONSTANTS = {
    # hydrolysis (6a)
    "eta_NO_h": 0.8, "eta_fe": 0.2, "K_O_h": 0.2, "K_NO_h": 0.5,
    # heterotrophs (6a)
    "eta_NO_H": 0.8, "K_O_H": 0.2, "K_F": 4.0, "K_fe": 20.0, "K_Ac_H": 4.0, "K_NO_H": 0.5,
    "K_N_H": 0.05, "K_P_H": 0.01, "K_HCO_H": 0.1,
    # autotrophs (6a)
    "K_A_O": 0.5, "K_NH_A": 1.0, "K_P_A": 0.01,
    # PAO (6b)
    "m_OC": 0.096, "g_PP": 0.22, "eta_NO_PAO": 0.8, "K_PO": 1.0, "K_Ac_PAO": 4.0,
    "K_NO_PAO": 0.5, "K_O_PAO": 0.2, "K_fPHA": 0.2, "K_P_PAO": 0.02, "K_N_PAO": 0.05,
    "f_PP_max": 0.35, "f_GLY_max": 0.5, "K_PP": 0.01, "K_GLY": 0.01, "K_PHA": 0.01,
    "K_fGLY": 0.01, "K_fPP": 0.01, "K_HCO_PAO": 0.01,
}

#: Tables 4 and 5.
STOICHIOMETRIC = {
    "f_SI": 0.0, "Y_H": 0.63, "f_XI_H": 0.10, "Y_A": 0.24, "f_XI_A": 0.10,
    "delta": 1.85, "alpha": 0.334, "Y_SA_AN": 1.50, "Y_PO_NO": 0.23,
    "i_N_SI": 0.01, "i_N_SF": 0.03, "i_N_XI": 0.03, "i_N_XS": 0.03, "i_N_BM": 0.07,
    "i_P_SI": 0.0, "i_P_SF": 0.01, "i_P_XI": 0.01, "i_P_XS": 0.01, "i_P_BM": 0.02,
    "i_TSS_XI": 0.75, "i_TSS_XS": 0.75, "i_TSS_BM": 0.90, "i_TSS_PP": 3.23,
    "i_TSS_PHA": 0.6, "i_TSS_GLY": 0.84,
}

#: Table 5's printed values of its formula yields.
PRINTED_YIELDS = {
    "Y_SA_NO": 0.71, "Y_PHA_NO": 1.72, "Y_GLY_NO": 1.18, "Y_PP_NO": 3.02,
    "Y_PHA_O": 1.39, "Y_GLY_O": 1.11, "Y_PP_O": 4.42, "Y_PO_AN": 0.35,
}


def yields(p, pH=7.0, rounded_yields=False, scale=None) -> dict:
    """Table 5's formula yields (``rounded_yields``: the printed values, each
    times its ``scale`` factor)."""
    if rounded_yields:
        return {k: v * (scale or {}).get(k, 1.0) for k, v in PRINTED_YIELDS.items()}
    d, a = p["delta"], p["alpha"]
    return {
        "Y_SA_NO": (8.3 * p["Y_PO_NO"] - 4.9 + 8 * d) / (9 * d),
        "Y_PHA_NO": (19 + 3 * d / a) / (4 + 9 * d),
        "Y_GLY_NO": (12.6 + 2 * d / a) / (9 + 6 * d),
        "Y_PP_NO": (57 + 9 * d / a) / (28 + 4 * d),
        "Y_PHA_O": (9.4 + 3 * d / a) / (2 + 9 * d),
        "Y_GLY_O": (12.6 + 4 * d / a) / (9 + 12 * d),
        "Y_PP_O": (57 + 18 * d / a) / (28 + 4 * d),
        "Y_PO_AN": 0.184 * pH - 0.94,
    }


#: The printed values of m_O and m_NO's formulas (Table 6b).
PRINTED_MAINTENANCE = {"m_O": 0.06, "m_NO": 0.09}


def kinetic_constants(
    T_celsius, theta_decimals=None, scale=None, rounded_yields=False, shared=None
) -> dict:
    """Every kinetic constant at ``T_celsius``. ``theta_decimals`` rounds each
    exp(c) as a model written with numbers does; ``scale`` multiplies a
    constant at every temperature (m_OC's through m_O and m_NO);
    ``rounded_yields`` takes m_O and m_NO's printed values; ``shared``
    (``{constant: other}``) makes a constant the paper lists twice with one
    value the other one, as a model that shares it does."""
    scale = scale or {}
    p = {**CONSTANTS, **STOICHIOMETRIC}
    p = {n: v * scale.get(n, 1.0) for n, v in p.items()}
    for name, other in (shared or {}).items():
        p[name] = p[other]
    d, a = p["delta"], p["alpha"]
    base = {"m_O": 3 * d * p["m_OC"] / (3.2 + d / a), "m_NO": 6 * d * p["m_OC"] / (6.3 + d / a)}
    if rounded_yields:
        base = dict(PRINTED_MAINTENANCE)
    out = dict(p)
    dT = T_celsius - 20.0
    for name, (k20, c) in RATES_20.items():
        factor = float(np.exp(c))
        if theta_decimals is not None:
            factor = round(factor, theta_decimals)
        k20 = base[name] if k20 is None else k20
        out[name] = k20 * scale.get(name, 1.0) * factor**dT
    return out


def stoichiometry(
    scale=None, pH=7.0, rounded_yields=False, exact_nitrogen=False, **_
) -> np.ndarray:
    """Table 1 with Tables 3a, 3b, 4 and 5, shape (22, 18)."""
    p = {k: v * (scale or {}).get(k, 1.0) for k, v in STOICHIOMETRIC.items()}
    y = yields(p, pH, rounded_yields, scale)
    r_no, r_o = (40.0 / 14.0, 64.0 / 14.0) if exact_nitrogen else (2.86, 4.57)
    YH, YA, fH, fA = p["Y_H"], p["Y_A"], p["f_XI_H"], p["f_XI_A"]
    iN, iP, iT = (lambda s: p[f"i_N_{s}"]), (lambda s: p[f"i_P_{s}"]), (lambda s: p[f"i_TSS_{s}"])
    cN = {
        1: iN("XS") - iN("SI") * p["f_SI"] - iN("SF") * (1 - p["f_SI"]),
        4: iN("SF") / YH - iN("BM"), 5: -iN("BM"), 6: iN("SF") / YH - iN("BM"), 7: -iN("BM"),
        8: iN("SF"), 9: iN("BM") - iN("XI") * fH - iN("XS") * (1 - fH),
        10: 0.0, 11: 0.0, 12: 0.0,
        13: -iN("BM") / y["Y_PHA_NO"], 14: iN("BM") / y["Y_PP_NO"],
        15: iN("BM") / y["Y_GLY_NO"], 16: iN("BM"),
        17: -iN("BM") / y["Y_PHA_O"], 18: iN("BM") / y["Y_PP_O"],
        19: iN("BM") / y["Y_GLY_O"], 20: iN("BM"),
        21: -iN("BM") - 1 / YA, 22: iN("BM") - iN("XI") * fA - iN("XS") * (1 - fA),
    }
    cP = {
        1: iP("XS") - iP("SI") * p["f_SI"] - iP("SF") * (1 - p["f_SI"]),
        4: iP("SF") / YH - iP("BM"), 5: -iP("BM"), 6: iP("SF") / YH - iP("BM"), 7: -iP("BM"),
        8: iP("SF"), 9: iP("BM") - iP("XI") * fH - iP("XS") * (1 - fH),
        10: y["Y_PO_AN"], 11: 1.0, 12: p["Y_PO_NO"],
        13: -iP("BM") / y["Y_PHA_NO"], 14: iP("BM") / y["Y_PP_NO"] - 1,
        15: iP("BM") / y["Y_GLY_NO"], 16: iP("BM"),
        17: -iP("BM") / y["Y_PHA_O"], 18: iP("BM") / y["Y_PP_O"] - 1,
        19: iP("BM") / y["Y_GLY_O"], 20: iP("BM"),
        21: -iP("BM"), 22: iP("BM") - iP("XI") * fA - iP("XS") * (1 - fA),
    }
    po = 1.5 / 31
    ce = {j: cN[j] / 14 - cP[j] * po for j in cN}
    ce[5] += 1 / (64 * YH)
    ce[6] += (1 / YH - 1) / (14 * r_no)
    ce[7] += (1 / YH - 1) / (14 * r_no) + 1 / (64 * YH)
    ce[8] -= 1 / 64
    ce[10] = -y["Y_PO_AN"] * po + 1 / 64 + y["Y_PO_AN"] / 31
    ce[11] = -po + 1 / 31
    ce[12] = -p["Y_PO_NO"] * po + 1 / 64 + p["Y_PO_NO"] / 31 + (1 - y["Y_SA_NO"]) / (14 * r_no)
    ce[13] -= (1 / y["Y_PHA_NO"] - 1) / (14 * r_no)
    ce[14] += 1 / (14 * r_no * y["Y_PP_NO"]) - 1 / 31
    ce[15] += (1 / y["Y_GLY_NO"] - 1) / (14 * r_no)
    ce[16] += 1 / (14 * r_no)
    ce[18] -= 1 / 31
    ce[21] -= 1 / (14 * YA)
    rows = {
        1: {"S_F": 1 - p["f_SI"], "S_I": p["f_SI"], "X_S": -1.0},
        4: {"S_O": -(1 / YH - 1), "S_F": -1 / YH, "X_H": 1.0},
        5: {"S_O": -(1 / YH - 1), "S_A": -1 / YH, "X_H": 1.0},
        6: {"S_F": -1 / YH, "S_NO": -(1 / YH - 1) / r_no, "S_N2": (1 / YH - 1) / r_no,
            "X_H": 1.0},
        7: {"S_A": -1 / YH, "S_NO": -(1 / YH - 1) / r_no, "S_N2": (1 / YH - 1) / r_no,
            "X_H": 1.0},
        8: {"S_F": -1.0, "S_A": 1.0},
        9: {"X_I": fH, "X_S": 1 - fH, "X_H": -1.0},
        10: {"S_A": -1.0, "X_PP": -y["Y_PO_AN"], "X_PHA": p["Y_SA_AN"],
             "X_GLY": 1 - p["Y_SA_AN"]},
        11: {"X_PP": -1.0},
        12: {"S_A": -1.0, "S_NO": -(1 - y["Y_SA_NO"]) / r_no, "S_N2": (1 - y["Y_SA_NO"]) / r_no,
             "X_PP": -p["Y_PO_NO"], "X_PHA": y["Y_SA_NO"]},
        13: {"S_NO": -(1 - 1 / y["Y_PHA_NO"]) / r_no, "S_N2": (1 - 1 / y["Y_PHA_NO"]) / r_no,
             "X_PAO": 1 / y["Y_PHA_NO"], "X_PHA": -1.0},
        14: {"S_NO": -(1 / y["Y_PP_NO"]) / r_no, "S_N2": (1 / y["Y_PP_NO"]) / r_no,
             "X_PAO": -1 / y["Y_PP_NO"], "X_PP": 1.0},
        15: {"S_NO": -(1 / y["Y_GLY_NO"] - 1) / r_no, "S_N2": (1 / y["Y_GLY_NO"] - 1) / r_no,
             "X_PAO": -1 / y["Y_GLY_NO"], "X_GLY": 1.0},
        16: {"S_NO": -1 / r_no, "S_N2": 1 / r_no, "X_PAO": -1.0},
        17: {"S_O": 1 / y["Y_PHA_O"] - 1, "X_PAO": 1 / y["Y_PHA_O"], "X_PHA": -1.0},
        18: {"S_O": -1 / y["Y_PP_O"], "X_PAO": -1 / y["Y_PP_O"], "X_PP": 1.0},
        19: {"S_O": 1 - 1 / y["Y_GLY_O"], "X_PAO": -1 / y["Y_GLY_O"], "X_GLY": 1.0},
        20: {"S_O": -1.0, "X_PAO": -1.0},
        21: {"S_O": 1 - r_o / YA, "S_NO": 1 / YA, "X_A": 1.0},
        22: {"X_I": fA, "X_S": 1 - fA, "X_A": -1.0},
    }
    tss = {
        1: -iT("XS"), 4: iT("BM"), 5: iT("BM"), 6: iT("BM"), 7: iT("BM"), 8: 0.0,
        9: iT("XI") * fH + iT("XS") * (1 - fH) - iT("BM"),
        10: iT("PP") * (-y["Y_PO_AN"]) + iT("PHA") * p["Y_SA_AN"] + iT("GLY") * (1 - p["Y_SA_AN"]),
        11: -iT("PP"), 12: iT("PP") * (-p["Y_PO_NO"]) + iT("PHA") * y["Y_SA_NO"],
        13: iT("BM") / y["Y_PHA_NO"] - iT("PHA"), 14: -iT("BM") / y["Y_PP_NO"] + iT("PP"),
        15: -iT("BM") / y["Y_GLY_NO"] + iT("GLY"), 16: -iT("BM"),
        17: iT("BM") / y["Y_PHA_O"] - iT("PHA"), 18: -iT("BM") / y["Y_PP_O"] + iT("PP"),
        19: -iT("BM") / y["Y_GLY_O"] + iT("GLY"), 20: -iT("BM"),
        21: iT("BM"),  # Hauduc 2010 Table 6: printed -i_TSS,BM
        22: iT("XI") * fA + iT("XS") * (1 - fA) - iT("BM"),
    }
    index = {s: n for n, s in enumerate(SPECIES)}
    out = np.zeros((len(PROCESSES), len(SPECIES)))
    for n in range(len(PROCESSES)):
        j = 1 if n < 3 else n + 1  # the three hydrolysis rows share row 1's coefficients
        for s, v in rows[j].items():
            out[n, index[s]] = v
        out[n, index["S_NH"]] = cN[j]
        out[n, index["S_PO"]] = cP[j]
        out[n, index["S_HCO"]] = ce[j]
        out[n, index["X_TSS"]] = tss[j]
    return out


def rates(
    c, T_celsius, theta_decimals=None, scale=None, rounded_yields=False, shared=None, **_
) -> np.ndarray:
    """Tables 7a and 7b's 22 process rates, with Hauduc's corrections
    (options: :func:`kinetic_constants`; the stoichiometric ones are
    :func:`stoichiometry`'s)."""
    k = kinetic_constants(T_celsius, theta_decimals, scale, rounded_yields, shared)
    so, sf, sa, snh, sno, spo, shco = (c["S_O"], c["S_F"], c["S_A"], c["S_NH"], c["S_NO"],
                                      c["S_PO"], c["S_HCO"])
    xs, xh, xpao, xpp, xpha, xgly, xa = (c["X_S"], c["X_H"], c["X_PAO"], c["X_PP"], c["X_PHA"],
                                         c["X_GLY"], c["X_A"])
    xb = xh + xpao
    hyd = k["k_h"] * (xs / xb) / (k["K_X"] + xs / xb) * xb
    nut_H = _m(snh, k["K_N_H"]) * _m(spo, k["K_P_H"]) * _m(shco, k["K_HCO_H"])
    on_f = sf / (sa + sf) * _m(sf, k["K_F"])
    on_a = sa / (sa + sf) * _m(sa, k["K_Ac_H"])
    anox_H = k["eta_NO_H"] * _m(sno, k["K_NO_H"]) * _i(so, k["K_O_H"])
    nut_P = _m(snh, k["K_N_PAO"]) * _m(spo, k["K_P_PAO"]) * _m(shco, k["K_HCO_PAO"])
    f_pha = xpha / xpao
    pha = f_pha / (k["K_fPHA"] + f_pha)
    room_pp = k["f_PP_max"] - xpp / xpao
    room_gly = k["f_GLY_max"] - xgly / xpao
    pp_end = _m(xpha, k["K_PHA"]) * room_pp / (k["K_fPP"] + room_pp)
    gly_end = _m(xpha, k["K_PHA"]) * room_gly / (k["K_fGLY"] + room_gly)
    inh_O, inh_NO = _i(so, k["K_O_PAO"]), _i(sno, k["K_NO_PAO"])
    return np.array([
        hyd * _m(so, k["K_O_h"]),
        k["eta_NO_h"] * hyd * _m(sno, k["K_NO_h"]) * _i(so, k["K_O_h"]),
        k["eta_fe"] * hyd * _i(so, k["K_O_h"]) * _i(sno, k["K_NO_h"]),
        k["mu_H"] * on_f * _m(so, k["K_O_H"]) * xh * nut_H,
        k["mu_H"] * on_a * _m(so, k["K_O_H"]) * xh * nut_H,
        k["mu_H"] * on_f * anox_H * xh * nut_H,
        k["mu_H"] * on_a * anox_H * xh * nut_H,
        k["q_fe"] * _m(sf, k["K_fe"]) * xh * _i(so, k["K_O_H"]) * _i(sno, k["K_NO_H"])
        * _m(shco, k["K_HCO_H"]),
        k["b_H"] * xh,
        k["q_Ac"] * _m(sa, k["K_Ac_PAO"]) * xpao * inh_O * inh_NO * _m(xgly, k["K_GLY"])
        * _m(xpp, k["K_PP"]),
        k["m_AN"] * xpao * inh_O * inh_NO * _m(xpp, k["K_PP"]),
        k["q_Ac_NO"] * _m(sa, k["K_Ac_PAO"]) * _m(sno, k["K_NO_PAO"]) * xpao * inh_O
        * _m(xpp, k["K_PP"]),
        k["eta_NO_PAO"] * k["k_PHA"] * pha * _m(sno, k["K_NO_PAO"]) * xpao * inh_O * nut_P,
        k["eta_NO_PAO"] * k["k_PP"] * (xpao / xpp) * _m(spo, k["K_PO"])
        * sno / (k["g_PP"] * k["K_NO_PAO"] + sno) * xpao * inh_O * pp_end,
        k["eta_NO_PAO"] * k["k_GLY"] * (xpha / xgly) * _m(sno, k["K_NO_PAO"]) * xpao * inh_O
        * gly_end,
        k["m_NO"] * _m(sno, k["K_NO_PAO"]) * xpao * inh_O,
        k["k_PHA"] * pha * _m(so, k["K_O_PAO"]) * xpao * nut_P,
        k["k_PP"] * (xpao / xpp) * _m(spo, k["K_PO"]) * so / (k["g_PP"] * k["K_O_PAO"] + so)
        * xpao * pp_end,
        k["k_GLY"] * (xpha / xgly) * _m(so, k["K_O_PAO"]) * xpao * gly_end,
        k["m_O"] * _m(so, k["K_O_PAO"]) * xpao,
        k["mu_A"] * _m(snh, k["K_NH_A"]) * _m(so, k["K_A_O"]) * xa * _m(spo, k["K_P_A"]),
        k["b_A"] * xa,
    ])
