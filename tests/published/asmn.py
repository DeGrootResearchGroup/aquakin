"""ASMN, the Activated Sludge Model for Nitrogen, as published, in plain
NumPy.

Transcribed from Hiatt & Grady (2008), An updated process model for carbon
oxidation, nitrification, and denitrification, Water Environ. Res. 80(11),
2145-2156: Table 2 (constants at 20 degC), Table 3 (rates R1-R16), Table 4
(process matrix), equations (2)-(5) (free ammonia and free nitrous acid) and
(18)-(21) (the composite maximum growth rates), read before the model file.

- **20 degC only.** Growth follows the Ratkowsky equation (17) and decay
  Arrhenius, whose constants the paper does not print (Hiatt 2006, not held);
  Table 2's values are at 20 degC.
- **mu_H** carries eq. (19)'s ammonia term S_NH / (K_N1 + S_NH); salt and the
  organic inhibitor (S_Z, S_J) are absent here, so their terms are 1.
- **Oxygen** is "mg/L as COD" in Table 1, so Table 4's oxygen coefficients
  are positive where oxygen is used; here ``S_O`` is in g O2/m3 (the
  concentration the rates' switches read), its coefficients those printed
  with the sign changed.
- **Free nitrous acid**: eq. (4) prints S_NO2 / (K_A + 10^pH), which makes FNA
  about 1e-7 of the nitrite and stops nitrite oxidation; it is read as
  Anthonisen's S_NO2 / (K_A 10^pH), with K_A = e^(-2300/(273+T)) (eq. 5).
  Free ammonia is eq. (2): S_NH 10^pH / (e^(6344/(273+T)) + 10^pH).
- **R17, R18** (an AOB inhibitor and a priority pollutant) are left out:
  their half-saturation constants are not in Table 2.
- **ANRA** (R6, R7): Table 3 prints 1.2 i_N/XB (R1 + ... - R14), which
  multiplies the ammonification rate R14 (already nitrogen) by i_N/XB; the
  text (p. 2150) defines the rate as 20 % above "the rate of nitrogen
  utilization ... the sum of the biological growth process rates ... less the
  ammonification process rate", which is read here: 1.2 (i_N/XB (R1-R5 + R9 +
  R10 + R11) - R14) (R17, R18 absent).
- **k_a** is printed in L/(mg COD h); it is read per day (0.1608 per hour
  would make ammonification 24 times ASM1's 0.08 per day and more).
- Options reproduce a model's listed choices: ``exact_nitrogen`` (16/14, 8/14,
  48/14 for the printed 1.143, 0.571, 3.43), ``kelvin`` (273.15 for eq. 2 and
  5's 273), ``fna_fraction`` (the exact HNO2 fraction S_NO2 / (1 + K_A 10^pH)),
  ``aob_growth`` (an AOB growth rate in R9's place in the ANRA sum) and
  ``anra_floor`` (the nitrogen demand floored at zero).
"""

import numpy as np

from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = ("X_S", "X_BH", "X_BA1", "X_BA2", "X_D", "S_S", "S_O", "S_NO3", "S_NO2", "S_NO",
           "S_N2O", "S_NH", "S_NS", "X_NS", "S_ALK")
PROCESSES = tuple(f"R{j}" for j in range(1, 17))

CONSTANTS = {
    "mu_H": 6.25, "b_LH": 0.408, "Y_H": 0.6, "eta_Y": 0.9, "eta_g": 0.8, "eta_g2": 0.28,
    "eta_g3": 0.16, "eta_g4": 0.35, "eta_g5": 0.35, "K_S1": 20.0, "K_S2": 20.0, "K_S3": 20.0,
    "K_S4": 20.0, "K_S5": 40.0, "K_OH1": 0.1, "K_OH2": 0.1, "K_OH3": 0.1, "K_OH4": 0.1,
    "K_OH5": 0.1, "K_NO3": 0.2, "K_NO2": 0.2, "K_NO": 0.05, "K_N2O": 0.05, "K_I3NO": 0.5,
    "K_I4NO": 0.3, "K_I5NO": 0.075, "K_6NO3": 0.1, "K_I6NO2": 0.05, "K_I6NH": 0.05,
    "K_7NO2": 0.1, "K_I7NH": 0.05, "mu_A1": 0.78, "mu_A2": 0.78, "beta_g": 6.0,
    "b_LA1": 0.096, "b_LA2": 0.096, "Y_A1": 0.18, "Y_A2": 0.06, "K_FA": 0.0075,
    "K_FNA": 0.0001, "K_S11": 20.0, "K_OA1": 0.6, "K_OA2": 1.2, "K_I9FA": 1.0,
    "K_I9FNA": 0.1, "K_I10FA": 0.2, "K_I10FNA": 0.04, "f_D": 0.08, "i_NXB": 0.086,
    "i_NXD": 0.06, "eta_h": 0.4, "k_a": 0.1608, "K_X": 0.15, "K_N1": 0.1, "k_h": 2.208,
}


def _p(scale):
    return {k: v * (scale or {}).get(k, 1.0) for k, v in CONSTANTS.items()}


def stoichiometry(scale=None, exact_nitrogen=False, **_) -> np.ndarray:
    """Table 4, shape (16, 15)."""
    p = _p(scale)
    r32, r16, r1p14, r3p43 = ((16 / 14, 8 / 14, 16 / 14, 48 / 14) if exact_nitrogen
                              else (1.143, 0.571, 1.14, 3.43))
    YH, ey, iN, iD, fD = p["Y_H"], p["eta_Y"], p["i_NXB"], p["i_NXD"], p["f_D"]
    Ye = YH * ey
    A = (1 - Ye) / (r32 * Ye)
    B = (1 - Ye) / (r16 * Ye)
    C = -iN / 14 + (1 - Ye) / (14 * r16 * Ye)
    D = -iN / 14 - 1 / (7 * p["Y_A1"])
    grow = {"S_NH": -iN, "S_ALK": -iN / 14}

    def lysis(biomass):
        return {"X_S": 1 - fD, biomass: -1.0, "X_D": fD, "X_NS": iN - fD * iD}

    rows = [
        {"X_BH": 1.0, "S_S": -1 / YH, "S_O": (1 - YH) / YH, **grow},
        {"X_BH": 1.0, "S_S": -1 / Ye, "S_NO3": -A, "S_NO2": A, **grow},
        {"X_BH": 1.0, "S_S": -1 / Ye, "S_NO2": -B, "S_NO": B, "S_NH": -iN, "S_ALK": C},
        {"X_BH": 1.0, "S_S": -1 / Ye, "S_NO": -B, "S_N2O": B, **grow},
        {"X_BH": 1.0, "S_S": -1 / Ye, "S_N2O": -B, **grow},
        {"S_S": -r1p14, "S_NO3": -1.0, "S_NO2": 1.0},
        {"S_S": -r3p43, "S_NO2": -1.0, "S_NH": 1.0, "S_ALK": 1 / 7},
        lysis("X_BH"),
        {"X_BA1": 1.0, "S_O": (r3p43 - p["Y_A1"]) / p["Y_A1"], "S_NO2": 1 / p["Y_A1"],
         "S_NH": -iN - 1 / p["Y_A1"], "S_ALK": D},
        {"X_BA2": 1.0, "S_O": (r1p14 - p["Y_A2"]) / p["Y_A2"], "S_NO3": 1 / p["Y_A2"],
         "S_NO2": -1 / p["Y_A2"], **grow},
        {"X_BA2": 1.0, "S_S": -1 / YH, "S_O": (1 - YH) / YH, **grow},
        lysis("X_BA1"),
        lysis("X_BA2"),
        {"S_NH": 1.0, "S_NS": -1.0, "S_ALK": 1 / 14},
        {"X_S": -1.0, "S_S": 1.0},
        {"S_NS": 1.0, "X_NS": -1.0},
    ]
    out = np.array([[r.get(s, 0.0) for s in SPECIES] for r in rows])
    out[:, SPECIES.index("S_O")] *= -1.0  # printed as COD; here g O2
    return out


def free_ammonia_and_nitrous_acid(s_nh, s_no2, T_celsius, pH, kelvin=273.0, fna_fraction=False):
    """Eqs. (2)-(5), free nitrous acid read as S_NO2 / (K_A 10^pH) (or, with
    ``fna_fraction``, the exact fraction S_NO2 / (1 + K_A 10^pH))."""
    T = kelvin + T_celsius
    h = 10.0**pH
    fa = s_nh * h / (np.exp(6344.0 / T) + h)
    ka_h = np.exp(-2300.0 / T) * h
    fna = s_no2 / (1.0 + ka_h) if fna_fraction else s_no2 / ka_h
    return fa, fna


def rates(c, T_celsius=20.0, pH=7.5, scale=None, kelvin=273.0, fna_fraction=False,
          aob_growth=None, anra_floor=False, **_) -> np.ndarray:
    """Table 3's R1-R16 at 20 degC (the module docstring says why, and what
    the options are)."""
    k = _p(scale)
    ss, so, no3, no2, no, n2o, snh = (c["S_S"], c["S_O"], c["S_NO3"], c["S_NO2"], c["S_NO"],
                                      c["S_N2O"], c["S_NH"])
    xbh, xa1, xa2, xs, xns, sns = c["X_BH"], c["X_BA1"], c["X_BA2"], c["X_S"], c["X_NS"], c["S_NS"]
    fa, fna = free_ammonia_and_nitrous_acid(snh, no2, T_celsius, pH, kelvin, fna_fraction)
    mu = k["mu_H"] * _m(snh, k["K_N1"]) * xbh
    r1 = mu * _m(ss, k["K_S1"]) * _m(so, k["K_OH1"])
    r2 = mu * k["eta_g2"] * _m(ss, k["K_S2"]) * _m(no3, k["K_NO3"]) * _i(so, k["K_OH2"])
    r3 = (mu * k["eta_g3"] * _m(ss, k["K_S3"]) * _m(no2, k["K_NO2"]) * _i(so, k["K_OH3"])
          * _i(no, k["K_I3NO"]))
    r4 = (mu * k["eta_g4"] * _m(ss, k["K_S4"]) * no / (k["K_NO"] + no + no * no / k["K_I4NO"])
          * _i(so, k["K_OH4"]))
    r5 = (mu * k["eta_g5"] * _m(ss, k["K_S5"]) * _m(n2o, k["K_N2O"]) * _i(so, k["K_OH5"])
          * _i(no, k["K_I5NO"]))
    r9 = (k["mu_A1"] * xa1 * fa / (k["K_FA"] + fa + fa * fa / k["K_I9FA"]) * _m(so, k["K_OA1"])
          * _i(fna, k["K_I9FNA"]))
    r10 = (k["mu_A2"] * xa2 * fna / (k["K_FNA"] + fna + fna * fna / k["K_I10FNA"])
           * _m(so, k["K_OA2"]) * _i(fa, k["K_I10FA"]))
    r11 = k["beta_g"] * _m(ss, k["K_S11"]) * r10
    r14 = k["k_a"] * sns * xbh
    growth_A1 = r9 if aob_growth is None else aob_growth
    using = k["i_NXB"] * (r1 + r2 + r3 + r4 + r5 + growth_A1 + r10 + r11) - r14
    if anra_floor:
        using = max(using, 0.0)
    r6 = 1.2 * _m(no3, k["K_6NO3"]) * _i(snh, k["K_I6NH"]) * _i(no2, k["K_I6NO2"]) * using
    r7 = 1.2 * _m(no2, k["K_7NO2"]) * _i(snh, k["K_I7NH"]) * using
    nox = no3 + no2 + no + n2o
    r15 = (k["k_h"] * xbh * (xs / xbh) / (k["K_X"] + xs / xbh)
           * (_m(so, k["K_OH1"]) + k["eta_h"] * _i(so, k["K_OH1"]) * _m(nox, k["K_NO3"])))
    return np.array([r1, r2, r3, r4, r5, r6, r7, k["b_LH"] * xbh, r9, r10, r11,
                     k["b_LA1"] * xa1, k["b_LA2"] * xa2, r14, r15, r15 * xns / xs])
