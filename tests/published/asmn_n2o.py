"""The ASMN model with a two-pathway AOB as published, in plain NumPy.

Two papers, joined where the first's process R9 (ammonia oxidation by AOB in
one step) is replaced by the second's five AOB processes:

- Hiatt & Grady (2008), Water Environment Research 80(11), 2145-2156: Table 1
  (components), Table 2 (parameters at 20 degC), Table 3 (rate equations),
  Table 4 (process matrix, with its A, B, C and D) and Eqs 2-5 (free ammonia
  and free nitrous acid). Processes R1-R8 and R10-R16, and R9's rate law.
- Pocquet et al. (2016), Water Research 88, 948-959: Tables 2 (matrix), 3 (rate
  expressions) and 5 (parameters). Processes 1-5.

The tables were read from page images and checked against the text layer,
before the model file was opened. (The model's entry in the user docs had been
read: it names the choices of rate law and ammonification unit below.)

How the printed equations are read:

- **Eqs 4 and 5, free nitrous acid.** They print S_NO2 / (K_A + 10^pH) with
  K_A = e^-[2,300 (273 + T)], which is zero in any arithmetic. Anthonisen et
  al. (1976), whom they cite, have K_A x 10^pH and 2,300 / (273 + T), and the
  paper's Fig. 2 settles it: its curve peaks near 190 mg N/L of nitrite at pH
  7.6 and 32 degC, which the printed form makes 5e-6 mg/L of free nitrous
  acid, far below the K_FNA of 1e-4, and the product form 9e-3.
- **K_FNA is Table 2's**, 1e-4 mg/L. The curves of Figs 2 and 3 (32 degC) are not
  drawn with it: they need about 1e-3, with K_I10FNA 0.04 to 0.09. The paper
  does not say why; Table 2 states the model's defaults.
- **k_a's unit.** Table 2 prints 0.1608 L/(mg COD h); every other starred rate
  is per day, and 0.1608 per hour would be some fifty times ASM1's 0.08
  m3/(g COD d). Read as per day.
- **Dissolved oxygen** is "mg/L as COD" (Table 1), so Table 4 prints its
  consumption as a positive coefficient; here it is oxygen, with the sign
  changed.
- **K_OH in R3's numerator** (Table 3) is K_OH3, as in its denominator.
- **R11's K_S1** (Table 3) is Table 2's K_S11, "half-saturation coefficient for
  substrate, S_S, R11"; both are 20.
- **Nitrogen gas** has no column in Table 4; R5 reduces its B of nitrous oxide to
  it (Table 3's description), so S_N2 gains B.
- **R17, R18** (an inhibitory and a special-interest compound) and the salt
  terms are not carried: they are zero without S_J, S_W and S_Z.
- **K_N1.** Table 3 leaves out, "to emphasize the most important factors", a
  factor S_NH / (K_N1 + S_NH) of the heterotrophs' maximum growth rate (Eq.
  19): ``ammonia_limited_growth`` puts it in.
- **R6 and R7** follow the sum of the growth rates less R14. The first is in
  COD and the second in nitrogen, though the text calls the sum "the rate of
  nitrogen utilization": ``ammonification_in_nitrogen`` takes i_N/XB times the
  growth, less R14, in place of i_N/XB times both.

Pocquet's matrix has no alkalinity: it is the charge of his reactions with
ammonium, nitrite and the rest uncharged, which gives the same total as
Table 4's D for ammonium oxidized to nitrite.
"""

import numpy as np

from tests.published_rhs import inhibition as _i
from tests.published_rhs import monod as _m

SPECIES = (
    "X_S", "X_BH", "X_BA1", "X_BA2", "X_D", "S_S", "S_O", "S_NO3", "S_NO2", "S_NO", "S_N2O",
    "S_N2", "S_NH", "S_NS", "X_NS", "S_ALK", "S_NH2OH",
)

PROCESSES = (
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",
    "AOB1", "AOB2", "AOB3", "AOB4", "AOB5",
    "R10", "R11", "R12", "R13", "R14", "R15", "R16",
)

#: Hiatt & Grady (2008) Table 2, at 20 degC, per day.
HIATT_GRADY = {
    "mu_H": 6.25, "b_LH": 0.408, "Y_H": 0.6, "eta_Y": 0.9,
    "eta_g2": 0.28, "eta_g3": 0.16, "eta_g4": 0.35, "eta_g5": 0.35,
    "K_S1": 20.0, "K_S2": 20.0, "K_S3": 20.0, "K_S4": 20.0, "K_S5": 40.0,
    "K_OH1": 0.1, "K_OH2": 0.1, "K_OH3": 0.1, "K_OH4": 0.1, "K_OH5": 0.1,
    "K_NO3": 0.2, "K_NO2": 0.2, "K_NO": 0.05, "K_N2O": 0.05,
    "K_I3NO": 0.5, "K_I4NO": 0.3, "K_I5NO": 0.075,
    "K_6NO3": 0.1, "K_I6NO2": 0.05, "K_I6NH": 0.05, "K_7NO2": 0.1, "K_I7NH": 0.05,
    "mu_A2": 0.78, "beta_g": 6.0, "b_LA1": 0.096, "b_LA2": 0.096, "Y_A2": 0.06,
    "K_FA": 0.0075, "K_FNA": 0.0001, "K_S11": 20.0, "K_OA1": 0.6, "K_OA2": 1.2,
    "K_I9FA": 1.0, "K_I9FNA": 0.1, "K_I10FA": 0.2, "K_I10FNA": 0.04,
    "f_D": 0.08, "i_NXB": 0.086, "i_NXD": 0.06, "eta_h": 0.4, "k_a": 0.1608, "K_X": 0.15,
    "K_N1": 0.1, "k_h": 2.208,
    "f_ANRA": 1.2,  # printed as a number in Eqs 12 and 13
}
#: Table 2's AOB growth rate and yield, which Pocquet's processes replace.
HIATT_GRADY_AOB = {"mu_A1": 0.78, "Y_A1": 0.18}

#: Pocquet et al. (2016) Table 5, at 20 degC; mu_AOB is printed per hour.
POCQUET = {
    "mu_AOB": 0.0325 * 24.0, "Y_AOB": 0.15, "i_NBM": 0.07, "eta_ND": 0.250, "eta_NN": 0.0015,
    "K_NH3_AOB": 0.20, "K_NH2OH": 0.90, "K_HNO2": 0.004, "K_NO_HAO": 3e-4, "K_NO_NN": 0.008,
    "K_I_O2": 0.8, "K_O2_ND": 0.5, "K_O2_1": 1.0, "K_O2_2": 0.6,
}
#: Table 5's heading: "Arrhenius equation with theta_AOB = 0.094 for growth rate".
THETA_AOB = 0.094


def constants(scale=None, shared=None) -> dict:
    """Both papers' constants at 20 degC; ``scale`` multiplies the named ones,
    and ``shared`` ``{constant: other}`` gives one the value of another."""
    k = {**HIATT_GRADY, **HIATT_GRADY_AOB, **POCQUET}
    for name, factor in (scale or {}).items():
        k[name] = k[name] * factor
    for name, other in (shared or {}).items():
        k[name] = k[other]
    return k


def free_ammonia(S_NH, pH, T_celsius, zero_celsius=273.0):
    """Eqs 2 and 3, mg N/L."""
    return S_NH * 10**pH / (np.exp(6344.0 / (zero_celsius + T_celsius)) + 10**pH)


def free_nitrous_acid(S_NO2, pH, T_celsius, zero_celsius=273.0, plus_one=False):
    """Eqs 4 and 5 as the module docstring reads them, mg N/L; ``plus_one``
    keeps the total of acid and nitrite, S_NO2 / (1 + K_A 10^pH)."""
    return S_NO2 / (float(plus_one) + np.exp(-2300.0 / (zero_celsius + T_celsius)) * 10**pH)


def andrews(s, k, ki):
    """The Andrews (1968) switch S / (K + S + S^2 / K_I)."""
    return s / (k + s + s**2 / ki)


def stoichiometry(scale=None, shared=None, exact_nitrogen=False, **_) -> np.ndarray:
    """Table 4 of Hiatt & Grady with R9 replaced by Table 2 of Pocquet.

    ``exact_nitrogen`` uses 8/7, 4/7 and 24/7 g O2 per g N where Table 4
    prints 1.143 (1.14), 0.571 and 3.43.
    """
    k = constants(scale, shared)
    YH, Yan, YA2 = k["Y_H"], k["Y_H"] * k["eta_Y"], k["Y_A2"]
    iB, iD, fD = k["i_NXB"], k["i_NXD"], k["f_D"]
    o1, o1b, o2, o3 = (8 / 7, 8 / 7, 4 / 7, 24 / 7) if exact_nitrogen else (1.143, 1.14, 0.571, 3.43)
    A = (1 - Yan) / (o1 * Yan)
    B = (1 - Yan) / (o2 * Yan)
    C = -iB / 14 + (1 - Yan) / (14 * (o2 * Yan))
    grow = {"X_BH": 1.0, "S_NH": -iB, "S_ALK": -iB / 14}
    anoxic = {**grow, "S_S": -1 / Yan}
    lysis = {"X_S": 1 - fD, "X_D": fD, "X_NS": iB - fD * iD}
    Y, i = k["Y_AOB"], k["i_NBM"]
    rows = {
        "R1": {**grow, "S_S": -1 / YH, "S_O": -(1 - YH) / YH},
        "R2": {**anoxic, "S_NO3": -A, "S_NO2": A},
        "R3": {**anoxic, "S_NO2": -B, "S_NO": B, "S_ALK": C},
        "R4": {**anoxic, "S_NO": -B, "S_N2O": B},
        "R5": {**anoxic, "S_N2O": -B, "S_N2": B},
        "R6": {"S_S": -o1b, "S_NO3": -1.0, "S_NO2": 1.0},
        "R7": {"S_S": -o3, "S_NO2": -1.0, "S_NH": 1.0, "S_ALK": 1 / 7},
        "R8": {**lysis, "X_BH": -1.0},
        "AOB1": {"S_NH": -1.0, "S_NH2OH": 1.0, "S_O": -8 / 7, "S_ALK": -1 / 14},
        "AOB2": {"S_NH": -i, "S_NH2OH": -1 / Y, "S_NO": 1 / Y, "S_O": -(12 / 7 - Y) / Y,
                 "X_BA1": 1.0, "S_ALK": -i / 14},
        "AOB3": {"S_NO": -1.0, "S_NO2": 1.0, "S_O": -4 / 7, "S_ALK": -1 / 14},
        "AOB4": {"S_NH2OH": -1.0, "S_NO": -4.0, "S_NO2": 1.0, "S_N2O": 4.0, "S_ALK": -1 / 14},
        "AOB5": {"S_NH2OH": -1.0, "S_NO2": -1.0, "S_N2O": 2.0, "S_ALK": 1 / 14},
        "R10": {"X_BA2": 1.0, "S_O": -(o1b - YA2) / YA2, "S_NO3": 1 / YA2, "S_NO2": -1 / YA2,
                "S_NH": -iB, "S_ALK": -iB / 14},
        "R11": {"X_BA2": 1.0, "S_S": -1 / YH, "S_O": -(1 - YH) / YH, "S_NH": -iB,
                "S_ALK": -iB / 14},
        "R12": {**lysis, "X_BA1": -1.0},
        "R13": {**lysis, "X_BA2": -1.0},
        "R14": {"S_NH": 1.0, "S_NS": -1.0, "S_ALK": 1 / 14},
        "R15": {"X_S": -1.0, "S_S": 1.0},
        "R16": {"S_NS": 1.0, "X_NS": -1.0},
    }
    return np.array([[rows[p].get(s, 0.0) for s in SPECIES] for p in PROCESSES])


def rates(c, T_celsius, scale=None, *, pH, shared=None, theta=THETA_AOB, zero_celsius=273.0,
          plus_one=False, asmn_ammonia_oxidation=False, ammonification_in_nitrogen=False,
          ammonia_limited_growth=False, **_) -> np.ndarray:
    """The 20 process rates, g/m3/d: Table 3 of Hiatt & Grady and Table 3 of
    Pocquet, at ``pH`` and ``T_celsius``.

    ``asmn_ammonia_oxidation`` gives Pocquet's process 1 the switches of R9
    (Andrews in free ammonia, K_OA1 for oxygen, K_I9FNA) in place of his own;
    the other options are in the module docstring and the functions above.
    """
    k = constants(scale, shared)
    ss, so, no3, no2, no, n2o, nh, noh = (c[s] for s in (
        "S_S", "S_O", "S_NO3", "S_NO2", "S_NO", "S_N2O", "S_NH", "S_NH2OH"))
    xs, xh, xa1, xa2 = c["X_S"], c["X_BH"], c["X_BA1"], c["X_BA2"]
    fa = free_ammonia(nh, pH, T_celsius, zero_celsius)
    fna = free_nitrous_acid(no2, pH, T_celsius, zero_celsius, plus_one)
    mu_H = k["mu_H"] * (_m(nh, k["K_N1"]) if ammonia_limited_growth else 1.0)
    r1 = mu_H * xh * _m(ss, k["K_S1"]) * _m(so, k["K_OH1"])
    r2 = (mu_H * k["eta_g2"] * xh * _m(ss, k["K_S2"]) * _m(no3, k["K_NO3"])
          * _i(so, k["K_OH2"]))
    r3 = (mu_H * k["eta_g3"] * xh * _m(ss, k["K_S3"]) * _m(no2, k["K_NO2"])
          * _i(so, k["K_OH3"]) * _i(no, k["K_I3NO"]))
    r4 = (mu_H * k["eta_g4"] * xh * _m(ss, k["K_S4"]) * andrews(no, k["K_NO"], k["K_I4NO"])
          * _i(so, k["K_OH4"]))
    r5 = (mu_H * k["eta_g5"] * xh * _m(ss, k["K_S5"]) * _m(n2o, k["K_N2O"])
          * _i(so, k["K_OH5"]) * _i(no, k["K_I5NO"]))
    # Pocquet's five; the maximum rates follow from mu_AOB (Table 5's last rows).
    mu = k["mu_AOB"] * np.exp(theta * (T_celsius - 20.0))
    q = mu / k["Y_AOB"]
    hao = _m(so, k["K_O2_2"])
    if asmn_ammonia_oxidation:
        amo = andrews(fa, k["K_FA"], k["K_I9FA"]) * _m(so, k["K_OA1"]) * _i(fna, k["K_I9FNA"])
    else:
        amo = _m(so, k["K_O2_1"]) * _m(fa, k["K_NH3_AOB"])
    kd, ki = k["K_O2_ND"], k["K_I_O2"]
    f_nd = so / (kd + (1 - 2 * np.sqrt(kd / ki)) * so + so**2 / ki)
    a1 = q * amo * xa1
    a2 = mu * hao * _m(noh, k["K_NH2OH"]) * nh / (nh + 1e-12) * xa1
    a3 = q * hao * _m(no, k["K_NO_HAO"]) * xa1
    a4 = q * k["eta_NN"] * _m(noh, k["K_NH2OH"]) * _m(no, k["K_NO_NN"]) * xa1
    a5 = q * k["eta_ND"] * _m(noh, k["K_NH2OH"]) * _m(fna, k["K_HNO2"]) * f_nd * xa1
    r10 = (k["mu_A2"] * xa2 * andrews(fna, k["K_FNA"], k["K_I10FNA"]) * _m(so, k["K_OA2"])
           * _i(fa, k["K_I10FA"]))
    r11 = k["beta_g"] * _m(ss, k["K_S11"]) * r10
    r14 = k["k_a"] * c["S_NS"] * xh
    growth = r1 + r2 + r3 + r4 + r5 + a2 + r10 + r11
    if ammonification_in_nitrogen:
        demand = k["i_NXB"] * (growth - a2) + k["i_NBM"] * a2 - r14
    else:
        demand = k["i_NXB"] * (growth - r14)
    r6 = k["f_ANRA"] * demand * _m(no3, k["K_6NO3"]) * _i(nh, k["K_I6NH"]) * _i(no2, k["K_I6NO2"])
    r7 = k["f_ANRA"] * demand * _m(no2, k["K_7NO2"]) * _i(nh, k["K_I7NH"])
    nox = no3 + no2 + no + n2o
    r15 = (k["k_h"] * xh * _m(xs / xh, k["K_X"])
           * (_m(so, k["K_OH1"]) + k["eta_h"] * _i(so, k["K_OH1"]) * _m(nox, k["K_NO3"])))
    return np.array([
        r1, r2, r3, r4, r5, r6, r7, k["b_LH"] * xh, a1, a2, a3, a4, a5, r10, r11,
        k["b_LA1"] * xa1, k["b_LA2"] * xa2, r14, r15, r15 * c["X_NS"] / xs,
    ])
