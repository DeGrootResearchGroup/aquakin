"""The two-pathway AOB N2O model as published, in plain NumPy.

Transcribed from Pocquet et al. (2016), A two pathway model for N2O emissions
by ammonium oxidizing bacteria supported by the NO/N2O variation, Water Res.
88, 948-959: Table 2 (process matrix), Table 3 (rate expressions) and Table 5
(constants at 20 degC, with theta_AOB = 0.094 1/degC for the growth rate),
read from the rendered page images before reading the model file.

- The maximum rates follow from the growth rate as Table 5 gives them:
  q_AMO = q_HAO = mu_AOB / Y_AOB, q_N2O,NN = q_HAO eta_NN and
  q_N2O,ND = q_HAO eta_ND, and so carry mu_AOB's temperature dependence.
- Process 2's ammonium limitation is Table 3's footnote: S_NH / (S_NH + 1e-12)
  (``nh_floor``).
- The free ammonia and free nitrous acid the rates use are Anthonisen et al.
  (1976)'s, which the paper cites without printing: NH3 = NH4 10^pH /
  (e^(6344/T) + 10^pH) and HNO2 = NO2 / (1 + e^(-2300/T) 10^pH), T in K.
- Units: g N/m3 (= mg N/L), g O2/m3, d (Table 5's per-hour values x 24).
"""

import numpy as np

from tests.published_rhs import monod as _m

SPECIES = ("S_NH", "S_NH2OH", "S_NO", "S_NO2", "S_N2O", "S_O2", "X_AOB")
PROCESSES = ("AMO", "HAO_growth", "HAO_NO", "N2O_NN", "N2O_ND")

#: Table 5 (per hour; x 24 to per day).
CONSTANTS = {
    "mu_AOB": 0.0325 * 24, "Y_AOB": 0.15, "i_N_BM": 0.07, "eta_ND": 0.250, "eta_NN": 0.0015,
    "K_NH3": 0.20, "K_NH2OH": 0.90, "K_HNO2": 0.004, "K_NO_HAO": 3e-4, "K_NO_NN": 0.008,
    "K_I_O2": 0.8, "K_O2_ND": 0.5, "K_O2_1": 1.0, "K_O2_2": 0.6,
}
THETA_AOB = 0.094


def stoichiometry(scale=None, **_) -> np.ndarray:
    """Table 2, shape (5, 7)."""
    p = {k: v * (scale or {}).get(k, 1.0) for k, v in CONSTANTS.items()}
    Y, iN = p["Y_AOB"], p["i_N_BM"]
    rows = [
        {"S_NH": -1.0, "S_NH2OH": 1.0, "S_O2": -8 / 7},
        {"S_NH": -iN, "S_NH2OH": -1 / Y, "S_NO": 1 / Y, "S_O2": -(12 / 7 - Y) / Y, "X_AOB": 1.0},
        {"S_NO": -1.0, "S_NO2": 1.0, "S_O2": -4 / 7},
        {"S_NH2OH": -1.0, "S_NO": -4.0, "S_NO2": 1.0, "S_N2O": 4.0},
        {"S_NH2OH": -1.0, "S_NO2": -1.0, "S_N2O": 2.0},
    ]
    return np.array([[r.get(s, 0.0) for s in SPECIES] for r in rows])


def rates(c, T_celsius, pH=7.5, nh_floor=1e-12, theta_decimals=None,
          scale=None, own_q=False, amo_on_total=None, **_) -> np.ndarray:
    """Table 3's five rates at ``T_celsius`` and ``pH``. ``own_q`` makes
    q_AMO and q_HAO constants of their own at their 20 degC value mu/Y (each
    scaled by its own factor), as a model that sets them so does.
    ``amo_on_total`` writes the AMO rate as Monod in total ammonium with that
    affinity (scaled as ``K_NHx``), as a model that departs from the paper's
    free ammonia so does."""
    scale = scale or {}
    k = {n: v * scale.get(n, 1.0) for n, v in CONSTANTS.items()}
    f = float(np.exp(THETA_AOB))
    f = f if theta_decimals is None else round(f, theta_decimals)
    mu = k["mu_AOB"] * f ** (T_celsius - 20.0)
    q_amo = q_hao = mu / k["Y_AOB"]
    if own_q:
        q20 = CONSTANTS["mu_AOB"] / CONSTANTS["Y_AOB"] * f ** (T_celsius - 20.0)
        q_amo, q_hao = q20 * scale.get("q_AMO", 1.0), q20 * scale.get("q_HAO", 1.0)
    T = T_celsius + 273.15
    h = 10.0**pH
    nh3 = c["S_NH"] * h / (np.exp(6344.0 / T) + h)
    hno2 = c["S_NO2"] / (1.0 + np.exp(-2300.0 / T) * h)
    so, nh2oh, no, x = c["S_O2"], c["S_NH2OH"], c["S_NO"], c["X_AOB"]
    f_do = so / (k["K_O2_ND"] + (1 - 2 * np.sqrt(k["K_O2_ND"] / k["K_I_O2"])) * so
                 + so * so / k["K_I_O2"])
    amo_substrate = (_m(nh3, k["K_NH3"]) if amo_on_total is None
                     else _m(c["S_NH"], amo_on_total * scale.get("K_NHx", 1.0)))
    return np.array([
        q_amo * _m(so, k["K_O2_1"]) * amo_substrate * x,
        mu * _m(so, k["K_O2_2"]) * _m(nh2oh, k["K_NH2OH"]) * _m(c["S_NH"], nh_floor) * x,
        q_hao * _m(so, k["K_O2_2"]) * _m(no, k["K_NO_HAO"]) * x,
        q_hao * k["eta_NN"] * _m(nh2oh, k["K_NH2OH"]) * _m(no, k["K_NO_NN"]) * x,
        q_hao * k["eta_ND"] * _m(nh2oh, k["K_NH2OH"]) * _m(hno2, k["K_HNO2"]) * f_do * x,
    ])
