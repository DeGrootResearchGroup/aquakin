"""The two-pathway AOB N2O model as published, in plain NumPy.

Transcribed from Pocquet et al. (2016), A two pathway model for N2O emissions
by ammonium oxidizing bacteria supported by the NO/N2O variation, Water Res.
88, 948-959: Table 2 (process matrix), Table 3 (rate expressions) and Table 5
(constants at 20 degC, with theta_AOB = 0.094 1/degC for the growth rate),
read from the rendered page images before reading the model files. The one
transcription of these tables: ``asmn_n2o`` (Hiatt & Grady's ASMN with these
five processes in place of its R9) and ``asm3_2step_n2o`` both use it.

- The maximum rates follow from the growth rate as Table 5 gives them:
  q_AMO = q_HAO = mu_AOB / Y_AOB, q_N2O,NN = q_HAO eta_NN and
  q_N2O,ND = q_HAO eta_ND, and so carry mu_AOB's temperature dependence.
- Process 2's ammonium limitation is Table 3's footnote: S_NH / (S_NH + 1e-12).
- Free ammonia and free nitrous acid: the paper cites Anthonisen et al. (1976)
  without printing them. Hiatt & Grady (2008), Eqs 2-5, print them as
  NH3 = NH4 10^pH / (e^(6344 / (273 + T)) + 10^pH) and
  HNO2 = NO2 / (e^(-2300 / (273 + T)) 10^pH), T in degC; see ``asmn_n2o`` for
  how Eqs 4 and 5 are read. A model that writes T in kelvin (273.15) or the
  exact acid fraction 1 / (1 + K_A 10^pH) takes ``zero_celsius`` and
  ``plus_one``.
- The matrix has no alkalinity; ``rows`` gives it as the charge of each
  reaction, ammonium and nitrite charged and the rest uncharged (mol/m3 per
  g N/m3).
- Units: g N/m3 (= mg N/L), g O2/m3, d (Table 5's per-hour values x 24).
"""

import numpy as np

from tests.published_rhs import monod as _m

SPECIES = ("S_NH", "S_NH2OH", "S_NO", "S_NO2", "S_N2O", "S_O2", "X_AOB", "S_ALK")
PROCESSES = ("AMO", "HAO_growth", "HAO_NO", "N2O_NN", "N2O_ND")

#: Table 5, at 20 degC; mu_AOB is printed per hour.
CONSTANTS = {
    "mu_AOB": 0.0325 * 24.0, "Y_AOB": 0.15, "i_NBM": 0.07, "eta_ND": 0.250, "eta_NN": 0.0015,
    "K_NH3_AOB": 0.20, "K_NH2OH": 0.90, "K_HNO2": 0.004, "K_NO_HAO": 3e-4, "K_NO_NN": 0.008,
    "K_I_O2": 0.8, "K_O2_ND": 0.5, "K_O2_1": 1.0, "K_O2_2": 0.6,
}
#: Table 5's heading: "Arrhenius equation with theta_AOB = 0.094 for growth rate".
THETA_AOB = 0.094


def free_ammonia(S_NH, pH, T_celsius, zero_celsius=273.0):
    """Free ammonia, g N/m3 (Hiatt & Grady Eqs 2 and 3)."""
    return S_NH * 10**pH / (np.exp(6344.0 / (zero_celsius + T_celsius)) + 10**pH)


def free_nitrous_acid(S_NO2, pH, T_celsius, zero_celsius=273.0, plus_one=False):
    """Free nitrous acid, g N/m3 (Hiatt & Grady Eqs 4 and 5 as the module
    docstring reads them); ``plus_one`` keeps the total of acid and nitrite,
    S_NO2 / (1 + K_A 10^pH)."""
    return S_NO2 / (float(plus_one) + np.exp(-2300.0 / (zero_celsius + T_celsius)) * 10**pH)


def rows(k, oxygen="S_O2", biomass="X_AOB", ammonium="S_NH", alkalinity="S_ALK") -> list:
    """Table 2's five rows as ``{species: coefficient}``, under the caller's
    names, with each reaction's charge as ``alkalinity``."""
    Y, i = k["Y_AOB"], k["i_NBM"]
    return [
        {ammonium: -1.0, "S_NH2OH": 1.0, oxygen: -8 / 7, alkalinity: -1 / 14},
        {ammonium: -i, "S_NH2OH": -1 / Y, "S_NO": 1 / Y, oxygen: -(12 / 7 - Y) / Y,
         biomass: 1.0, alkalinity: -i / 14},
        {"S_NO": -1.0, "S_NO2": 1.0, oxygen: -4 / 7, alkalinity: -1 / 14},
        {"S_NH2OH": -1.0, "S_NO": -4.0, "S_NO2": 1.0, "S_N2O": 4.0, alkalinity: -1 / 14},
        {"S_NH2OH": -1.0, "S_NO2": -1.0, "S_N2O": 2.0, alkalinity: 1 / 14},
    ]


def process_rates(k, *, so, nh, noh, no, fna, x, mu, q_amo, q_hao, amo, nh_floor=1e-12):
    """Table 3's five rates, g/m3/d. ``amo`` is process 1's substrate and
    oxygen switches (Table 3's are ``monod(so, K_O2_1) * monod(fa, K_NH3_AOB)``),
    so a model that writes them otherwise passes its own."""
    hao = _m(so, k["K_O2_2"])
    kd, ki = k["K_O2_ND"], k["K_I_O2"]
    f_nd = so / (kd + (1 - 2 * np.sqrt(kd / ki)) * so + so**2 / ki)
    return np.array([
        q_amo * amo * x,
        mu * hao * _m(noh, k["K_NH2OH"]) * nh / (nh + nh_floor) * x,
        q_hao * hao * _m(no, k["K_NO_HAO"]) * x,
        q_hao * k["eta_NN"] * _m(noh, k["K_NH2OH"]) * _m(no, k["K_NO_NN"]) * x,
        q_hao * k["eta_ND"] * _m(noh, k["K_NH2OH"]) * _m(fna, k["K_HNO2"]) * f_nd * x,
    ])


def stoichiometry(scale=None, **_) -> np.ndarray:
    """Table 2, shape (5, 8), over :data:`SPECIES`."""
    k = {n: v * (scale or {}).get(n, 1.0) for n, v in CONSTANTS.items()}
    return np.array([[r.get(s, 0.0) for s in SPECIES] for r in rows(k)])


def rates(c, T_celsius, pH=7.5, nh_floor=1e-12, theta_decimals=None, scale=None, own_q=False,
          amo_on_total=None, zero_celsius=273.0, plus_one=False, **_) -> np.ndarray:
    """Table 3's five rates at ``T_celsius`` and ``pH``, over :data:`SPECIES`.

    ``theta_decimals`` rounds exp(theta_AOB) as a model that writes it so does.
    ``own_q`` makes q_AMO and q_HAO constants of their own at their 20 degC
    value mu/Y (each scaled by its own factor), as a model that sets them so
    does. ``amo_on_total`` writes the AMO rate as Monod in total ammonium with
    that affinity (scaled as ``K_NHx``), as a model that departs from the
    paper's free ammonia so does. ``zero_celsius`` and ``plus_one`` are
    :func:`free_ammonia`'s and :func:`free_nitrous_acid`'s.
    """
    scale = scale or {}
    k = {n: v * scale.get(n, 1.0) for n, v in CONSTANTS.items()}
    f = float(np.exp(THETA_AOB))
    f = f if theta_decimals is None else round(f, theta_decimals)
    mu = k["mu_AOB"] * f ** (T_celsius - 20.0)
    q_amo = q_hao = mu / k["Y_AOB"]
    if own_q:
        q20 = CONSTANTS["mu_AOB"] / CONSTANTS["Y_AOB"] * f ** (T_celsius - 20.0)
        q_amo, q_hao = q20 * scale.get("q_AMO", 1.0), q20 * scale.get("q_HAO", 1.0)
    so, nh = c["S_O2"], c["S_NH"]
    fa = free_ammonia(nh, pH, T_celsius, zero_celsius)
    fna = free_nitrous_acid(c["S_NO2"], pH, T_celsius, zero_celsius, plus_one)
    amo = _m(so, k["K_O2_1"]) * (_m(fa, k["K_NH3_AOB"]) if amo_on_total is None
                                 else _m(nh, amo_on_total * scale.get("K_NHx", 1.0)))
    return process_rates(k, so=so, nh=nh, noh=c["S_NH2OH"], no=c["S_NO"], fna=fna,
                         x=c["X_AOB"], mu=mu, q_amo=q_amo, q_hao=q_hao, amo=amo,
                         nh_floor=nh_floor)
