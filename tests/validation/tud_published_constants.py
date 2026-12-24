"""The constants of the TUD model as van Veldhuizen et al. (1999) published it,
mapped onto the shipped ``asm2d_tud`` (Meijer 2004).

The full-scale validations at Holten (van Veldhuizen et al. 1999) and
Hardenberg (Meijer et al. 2001) ran this published set, with the plant's own
calibrated values on top. A run "with the authors' constants" sets every
constant of that set that has a counterpart in the shipped equations, not only
the calibrated ones. Each entry of ``MAPPING`` says what the paper gives, what
the shipped model has, and whether the run takes the paper's value, and why.

Sources: van Veldhuizen et al. (1999), Table 3 (the PAO constants; "other
parameters used are the same as in ASM2"); for the heterotroph, nitrifier and
hydrolysis constants, ASM2's typical values as the IWA report reproduces them
(Henze et al. 2000, STR 9: Table 4.2 and the heterotroph, hydrolysis and
nitrifier rows of Table 4.3, which ASM2d keeps from ASM2). All at 20 degC.
Written down, and committed, before the run that uses it. The temperature
coefficients (``PUBLISHED_THETA``) were added after the first run of A', when
a re-reading of the paper's model section found them unmapped.
"""

import functools
import math
from dataclasses import dataclass

import aquakin


@dataclass(frozen=True)
class Entry:
    paper: str  # the paper's symbol
    paper_value: float | None
    shipped: str | None  # the shipped parameter, None where it has no counterpart
    mapped: bool  # the run takes the paper's value
    why: str


MAPPING = (
    # --- PAO kinetics (van Veldhuizen et al. 1999, Table 3) -----------------------
    Entry("q_s,max", 9.67, "qAc", True, "anaerobic acetate uptake rate, same process"),
    Entry("K_PA", 4.0, "Kac", True, "equal already"),
    Entry("K_PNO3", 1.40, "KNO_PAO", True, "PAO nitrate affinity"),
    Entry("K_PO2", 0.20, "KO_PAO", True, "equal already"),
    Entry("K_PALK", 0.10, "KHCO_PAO", True, "0.1 mol HCO3/m3 = 1e-4 kmol/m3, the model's unit"),
    Entry("K_PNH4", 0.05, "KN_H", True, "equal already (the shipped model shares it)"),
    Entry("K_PPO4", 0.01, "KP_PAO", True, "PAO phosphate affinity for growth"),
    Entry("K_PPPO4", 3.10, "KPO", True, "phosphate affinity of poly-P storage"),
    Entry("K_PPHA", 0.01, "KPHA", True, "equal already"),
    Entry("K_PGLY", 0.01, "KGLY", True, "equal already"),
    Entry("K_PPP", 0.01, "KPP", True, "equal already"),
    Entry("g_PP", 0.10, "gPP", True, "affinity reduction of poly-P storage"),
    Entry("k_PHA", 7.55, "qPHA", True, "PHA consumption; the 2001 rate law (f_PHA^(2/3)) differs"),
    Entry("k_GLY", 1.09, "qGLY", True, "glycogen formation; the 2004 rate law (eq. 6.2) differs"),
    Entry("k_PP", 0.05, "qPP", True,
          "Table 7's pre-calibration value, which the simulations used; Table 3 prints 0.45"),
    Entry("eta_PNO3", 0.50, "etaNO_PAO", True, "anoxic reduction factor of PAO activity"),
    Entry("m_AN", 0.05, "mAN", True, "equal already"),
    Entry("Y_PO4", 0.36, "YPO_AN", True, "phosphate released per acetate taken up"),
    Entry("Y_PHA", 1.50, "YSA_AN", True, "equal already"),
    Entry("m_O, m_NO", None, "mO, mNO", False,
          "printed as functions of m_ATP and delta with typesetting errors (Table 3's footnote);"
          " Meijer (2004) recomputed them from the same m_ATP 0.456 and delta 1.8"),
    Entry("aerobic and anoxic yields", None, "YPHA_O, YPP_O, YGLY_O, ..._NO", False,
          "the same delta-based stoichiometry, recomputed by Meijer (2004) where the earlier"
          " publications carried rounding and typesetting errors"),
    Entry("(none)", None, "qAc_NO", False, "anoxic acetate storage is a 2004 process with no 1999 counterpart"),
    Entry("(none)", None, "fPP_max, fGLY_max, KfPP, KfGLY, KfPHA", False,
          "the storage-ceiling and ratio terms are 2004 additions with no 1999 counterpart"),
    # --- Heterotrophs and hydrolysis (ASM2) ---------------------------------------
    Entry("K_h", 3.0, "qh", True, "equal already"),
    Entry("eta_NO3 (hydrolysis)", 0.60, "etaNO_HYD", True, "anoxic hydrolysis reduction"),
    Entry("eta_fe", 0.40, "etafe", True, "anaerobic hydrolysis reduction"),
    Entry("K_O2 (hydrolysis)", 0.20, "KO_HYD", True, "equal already"),
    Entry("K_NO3 (hydrolysis)", 0.50, "KNO_HYD", True, "equal already"),
    Entry("K_X", 0.10, "KX", True, "equal already"),
    Entry("mu_H", 6.0, "muH", True, "equal already"),
    Entry("q_fe", 3.0, "qfe", True, "equal already"),
    Entry("eta_NO3 (heterotrophs)", 0.80, "etaNO_H", True, "equal already"),
    Entry("b_H", 0.40, "bH", True, "equal already"),
    Entry("K_O2 (heterotrophs)", 0.20, "KO_H", True, "equal already"),
    Entry("K_F", 4.0, "KF", True, "equal already"),
    Entry("K_fe", 4.0, "Kfe", True, "fermentation affinity"),
    Entry("K_NO3 (heterotrophs)", 0.50, "KNO_H", True, "equal already"),
    Entry("K_P (heterotrophs)", 0.01, "KP_H", True, "equal already"),
    Entry("K_ALK (heterotrophs)", 0.10, "KHCO_H", True, "0.1 mol/m3, equal already"),
    Entry("Y_H", 0.625, "YH", True, "the shipped 0.63 is the rounded value"),
    Entry("f_XI", 0.10, "fXI_H", True, "equal already"),
    # --- Nitrifiers (ASM2) --------------------------------------------------------
    Entry("mu_AUT", 1.0, "muA", True, "equal already"),
    Entry("b_AUT", 0.15, "bA", True, "equal already"),
    Entry("K_O2 (nitrifiers)", 0.50, "KO_A", True, "equal already"),
    Entry("K_NH4 (nitrifiers)", 1.0, "KNH_A", True, "equal already"),
    Entry("Y_A", 0.24, "YA", True, "equal already"),
    Entry("K_P (nitrifiers)", 0.01, "KP_A", True, "equal already"),
    Entry("K_ALK (nitrifiers)", 0.50, None, False, "the shipped nitrifier rate has no alkalinity term"),
    # --- Composition (ASM2, Table 4.2) ---------------------------------------------
    Entry("i_N,XI", 0.02, "iN_XI", True, "nitrogen content of inert particulates"),
    Entry("i_N,XS", 0.04, "iN_XS", True, "nitrogen content of slowly biodegradable substrate"),
    Entry("i_N,SI, i_N,SF, i_N,BM", None, "iN_SI, iN_SF, iN_BM", False, "equal already (0.01, 0.03, 0.07)"),
    Entry("i_P (all)", None, "iP_*", False,
          "equal already; the influent's organic P is the separate phosphorus case"),
    Entry("i_TSS (XI, XS, BM)", None, "iTSS_*", False, "equal already (0.75, 0.75, 0.90)"),
)

#: The alkalinity affinities: the papers' mol/m3 in the model's kmol/m3.
_UNIT = {"KHCO_PAO": 1e-3, "KHCO_H": 1e-3}


def published_set():
    """The shipped parameters the paper's set changes, at 20 degC."""
    out = {}
    for e in MAPPING:
        if e.mapped and e.paper_value is not None:
            out[e.shipped] = e.paper_value * _UNIT.get(e.shipped, 1.0)
    return out


#: The paper's temperature coefficients where they differ from the shipped ones,
#: as theta in ``k(T) = k20 * theta**(T - 20 degC)``. van Veldhuizen et al.
#: (1999, p. 3461) write ``r_T = r_293 exp(theta (T - 293))``: "temperature
#: coefficients for the PAO kinetics are taken the same as for heterotrophic
#: growth, i.e. theta = 0.069", and "the affinity constants are considered to be
#: independent of temperature". The shipped model gives the PAO rates Meijer's
#: (2004) coefficients and K_X a coefficient of -0.110, where ASM2 has K_X 0.10
#: at both 20 and 10 degC (STR 9, Table 4.3). The other ASM2 rates (q_h, mu_H,
#: q_fe, b_H, mu_AUT, b_AUT) carry ASM2's 20 and 10 degC values in the shipped
#: model already. ``qAc_NO`` has no 1999 counterpart and keeps its coefficient.
PUBLISHED_THETA = {
    "qAc": math.exp(0.069),
    "qPHA": math.exp(0.069),
    "qGLY": math.exp(0.069),
    "qPP": math.exp(0.069),
    "mAN": math.exp(0.069),
    "KX": 1.0,
}


@functools.cache
def _shipped_theta():
    """The shipped model's temperature coefficient of each corrected constant."""
    model = aquakin.load_model("asm2d_tud")
    names = {index: name for name, index in model.param_index.items()}
    return {names[int(i)]: math.exp(float(ln_theta)) for i, ln_theta, _, _ in model.temperature_corrections}


def at_published_temperature(values, temperature_c, *, given_at_temperature=()):
    """
    ``values`` with the paper's temperature dependence at ``temperature_c``.

    The shipped model corrects each constant with its own coefficient. Each
    constant of ``PUBLISHED_THETA`` is rescaled so that, corrected that way, it
    takes at ``temperature_c`` the value the paper's coefficient gives its
    20 degC value: ``k20 * (theta_paper / theta_shipped)**(T - 20)``.

    Parameters
    ----------
    values : dict
        Constants at 20 degC, holding every constant of ``PUBLISHED_THETA``
        that is not in ``given_at_temperature``.
    temperature_c : float
        The plant's temperature (degC).
    given_at_temperature : tuple of str
        Constants the paper gives at the plant's temperature, already carried
        to 20 degC with the shipped coefficient: their value at
        ``temperature_c`` is the paper's whatever the coefficient, so they are
        left as they are.

    Returns
    -------
    dict
    """
    shipped = _shipped_theta()
    out = dict(values)
    for name, theta in PUBLISHED_THETA.items():
        if name not in given_at_temperature:
            out[name] = out[name] * (theta / shipped[name]) ** (temperature_c - 20.0)
    return out
