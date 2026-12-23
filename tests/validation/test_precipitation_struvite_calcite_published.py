"""Validation: ``precipitation_struvite_calcite`` against published data.

1. **Calcite precipitation in three pH titrations** (Kazadi Mbamba et al.
   2015a, Fig. 1, p. 347). 1 L of NaHCO3 + CaCl2 solution is titrated with NaOH
   from pH ~6.3 to ~12 over about 5 h, unseeded (A) or with calcite seed added
   once the solution reaches saturation (B, C); dissolved calcium is sampled
   through the precipitation. The paper is a calibration of the rate law this
   model uses, ``R = k X_CaCO3 sigma^2`` (Eq. 7, p. 346), against these three
   titrations, and the model's shipped rate coefficient is that paper's fit,
   ``k = 0.0025 /min = 3.6 /d`` (p. 347-348); the case runs it and checks that
   the model reproduces the measured calcium within the paper's own 95%
   confidence bound on that fit: the residual sum of squares of calcium (in
   g Ca/m3) must not exceed ``J_crit,95 = 2764.8`` (Eq. 9, p. 347; value on
   p. 348, Fig. 2). The measured pH is imposed along the run as a particle
   track (the model's pH is a fixed operating condition). With the paper's
   ``k`` the RSS is 2268, with the model's ion pairs (815 without them: the
   pairs leave less free calcium and carbonate, so the same ``k`` precipitates
   more slowly). The ends of the paper's 95% interval for ``k``
   (0.0018-0.0038 /min, i.e. 2.6-5.5 /d, p. 348) give 5695 (2.6 /d) and 1168
   (5.5 /d): the paper fitted its ``k`` with Visual MINTEQ's fuller set of
   pairs (CaCl+ among them), which these do not reproduce exactly.

2. **Struvite conditional solubility** (Ohlinger, Young & Schroeder 1998,
   Fig. 3, p. 3612): the solubility limit ``pPs = -log10(C_Mg C_NH3 C_PO4)``
   against pH, computed by MINTEQA2 at a fixed ionic strength of 0.1 M and
   25 degC with ``pKso = 13.26`` (the value this model ships, p. 3610).
   Curve 3 leaves out the magnesium-phosphate complexes: the model is read at
   trace totals, where its pairs are negligible, so the case checks its
   ammonium and phosphate speciation and Davies activities. Curve 4 includes
   them, with the constants of Table 1 that the model's magnesium pairs use:
   the model is read at the equimolar totals that saturate it, at the same
   fixed ionic strength, so the case checks its pairing. Without the pairs it
   misses curve 4 by 0.16-0.33 pPs. With the same ``pKso`` either case is
   close to a tautology for the solubility constant itself.

Data read from the published figures, with the digitizing uncertainty given at
each set. Concentrations are in mol/m3 throughout, the model's units.

References
----------
Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S. (2015).
Water Research 68, 342-353. doi:10.1016/j.watres.2014.10.011 (calcite
precipitation).
Ohlinger, K.N., Young, T.M. & Schroeder, E.D. (1998). Predicting struvite
formation in digestion. Water Research 32(12), 3607-3614.
"""

import textwrap

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

import aquakin

pytestmark = pytest.mark.validation

MW_CA = 40.078  # g/mol
MW_CACO3 = 100.087  # g/mol
MIN_PER_DAY = 1440.0
T_25C = 298.15  # K

# --- Kazadi Mbamba et al. (2015a), Fig. 1 ------------------------------------

# Initial solution (p. 344, Section 2.3, conditions a-c): NaHCO3 and CaCl2, mM.
# Seed: A none (the paper models it with a nominal 1e-6 M of calcite, p. 346,
# which is the shipped model's default seed); B 50 mg/L; C 200 mg/L (Section
# 2.3(c), Section 3.1 and the Fig. 3 caption; the Fig. 1 caption says 100).
TITRATIONS = {
    "A": {"ca_mM": 1.96, "ic_mM": 4.95, "seed_mg_L": None},
    "B": {"ca_mM": 1.95, "ic_mM": 4.86, "seed_mg_L": 50.0},
    "C": {"ca_mM": 1.98, "ic_mM": 4.87, "seed_mg_L": 200.0},
}

# Measured pH, Fig. 1 A.1 / B.1 / C.1, at t = 5, 10, ..., 290 min. Read from the
# figure by scanning each pixel column of the 400 dpi page for the plotted
# points (the measured stars overlap the fitted line); +/- 0.03 pH units.
PH_TIMES_MIN = np.arange(5.0, 295.0, 5.0)
PH = {
    "A": (6.46, 6.64, 6.74, 6.95, 7.09, 7.33, 7.87, 8.52, 8.94, 9.20, 9.41, 9.49, 9.46, 9.42,
          9.67, 9.61, 9.76, 10.03, 10.13, 10.29, 10.43, 10.59, 10.75, 10.85, 10.97, 11.05,
          11.16, 11.21, 11.27, 11.35, 11.43, 11.47, 11.50, 11.56, 11.59, 11.61, 11.64, 11.67,
          11.70, 11.73, 11.75, 11.79, 11.80, 11.83, 11.84, 11.85, 11.87, 11.87, 11.89, 11.90,
          11.90, 11.91, 11.93, 11.93, 11.91, 11.91, 11.91, 11.91),
    "B": (6.47, 6.58, 6.74, 6.89, 7.08, 7.32, 7.75, 8.38, 8.69, 8.82, 8.94, 9.00, 9.08, 9.22,
          9.36, 9.53, 9.70, 9.93, 10.08, 10.22, 10.37, 10.50, 10.64, 10.78, 10.88, 10.96,
          11.09, 11.17, 11.23, 11.28, 11.35, 11.40, 11.43, 11.48, 11.52, 11.54, 11.57, 11.62,
          11.64, 11.66, 11.68, 11.72, 11.73, 11.75, 11.78, 11.80, 11.81, 11.83, 11.85, 11.86,
          11.86, 11.87, 11.90, 11.89, 11.89, 11.92, 11.92, 11.92),
    "C": (6.35, 6.46, 6.56, 6.69, 6.81, 6.92, 7.09, 7.26, 7.58, 8.05, 8.33, 8.40, 8.47, 8.59,
          8.70, 8.82, 8.97, 9.23, 9.41, 9.63, 9.82, 9.98, 10.16, 10.28, 10.40, 10.51, 10.65,
          10.76, 10.86, 10.98, 11.10, 11.17, 11.21, 11.30, 11.37, 11.41, 11.45, 11.51, 11.54,
          11.58, 11.62, 11.64, 11.70, 11.69, 11.73, 11.77, 11.78, 11.80, 11.83, 11.85, 11.85,
          11.85, 11.90, 11.89, 11.87, 11.91, 11.89, 11.88),
}

# Measured dissolved calcium, Fig. 1 A.2 / B.2 / C.2: (t min, g Ca/m3). Star
# centres read off a 5 min x 2 g/m3 grid laid over the 400 dpi page; +/- 1 min
# and +/- 1 g/m3.
CALCIUM = {
    "A": [(5, 78.6), (30, 78.2), (60, 67.8), (70, 33.9), (80, 17.7), (90, 9.3), (100, 4.9),
          (120, 2.6), (140, 2.4), (160, 2.4), (180, 2.0), (210, 2.0)],
    "B": [(5, 78.2), (30, 77.3), (60, 46.0), (70, 29.2), (80, 14.9), (90, 6.1), (105, 2.4),
          (120, 2.1), (140, 1.9), (160, 1.9), (180, 1.9), (210, 1.9)],
    "C": [(5, 79.3), (30, 79.1), (50, 77.5), (60, 63.9), (70, 45.2), (85, 19.5), (100, 4.8),
          (120, 0.8), (140, 0.8), (160, 0.8), (180, 0.8), (210, 0.8)],
}
# The first sample is plotted at t = 0; it is compared at 5 min, where the track
# starts, since the solution is undersaturated in between (pH < 6.5).

# The paper's fitted rate coefficient (p. 347) and the 95% confidence bound on
# its objective (p. 348): RSS of calcium over the three titrations, g2/m6.
K_CALCITE_PER_MIN = 0.0025
J_CRIT_95 = 2764.8

# Background electrolyte of the titrated solution, mol/L: the ions the model
# does not count itself (Na+, Cl-, HCO3-). At the precipitation (60-90 min):
# Na+ about 10 mM (4.9 mM NaHCO3 plus the NaOH titrated so far), Cl- about
# 6 mM (3.9 mM from CaCl2 plus the HCl that set the starting pH), HCO3- about
# 4 mM, so I = 0.5 * (10 + 6 + 4) mM = 0.01 M. The model adds Ca2+ and CO3 2-.
# The shipped 0.1 M is a digester supernatant's. The result is insensitive to
# this estimate: the RSS stays within 720-1240 for 0.006-0.015 M.
TITRATION_IONIC_STRENGTH = 0.01

_TITRATION_VARIANT = textwrap.dedent(
    f"""
    extends: precipitation_struvite_calcite
    model:
      name: precipitation_struvite_calcite_titration
      version: "1.0"
      description: >
        The shipped struvite/calcite model in the dilute NaHCO3 + CaCl2 solution
        of Kazadi Mbamba et al. (2015a): only the background ionic strength differs.
    precipitation:
      ionic_strength_offset: {TITRATION_IONIC_STRENGTH}
    """
)


def load_titration_model(directory):
    """The shipped model at the titrations' ionic strength, written to ``directory``."""
    path = directory / "titration.yaml"
    path.write_text(_TITRATION_VARIANT)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def titration_model(tmp_path_factory):
    return load_titration_model(tmp_path_factory.mktemp("models"))


def _track(model, ph_values, start, stop):
    """The measured pH between sample indices ``start`` and ``stop`` (inclusive)."""
    t = jnp.asarray(PH_TIMES_MIN[start : stop + 1] / MIN_PER_DAY)
    fields = {"pH": jnp.asarray(ph_values[start : stop + 1]), "T": jnp.full(t.shape, T_25C)}
    return aquakin.Track(t=t, fields=fields)


def _seed_index(model, C0, params, ph_values):
    """First pH sample at which the starting solution is saturated with calcite.

    The paper adds the seed when its model put the saturation index near zero
    (p. 345, conditions b-c); before any precipitation the composition is the
    starting one, so the index follows from the pH record alone.
    """
    for i, ph in enumerate(ph_values):
        fields = {"pH": jnp.array([ph]), "T": jnp.array([T_25C])}
        if float(model.derived_condition_fn(C0, params, fields, 0)["SI_calcite"]) >= 0.0:
            return i
    raise AssertionError("the titration never reaches calcite saturation")


def simulate_titration(model, params, name, t_out=None):
    """Dissolved calcium (g/m3) of one titration at ``t_out`` (min; the
    measured sample times when ``None``)."""
    run = TITRATIONS[name]
    ph_values = np.asarray(PH[name])
    species = list(model.species)
    C0 = model.concentrations(
        {"S_Ca": run["ca_mM"], "S_IC": run["ic_mM"], "S_Mg": 0.0, "S_NH": 0.0, "S_PO4": 0.0}
    )
    last = len(ph_values) - 1
    if run["seed_mg_L"] is None:
        segments = [(0, last, None)]
    else:
        i_seed = _seed_index(model, C0, params, ph_values)
        segments = [(0, i_seed, None), (i_seed, last, run["seed_mg_L"] / MW_CACO3)]

    times, calcium = [], []
    C = C0
    for start, stop, seed_mM in segments:
        if seed_mM is not None:
            C = C.at[species.index("X_calcite")].add(seed_mM)
        sol = aquakin.ParticleTrackReactor(model, _track(model, ph_values, start, stop)).solve(
            C, params=params
        )
        times.append(np.asarray(sol.t) * MIN_PER_DAY)
        calcium.append(np.asarray(sol.C[:, species.index("S_Ca")]) * MW_CA)
        C = sol.C[-1]
    t = np.concatenate(times)
    ca = np.concatenate(calcium)
    if t_out is None:
        t_out = np.array([max(tm, PH_TIMES_MIN[0]) for tm, _ in CALCIUM[name]])
    return np.interp(t_out, t, ca)


def titration_residuals(model, k_per_day):
    """Calcium RSS (g2/m6) of each titration at the calcite rate constant ``k_per_day``."""
    params = model.parameter_values({"calcite_precipitation.k": k_per_day})
    residuals = {}
    for name in TITRATIONS:
        measured = np.array([ca for _, ca in CALCIUM[name]])
        residuals[name] = float(np.sum((simulate_titration(model, params, name) - measured) ** 2))
    return residuals


@pytest.mark.validates("precipitation_struvite_calcite", source="Kazadi Mbamba et al. 2015a, Fig. 1", against="source_data", parameters="shipped")
def test_calcite_titrations_within_the_published_fit_confidence(titration_model):
    """Calcium RSS over the three titrations is within J_crit,95 of the paper's fit.

    The model runs at its shipped calcite rate constant, which is the paper's
    fitted k (0.0025 /min = 3.6 /d), with the measured pH. The digitizing
    (+/- 1 g/m3 at 36 points) adds at most about 36 to the RSS.
    """
    shipped = float(
        titration_model.default_parameters()[titration_model.param_index["calcite_precipitation.k"]]
    )
    assert shipped == pytest.approx(K_CALCITE_PER_MIN * MIN_PER_DAY, rel=1e-12)
    residuals = titration_residuals(titration_model, shipped)
    rss = sum(residuals.values())
    assert rss <= J_CRIT_95, f"calcium RSS {rss:.0f} > J_crit,95 = {J_CRIT_95}: {residuals}"


# --- Ohlinger et al. (1998), Fig. 3 ------------------------------------------

# Curve 3 ("u=0.1 & pKso=13.26 effects"): (pH, pPs), the conditional solubility
# product in (mol/L)^3. Read at 600 dpi by scanning pixel columns at each pH
# between the figure's gridlines (261 px per pPs unit); the steep curve spans
# about 20 px vertically, so its centre is read to +/- 0.04 pPs.
OHLINGER_CURVE_3 = [
    (6.0, 4.99), (6.5, 5.92), (7.0, 6.65), (7.5, 7.31),
    (8.0, 7.85), (8.5, 8.34), (9.0, 8.75), (9.5, 9.03),
]
# Tolerance: the digitizing (+/- 0.04), the uncertainty Ohlinger gives for pKso
# (+/- 0.04, p. 3610) and the difference between the model's phosphate pKa3
# (12.32) and the 12.35 Ohlinger used (Table 1, p. 3610), 0.03.
PPS_TOLERANCE = 0.04 + 0.04 + 0.03


def struvite_pps(model, ph):
    """pPs, -log10 of the conditional solubility product in (mol/L)^3, at ``ph`` and 25 degC.

    1 umol/L of each ion: its own contribution to the ionic strength is
    negligible, so the activities are those of the model's background alone.
    Ps is the product of the totals at saturation, and SI = log10(IAP/Ksp) is
    linear in log10 of that product, so Ps = product * 10**(-SI).
    """
    trace = 1.0e-3  # mol/m3
    C = model.concentrations(
        {"S_Mg": trace, "S_NH": trace, "S_PO4": trace, "S_Ca": 0.0, "S_IC": 0.0}
    )
    fields = {"pH": jnp.array([ph]), "T": jnp.array([T_25C])}
    si = float(model.derived_condition_fn(C, model.default_parameters(), fields, 0)["SI_struvite"])
    return -(3.0 * np.log10(trace * 1e-3) - si)


@pytest.mark.validates("precipitation_struvite_calcite", source="Ohlinger et al. 1998, Fig. 3", against="benchmark", parameters="shipped")
def test_struvite_solubility_matches_ohlinger_without_complexes(struvite_calcite):
    """pPs from the shipped model at I = 0.1 M matches Ohlinger's Fig. 3 curve 3."""
    for ph, pps_published in OHLINGER_CURVE_3:
        assert struvite_pps(struvite_calcite, ph) == pytest.approx(
            pps_published, abs=PPS_TOLERANCE
        ), f"pH {ph}"


# Curve 4 ("u=0.1 & pKso=13.26 & complexes effects"): (pH, pPs), read as curve 3 was.
OHLINGER_CURVE_4 = [
    (6.0, 4.77), (6.5, 5.62), (7.0, 6.389), (7.5, 7.074),
    (8.0, 7.665), (8.5, 8.199), (9.0, 8.641), (9.5, 8.932),
]

_FIXED_IONIC_STRENGTH_VARIANT = textwrap.dedent(
    """
    extends: precipitation_struvite_calcite
    model:
      name: precipitation_struvite_calcite_fixed_ionic_strength
      version: "1.0"
      description: >
        The shipped struvite/calcite model at the fixed ionic strength of
        Ohlinger et al.'s MINTEQA2 calculation: only where the ionic strength
        comes from differs.
    conditions:
      - {name: I_fixed, units: mol/L, default: 0.1, description: "Fixed ionic strength (mol/L)."}
    precipitation:
      ionic_strength_field: I_fixed
    """
)


def load_fixed_ionic_strength_model(directory):
    """The shipped model at Ohlinger's fixed ionic strength, written to ``directory``."""
    path = directory / "fixed_ionic_strength.yaml"
    path.write_text(_FIXED_IONIC_STRENGTH_VARIANT)
    return aquakin.load_model_from_file(path)


@pytest.fixture(scope="module")
def fixed_ionic_strength_model(tmp_path_factory):
    return load_fixed_ionic_strength_model(tmp_path_factory.mktemp("models"))


def saturating_pps(model, ph):
    """pPs at the equimolar Mg, NH3 and PO4 totals that saturate the model with
    struvite at ``ph``, 25 degC and the model's fixed ionic strength."""
    species = list(model.species)
    params = model.default_parameters()
    fields = {"pH": jnp.array([ph]), "T": jnp.array([T_25C]), "I_fixed": jnp.array([0.1])}

    def si(log10_molar):
        C = np.zeros(len(species))
        for name in ("S_Mg", "S_NH", "S_PO4"):
            C[species.index(name)] = 10.0**log10_molar * 1e3  # mol/m3
        return float(model.derived_condition_fn(jnp.asarray(C), params, fields, 0)["SI_struvite"])

    return -3.0 * brentq(si, -7.0, 0.0, xtol=1e-10)


def test_struvite_solubility_matches_ohlinger_with_complexes(fixed_ionic_strength_model):
    """pPs at saturation, with the model's ion pairs, matches Ohlinger's Fig. 3 curve 4."""
    for ph, pps_published in OHLINGER_CURVE_4:
        assert saturating_pps(fixed_ionic_strength_model, ph) == pytest.approx(
            pps_published, abs=PPS_TOLERANCE
        ), f"pH {ph}"
