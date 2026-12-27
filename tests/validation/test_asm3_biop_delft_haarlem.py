"""The shipped ``asm3_biop`` against bio-P data independent of its
calibration (#1630): a partial match. Three features of Smolders' cycles
match, most of the rest miss, and the Haarlem case checks one constant. The
module's equations match Rieger et al.'s to round-off (#1746), so the misses
are of constants or model form, not of the implementation.

Smolders' culture is **outside the model's intended use**: an acetate-fed
enrichment that runs on glycogen, which the module leaves out by design.
Rieger et al. (2001, p. 3888): "measurements in pilot and full-scale
experiments in Swiss municipal waste water did not show the expected
significant influence of glycogen on the EBPR process and therefore the
authors consider a model including glycogen unnecessary complex. This
assumption is to be seen with a view to diluted Swiss municipal waste water
under typical conditions." So case A tests the model beyond what it claims;
its misses say where that boundary lies, not that the model fails at its
purpose.

Rieger et al. (2001) calibrated the module's PAO constants on the Neugut and
Tueffenwies sludges ("The module was calibrated on the basis of measurements
made within the scope of a project at the Neugut WWTP, Duebendorf and at a
pilot plant in Tueffenwies, Zuerich", p. 3892), and its ASM3 constants are
Koch et al.'s (2000) from the same two. Its Fig. 3 is a calibration check
(``test_asm3_biop_rieger_calibration.py``). The data here come from neither:

A. **Smolders' anaerobic/aerobic cycles** (Smolders et al. 1995a, replotted
   by Meijer 2004, Fig. 6.3): an acetate-fed PAO enrichment at 20 degC and pH
   7, at sludge ages 5, 8 and 20 d. The measured points, the cycle (a sealed
   anaerobic batch, then an aerated tank with no flow) and the 10 % rules are
   ``test_asm2d_tud_lab_sbr.py``'s, run here on ``asm3_biop`` through
   ``smolders_cycle``'s ``start``. Acetate is the model's ``S_S``, PHB its
   ``X_PHA`` (both g COD/m3), and phosphate, poly-P and ammonium map one to
   one. The module has no glycogen, which the enrichment used as its reducing
   power; ordinary heterotrophs and nitrifiers are taken as zero, as there.

   Asserted, by those rules: the anaerobic phosphate plateau at 5 d (8 % low),
   the poly-P left after the anaerobic phase at 8 d (7 % high) and the aerobic
   PHA at 8 d (RMS 9 % of its plateau).

   **Not matched, recorded** (shipped defaults):

   - The phosphate released per acetate is the model's ``YPO4``, 0.35 g P/g
     COD, where the enrichment released 0.45-0.52 (the measured plateaus less
     the start, over the 200 g COD/m3 fed), above Rieger's own range for it
     (0.35-0.40, his Table 4). So the anaerobic phosphate plateau is 22 % and
     30 % low at 8 and 20 d.
   - The PHA plateau is 20-31 % low: without glycogen the model stores one
     g COD of PHA per g of acetate, where the enrichment stored 1.4-1.6.
   - Acetate uptake: RMS 24 % and 15 % of the acetate fed at 8 and 20 d, and
     5.7 and 11 g COD/m3 left unused at 8 and 5 d where the measured is gone.
   - Ammonium: the model's ``S_S`` carries ASM3's nitrogen content, which
     acetate does not, so the stored acetate releases about 6 g N/m3 in the
     anaerobic phase; the aerobic uptake is 2.8-3.2 g N/m3 against the
     measured 4.5-7.5.
   - The aerobic phosphate uptake at 5 d (RMS 33 % of the plateau) and 20 d
     (25 g P/m3 left at the end, against none).

   **Calibration check** (not validation: it fits the data it is judged on).
   **Constants within their published ranges cannot reach these data.**
   ``YPO4`` and ``qPHA``, the constants the anaerobic miss implicates, are
   fitted with ``aquakin.calibrate`` to the three cycles' anaerobic acetate
   and phosphate, within the wider bounds of the Rieger calibration check
   (his Table 4's ASM2d and Rieger values, halved and doubled), so the fit
   can show where they would have to go. It takes values beyond the
   published ranges, YPO4 0.443 +/- 0.017 and qPHA 9.4 +/- 0.6 /d against
   0.35-0.40 and 3-6 /d (one standard deviation, widened by the misfit; asserted: both exceed their published maximum), and
   even then 1.2-3.4 times the plateau scatter (5 %) remains, the most at
   8 d (recorded, ``CALIBRATED``). Adding ``KSS_PAO`` sends it to its bound.

B. **Haarlem activated sludge** (Brdjanovic et al. 2000, p. 852 and Fig. 4,
   p. 854): batch tests on return sludge from a full-scale plant at 20 degC
   and pH 7. Over five anaerobic tests with acetate, the phosphate released
   per acetate was 0.29 +/- 0.04 g P/g COD (p. 852). The model releases
   ``YPO4`` per acetate stored, whatever its PAO state, so this case is a
   check that ``YPO4`` (0.35) lies within two standard deviations of the
   measured value (0.21-0.37), made through an anaerobic batch run. The enrichment of A
   releases more (0.45-0.52), its PAOs not sharing the acetate with GAOs, as
   the authors say of Haarlem's left-over acetate.

   **Recorded, not asserted:** the anoxic and aerobic phosphate uptake by
   the same sludge (Fig. 4b, 4c; MLVSS 1.9 g/L). Read from the figure, they
   average 2.30 and 1.80 mg P/(g VSS h) over the 3.5 h (the paper: 2.2 and
   1.7), a ratio of 0.78 against the model's ``eta_NO`` of 0.6. But the ratio
   depends on the window: 0.65 over the first 1.5 h, 0.94 from 0.25 to 1.5 h
   (the aerobic phosphate falls 5 g P/m3 in the first quarter hour). The
   sludge's PHA and poly-P, which set how the model's uptake slows, are not
   given, so it is not a test of ``eta_NO``.

About 2 minutes.

References
----------
Brdjanovic, D., van Loosdrecht, M.C.M., Versteeg, P., Hooijmans, C.M.,
Alaerts, G.J. & Heijnen, J.J. (2000). Water Research 34(3), 846-858,
doi:10.1016/S0043-1354(99)00219-5 (the Haarlem Waarderpolder plant).
Meijer, S.C.F. (2004). Theoretical and practical aspects of modelling
activated sludge processes. PhD thesis, Delft University of Technology.
Rieger, L., Koch, G., Kuehni, M., Gujer, W. & Siegrist, H. (2001). The EAWAG
Bio-P module for activated sludge model No. 3. Water Research 35(16),
3887-3903.
Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. & Heijnen, J.J.
(1995a). A structured metabolic model for anaerobic and aerobic stoichiometry
and kinetics of the biological phosphorus removal process. Biotechnology and
Bioengineering 47(3), 277-287.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import with_solids_state
from tests.validation.fit_uncertainty import assert_recorded
from tests.validation.test_asm2d_tud_lab_sbr import (
    ACETATE_FED,
    ALKALINITY,
    REL_TOL,
    SMOLDERS,
    SMOLDERS_ANAEROBIC,
    SMOLDERS_END,
    SMOLDERS_PHOSPHATE_FED,
    SMOLDERS_T,
    SMOLDERS_X_PAO,
    smolders_cycle,
)
from tests.validation.test_asm3_biop_rieger_calibration import BOUNDS

pytestmark = pytest.mark.validation

#: asm3_biop's state for each measured series of ``SMOLDERS``.
MEASURED_AS = {"Ac": "SS", "PO4": "SPO4", "PHB": "XPHA", "PP": "XPP", "NH4": "SNH4"}
#: The sludge ages whose cycles carry an assertion.
ASSERTED_SRT = (5, 8)


def smolders_start(model, srt):
    """The start of a Smolders cycle in ``asm3_biop``'s states: the acetate
    fed as ``SS``, the measured phosphate (or the feed's, where the panel has
    no t = 0 sample), ammonium, PAO, PHA and poly-P; no glycogen state."""
    data = SMOLDERS[srt]
    t_po4, po4 = data["PO4"][0]
    return with_solids_state(model, model.concentrations({
        **dict.fromkeys(model.species, 0.0),
        "SS": ACETATE_FED,
        "SPO4": po4 if t_po4 == 0.0 else SMOLDERS_PHOSPHATE_FED,
        "SNH4": data["NH4"][0][1],
        "SHCO": ALKALINITY,
        "XPAO": SMOLDERS_X_PAO[srt],
        "XPHA": data["PHB"][0][1],
        "XPP": data["PP"][0][1],
    }))


@pytest.fixture(scope="module")
def cycles(asm3_biop):
    return {srt: smolders_cycle(asm3_biop, srt, start=smolders_start) for srt in ASSERTED_SRT}


def measured(srt, name, t_min=0.0, t_max=SMOLDERS_END):
    """The measured (time, value) samples of one series within a window."""
    pts = np.array(SMOLDERS[srt][name])
    keep = (pts[:, 0] >= t_min) & (pts[:, 0] <= t_max)
    return pts[keep, 0], pts[keep, 1]


def anaerobic_plateau(srt, name):
    """The measured anaerobic plateau (the samples after the measured acetate
    is gone) and its sample times."""
    gone = min(t for t, value in SMOLDERS[srt]["Ac"] if value < 1.0)
    t, values = measured(srt, name, gone, SMOLDERS_ANAEROBIC)
    return float(np.mean(values)), t


def modelled(cycle, name, times):
    t, states = cycle
    return np.interp(times, t, states[MEASURED_AS[name]])


def test_anaerobic_phosphate_plateau_at_5d_matches(cycles):
    """Smolders 5 d: the anaerobic phosphate plateau within ``REL_TOL``."""
    plateau, t = anaerobic_plateau(5, "PO4")
    assert float(np.mean(modelled(cycles[5], "PO4", t))) == pytest.approx(plateau, rel=REL_TOL)


def test_poly_p_after_the_anaerobic_phase_at_8d_matches(cycles):
    """Smolders 8 d: the poly-P left at the end of the anaerobic phase (its
    one sample there) within ``REL_TOL``."""
    t, value = SMOLDERS[8]["PP"][1]
    assert float(modelled(cycles[8], "PP", t)) == pytest.approx(value, rel=REL_TOL)


def test_aerobic_pha_consumption_at_8d_matches(cycles):
    """Smolders 8 d: the PHA through the aerobic phase, RMS deviation within
    ``REL_TOL`` of the anaerobic plateau it starts from."""
    plateau, _ = anaerobic_plateau(8, "PHB")
    t, values = measured(8, "PHB", SMOLDERS_ANAEROBIC, SMOLDERS_END)
    rms = float(np.sqrt(np.mean((modelled(cycles[8], "PHB", t) - values) ** 2)))
    assert rms <= REL_TOL * plateau, rms / plateau


#: Brdjanovic et al. (2000), p. 852: phosphate released per acetate taken up,
#: mean and standard deviation over five anaerobic tests, g P/g COD.
HAARLEM_RELEASE_PER_ACETATE = (0.29, 0.04)


def release_per_acetate(model, hours=1.0):
    """The phosphate released per acetate taken up (g P/g COD) in an
    anaerobic batch of PAO sludge with poly-P in excess, at 20 degC."""
    start = with_solids_state(model, model.concentrations({
        **dict.fromkeys(model.species, 0.0),
        "SS": 100.0, "SPO4": 5.0, "SNH4": 20.0, "SHCO": ALKALINITY,
        "XPAO": 1500.0, "XPP": 300.0, "XPHA": 50.0,
    }))
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=SMOLDERS_T))
    sol = reactor.solve(start, (0.0, hours / 24.0), t_eval=jnp.asarray([hours / 24.0]))
    end = np.asarray(sol.C)[-1]
    ix = model.species_index
    return float((end[ix["SPO4"]] - start[ix["SPO4"]]) / (start[ix["SS"]] - end[ix["SS"]]))


def test_phosphate_released_per_acetate_lies_in_haarlem_s_range(asm3_biop):
    """Haarlem activated sludge: the model's anaerobic phosphate release per
    acetate taken up, which is ``YPO4`` (0.35), lies within two standard
    deviations of the 0.29 g P/g COD measured over five tests (0.21-0.37)."""
    mean, std = HAARLEM_RELEASE_PER_ACETATE
    assert abs(release_per_acetate(asm3_biop) - mean) <= 2.0 * std


#: The calibration check's constants and what it gives (recorded): value and
#: standard deviation widened by the misfit (``fit_uncertainty``), and the RMS misfit of (acetate, phosphate) per
#: sludge age in units of ``CALIBRATION_SIGMA``.
CALIBRATION_FREE = ("YPO4", "qPHA")
CALIBRATED = {
    "YPO4": (0.443, 0.017), "qPHA": (9.37, 0.61),
    "rms": {5: (1.8, 2.6), 8: (2.7, 3.4), 20: (1.2, 2.2)},
}
#: The anaerobic plateaus scatter by up to +-5 % (test_asm2d_tud_lab_sbr.py):
#: 5 % of the acetate fed and of each phosphate plateau.
CALIBRATION_SCATTER = 0.05


def calibrate_anaerobic(model, srts=(5, 8, 20), free=CALIBRATION_FREE):
    """``aquakin.calibrate`` of ``free`` to the anaerobic acetate (``SS``) and
    phosphate of the Smolders cycles, within ``BOUNDS``."""
    ix = model.species_index
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=SMOLDERS_T))
    starts, observed, times, sigma = [], [], [], []
    for srt in srts:
        t = sorted({tt for name in ("Ac", "PO4") for tt, _ in SMOLDERS[srt][name] if 0.0 < tt <= SMOLDERS_ANAEROBIC})
        obs = np.full((len(t), 2), np.nan)
        for column, name in enumerate(("Ac", "PO4")):
            for tt, value in SMOLDERS[srt][name]:
                if tt in t:
                    obs[t.index(tt), column] = value
        plateau, _ = anaerobic_plateau(srt, "PO4")
        starts.append(smolders_start(model, srt))
        observed.append(jnp.asarray(obs))
        times.append(jnp.asarray(t))
        sigma.append(jnp.asarray([CALIBRATION_SCATTER * ACETATE_FED, CALIBRATION_SCATTER * plateau]))
    return aquakin.calibrate(
        reactor, starts, observed, times, list(free),
        observation_fn=lambda C, p: jnp.stack([C[ix["SS"]], C[ix["SPO4"]]]),
        loss="nll", sigma=sigma, priors=None, laplace=aquakin.LaplaceConfig(method="gauss_newton"),
        optimizer=aquakin.OptimizerConfig(bounds={k: BOUNDS[k] for k in free}, n_starts=3),
    )


#: The published ranges (Rieger et al. 2001, Table 4: ASM2d's value to his).
PUBLISHED_MAX = {"YPO4": 0.40, "qPHA": 6.0}


def test_calibration_check_anaerobic_phase_needs_ypo4_and_qpha_beyond_their_published_ranges(asm3_biop):
    """A calibration check: ``YPO4`` and ``qPHA`` fitted to the three cycles'
    anaerobic acetate and phosphate, within the Rieger check's wider bounds,
    settle inside those bounds but above their published maxima: constants in
    their published ranges cannot reach these data. The values and the misfit
    that remains are ``CALIBRATED``."""
    result = calibrate_anaerobic(asm3_biop)
    assert not result.at_bound, result.at_bound
    assert_recorded(result, {name: CALIBRATED[name] for name in CALIBRATION_FREE})
    fitted = {name: float(result.params[asm3_biop.param_index[name]]) for name in CALIBRATION_FREE}
    assert all(fitted[name] > PUBLISHED_MAX[name] for name in CALIBRATION_FREE), fitted
