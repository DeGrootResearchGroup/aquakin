"""Validation finding: the shipped ``asm2d_tud`` does not nitrify at WWTP Holten.

van Veldhuizen, van Loosdrecht & Heijnen (1999) sampled the plant over two days
(November 1995) and simulated it with the TUD model; Fig. 3 gives the measured
ammonium, nitrate and phosphate at the ends of the anaerobic, anoxic,
simultaneous and aerobic zones, and Table 8 their calibrated simulation. The
plant and its inputs are in ``holten_plant``; the targets, bands and runs in
``holten_targets`` and the published constants in ``tud_published_constants``,
each committed before the run that uses it.

**The finding, in two parts.**

(a) With its default constants (run B), ``asm2d_tud`` does not nitrify at Holten:
aerobic NH4 42 against 0 measured, NO3 0.01 against 14.3 g N/m3. The
aerated phosphate falls to about 0.003 g P/m3, below the 0.01 at which the
nitrifiers' growth is limited, and they wash out.

(b) Nor does the paper's own full constant set on the shipped equations (run
A'), although the paper's simulation, with those constants, nitrified (Table 8:
aerobic NO3 14.1). So the constants are not the reason; the cause of (b) is not
established. It may be the change from the 1999 equations to Meijer's (2004)
revision that the shipped model follows, or a detail of the set-up the paper
does not give.

Both are asserted as strict recorded misses, so a change to the model that
makes the plant nitrify is seen. Nothing here passes a band, and the module
carries no ``validates`` mark: it is a finding, not a validation.

**Not an artefact.** A dynamic run with run B's constants from a nitrifying state
(B with KP_H = 0.001), at the same waste flow, loses its nitrifiers: aerobic X_A
129, 48, 21, 4.5, 0.56 and 0.41 g COD/m3 at 0, 25, 50, 100, 200 and 300 d,
while NH4 rises from 0.5 to 42.9 g N/m3 and the aerobic phosphate stays at
0.001-0.003 g P/m3.

**Scorecards** (bands: the larger of 20 % and 0.5 g/m3, plus the reading error
for a value read from Fig. 3; a verdict counts only where the shipped and the
low influent organic P agree):

- Run A' (the published set, ``tud_published_constants``, with Table 7's
  Holten values) against Table 8: 9 informative, 0 pass; against the
  measurements: 7 informative, 0 pass.
- Run B against the measurements: 7 informative, 0 pass.
- The runs fixed before A' (A: Table 7's values with the rest shipped; A2; the
  constants before calibration; B), on record: none nitrifies; A against Table
  8 0 of 9, against the measurements 0 of 7; before-calibration against the
  paper's own before-calibration simulation (Fig. 3) 0 of 9. A' was defined after
  A had failed, because "the authors' constants" are all of theirs that have a
  shipped counterpart, not only the calibrated ones.
- Uninformative, their bands reaching zero: against Table 8, anaerobic NO3,
  aerobic NH4 and aerobic PO4; against the measurements, those and anoxic and
  simultaneous NO3.

**Diagnostic, not asserted** (post hoc at this plant): with the nitrifiers'
phosphate affinity KP_H at 0.001 (Meijer et al. 2001's step-2 value at
Hardenberg), A' nitrifies and meets 3 of the measured quantities (anaerobic NH4
22.3, anaerobic PO4 21.8, anoxic NH4 13.7), misses 3 (simultaneous NH4 9.2,
simultaneous PO4 0.03, aerobic NO3 9.9) and leaves anoxic PO4 undetermined
(7.4 or 9.2, band 5.5-9.1). B with KP_H = 0.001 nitrifies too.

**Plant balances** (run A', shipped influent P): waste flow 96 m3/d holding the
MLSS at 6.5 g/L (the 1988-1992 surplus was 70 m3/d, for orientation only);
phosphorus in 34.7 kg P/d = stripper 13.5 + waste 20.2 + effluent 1.1.

**The change of equations** at Holten's states (simultaneous / aerobic zone;
f_PHA 0.12 / 0.09, f_PP 0.018, f_GLY 0.28 / 0.29), the 1999 rate over the
shipped rate with run A''s constants in both: PHA consumption 0.65 / 0.65, PP
storage 1.03 / 1.03, glycogen formation 2.15 / 2.33. The PAOs' poly-P is low
here (f_PP 0.018, against 0.19 at Hardenberg).

**Readings of the paper**, fixed before the first run: the 6.5 g/L held is the
mixed liquor suspended solids ("sludge concentrations (MLSS)", Table 5), so the
model's TSS state is held, not its particulate COD; the stripper withdraws 450
m3/d of phosphate-rich water "by means of an integrated settler" at the end of
the anaerobic zone, which leaves the simulated plant (it is treated in the
prethickener), so it is taken as clear liquid with its dissolved species. The
influent ammonium and phosphate are Table 5's TKN (51) and total P (7.3) less
the organic N and P of Table 6's COD at the run's contents; the alkalinity (5
mol/m3), the influent and effluent suspended solids, the oxygen held in each
aerated tank (0.2 and 4 g/m3) and the two-day averages as a steady state are
stated in ``holten_plant``. Table 6's X_I/X_S was calibrated by the authors to
close the solids balance (Meijer et al. 2001, Table 7, note c).

References
----------
van Veldhuizen, H. M., van Loosdrecht, M. C. M. & Heijnen, J. J. (1999).
Modelling biological phosphorus and nitrogen removal in a full scale activated
sludge process. Water Res. 33(16), 3459-3468.
Meijer, S. C. F., van Loosdrecht, M. C. M. & Heijnen, J. J. (2001). Metabolic
modelling of full-scale biological nitrogen and phosphorus removing WWTP's.
Water Res. 35(11), 2711-2723.
Henze, M., Gujer, W., Mino, T. & van Loosdrecht, M. (2000). Activated sludge
models ASM1, ASM2, ASM2d and ASM3. IWA Scientific and Technical Report No. 9.
"""

import pytest

from tests.validation.holten_plant import holten_plant, steady_at_held_mlss, with_values
from tests.validation.holten_targets import P_CASES, RUNS

pytestmark = pytest.mark.validation

#: A plant that nitrifies has its aerobic ammonium near zero and its
#: nitrifiers at a hundred g COD/m3 or more (B with KP_H = 0.001: 0.3 and 128).
NOT_NITRIFYING_NH4 = 30.0
NOT_NITRIFYING_XA = 5.0

#: The recorded misses: (run, species) -> the value in the last aerobic tank.
RECORDED_MISSES = {
    ("A_prime", "SNH"): 41.31,
    ("A_prime", "XA"): 0.38,
    ("B", "SNH"): 42.12,
    ("B", "XA"): 3.24,
}


def run_values(run):
    """The constants of ``run`` with the shipped influent organic P."""
    return {**RUNS[run], **P_CASES["shipped"]}


def aerobic_steady(model, run):
    """The last aerobic tank's concentrations at ``run``'s steady state."""
    values = run_values(run)
    plant = holten_plant(model, values)
    steady = steady_at_held_mlss(plant, model, with_values(plant, model, values))
    return steady.streams[("Ae4", "out")].C


@pytest.fixture(scope="module")
def aerobic(asm2d_tud):
    """Runs A' and B, each on its own plant (the influent depends on the
    constants)."""
    return {run: aerobic_steady(asm2d_tud, run) for run in ("A_prime", "B")}


@pytest.mark.slow
@pytest.mark.parametrize(("key", "recorded"), list(RECORDED_MISSES.items()), ids=lambda k: "-".join(k) if isinstance(k, tuple) else str(k))
def test_the_plant_does_not_nitrify(asm2d_tud, aerobic, key, recorded):
    """Recorded finding: neither the shipped defaults nor the paper's full
    constant set nitrify (aerobic NH4 above 30 g N/m3, nitrifiers below 5 g
    COD/m3), each at its recorded value (to 2 %), so a model change that makes
    the plant nitrify is seen."""
    run, species = key
    value = float(aerobic[run][asm2d_tud.species.index(species)])
    if species == "SNH":
        assert value > NOT_NITRIFYING_NH4
    else:
        assert value < NOT_NITRIFYING_XA
    assert value == pytest.approx(recorded, rel=0.02)
