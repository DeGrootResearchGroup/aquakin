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
A', the paper's temperature coefficients included): aerobic NH4 41.1 g N/m3,
X_A 0.35 g COD/m3. The paper's simulation, with those constants, nitrified
(Table 8: aerobic NO3 14.1). So the constants are not the reason; the cause of (b) is not
established. It may be the change from the 1999 equations to Meijer's (2004)
revision that the shipped model follows, or a detail of the set-up the paper
does not give.

Both are asserted as the finding itself (aerobic NH4 above 30 g N/m3,
nitrifiers below 5 g COD/m3), so a change to the model that makes the plant
nitrify is seen. Nothing here passes a band, and the module
carries no ``validates`` mark: it is a finding, not a validation.

**Not an artefact.** Run B's steady state is converged (scaled residual 7e-12)
and stable: a 1000-day dynamic run from it, at its waste flow, moves nothing.
It is not the only steady state. From a nitrifying state (B with the
nitrifiers' phosphate affinity at 0.001; these runs predate KP_A, so KP_H, the
heterotrophs' too, was at 0.001) at the same constants and waste flow, the
plant loses its nitrifiers (aerobic X_A 129, 20, 5.4 and 0.85 g COD/m3 at 0,
50, 100 and 200 d, NH4 from 0.5 to 42.9 g N/m3) and ends at another steady state, with more PAOs and PHA and less
glycogen (X_PAO 1200 against 860, X_GLY 660 against 1420 g COD/m3), MLSS 6.35
g/L and X_A 0.43 (0.52 in a run from a slightly different start). Run A' from
that nitrifying start ends at NH4 41.8 and X_A 0.49. No steady state found
nitrifies. The values quoted here are those of the steady state the solve
reaches from the model's default initial state (A': NH4 41.13, X_A 0.346; B:
42.12 and 3.24). They are not pinned, since a harmless change to the solver
could land on another branch; the thresholds asserted hold on every branch
found.

**Scorecards** (bands: the larger of 20 % and 0.5 g/m3, plus the reading error
for a value read from Fig. 3; a verdict counts only where the shipped and the
low influent organic P agree):

- Run A' (the published set, ``tud_published_constants``, its temperature
  coefficients included, with Table 7's Holten values) against Table 8: 9
  informative, 0 pass; against the measurements: 7 informative, 0 pass. Its
  first run, with the shipped temperature coefficients, gave the same (aerobic
  NH4 41.3, X_A 0.38), on record as ``A_prime_shipped_theta``.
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
phosphate affinity KP_A at 0.001 (Meijer et al. 2001's step-2 value at
Hardenberg), A' nitrifies and meets 3 of the measured quantities (anaerobic NH4
22.2, anaerobic PO4 22.5, anoxic NH4 13.7) and misses 4 (anoxic PO4 9.4,
simultaneous NH4 8.5, simultaneous PO4 0.03, aerobic NO3 10.0). B with KP_A =
0.001 nitrifies too.

**Plant balances** (run A', shipped influent P): waste flow 95 m3/d holding the
MLSS at 6.5 g/L (the 1988-1992 surplus was 70 m3/d, for orientation only);
phosphorus in 34.7 kg P/d = stripper 13.6 + waste 20.1 + effluent 1.0.

**Sludge age.** The solids held (22.1 t TSS) over the solids leaving (916 kg
TSS/d) give 24 d; the paper gives "about 50 d" (p. 3462). Not tuned to: at 6.5
g/L, 50 d looks unreachable. The influent's inert X_I alone (86 g COD/m3,
409 kg COD/d) would hold 20.5 t COD, 15.3 t TSS, at 50 d: 70 % of what the
plant holds, 81 % with the endogenous residue at its present rate (65 kg
COD/d), leaving 4.2 t for the biomass, the storage pools and X_S, which hold
13.5 t at 24 d and would not shrink with a longer sludge age. Even the yearly
surplus (70 m3/d, at this run's underflow of 9.2 kg TSS/m3) gives about 32 d.
The 50 d is read as a figure on another basis.

**The change of equations** at Holten's states (simultaneous / aerobic zone;
f_PHA 0.067 / 0.047, f_PP 0.017, f_GLY 0.24 / 0.25), the 1999 rate over the
shipped rate with run A''s constants in both: PHA consumption 0.66 / 0.69, PP
storage 1.03 / 1.03, glycogen formation 2.56 / 2.89. The PAOs' poly-P is low
here (f_PP 0.017, against 0.19 at Hardenberg).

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

from tests.validation.holten_plant import T_CELSIUS, holten_plant, steady_at_held_mlss
from tests.validation.holten_targets import P_CASES, RUNS
from tests.validation.plant_steady import with_values

pytestmark = pytest.mark.validation

#: A plant that nitrifies has its aerobic ammonium near zero and its
#: nitrifiers at a hundred g COD/m3 or more (B with KP_A = 0.001: 0.3 and 130).
NOT_NITRIFYING_NH4 = 30.0
NOT_NITRIFYING_XA = 5.0

#: The finding asserted: (run, species) for the last aerobic tank.
FINDING = [(run, species) for run in ("A_prime", "B") for species in ("SNH", "XA")]

def run_values(run):
    """The constants of ``run`` with the shipped influent organic P."""
    return {**RUNS[run], **P_CASES["shipped"]}


def aerobic_steady(model, run):
    """The last aerobic tank's concentrations at ``run``'s steady state."""
    values = run_values(run)
    plant = holten_plant(model, values)
    steady = steady_at_held_mlss(plant, model, with_values(plant, model, values, T_CELSIUS))
    return steady.streams[("Ae4", "out")].C


@pytest.fixture(scope="module")
def aerobic(asm2d_tud):
    """Runs A' and B, each on its own plant (the influent depends on the
    constants)."""
    return {run: aerobic_steady(asm2d_tud, run) for run in ("A_prime", "B")}


@pytest.mark.slow
@pytest.mark.parametrize(("run", "species"), FINDING)
def test_the_plant_does_not_nitrify(asm2d_tud, aerobic, run, species):
    """Recorded finding: neither the shipped defaults nor the paper's full
    constant set nitrify: aerobic NH4 above 30 g N/m3 and nitrifiers below 5 g
    COD/m3, on every steady state found."""
    value = float(aerobic[run][asm2d_tud.species.index(species)])
    if species == "SNH":
        assert value > NOT_NITRIFYING_NH4
    else:
        assert value < NOT_NITRIFYING_XA
