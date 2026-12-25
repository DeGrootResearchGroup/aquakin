"""Validation finding: the shipped ``asm2d_tud`` does not nitrify at WWTP Holten.

van Veldhuizen, van Loosdrecht & Heijnen (1999) sampled the plant over two days
(November 1995) and simulated it with the TUD model; Fig. 3 gives the measured
ammonium, nitrate and phosphate at the ends of the anaerobic, anoxic,
simultaneous and aerobic zones, and Table 8 their calibrated simulation. The
plant and its inputs are in ``holten_plant``; the targets, bands and runs in
``holten_targets`` and the published constants in ``tud_published_constants``,
each committed before the run that uses it. Nothing here passes, so the module
carries no ``validates`` mark: it is a finding, not a validation. (The model's
equations are verified against Meijer 2004 elsewhere.)

**Why the set-up changed (2026-12-24, issue #1840).** The paper gives the
influent's Kjeldahl N (51) and total P (7.3 g/m3) and not how its simulation split
them. Until this date the plant took the organics' N and P out of the totals
(ammonium 37, phosphate 3.1), as the characterization guideline the paper cites
does. The paper's Fig. 3 plots the influent at ammonium 51 and phosphate 7.3, and
its next point is the mix with the return flow at those values. So there are now
three labelled influents (``holten_plant.INFLUENT_CASES``), with the bands and
rules as they were committed:

- *measured totals*: 51 and 7.3, the organics with no N or P, judged against the
  measurements;
- *as the authors' simulation appears to have used*: 51 and 7.3 with the
  organics' N and P on top, compared with Table 8. **Inferred**, not published: it
  carries about 11.5 g P/m3 where the paper measured 7.3;
- *by the characterization guideline*: the first set-up, kept on record.

**The finding.** ``asm2d_tud`` nitrifies on none of the three, with its defaults
(run B) or the paper's whole published constant set (run A', its temperature
coefficients and Table 7's Holten values included). The aerated phosphate falls to
0.002 to 0.006 g P/m3, below the 0.01 at which the nitrifiers' growth is limited,
and they wash out. In the last aerobic tank (g/m3; measured NH4 0, NO3 14.3;
Table 8 NH4 0.16, NO3 14.1):

====================  ===  =====  =====  =====  ======  =============  ========
influent              run  NH4    NO3    PO4    X_A     measured (7)   Table 8 (9)
====================  ===  =====  =====  =====  ======  =============  ========
measured totals       A'   43.0   0.01   0.003  0.42    0              0
measured totals       B    45.8   0.01   0.002  0.38    0              0
authors' simulation   A'   54.1   0.10   0.006  2.1     0              0
authors' simulation   B    53.7   0.01   0.004  0.57    0              0
guideline             A'   41.1   0.01   0.003  0.35    0              0
guideline             B    43.0   0.01   0.003  0.51    0              0
====================  ===  =====  =====  =====  ======  =============  ========

The last two columns count the informative quantities in their bands. Asserted: the
aerobic NH4 is above 30 g N/m3 and the nitrifiers below 5 g COD/m3, so a change to
the model that makes the plant nitrify is seen.

**How the states are reached** (``holten_plant.settled_steady``): the plant is run
forward from a nitrifying mixed liquor and then solved. From the model's default
start the steady solver's Newton steps could jump the pole of the glycogen limiter
(XGLY/XPAO = 0.51). The first recorded values of run B, and the second steady state
and the 1000-day run once described here, lay past it, where no trajectory leads
(issue #1821); they are withdrawn. Every state above has XGLY/XPAO below its
maximum of 0.5, run B's just below (0.4997 on two influents). The finding did not
change.

**Why it does not nitrify: a post hoc diagnosis**, chosen after the runs above and
no part of the verdict. With the paper's constants, ``asm2d_tud`` nitrifies when it
gets both

1. the *authors' simulation* influent, which is inferred, and
2. the glycogen formation rate of the paper's own Table 2, ``k_GLY f_PHA^(2/3) /
   f_GLY``, in place of Meijer's (2004) revision, ``k_GLY f_PHA / f_GLY``, which the
   shipped model follows.

Aerobic NO3 is then 13.6 g N/m3, with 4 of 9 of Table 8's quantities and 4 of 7 of
the measured ones in their bands. Either change alone does not nitrify, nor does
the second on the measured totals. Of the five differences between the 1999 and
2004 rates tried one at a time, this one alone is enough, and the other four
without it are not. With all five and the paper's inhibition constant (0.01 g/m3),
6 of 9 and 5 of 7 are in their bands. It rests on ``k_GLY`` = 1.09, which the paper
(Table 3) and Meijer et al. (2001) print; Brdjanovic et al. (2000, Tables 4 and 6)
say the Holten study used 0.45, and at 0.45 the plant does not nitrify.
``test_nitrification_returns_with_the_1999_glycogen_rate_and_the_inferred_influent``
asserts the first half; ``full_scale_diagnosis`` has the variants and the design
note ``.claude/notes/plantwide-model-design.md`` the tables.

With the nitrifiers' phosphate affinity KP_A at 0.001 (Meijer et al. 2001's step-2
value at Hardenberg), both runs nitrify on all three influents (aerobic NO3 9.6 to
13.6) and 3 or 4 of the 7 measured quantities are in their bands. Post hoc too, and
not asserted.

**Other recorded runs**, on the guideline influent and before the forward run was
used, their storage fractions not checked against the pole: run A (Table 7's
values with the rest shipped), A2 and the constants before calibration. None
nitrifies; A meets 0 of 9 of Table 8 and 0 of 7 measured, before-calibration 0 of
9 of the paper's own before-calibration simulation.

**Plant balances** (run A', the guideline influent): waste flow 95 m3/d holding the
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

**Readings of the paper**, fixed before the first run: the 6.5 g/L held is the
mixed liquor suspended solids ("sludge concentrations (MLSS)", Table 5), so the
model's TSS state is held, not its particulate COD; the stripper withdraws 450
m3/d of phosphate-rich water "by means of an integrated settler" at the end of
the anaerobic zone, which leaves the simulated plant (it is treated in the
prethickener), so it is taken as clear liquid with its dissolved species. The
alkalinity (5 mol/m3), the influent and effluent suspended solids, the oxygen
held in each aerated tank (0.2 and 4 g/m3) and the two-day averages as a steady
state are stated in ``holten_plant``. Table 6's X_I/X_S was calibrated by the authors to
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
Brdjanovic, D., van Loosdrecht, M. C. M., Versteeg, P., Hooijmans, C. M., Alaerts,
G. J. & Heijnen, J. J. (2000). Water Res. 34(3), 846-858 (WWTP Haarlem
Waarderpolder).
"""

import pytest

from tests.validation import holten_plant as holten
from tests.validation.full_scale_diagnosis import asm2d_tud_variant
from tests.validation.holten_targets import RUNS

pytestmark = pytest.mark.validation

#: A plant that nitrifies has its aerobic ammonium near zero and its nitrifiers at
#: a hundred g COD/m3 or more (with the 1999 glycogen rate: 0.6 and 170).
NOT_NITRIFYING_NH4 = 30.0
NOT_NITRIFYING_XA = 5.0

#: The cases asserted: the runs judged against the measurements, the one compared
#: with the authors' simulation, and the first set-up's.
FINDING = [
    pytest.param(case, run, id=f"{run}-{case}")
    for case, run in [
        (holten.MEASURED_TOTALS, "A_prime"),
        (holten.MEASURED_TOTALS, "B"),
        (holten.AUTHORS_SIMULATION, "A_prime"),
        (holten.GUIDELINE, "A_prime"),
        (holten.GUIDELINE, "B"),
    ]
]


def last_aerobic_tank(model, run, case):
    """``{species: value}`` of the last aerobic tank at the steady state of the
    constants ``run`` on the influent ``case``."""
    steady = holten.settled_steady(model, RUNS[run], case)
    return dict(zip(model.species, map(float, steady.streams[("Ae4", "out")].C), strict=True))


@pytest.mark.slow
@pytest.mark.parametrize(("case", "run"), FINDING)
def test_the_plant_does_not_nitrify(asm2d_tud, case, run):
    """Recorded finding: neither the shipped defaults nor the paper's full
    constant set nitrify: aerobic NH4 above 30 g N/m3 and nitrifiers below 5 g
    COD/m3. The state is one the plant can reach: its glycogen is within the
    maximum, below the limiter's pole."""
    tank = last_aerobic_tank(asm2d_tud, run, case)
    assert tank["SNH"] > NOT_NITRIFYING_NH4
    assert tank["XA"] < NOT_NITRIFYING_XA
    assert tank["XGLY"] < 0.5 * tank["XPAO"]


@pytest.mark.slow
def test_nitrification_returns_with_the_1999_glycogen_rate_and_the_inferred_influent(tmp_path):
    """The post hoc diagnosis: the paper's constants with its own glycogen rate
    form, on the influent its simulation appears to have used, nitrify (aerobic NO3
    13.6 g N/m3, inside the band around Table 8's 14.1)."""
    model = asm2d_tud_variant(["glycogen formation"], tmp_path)
    tank = last_aerobic_tank(model, "A_prime", holten.AUTHORS_SIMULATION)
    assert tank["SNH"] < 1.0
    assert tank["SNO"] == pytest.approx(13.6, rel=0.02)
