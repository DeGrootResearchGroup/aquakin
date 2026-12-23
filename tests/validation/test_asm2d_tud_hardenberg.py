"""Validation: the shipped ``asm2d_tud`` against the full-scale plant WWTP Hardenberg.

Meijer, van Loosdrecht & Heijnen (2001) recorded the plant over 60 hours (23-25
June 1998) and simulated it with the metabolic model; Table 3 gives the zone
averages with their standard deviations and, in italics, the authors'
calibrated simulation. The plant and its inputs are in ``hardenberg_plant``, the
targets and every tolerance in ``hardenberg_targets``, both fixed before the
model was first run.

**What this shows.** Against the measured averages, the shipped defaults meet
2 of 9 informative quantities; with the authors' constants for this plant,
8 of 9. With the authors' constants and the influent phosphorus matched to the
measured total, the shipped equations reproduce the plant. With the shipped
defaults (run B), denitrification is too low: effluent NOx 5.9 against
3.2 +/- 0.5 g N/m3. This is a validation of the shipped model against the
plant's data, not a replication of the paper's simulation: the shipped
equations are Meijer's (2004) revision (Appendix III, the full-scale variant:
glycogen formation by eq. 6.2 and the Table 6b constants), not the 2001 model
(van Veldhuizen et al. 1999, with Murnleitner et al.'s storage kinetics), and a
miss is not evidence of an implementation error, since the equations were
checked against Meijer (2004) separately.

**Calibration caveat.** K_O2, the influent X_S fraction, g_PP, the nitrifiers'
phosphate affinity and the recycle flows A and B were fitted by the authors to
these same Table 3 averages, so run A shows that a calibrated fit is
reproduced, not a prediction (evidence: own source data). Run B, the shipped
defaults (Meijer 2004, Table 6b), is the closer thing to a prediction, though
that set comes from the same group.

**Runs** (``hardenberg_targets.RUNS``):

- A, asserted: the constants of the paper's Table 7, the rest shipped (qPP
  0.05, qGLY 1.09, gPP 0.25, KO_PAO and KO_H 0.7, KP_H 0.001), on the shipped
  equations.
- A', recorded beside A: the paper's whole published set (van Veldhuizen et
  al. 1999, Table 3, and ASM2, with the paper's temperature coefficients)
  wherever it has a shipped counterpart, with Table 7 on top. Defined after
  A had been run, so A stays the asserted case.
- B, the shipped defaults, scored against the measurements under the same
  bands, misses included.
- Recorded, not run in CI (``reproduce_recorded_cases``): A2 (A with the
  shipped qPP and qGLY, since k_PP and k_GLY were fitted to other rate laws), B
  with KP_H alone, A at 17 and 20 degC, A with S and R2 as one tank, and every
  run with the shipped organic phosphorus contents.

**Influent phosphorus.** Table 2's model influent read with the shipped
(ASM2d) contents iP_SF = iP_XI = iP_XS = 0.01 carries 11.3 g P/m3 against the
measured 8.4 (82 against 62 kg P/d with the thickener's 4.8), while the
authors' simulated waste and effluent balance 8.4. The asserted case sets
those contents to 0.0038, so that 6.6 + 0.0038 x 472.5 = 8.4: an inference
from those two numbers, chosen after run B with the shipped contents had been
seen and before run A was run. With the shipped contents every phosphorus
quantity misses (R4 Ptot 210, waste Ptot 377 g P/m3); COD, nitrogen and solids
agree with the main case to 1 %, except R2 PO4 (8.4 against 7.5).

**Scorecard, run A** (17.6 degC, S and R2 two tanks, waste flow 209 m3/d holding
R4 at 4693 g COD/m3). Against the authors' simulation: 16 informative, 15 pass;
the miss is R3 PO4 (0.85 g P/m3, band 0.96-1.44); R2 NOx's band reaches zero.
Against the measurements (+/- 1 s.d.): 9 informative, 8 pass; the miss is the
waste sludge's total phosphorus (289 against 268 +/- 17 g P/m3). Not counted,
their bands reaching zero: R3 PO4 (1.6 +/- 2.5), R3 NOx (1 +/- 1), R4 NH4
(0.6 +/- 1.8), effluent PO4 (0.4 +/- 0.8). R1-R3 particulate COD and effluent
NH4 have no standard deviation and are judged against the simulation only.

**Scorecard, run A'** (the same bands and influent phosphorus; waste flow 209
m3/d). Against the authors' simulation: 16 informative, 13 pass; the misses
are R2 PO4 (9.4, band 5.7-8.5), R3 PO4 (1.54, band 0.96-1.44) and R3 NOx (2.64,
band 1.52-2.28). Against the measurements: 9 informative, 8 pass; the miss is
R2 NOx (0.37 against 0.2 +/- 0.1), and waste Ptot passes (281). A and A' each
meet 8 of the 9 measured quantities, but not the same 8.

**Scorecard, run B** (the shipped defaults) against the measurements: 9
informative, 2 pass (R2 NH4 6.9 against 6.4 +/- 2.6; waste particulate COD
8444 against 8574 +/- 1762). The misses, each with its distance outside the
band and the change that closes it in the recorded runs (A2 changes K_O2,
g_PP and KP_H; KP_H alone moves none of these, so it is K_O2 and g_PP, which
the runs do not separate):

- effluent NOx 5.9 against 3.2 +/- 0.5 (2.2 above): A2 2.8;
- R4 NOx 5.9 against 2.8 +/- 1.6 (1.5 above): A2 2.8;
- R2 NOx 0.87 against 0.2 +/- 0.1 (0.57 above): A2 0.14;
- R1 PO4 17.4 against 24 +/- 5 (1.6 below): A2 20.1;
- R2 PO4 2.8 against 7.4 +/- 3.9 (0.7 below): A2 5.4;
- R4 Ptot 164 against 155 +/- 6 (2.6 above): not by A2 (162); by run A's
  storage rates (161);
- waste Ptot 294 against 268 +/- 17 (9 above): by run A' (281), not A (289).

**The change of equations** at this plant's storage fractions (R3 / R4: f_PHA
0.027 / 0.018, f_PP 0.19, f_GLY 0.15), the 2001 rate (van Veldhuizen et al.
1999's forms, 2001 constants) over the shipped one (run A's constants), per
PAO at 20 degC: PHA consumption 1.05 / 1.23, PP storage 0.50 / 0.37 (2001's
phosphate affinity 3.1 against 1.0), glycogen formation 3.4 / 3.9 (f_PHA^(2/3)
against f_PHA). A2 shows what the shipped storage rates give: R2 PO4 5.4, R3
PO4 0.15, effluent PO4 0.01.

**Nitrifiers and phosphate.** The shipped model has one phosphate affinity
(KP_H) for heterotrophs and nitrifiers. With the shipped 0.01 g P/m3 and the
aerobic phosphate near 0.01-0.04, the nitrifiers are phosphate-limited: in run
B, KP_H = 0.001 alone lowers effluent NH4 from 0.60 to 0.31 g N/m3 (NOx 5.9 to
6.0).

**Assumptions the paper leaves open**, each fixed before the first run: the
temperature (17.6 degC, the authors' simulated value for 22 June in Meijer 2004,
Fig. 4.4; 17 and 20 degC recorded); each carrousel aerated by one oxygen
controller sensing its third tank; the effluent solids a fixed loss (the
authors' simulated 5 g COD/m3, not compared); the thickener overflow clear
water with its listed solubles; recycle A thickened 4895 / 4654 times R2's
solids (Table 4).

References
----------
Meijer, S. C. F., van Loosdrecht, M. C. M. & Heijnen, J. J. (2001). Metabolic
modelling of full-scale biological nitrogen and phosphorus removing WWTP's.
Water Res. 35(11), 2711-2723.
Meijer, S. C. F. (2004). Theoretical and practical aspects of modelling
activated sludge processes. PhD thesis, TU Delft.
van Veldhuizen, H. M., van Loosdrecht, M. C. M. & Heijnen, J. J. (1999).
Modelling biological phosphorus and nitrogen removal in a full scale activated
sludge process. Water Res. 33(16), 3459-3468.
"""

import pytest

from tests.validation.hardenberg_plant import (
    MAIN,
    T_BAND,
    T_CELSIUS,
    Layout,
    hardenberg_plant,
    particulate_cod,
    steady_at_controlled_solids,
)
from tests.validation.hardenberg_targets import (
    ASSERTED_P_CASE,
    P_CASES,
    RUNS,
    TABLE_3,
    informative,
    measured_band,
    simulated_band,
)
from tests.validation.plant_steady import total_phosphorus, with_values

pytestmark = pytest.mark.validation

#: Where each Table 3 zone is read in the plant.
ZONE_STREAMS = {
    "R1": ("R1_3", "out"),
    "R2": ("R2", "out"),
    "R3": ("R36", "out"),
    "R4": ("R46", "out"),
    "effluent": ("settler", "overflow"),
    "waste": ("underflow", "waste"),
}
_SPECIES = {"PO4": "SPO", "NH4": "SNH", "NOx": "SNO"}

#: The comparisons each run misses, by (run, reference, zone, variable): the
#: value the model gave when the bands were applied. Asserted still to miss, so
#: a change that closes one is seen and the record updated.
RECORDED_MISSES = {
    ("A", "simulated", "R3", "PO4"): 0.85,
    ("A", "measured", "waste", "Ptot"): 288.9,
    ("B", "measured", "R1", "PO4"): 17.4,
    ("B", "measured", "R2", "PO4"): 2.82,
    ("B", "measured", "R2", "NOx"): 0.87,
    ("B", "measured", "R4", "NOx"): 5.91,
    ("B", "measured", "R4", "Ptot"): 163.6,
    ("B", "measured", "effluent", "NOx"): 5.91,
    ("B", "measured", "waste", "Ptot"): 294.3,
}


def zone_value(model, streams, values, zone, variable):
    """The model's value of ``variable`` in ``zone``."""
    C = streams[ZONE_STREAMS[zone]].C
    if variable == "X":
        return particulate_cod(model, C)
    if variable == "Ptot":
        return total_phosphorus(model, C, values)
    return float(C[model.species.index(_SPECIES[variable])])


def run_values(run, p_case=ASSERTED_P_CASE):
    """The model constants of ``run`` with the phosphorus case ``p_case``."""
    return {**RUNS[run], **P_CASES[p_case]}


def solve(model, plant, run, p_case=ASSERTED_P_CASE, temperature_c=T_CELSIUS, start=None):
    """The steady state of ``run``, warm-started from ``start`` if given."""
    params = with_values(plant, model, run_values(run, p_case), temperature_c)
    if start is None:
        return steady_at_controlled_solids(plant, model, params)
    return steady_at_controlled_solids(plant, model, params, q_waste=start.q_waste, y0=start.state)


def comparisons(run, reference):
    """The informative (target, band) pairs of ``reference`` ("simulated" or
    "measured") for ``run``: run B is scored against the measurements only."""
    pairs = []
    for target in TABLE_3:
        band = simulated_band(target) if reference == "simulated" else measured_band(target)
        if informative(band):
            pairs.append((target, band))
    return pairs


def _cases(run, reference):
    return [
        pytest.param(t, band, id=f"{t.zone}-{t.variable}")
        for t, band in comparisons(run, reference)
        if (run, reference, t.zone, t.variable) not in RECORDED_MISSES
    ]


@pytest.fixture(scope="module")
def steady(asm2d_tud):
    """Runs A and B on the main layout, B warm-started from A."""
    plant = hardenberg_plant(asm2d_tud, 207.0, MAIN)
    a = solve(asm2d_tud, plant, "A")
    return {"A": a, "B": solve(asm2d_tud, plant, "B", start=a)}


def _value(asm2d_tud, steady, run, target):
    return zone_value(asm2d_tud, steady[run].streams, run_values(run), target.zone, target.variable)


@pytest.mark.slow
@pytest.mark.validates(
    "asm2d_tud",
    source="Meijer et al. 2001, Table 3 (Hardenberg), with influent organic P set to match the measured total",
    against="source_data",
    parameters="published",
)
@pytest.mark.parametrize(("target", "band"), _cases("A", "simulated"))
def test_authors_constants_reproduce_their_simulation(asm2d_tud, steady, target, band):
    """Run A is within the band around the authors' simulated value (5 %
    particulate COD, 10 % Ptot, the larger of 20 % and 0.2 g/m3 otherwise)."""
    assert band[0] <= _value(asm2d_tud, steady, "A", target) <= band[1]


@pytest.mark.slow
@pytest.mark.validates(
    "asm2d_tud",
    source="Meijer et al. 2001, Table 3 (Hardenberg), with influent organic P set to match the measured total",
    against="source_data",
    parameters="published",
)
@pytest.mark.parametrize(("target", "band"), _cases("A", "measured"))
def test_authors_constants_meet_the_measured_averages(asm2d_tud, steady, target, band):
    """Run A is within one standard deviation of the measured average."""
    assert band[0] <= _value(asm2d_tud, steady, "A", target) <= band[1]


@pytest.mark.slow
@pytest.mark.parametrize(("target", "band"), _cases("B", "measured"))
def test_shipped_defaults_meet_these_measured_averages(asm2d_tud, steady, target, band):
    """Run B (the shipped defaults) is within one standard deviation of the
    measured averages it meets; its misses are recorded."""
    assert band[0] <= _value(asm2d_tud, steady, "B", target) <= band[1]


@pytest.mark.slow
@pytest.mark.parametrize(("key", "recorded"), list(RECORDED_MISSES.items()), ids=lambda k: "-".join(k) if isinstance(k, tuple) else str(k))
def test_recorded_misses_still_miss_at_their_recorded_value(asm2d_tud, steady, key, recorded):
    """Each recorded miss is still outside its band, at its recorded value
    (to 1 % or 0.01 g/m3), so a change that moves one updates the record."""
    run, reference, zone, variable = key
    target = next(t for t in TABLE_3 if (t.zone, t.variable) == (zone, variable))
    band = simulated_band(target) if reference == "simulated" else measured_band(target)
    value = _value(asm2d_tud, steady, run, target)
    assert not band[0] <= value <= band[1]
    assert value == pytest.approx(recorded, rel=0.01, abs=0.01)


def reproduce_recorded_cases(model):
    """Every case the module docstring records but CI does not run, as
    ``{case: {(zone, variable): value}}``: A2, A' (the published set, ``tud_published_constants``, with Table 7 on top) and its first run with the shipped
    temperature coefficients, B with KP_H alone, A at the
    temperature band's ends, A with S and R2 as one tank, and each run with the
    shipped organic phosphorus contents. About ten minutes."""
    plant = hardenberg_plant(model, 207.0, MAIN)
    out, start = {}, None
    cases = [(run, p) for run in ("A", "A2", "A_prime", "A_prime_shipped_theta", "B", "B_KP") for p in P_CASES]
    for run, p_case in cases:
        start = solve(model, plant, run, p_case, start=start)
        out[(run, p_case, "main")] = _table(model, start, run_values(run, p_case))
    for t in T_BAND:
        steady_t = solve(model, plant, "A", temperature_c=t, start=start)
        out[("A", ASSERTED_P_CASE, f"{t} degC")] = _table(model, steady_t, run_values("A"))
    one = hardenberg_plant(model, 207.0, Layout(s_r2_separate=False))
    out[("A", ASSERTED_P_CASE, "one tank")] = _table(model, solve(model, one, "A"), run_values("A"))
    return out


def _table(model, steady, values):
    return {
        (t.zone, t.variable): zone_value(model, steady.streams, values, t.zone, t.variable)
        for t in TABLE_3
    }
