"""Validation: the shipped ``asm2d_tud`` against the laboratory SBR cycles
Meijer (2004) replots: Smolders' anaerobic/aerobic cycles (Fig. 6.3) and Kuba's
anaerobic/anoxic cycles (Fig. 6.1).

**Smolders.** Smolders et al. (1995a, Materials and Methods, p. 281) ran a 2 L
sequencing batch reactor at 20 degC and pH 7.0 on a 6 h cycle: 2.25 h
anaerobic (nitrogen sparged), 2.25 h aerobic, 1.5 h settling. One litre of
medium (400 mg COD/L acetate, 15 mg P/L, 107 mg/L NH4Cl) was fed at the start
of the anaerobic phase, the dissolved oxygen was always above 50 % of
saturation in the aerobic phase, and there was no nitrification and no
nitrate. Meijer (2004, Fig. 6.3, PDF p. 116 / p. 104) plots the measured
acetate, phosphate, ammonium, PHB, glycogen and poly-P of one cycle at each of
three sludge ages (5, 8 and 20 d), with the PAO concentration of each (1440,
2196 and 3600 g COD/m3) printed on the panel.

Each Smolders cycle is run as a sealed batch for the anaerobic phase (no
oxygen, no nitrate), then a tank with no flow, aerated at a kLa that keeps the
dissolved oxygen above half its 20 degC saturation (checked), to the end of
the aerobic phase. The paper does not say how long the feed took, so it is
mixed in at t = 0: acetate 200 g COD/m3 (the feed's 400 diluted 1:1; the 8 and
20 d panels measure 200.0 and 200.1 at t = 0), with the measured PHB,
glycogen, poly-P, phosphate and ammonium. The 5 d panel has no phosphate
sample at t = 0; its start is the feed's 15 mg P/L diluted 1:1, since the
previous cycle ended with none left (the panel's last samples read 0).
Ammonium at 8 d is first sampled at the end of the anaerobic phase; the model
takes none up anaerobically, so that value is the start.

**Kuba.** Kuba et al. (1996, Materials and Methods, p. 687) ran a 3.5-3.6 L
SBR at room temperature (20-25 degC) and pH 7.0 under a nitrogen headspace, on
a 6 h cycle: 2.0 h anaerobic, 3.5 h anoxic, 0.5 h settling. 1.75 L of medium
(400 mg COD/L acetate, 15 mg P/L, 60 mg N/L ammonium) was pumped in over the
first 10 min; in the anoxic phase, 100 mL of 117 mmol/L NaNO3 was pumped in at
a constant rate over the first 110 min; 112 or 64 mL of sludge was wasted at
the end of the anoxic phase (sludge ages 8 and 14 d) and 1.85 L decanted after
settling. Meijer (2004, Fig. 6.1, PDF p. 114 / p. 102) plots one cycle at each
sludge age, with the PAO concentration (1152 and 2160 g COD/m3).

Each Kuba cycle is run as that SBR (``SBRUnit``): the 1.75 L heel left by the
decant, the 10 min fill and the nitrate feed as the influent. The t = 0
samples are the end of the previous cycle: the heel holds their dissolved
concentrations, and their particulates thickened into it (the 3.6 L of mixed
liquor less the wasted sludge, settled into 1.75 L). So until the fill ends
(0.007 d) the modelled PHB, glycogen and poly-P are those of the thickened
heel, about twice the t = 0 samples; the comparisons start after the fill,
and a plot of the two should too. The temperature is not
known within 20-25 degC, so each cycle runs at both ends of that range, and a
check passes if the model matches at either.

For both, the culture was an enrichment, so ordinary heterotrophs and
nitrifiers are taken as zero; alkalinity is 5 mmol/L (the reactors were
pH-controlled, and the PAO alkalinity switches, 0.1 and 0.5 mmol/L, are then
saturated); the parameters are the shipped defaults.

The data were taken from the figures' vector drawings (the marker centres in
the PDF's own coordinates, scaled by the axis frames and tick labels), so the
digitizing error is below 0.5 g/m3, far inside the data's own scatter.
Tolerances come from that scatter:

- the anaerobic plateaus (the samples after the measured acetate is gone)
  scatter by up to +-5 % about their mean (Smolders
  20 d: PHB 396-432, phosphate 99.5-106.9), and Kuba's paired phosphate
  samples by up to 6.5 % of the plateau (14 d at 0.158 d: 13.7 and 3.2); the
  start values the model begins from are single samples with the same
  scatter. So a plateau must match within 10 %, and a profile must match in
  root-mean-square deviation within 10 % of the plateau it starts from (or of
  the acetate or nitrate fed);
- glycogen is uncertain by up to 50 % as a measured value (Murnleitner et al.
  1997, p. 446), so its consumption and formation must match within 50 %.

What does not match is not asserted here; it is reported in #1630 with the
numbers, for the owner to decide on the model:

- Meijer's lab-scale set cannot be run in the aerobic and anoxic phases: its
  poly-P storage has another K_PO (3.1 g P/m3, against Table 6b's 1.0) and
  its glycogen formation another form (eq. 6.1). The calibration checks below
  show that the misses there are parametric. With the shipped defaults:
- After the phosphate is taken up, the aerobic PHA consumption slows too
  early (Smolders 8 d: 185 against 90 g COD/m3 at the end; 20 d: 160 against
  108), and glycogen formation outruns growth, so the modelled ammonium rises
  (8 d: 17.7 to 19.1; 20 d: 15.3 to 23.0) where the measured one falls (to
  12.4 and 8.8). The aerobic PHB at 8 d misses (RMS 18 % of the plateau).
- The anoxic phosphate uptake at Kuba 8 d stops with phosphate left over: at
  the last sample (0.212 d) the model has 31 g P/m3 at 20 degC (43 at 25
  degC) where the measured phosphate is 1.0 (RMS 24 % of the plateau). The
  modelled minimum comes earlier (30 at 0.185 d); the phosphate rises again
  once the nitrate is used up.
- The anoxic nitrate (Kuba) is consumed faster than measured: its peak is
  9.9 g N/m3 against the measured 16.6 at 8 d and 1.0 against 6.7 at 14 d
  (20 degC; about 1 or less at 25 degC), an RMS deviation of 29 % and 44 % of
  the measured peak.
- The anaerobic phosphate release at Smolders 8 and 20 d is 10 % and 14 %
  below the measured plateau, with the shipped and the lab-scale set alike:
  the 0.35 g P/g COD released per acetate is Meijer's own (Table 5,
  0.184 pH - 0.94 at pH 7), below Smolders' 0.44 P-mol/C-mol (0.43 g P/g
  COD; Table II, R1).
- The acetate uptake with the shipped defaults runs ahead of the measured one
  except at Smolders 8 d (RMS deviation 22 % and 17 % of the acetate fed at
  Smolders 5 and 20 d, 15 % and 29 % at Kuba 8 and 14 d at 20 degC, more at
  25 degC). With the lab-scale set Meijer used for these reactors
  (``LAB_SET``), Kuba's match (4.0 % and 4.6 %) and are asserted; Smolders 5
  and 20 d still miss (21 % and 14 %):
  the measured uptake slows as the acetate falls, as Meijer's lab-scale
  half-saturation of 32 g COD/m3 (Table 6c) would make it, where the shipped
  4 g COD/m3 keeps it near zero order.
- The ammonium uptake in every Smolders cycle, the aerobic phosphate uptake at
  Smolders 5 and 8 d (RMS 15 % and 11 % of the plateau), the aerobic
  glycogen at 20 d (the model raises it by 290 g COD/m3 where the measured one
  barely moves), and the poly-P left after
  the anaerobic phase at Smolders 5 d (79 against 63 g P/m3) and Kuba 8 d
  (167 against 149).
- The anaerobic glycogen at Smolders 20 d is not tested: the measured value
  rises during the anaerobic phase (192 at t = 0, 224-255 after), which acetate
  uptake cannot do (it consumes glycogen), so the t = 0 sample is suspect.

**Calibration checks** (the end of the module; not validation, since each fits
the data it is judged on, and they change no shipped default). A few of the
shipped model's own rate constants, chosen as the ones the miss implicates and
kept to the ones the data identify (KP_H, also tried, has no finite standard
error), are fitted within literature ranges (``CALIBRATION_BOUNDS``):

- every case reaches the data within the tolerances above, every parameter
  in range and off its bounds (asserted): the acetate uptake at Smolders 5
  and 20 d (qAc 4.73 and 5.60); the aerobic phase at Smolders 5, 8 and 20 d;
  the anoxic phase at Kuba 8 and 14 d, its nitrate peak included.
  ``CALIBRATED`` holds the values with their standard deviations; qGLY is weakly
  identified at Kuba 8 d. So with the reference model's structure every miss with the
  shipped defaults is parametric: the model can match all five cycles with
  in-range values of its own rate constants. (Before the model's poly-P
  storage and glycogen formation took the reference forms, the aerobic
  phosphate at 8 and 20 d and the anoxic nitrate at 14 d could not be
  reached.)

References
----------
Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. & Heijnen, J.J.
(1995a). A structured metabolic model for anaerobic and aerobic stoichiometry
and kinetics of the biological phosphorus removal process. Biotechnol.
Bioeng. 47(3), 277-287.

Kuba, T., Murnleitner, E., van Loosdrecht, M.C.M. & Heijnen, J.J. (1996). A
metabolic model for biological phosphorus removal by denitrifying organisms.
Biotechnol. Bioeng. 52(6), 685-695.

Meijer, S.C.F. (2004). Theoretical and practical aspects of modelling
activated sludge processes. PhD thesis, Delft University of Technology.

Murnleitner, E., Kuba, T., van Loosdrecht, M.C.M. & Heijnen, J.J. (1997). An
integrated metabolic model for the aerobic and denitrifying biological
phosphorus removal. Biotechnol. Bioeng. 54(5), 434-450.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.plant.cstr import oxygen_saturation
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.sbr import SBRPhase, SBRUnit
from aquakin.plant.settling import InterfaceSettling
from tests.helpers import published_values, with_solids_state

pytestmark = pytest.mark.validation

#: Meijer (2004), Fig. 6.3 (PDF p. 116 / p. 104): the measured points of one
#: cycle per sludge age (d), as (time in d, value). Acetate (``Ac``), PHB,
#: glycogen (``GLY``) in g COD/m3; phosphate (``PO4``) and poly-P (``PP``) in
#: g P/m3; ammonium (``NH4``) in g N/m3 (the right-hand axis of the bulk-liquid
#: panels). Read from the PDF's vector drawing (see the module docstring).
SMOLDERS = {
    5: {
        "Ac": [(0.0041, 188.8), (0.0062, 173.1), (0.0139, 105.7), (0.0206, 57.7), (0.0414, 0.1)],
        "PO4": [(0.0041, 23.0), (0.0062, 37.4), (0.0139, 45.3), (0.0206, 66.3), (0.0414, 82.6), (0.0626, 82.7), (0.0917, 82.7), (0.0958, 72.2), (0.1000, 66.3), (0.1061, 45.3), (0.1165, 25.0), (0.1290, 1.4), (0.1373, 0.1)],
        "NH4": [(0.0109, 21.0), (0.0145, 21.0), (0.0202, 20.3), (0.0290, 20.2), (0.0498, 20.6), (0.0704, 20.5), (0.1000, 19.9), (0.1041, 19.5), (0.1094, 18.9), (0.1140, 18.4), (0.1238, 17.6), (0.1373, 16.5), (0.1508, 16.1), (0.1689, 15.4), (0.1912, 14.2)],
        "PHB": [(0.0000, 87.1), (0.0062, 172.5), (0.0103, 244.6), (0.0208, 274.1), (0.0415, 403.5), (0.0623, 403.4), (0.0914, 418.3), (0.0976, 360.9), (0.1043, 316.6), (0.1148, 274.1), (0.1292, 216.7), (0.1417, 172.5), (0.1583, 159.3)],
        "GLY": [(0.0000, 319.7), (0.0042, 306.7), (0.0063, 218.1), (0.0104, 255.9), (0.0416, 154.3), (0.0624, 167.3), (0.0914, 167.3), (0.0976, 191.9), (0.1044, 178.8), (0.1148, 178.8), (0.1418, 154.3), (0.1584, 282.1)],
        "PP": [(0.0000, 155.9), (0.0934, 62.6)],
    },
    8: {
        "Ac": [(0.0000, 200.0), (0.0031, 128.0), (0.0062, 89.6), (0.0104, 57.8), (0.0187, 6.4), (0.0312, 0.1)],
        "PO4": [(0.0000, 6.4), (0.0031, 49.8), (0.0062, 62.3), (0.0104, 74.6), (0.0187, 90.1), (0.0312, 96.4), (0.0916, 96.4), (0.0958, 87.0), (0.1000, 74.6), (0.1041, 62.3), (0.1125, 41.7), (0.1291, 4.4), (0.1791, 0.1)],
        "NH4": [(0.0938, 17.7), (0.1063, 16.5), (0.1146, 16.0), (0.1240, 15.3), (0.1338, 14.5), (0.1453, 14.2), (0.1573, 13.4), (0.1656, 13.1), (0.1781, 12.7), (0.1870, 12.4)],
        "PHB": [(0.0000, 90.0), (0.0135, 306.5), (0.0276, 360.9), (0.0416, 360.9), (0.0583, 360.9), (0.0729, 360.9), (0.0937, 360.9), (0.1041, 288.1), (0.1249, 269.4), (0.1354, 216.8), (0.1458, 162.7), (0.1666, 125.4), (0.1770, 108.5), (0.1874, 89.9)],
        "GLY": [(0.0000, 320.4), (0.0136, 255.4), (0.0277, 239.8), (0.0417, 239.8), (0.0584, 255.4), (0.0729, 224.4), (0.0938, 255.4), (0.1042, 255.4), (0.1250, 320.4), (0.1354, 320.4), (0.1458, 351.4), (0.1667, 320.4), (0.1771, 351.4), (0.1875, 383.8)],
        "PP": [(0.0000, 185.9), (0.0937, 108.5)],
    },
    20: {
        "Ac": [(0.0000, 200.1), (0.0062, 89.5), (0.0082, 32.4), (0.0187, 0.1)],
        "PO4": [(0.0000, 3.2), (0.0062, 46.7), (0.0082, 71.5), (0.0104, 90.2), (0.0207, 99.5), (0.0291, 106.9), (0.0416, 102.6), (0.0499, 105.7), (0.0937, 106.9), (0.0963, 90.2), (0.0989, 77.7), (0.1009, 71.5), (0.1041, 62.2), (0.1124, 34.3), (0.1290, 0.1)],
        "NH4": [(0.0026, 15.3), (0.0068, 15.9), (0.0187, 16.0), (0.0281, 16.2), (0.0484, 15.4), (0.0932, 15.9), (0.0974, 16.3), (0.0995, 14.4), (0.1052, 14.9), (0.1109, 13.8), (0.1151, 13.0), (0.1318, 10.8), (0.1495, 10.2), (0.1838, 8.8)],
        "PHB": [(0.0000, 119.2), (0.0062, 360.9), (0.0188, 432.1), (0.0292, 396.4), (0.0480, 396.4), (0.0940, 432.1), (0.0981, 396.4), (0.1039, 360.9), (0.1122, 323.7), (0.1143, 288.0), (0.1310, 216.8), (0.1498, 144.1), (0.1833, 108.4)],
        "GLY": [(0.0000, 192.0), (0.0062, 255.2), (0.0188, 255.2), (0.0292, 224.3), (0.0480, 224.3), (0.0940, 255.2), (0.0982, 192.0), (0.1039, 192.0), (0.1123, 383.9), (0.1144, 255.2), (0.1310, 224.3), (0.1499, 192.0), (0.1833, 255.2)],
        "PP": [(0.0000, 433.6)],
    },
}
#: Meijer (2004), Fig. 6.1 (PDF p. 114 / p. 102): Kuba's measured points of
#: one cycle per sludge age (d), as (time in d, value), in the units of
#: ``SMOLDERS``; nitrate (``NO3``) in g N/m3 (the right-hand axis). Phosphate
#: has paired samples at several times. Read from the PDF's vector drawing.
KUBA = {
    8: {
        "Ac": [(0.0000, 0.1), (0.0067, 149.6), (0.0170, 93.4), (0.0308, 45.3), (0.0520, 5.5), (0.0827, 0.1)],
        "PO4": [(0.0000, 1.0), (0.0000, 0.1), (0.0067, 18.0), (0.0067, 14.0), (0.0170, 35.4), (0.0206, 44.3), (0.0308, 59.2), (0.0411, 66.7), (0.0520, 75.0), (0.0827, 83.0), (0.0827, 76.5), (0.0966, 68.2), (0.1039, 66.2), (0.1111, 53.7), (0.1249, 47.8), (0.1315, 34.9), (0.1527, 25.9), (0.1533, 20.4), (0.1732, 10.5), (0.1979, 4.5), (0.2118, 1.0), (0.2293, 0.1)],
        "NH4": [(0.0000, 43.8), (0.0068, 49.7), (0.0171, 50.3), (0.0309, 50.3), (0.0521, 50.3), (0.0828, 50.3), (0.0967, 50.3), (0.1112, 48.6), (0.1316, 48.1), (0.1534, 46.6), (0.1733, 45.8), (0.2119, 45.5)],
        "NO3": [(0.0000, 2.1), (0.0068, 0.0), (0.0171, 0.0), (0.0309, 0.0), (0.0521, 0.0), (0.0828, 0.0), (0.0967, 4.5), (0.1112, 6.0), (0.1316, 10.8), (0.1534, 16.6), (0.1733, 10.8), (0.2119, 3.9)],
        "PHB": [(0.0000, 377.3), (0.0204, 512.7), (0.0826, 667.4), (0.1244, 568.4), (0.2291, 361.9)],
        "GLY": [(0.0000, 321.1), (0.0068, 342.8), (0.0205, 349.0), (0.0414, 305.7), (0.0827, 253.1), (0.1036, 250.0), (0.1245, 274.7), (0.1526, 314.9), (0.1975, 345.9), (0.2292, 398.5)],
        "PP": [(0.0000, 241.2), (0.0204, 185.6), (0.0826, 148.8), (0.1244, 182.5), (0.2291, 238.1)],
    },
    14: {
        "Ac": [(0.0000, 0.1), (0.0069, 151.7), (0.0173, 88.0), (0.0309, 26.7), (0.0830, 0.1), (0.1039, 0.1), (0.1247, 0.1), (0.1581, 0.1), (0.1873, 0.1)],
        "PO4": [(0.0000, 3.8), (0.0000, 3.2), (0.0064, 21.8), (0.0069, 23.0), (0.0173, 48.4), (0.0204, 55.8), (0.0309, 71.9), (0.0413, 75.0), (0.0830, 84.3), (0.0830, 80.0), (0.1039, 65.1), (0.1039, 55.8), (0.1247, 42.2), (0.1247, 33.5), (0.1581, 13.7), (0.1581, 3.2), (0.1769, 0.7), (0.1873, 1.9)],
        "NH4": [(0.0000, 46.1), (0.0070, 53.5), (0.0174, 53.5), (0.0309, 53.3), (0.0831, 53.1), (0.1040, 51.6), (0.1248, 51.6), (0.1582, 49.2), (0.1874, 48.3)],
        "NO3": [(0.0000, 0.0), (0.0070, 0.0), (0.0831, 0.0), (0.1040, 1.1), (0.1248, 2.0), (0.1582, 6.7), (0.1874, 0.0)],
        "PHB": [(0.0000, 461.4), (0.0205, 691.9), (0.0413, 779.0), (0.0832, 735.7), (0.1035, 679.4), (0.1245, 595.3), (0.1579, 489.4), (0.1767, 433.5)],
        "GLY": [(0.0000, 492.3), (0.0205, 389.5), (0.0414, 336.6), (0.0832, 324.2), (0.1036, 361.4), (0.1245, 414.6), (0.1580, 457.9), (0.1768, 479.9)],
        "PP": [(0.0000, 318.4), (0.0205, 268.5), (0.0413, 249.7), (0.0832, 246.8), (0.1035, 268.3), (0.1245, 290.1), (0.1579, 318.4), (0.1767, 321.5)],
    },
}

#: The PAO concentration (g COD/m3) printed on each panel.
SMOLDERS_X_PAO = {5: 1440.0, 8: 2196.0, 20: 3600.0}
KUBA_X_PAO = {8: 1152.0, 14: 2160.0}

#: The parameter set Meijer (2004, pp. 108-109) used for the lab-scale SBRs,
#: where it differs from the shipped (full-scale) defaults, for the processes
#: the shipped model has in the same form: the anaerobic acetate uptake rate
#: (Table 6c: 9.67 for the A/O SBR, 4.3 for the A2 SBR, g COD/(g COD d) at
#: 20 degC), its half-saturation constant (Table 6c, A/O: 32 g COD/m3, from
#: Smolders et al. 1995a; Kuba et al. 1996, Table I, give the same 1.0 mmol
#: C/L for the A2 SBR) and the PAOs' nitrate constant (Table 6c: 1.4 g N/m3).
#: Its poly-P storage (own K_PO 3.1 and g_PP) and glycogen formation (eq. 6.1,
#: kGLY 5.83) have forms the shipped model does not, so the set is used only
#: for the anaerobic phase, which neither touches.
LAB_SET = {
    "A/O": published_values("asm2d_tud", "meijer_2004_lab_ao"),
    "A2": published_values("asm2d_tud", "meijer_2004_lab_a2"),
}

#: The cases: (data, sludge age).
CASES = {f"smolders-{srt}d": (SMOLDERS, srt) for srt in SMOLDERS_X_PAO} | {
    f"kuba-{srt}d": (KUBA, srt) for srt in KUBA_X_PAO
}

ACETATE_FED = 200.0  # g COD/m3: 400 mg COD/L, diluted 1:1 (both papers)
ALKALINITY = 0.005  # kmol/m3; the reactors were pH-controlled

# Smolders et al. (1995a), p. 281.
SMOLDERS_T = 293.15  # 20 degC
SMOLDERS_ANAEROBIC = 2.25 / 24.0  # d
SMOLDERS_END = 4.5 / 24.0  # end of the aerobic phase, d
SMOLDERS_PHOSPHATE_FED = 7.5  # g P/m3: 15 mg P/L, 1 L into 2 L
SMOLDERS_VOLUME = 2e-3  # m3
#: Oxygen saturation at 20 degC; the measured DO stayed above half of it.
DO_SAT = float(oxygen_saturation(SMOLDERS_T))
#: kLa (1/d) that holds the DO above half saturation through the aerobic
#: phase's oxygen demand (checked in ``smolders_cycle``).
SMOLDERS_KLA = 2000.0

# Kuba et al. (1996), p. 687.
KUBA_T = (293.15, 298.15)  # room temperature, 20-25 degC
KUBA_FILL = 10.0 / 1440.0  # d
KUBA_ANAEROBIC = 2.0 / 24.0  # d, from the start of the fill
KUBA_ANOXIC = 3.5 / 24.0  # d
KUBA_NITRATE_FEED = 110.0 / 1440.0  # d, from the start of the anoxic phase
KUBA_SETTLE = 0.5 / 24.0  # d
KUBA_FEED_VOLUME = 1.75e-3  # m3
KUBA_HEEL = 1.75e-3  # m3: 3.6 L less the 1.85 L decanted
KUBA_MIXED_VOLUME = 3.6e-3  # m3, at the end of the anoxic phase
KUBA_WASTE = {8: 112e-6, 14: 64e-6}  # m3 of mixed liquor wasted per cycle
KUBA_NITRATE_VOLUME = 1e-4  # m3
KUBA_NITRATE = 117.0 * 14.0  # g N/m3: 117 mmol/L NaNO3
KUBA_FEED = {"SA": 400.0, "SPO": 15.0, "SNH": 60.0}
#: The ramp (d) over which a pump starts or stops in the sampled influent.
PUMP_RAMP = 1e-7

#: Markers of different species at one sample time sit up to 0.0002 d apart
#: in the figures; samples within this of a time belong to it.
SAME_SAMPLE = 0.001  # d
#: Plateau scatter (+-5 %) plus the same scatter on the start values.
REL_TOL = 0.10
#: Measured glycogen is uncertain by up to 50 % (Murnleitner et al. 1997, p. 446).
GLYCOGEN_REL_TOL = 0.5
N_SAVE = 91  # saved points per phase


def _anaerobic_end(data):
    return SMOLDERS_ANAEROBIC if data is SMOLDERS else KUBA_ANAEROBIC


def _cycle_end(data):
    return SMOLDERS_END if data is SMOLDERS else KUBA_ANAEROBIC + KUBA_ANOXIC


def _series(case, name, t_min=0.0, t_max=None):
    data, srt = CASES[case]
    t_max = _cycle_end(data) if t_max is None else t_max
    pts = np.array(data[srt][name])
    keep = (pts[:, 0] >= t_min) & (pts[:, 0] <= t_max)
    return pts[keep, 0], pts[keep, 1]


def lab_parameters(model, system):
    """The model's parameters with Meijer's lab-scale SBR values (``system``
    ``"A/O"`` for Smolders, ``"A2"`` for Kuba)."""
    params = model.default_parameters()
    for name, value in LAB_SET[system].items():
        params = params.at[model.param_index[name]].set(value)
    return params


def _plant_parameters(plant, model, params):
    """A plant's parameters with its model block set to ``params``."""
    full = plant.default_parameters()
    for name, index in model.param_index.items():
        full = full.at[plant.parameter_index(f"{model.name}.{name}")].set(params[index])
    return full


def _smolders_start(model, srt):
    data = SMOLDERS[srt]
    t_po4, po4 = data["PO4"][0]
    return with_solids_state(model, model.concentrations(
        {
            **dict.fromkeys(model.species, 0.0),
            "SA": ACETATE_FED,
            "SPO": po4 if t_po4 == 0.0 else SMOLDERS_PHOSPHATE_FED,
            "SNH": data["NH4"][0][1],
            "SHCO": ALKALINITY,
            "XPAO": SMOLDERS_X_PAO[srt],
            "XPHA": data["PHB"][0][1],
            "XGLY": data["GLY"][0][1],
            "XPP": data["PP"][0][1],
        }
    ))


def _smolders_aerobic_plant(model, C0):
    plant = Plant("smolders_sbr", time_unit="d")
    plant.add_unit(
        CSTRUnit(
            name="tank",
            model=model,
            volume=SMOLDERS_VOLUME,
            input_port_names=["inlet"],
            conditions={"T": SMOLDERS_T},
            aeration=Aeration(species="SO", kla=SMOLDERS_KLA, do_sat=DO_SAT),
        )
    )
    plant.add_influent(
        "feed",
        InfluentSeries(
            t=jnp.asarray([0.0, 1.0]), Q=jnp.zeros(2), C=jnp.tile(C0, (2, 1)), model=model
        ),
        to="tank.inlet",
    )
    return plant


def smolders_cycle(model, srt, params=None, start=None):
    """The modelled Smolders cycle: times (d) and ``{species: values}``, at
    the shipped parameters or at ``params``, from ``start(model, srt)`` (this
    module's ``asm2d_tud`` start by default; another model's validation passes
    its own)."""
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=SMOLDERS_T))
    t_an = jnp.linspace(0.0, SMOLDERS_ANAEROBIC, N_SAVE)
    anaerobic = reactor.solve(
        (start or _smolders_start)(model, srt), (0.0, SMOLDERS_ANAEROBIC), t_eval=t_an, params=params
    )
    plant = _smolders_aerobic_plant(model, anaerobic.C[-1])
    t_ae = jnp.linspace(SMOLDERS_ANAEROBIC, SMOLDERS_END, N_SAVE)
    aerobic = plant.solve(
        t_span=(SMOLDERS_ANAEROBIC, SMOLDERS_END),
        params=None if params is None else _plant_parameters(plant, model, params),
        t_eval=t_ae,
        y0=plant.initial_state({"tank": anaerobic.C[-1]}),
        rtol=1e-7,
        atol=1e-9,
    )
    t = np.concatenate([np.asarray(t_an), np.asarray(t_ae)[1:]])
    states = {
        name: np.concatenate(
            [np.asarray(anaerobic.C_named(name)), np.asarray(aerobic.C_named("tank", name))[1:]]
        )
        for name in model.species
    }
    # The DO stays above half its saturation, as measured (p. 281).
    assert states["SO"][t > SMOLDERS_ANAEROBIC + 0.002].min() > 0.5 * DO_SAT
    return t, states


def _kuba_heel(model, srt):
    """The heel the previous cycle's decant left: the t = 0 samples, with the
    particulates of the mixed liquor (less the wasted sludge) settled into it."""
    data = KUBA[srt]
    thickening = (KUBA_MIXED_VOLUME - KUBA_WASTE[srt]) / KUBA_HEEL
    return with_solids_state(model, model.concentrations(
        {
            **dict.fromkeys(model.species, 0.0),
            "SPO": np.mean([v for t, v in data["PO4"] if t == 0.0]),
            "SNH": data["NH4"][0][1],
            "SNO": data["NO3"][0][1],
            "SHCO": ALKALINITY,
            "XPAO": KUBA_X_PAO[srt] * thickening,
            "XPHA": data["PHB"][0][1] * thickening,
            "XGLY": data["GLY"][0][1] * thickening,
            "XPP": data["PP"][0][1] * thickening,
        }
    ))


def _kuba_influent(model):
    """The 10 min fill, then the nitrate pumped over the first 110 min of the
    anoxic phase; nothing otherwise."""
    zero = dict.fromkeys(model.species, 0.0)
    feed = model.concentrations({**zero, **KUBA_FEED, "SHCO": ALKALINITY})
    nitrate = model.concentrations({**zero, "SNO": KUBA_NITRATE, "SHCO": ALKALINITY})
    q_fill = KUBA_FEED_VOLUME / KUBA_FILL
    q_nitrate = KUBA_NITRATE_VOLUME / KUBA_NITRATE_FEED
    no3_off = KUBA_ANAEROBIC + KUBA_NITRATE_FEED
    schedule = [
        (0.0, q_fill, feed),
        (KUBA_FILL, q_fill, feed),
        (KUBA_FILL + PUMP_RAMP, 0.0, feed),
        (KUBA_ANAEROBIC, 0.0, nitrate),
        (KUBA_ANAEROBIC + PUMP_RAMP, q_nitrate, nitrate),
        (no3_off, q_nitrate, nitrate),
        (no3_off + PUMP_RAMP, 0.0, nitrate),
        (_cycle_end(KUBA), 0.0, nitrate),
    ]
    return InfluentSeries(
        t=jnp.asarray([row[0] for row in schedule]),
        Q=jnp.asarray([row[1] for row in schedule]),
        C=jnp.stack([row[2] for row in schedule]),
        model=model,
    )


def kuba_plant(model, srt, T):
    """Kuba's SBR at sludge age ``srt`` (d) and temperature ``T`` (K): the
    heel, the fill and the nitrate pump as its influent. It starts from the
    thickened heel, so its particulates before the fill ends are about twice
    the t = 0 samples."""
    phases = [
        SBRPhase("fill", KUBA_FILL, feed=True),
        SBRPhase("anaerobic", KUBA_ANAEROBIC - KUBA_FILL, mixed=True),
        SBRPhase("anoxic", KUBA_ANOXIC, mixed=True),
        SBRPhase("settle", KUBA_SETTLE / 2.0, settle=True),
        SBRPhase("decant", KUBA_SETTLE / 2.0, decant=True),
    ]
    # The tank's capacity has 10 mL of headroom over the 3.6 L it reaches, for
    # the pump ramps; the settling model is never active in the solved span.
    capacity = KUBA_MIXED_VOLUME + 1e-5
    sbr = SBRUnit(
        "sbr",
        model,
        phases,
        full_volume=capacity,
        feed_flow=None,
        decant_flow=(KUBA_MIXED_VOLUME - KUBA_HEEL) / (KUBA_SETTLE / 2.0),
        settling=InterfaceSettling(v_settle=2.0, area=0.015, remix_rate=1.0),
        initial_fraction=KUBA_HEEL / capacity,
        initial_concentrations=_kuba_heel(model, srt),
        conditions={"T": T},
        feed="continuous",
        oxygen_species="SO",
    )
    plant = Plant("kuba_sbr", time_unit="d")
    plant.add_unit(sbr)
    plant.add_influent("feed", _kuba_influent(model), to="sbr.feed")
    return plant


def kuba_cycle(model, srt, T, params=None):
    """The modelled Kuba cycle at temperature ``T`` (K), at the shipped
    parameters or at ``params``: times (d) and ``{species: values}``."""
    plant = kuba_plant(model, srt, T)
    t_end = _cycle_end(KUBA)
    t = jnp.linspace(0.0, t_end, 2 * N_SAVE)
    sol = plant.solve(
        t_span=(0.0, t_end),
        t_eval=t,
        rtol=1e-7,
        atol=1e-9,
        params=None if params is None else _plant_parameters(plant, model, params),
    )
    return np.asarray(t), {name: np.asarray(sol.C_named("sbr", name)) for name in model.species}


def modelled_cycles(model):
    """Each case's modelled cycles with the shipped defaults: one for Smolders
    (20 degC), one at each end of Kuba's 20-25 degC."""
    runs = {f"smolders-{srt}d": [smolders_cycle(model, srt)] for srt in SMOLDERS_X_PAO}
    for srt in KUBA_X_PAO:
        runs[f"kuba-{srt}d"] = [kuba_cycle(model, srt, T) for T in KUBA_T]
    return runs


@pytest.fixture(scope="module")
def cycles(asm2d_tud):
    """Each case's modelled cycles with the shipped defaults."""
    return modelled_cycles(asm2d_tud)


def _at(cycle, species, times):
    t, states = cycle
    return np.interp(times, t, states[species])


def _plateau_start(case):
    """The anaerobic plateau starts at the first sample after the fill at
    which the measured acetate is gone (below 1 g COD/m3). Kuba's t = 0 sample
    precedes the fill, so the search starts from the highest acetate."""
    t, ac = _series(case, "Ac")
    peak = np.argmax(ac)
    return t[peak + np.argmax(ac[peak:] < 1.0)] - SAME_SAMPLE


def _plateau(case, name):
    """The mean of the anaerobic plateau's samples."""
    data, _ = CASES[case]
    return _series(case, name, _plateau_start(case), _anaerobic_end(data))[1].mean()


def _best(cycles, case, metric):
    """The smallest of ``metric(cycle)`` over the case's modelled cycles (Kuba's
    temperature is known only within 20-25 degC)."""
    return min(metric(cycle) for cycle in cycles[case])


def _rel_error(modelled, measured):
    return abs(modelled - measured) / abs(measured)


def _rms(cycle, case, name, species, t_min, t_max, scale):
    t, measured = _series(case, name, t_min, t_max)
    return np.sqrt(np.mean((_at(cycle, species, t) - measured) ** 2)) / scale


ALL = sorted(CASES)
# Each check runs on the cases that match; the module docstring lists the
# others and by how much they miss.


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ALL)
def test_anaerobic_phb_plateau_matches(cycles, case):
    """The PHB at the end of the anaerobic phase is within 10 % of the
    measured anaerobic plateau."""
    data, _ = CASES[case]
    measured = _plateau(case, "PHB")
    end = _anaerobic_end(data)
    assert _best(cycles, case, lambda c: _rel_error(_at(c, "XPHA", end), measured)) <= REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-8d", "kuba-14d", "smolders-5d"])
def test_anaerobic_phosphate_release_plateau_matches(cycles, case):
    """The phosphate at the end of the anaerobic phase is within 10 % of the
    measured anaerobic plateau."""
    data, _ = CASES[case]
    measured = _plateau(case, "PO4")
    end = _anaerobic_end(data)
    assert _best(cycles, case, lambda c: _rel_error(_at(c, "SPO", end), measured)) <= REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["smolders-8d"])
def test_acetate_uptake_profile_matches(cycles, case):
    """The anaerobic acetate profile (the samples after the fill) is within
    10 % of the acetate fed in RMS deviation."""
    data, _ = CASES[case]
    t_min = 0.0 if data is SMOLDERS else KUBA_FILL - 0.001
    end = _anaerobic_end(data)
    rms = _best(cycles, case, lambda c: _rms(c, case, "Ac", "SA", t_min, end, ACETATE_FED))
    assert rms <= REL_TOL


#: The cases whose acetate uptake matches with Meijer's lab-scale set.
LAB_SET_CASES = ("kuba-8d", "kuba-14d", "smolders-8d")


def lab_set_cycles(model, cases=LAB_SET_CASES):
    """The modelled cycles of ``cases`` run with Meijer's lab-scale set."""
    runs = {}
    for case in cases:
        data, srt = CASES[case]
        if data is SMOLDERS:
            runs[case] = [smolders_cycle(model, srt, lab_parameters(model, "A/O"))]
        else:
            params = lab_parameters(model, "A2")
            runs[case] = [kuba_cycle(model, srt, T, params) for T in KUBA_T]
    return runs


@pytest.fixture(scope="module")
def lab_cycles(asm2d_tud):
    """The cases of ``LAB_SET_CASES`` run with Meijer's lab-scale set."""
    return lab_set_cycles(asm2d_tud)


@pytest.mark.validates(
    "asm2d_tud",
    source="Meijer 2004, Figs. 6.1 and 6.3, with Meijer's lab-scale set",
    against="source_data",
    parameters="published",
)
@pytest.mark.parametrize("case", LAB_SET_CASES)
def test_acetate_uptake_profile_matches_with_the_lab_scale_set(lab_cycles, case):
    """With Meijer's lab-scale acetate uptake rate and half-saturation
    (``LAB_SET``), the anaerobic acetate profile is within 10 % of the acetate
    fed in RMS deviation (Kuba 8 d: 4.0 %, 14 d: 4.6 %; Smolders 8 d: 5.9 %).
    With the shipped defaults Kuba's misses (14.6 % and 28.7 %)."""
    data, _ = CASES[case]
    t_min = 0.0 if data is SMOLDERS else KUBA_FILL - 0.001
    end = _anaerobic_end(data)
    rms = _best(lab_cycles, case, lambda c: _rms(c, case, "Ac", "SA", t_min, end, ACETATE_FED))
    assert rms <= REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-14d", "smolders-8d"])
def test_anaerobic_poly_p_matches(cycles, case):
    """The poly-P at the last anaerobic sample is within 10 % of the measured
    value (a single sample, given the plateaus' scatter)."""
    data, _ = CASES[case]
    t, pp = _series(case, "PP", _plateau_start(case), _anaerobic_end(data))
    assert _best(cycles, case, lambda c: _rel_error(_at(c, "XPP", t[-1]), pp[-1])) <= REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-8d", "kuba-14d", "smolders-5d", "smolders-8d"])
def test_anaerobic_glycogen_consumption_matches(cycles, case):
    """The glycogen consumed between the start and the end of the anaerobic
    phase is within 50 % of the measured drop to the anaerobic plateau."""
    data, _ = CASES[case]
    start = data[CASES[case][1]]["GLY"][0][1]
    measured = start - _plateau(case, "GLY")
    end = _anaerobic_end(data)
    assert measured > 0.0
    # The modelled drop starts from the t = 0 sample too (Kuba's model starts
    # from the thickened heel, which the fill dilutes back to about it).
    error = _best(cycles, case, lambda c: _rel_error(start - _at(c, "XGLY", end), measured))
    assert error <= GLYCOGEN_REL_TOL


def _second_phase(case):
    """The samples of the aerobic or anoxic phase (from just after it starts)."""
    data, _ = CASES[case]
    return _anaerobic_end(data) + 0.002, _cycle_end(data)


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-8d", "kuba-14d", "smolders-5d", "smolders-8d"])
def test_second_phase_glycogen_formation_matches(cycles, case):
    """The glycogen formed from the end of the anaerobic phase to the last
    aerobic or anoxic sample is within 50 % of the measured rise."""
    data, _ = CASES[case]
    t, gly = _series(case, "GLY", *_second_phase(case))
    measured = gly[-1] - _plateau(case, "GLY")
    end = _anaerobic_end(data)

    def error(c):
        return _rel_error(_at(c, "XGLY", t[-1]) - _at(c, "XGLY", end), measured)

    assert _best(cycles, case, error) <= GLYCOGEN_REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-14d", "smolders-20d"])
def test_second_phase_phosphate_uptake_matches(cycles, case):
    """The aerobic or anoxic phosphate profile is within 10 % of the anaerobic
    plateau in RMS deviation."""
    scale = _plateau(case, "PO4")
    rms = _best(cycles, case, lambda c: _rms(c, case, "PO4", "SPO", *_second_phase(case), scale))
    assert rms <= REL_TOL


@pytest.mark.validates(
    "asm2d_tud",
    source="Smolders 1995a and Kuba 1996 SBR cycles, as Meijer 2004 Figs. 6.1 and 6.3 replot them",
    against="source_data",
    parameters="shipped",
)
@pytest.mark.parametrize("case", ["kuba-8d", "kuba-14d", "smolders-5d", "smolders-20d"])
def test_second_phase_phb_consumption_matches(cycles, case):
    """The aerobic or anoxic PHB profile is within 10 % of the anaerobic
    plateau in RMS deviation."""
    scale = _plateau(case, "PHB")
    rms = _best(cycles, case, lambda c: _rms(c, case, "PHB", "XPHA", *_second_phase(case), scale))
    assert rms <= REL_TOL


# ----- Calibration checks ----------------------------------------------------
#
# Not validation: each fits a few of the shipped model's own rate constants to
# the data it is then judged on. Where the fit reaches the data within the
# validation tolerance, with every parameter inside its literature range and
# off its bounds, the miss with the shipped defaults is parametric: the model
# can match the data with other values. Where it cannot, the miss is evidence
# of structure (the module docstring lists both). Only the cases that reach
# the data are asserted; the fitted values never change a shipped default.

#: Literature ranges the fitted rate constants are held to (g COD or g P per
#: g COD of PAO per day, at 20 degC; KP_H in g P/m3).
CALIBRATION_BOUNDS = {
    # Meijer (2004) Table 6c: 4.3 (A2 SBR) to 9.67 (A/O SBR), widened by half.
    "qAc": (2.0, 15.0),
    # Meijer (2004) Table 6b: 5.51; Murnleitner et al. (1997): about 3-10.
    "qPHA": (1.0, 15.0),
    # Meijer (2004): 0.93 (Table 6b, full scale) to 5.83 (Table 6c, lab scale).
    "qGLY": (0.1, 6.0),
    # Meijer (2004) Table 6b: 0.10; a factor of five either way.
    "qPP": (0.02, 0.5),
    # Meijer (2004) Table 6b: 0.8; anoxic factors 0.2-1.0 (Henze et al. 1999).
    "etaNO_PAO": (0.2, 1.0),
}

#: The fitted values as (value, Laplace standard deviation) that the checks below
#: reach, for the record and the documentation's model-against-data figures. Every
#: loss is the Gaussian likelihood, so the standard deviations are uncertainties:
#: for the acetate fits (5 and 3 samples) at the noise estimated from the misfit,
#: corrected for the one fitted constant; for the others at the stated 5 %, so they
#: are too small where the misfit is larger (up to 9 % of a plateau, Smolders 8 d).
CALIBRATED = {
    "smolders-5d": {
        "anaerobic": {"qAc": (4.73, 0.32)},
        "aerobic": {"qPHA": (7.4, 0.5), "qGLY": (0.82, 0.17), "qPP": (0.136, 0.006)},
    },
    "smolders-8d": {"aerobic": {"qPHA": (5.8, 0.3), "qGLY": (0.79, 0.08), "qPP": (0.053, 0.003)}},
    "smolders-20d": {
        "anaerobic": {"qAc": (5.60, 0.28)},
        "aerobic": {"qPHA": (5.9, 0.4), "qGLY": (0.24, 0.04), "qPP": (0.068, 0.003)},
    },
    "kuba-8d": {"anoxic": {"qPP": (0.27, 0.02), "etaNO_PAO": (0.54, 0.06), "qGLY": (1.2, 0.5)}},
    "kuba-14d": {"anoxic": {"qPP": (0.157, 0.005), "etaNO_PAO": (0.72, 0.05), "qGLY": (2.7, 0.4)}},
}

def calibrated_parameters(model, case):
    """The shipped parameters with the case's ``CALIBRATED`` values, every
    phase's fit together (each fit moves rates of its own phase only)."""
    params = model.default_parameters()
    for fitted in CALIBRATED[case].values():
        for name, (value, _) in fitted.items():
            params = params.at[model.param_index[name]].set(value)
    return params


#: The free parameters of each phase's fit.
ACETATE_FIT = ("qAc",)
AEROBIC_FIT = ("qPHA", "qGLY", "qPP")
ANOXIC_FIT = ("qPP", "etaNO_PAO", "qGLY")


def _observation_grid(case, names, t_min, t_max):
    """The union of the samples of ``names`` in ``[t_min, t_max]``: times and
    an observation matrix with NaN where a species was not sampled."""
    series = {name: _series(case, name, t_min, t_max) for name in names}
    times = np.unique(np.concatenate([t for t, _ in series.values()]))
    obs = np.full((len(times), len(names)), np.nan)
    for j, name in enumerate(names):
        t, values = series[name]
        obs[np.searchsorted(times, t), j] = values
    return times, obs


def _optimizer(free):
    return aquakin.OptimizerConfig(
        bounds={f"asm2d_tud.{k}": CALIBRATION_BOUNDS[k] for k in free},
        n_starts=2,
        max_iter=300,
    )


def calibrate_acetate(model, srt):
    """Fit the acetate uptake rate to a Smolders cycle's anaerobic acetate."""
    case = f"smolders-{srt}d"
    t, acetate = _series(case, "Ac", 1e-6, SMOLDERS_ANAEROBIC)
    reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=SMOLDERS_T))
    return aquakin.calibrate(
        reactor,
        _smolders_start(model, srt),
        observations=jnp.asarray(acetate)[:, None],
        t_obs=jnp.asarray(t),
        free_params=list(ACETATE_FIT),
        observed_species=["SA"],
        loss="nll",
        sigma="estimate",
        priors=None,
        optimizer=aquakin.OptimizerConfig(
            bounds={k: CALIBRATION_BOUNDS[k] for k in ACETATE_FIT}, n_starts=2
        ),
    )


#: The aerobic fit's channels (data name, species) and noise: 5 % of each
#: anaerobic plateau (the data's scatter) and 0.5 g N/m3 for ammonium.
AEROBIC_CHANNELS = (("PHB", "XPHA"), ("PO4", "SPO"), ("NH4", "SNH"))
#: The anoxic fit's channels, with 5 % of the plateau or of the nitrate peak.
ANOXIC_CHANNELS = (("PO4", "SPO"), ("NO3", "SNO"), ("PHB", "XPHA"))


def calibrate_aerobic(model, srt):
    """Fit the aerobic PAO rates to a Smolders cycle's aerobic phase, from the
    shipped model's state at the end of the anaerobic phase. Returns the fit,
    the plant, its start, the sample times and the observations."""
    case = f"smolders-{srt}d"
    t, states = smolders_cycle(model, srt)
    start = jnp.asarray([np.interp(SMOLDERS_ANAEROBIC, t, states[s]) for s in model.species])
    plant = _smolders_aerobic_plant(model, start)
    y0 = plant.initial_state({"tank": start})
    times, obs = _observation_grid(
        case, [n for n, _ in AEROBIC_CHANNELS], SMOLDERS_ANAEROBIC + 0.002, SMOLDERS_END
    )
    sigma = jnp.asarray([0.05 * _plateau(case, "PHB"), 0.05 * _plateau(case, "PO4"), 0.5])
    fit = plant.calibrate(
        jnp.asarray(obs),
        jnp.asarray(times),
        [f"asm2d_tud.{k}" for k in AEROBIC_FIT],
        target="tank.out",
        observed_channels=[s for _, s in AEROBIC_CHANNELS],
        t_span=(SMOLDERS_ANAEROBIC, SMOLDERS_END),
        y0=y0,
        sigma=sigma,
        loss="nll",
        priors=None,
        laplace=True,
        optimizer=_optimizer(AEROBIC_FIT),
    )
    return fit, plant, y0, times, obs


def calibrate_anoxic(model, srt, T):
    """Fit the anoxic PAO rates to a Kuba cycle's anoxic phase at temperature
    ``T`` (K), from the shipped model's state at the end of the anaerobic
    phase. Returns the fit, the plant, its start, the sample times and the
    observations."""
    case = f"kuba-{srt}d"
    plant = kuba_plant(model, srt, T)
    y0 = plant.solve(t_span=(0.0, KUBA_ANAEROBIC), rtol=1e-7, atol=1e-9).final_state
    times, obs = _observation_grid(case, [n for n, _ in ANOXIC_CHANNELS], *_second_phase(case))
    no3_peak = np.nanmax(obs[:, 1])
    sigma = jnp.asarray(
        [0.05 * _plateau(case, "PO4"), 0.05 * no3_peak, 0.05 * _plateau(case, "PHB")]
    )
    fit = plant.calibrate(
        jnp.asarray(obs),
        jnp.asarray(times),
        [f"asm2d_tud.{k}" for k in ANOXIC_FIT],
        target="sbr",
        observed_channels=[s for _, s in ANOXIC_CHANNELS],
        t_span=(KUBA_ANAEROBIC, _cycle_end(KUBA)),
        y0=y0,
        sigma=sigma,
        loss="nll",
        priors=None,
        laplace=True,
        optimizer=_optimizer(ANOXIC_FIT),
    )
    return fit, plant, y0, times, obs


def _fitted_rms(fit, plant, unit, y0, times, obs, channels, scales, t_span):
    """Each channel's RMS deviation at the fitted parameters, over ``scales``."""
    sol = plant.solve(
        t_span=t_span, t_eval=jnp.asarray(times), params=fit.params, y0=y0, rtol=1e-7, atol=1e-9
    )
    out = {}
    for j, (name, species) in enumerate(channels):
        if name not in scales:
            continue
        sampled = ~np.isnan(obs[:, j])
        modelled = np.asarray(sol.C_named(unit, species))[sampled]
        out[name] = np.sqrt(np.mean((modelled - obs[sampled, j]) ** 2)) / scales[name]
    return out


def _assert_fit_inside_its_ranges(fit, free):
    assert fit.converged
    assert not fit.at_bound, fit.at_bound
    for name in free:
        lo, hi = CALIBRATION_BOUNDS[name]
        assert lo < float(fit.params_named[f"asm2d_tud.{name}"]) < hi


def _assert_recorded(fit, case, phase):
    """``CALIBRATED`` holds what the fit gives: the values within 2 % and their
    standard deviations within 25 %, which its rounding needs."""
    for name, (value, std) in CALIBRATED[case][phase].items():
        (key,) = (k for k in fit.params_named if k.split(".")[-1] == name)
        assert fit.params_named[key] == pytest.approx(value, rel=0.02), name
        assert fit.params_named_std[key] == pytest.approx(std, rel=0.25), name


@pytest.mark.parametrize("srt", [5, 20])
def test_calibration_check_acetate_uptake_rate_reaches_the_data(asm2d_tud, srt):
    """Calibration, not validation: fitting the acetate uptake rate alone
    (literature range, off its bounds) brings the Smolders 5 and 20 d acetate
    profiles within 10 % of the acetate fed in RMS (5 d: 4.73, 5.1 %; 20 d:
    5.60, 3.5 %), so their miss with the shipped defaults is parametric."""
    fit = calibrate_acetate(asm2d_tud, srt)
    assert fit.converged
    assert not fit.at_bound, fit.at_bound
    case = f"smolders-{srt}d"
    _assert_recorded(fit, case, "anaerobic")
    cycle = smolders_cycle(asm2d_tud, srt, fit.params)
    assert _rms(cycle, case, "Ac", "SA", 0.0, SMOLDERS_ANAEROBIC, ACETATE_FED) <= REL_TOL


@pytest.mark.parametrize("srt", [5, 8, 20])
def test_calibration_check_aerobic_rates_reach_the_smolders_data(asm2d_tud, srt):
    """Calibration, not validation: fitting qPHA, qGLY and qPP (literature
    ranges, off their bounds) brings each Smolders cycle's aerobic PHB and
    phosphate within 10 % of their plateaus in RMS (5 d: 2.3 % and 3.4 %;
    8 d: 7.6 % and 8.9 %; 20 d: 4.6 % and 7.7 %)."""
    fit, plant, y0, times, obs = calibrate_aerobic(asm2d_tud, srt)
    _assert_fit_inside_its_ranges(fit, AEROBIC_FIT)
    case = f"smolders-{srt}d"
    _assert_recorded(fit, case, "aerobic")
    scales = {"PHB": _plateau(case, "PHB"), "PO4": _plateau(case, "PO4")}
    rms = _fitted_rms(
        fit, plant, "tank", y0, times, obs, AEROBIC_CHANNELS, scales,
        (SMOLDERS_ANAEROBIC, SMOLDERS_END),
    )
    assert max(rms.values()) <= REL_TOL, rms


@pytest.mark.parametrize("srt", [8, 14])
def test_calibration_check_anoxic_rates_reach_the_kuba_data(asm2d_tud, srt):
    """Calibration, not validation: fitting qPP, etaNO_PAO and qGLY
    (literature ranges, off their bounds) brings each Kuba cycle's anoxic
    phosphate and PHB within 10 % of their plateaus and the nitrate within 10 %
    of its measured peak in RMS, at 20 degC (8 d: 3.9 %, 2.6 % and 4.9 %;
    14 d: 5.5 %, 1.3 % and 6.1 %)."""
    fit, plant, y0, times, obs = calibrate_anoxic(asm2d_tud, srt, KUBA_T[0])
    _assert_fit_inside_its_ranges(fit, ANOXIC_FIT)
    case = f"kuba-{srt}d"
    _assert_recorded(fit, case, "anoxic")
    scales = {
        "PO4": _plateau(case, "PO4"),
        "NO3": np.nanmax(obs[:, 1]),
        "PHB": _plateau(case, "PHB"),
    }
    rms = _fitted_rms(
        fit, plant, "sbr", y0, times, obs, ANOXIC_CHANNELS, scales,
        (KUBA_ANAEROBIC, _cycle_end(KUBA)),
    )
    assert max(rms.values()) <= REL_TOL, rms
