"""The two-pathway AOB models (``asm3_2step_n2o``, ``asm3_2step_n2o_nhx`` and
``asmn_n2o``) on the 156 SBR cycles of Pocquet et al. (2016), their
validation set: the N2O and NO emission factors of each cycle's aerated phase.

**What the data are.** The paper calibrated its constants on the batch tests of
Table 1 only: "First the model was calibrated on batch tests (Table 1). Then
the calibrated model was evaluated and possibly validated by simulating the
long-term data collected on the SBR, i.e. for 187 cycles" (p. 951). The SBR
cycles were not used to fit any constant, so they are independent data in the
sense of the validation page, with one caveat: they come from the same reactor,
culture and authors, so they test the constants across DO, pH and six months,
not across sludges. Every rule below misses or is inconclusive against the
measurements, so no test here declares a validation.

**The data, digitized.** Fig. 4a-c (p. 955) plots each of the 187 cycles'
measured (grey) and simulated (black) N2O-EF, NO-EF and their ratio against
the cycle's maximum HNO2, with no DO. Its markers are vector paths, read from
the page's drawing commands and scaled by the gridlines (reading error at most
0.1 % of full scale). SI Fig. S6 plots, over two periods (days 36-45 and
116-126, 156 cycles), each cycle's measured N2O-EF, NO-EF, mean DO and mean
HNO2, with the authors' simulated N2O-EF and NO-EF as lines; it is an EMF
drawing whose circles (GDI records, scaled by the axis lines, about 0.3 % of
full scale) and lines (EMF+ records, mapped onto the same axes through the
shared circles to 0.03 drawing units) are read the same way. The S6 lines
agree with Fig. 4's black points to a median 0.04 % of full scale, so each
cycle's simulated values are read from the lines at its time. All 156 S6
cycles pair with Fig. 4's grey points on (N2O-EF, NO-EF, HNO2) to a median
0.13 % of full scale (six beyond 0.8 %, one ambiguous); the 31 Fig. 4 cycles
outside S6 (``FIG4_WITHOUT_DO``) have no DO and are not tested. S6's "average
HNO2" equals Fig. 4's "maximum HNO2" for the paired cycles to 0.1 %: the two
figures plot one quantity.

**How a cycle is run** (the main case, fixed before the runs). The aerated
phase starts after full denitrification (p. 950), so nitrite starts at 0 and
rises with the ammonium oxidized. The feed (403-445 mg N/L at 20 mL/min for
7-10 min into 1.43 L) adds 39-62 mg N/L: the main case uses 50, with 300 g
COD/m3 of AOB (the batch tests' value; unpublished for the SBR). DO is held at
the cycle's S6 mean. The pH is the one at which 50 mg N/L of nitrite holds the
cycle's maximum HNO2 in the model, read through the model's own HNO2
expression (:func:`~tests.validation.pocquet_reactor.hno2_per_nitrite`). The
cycle ends when 99 % of the ammonium is oxidized; its N2O-EF is the N2O formed
per ammonium oxidized and its NO-EF the NO stripped per ammonium oxidized
(the off-gas counts only stripped NO). The sensitivity values are the feed's
range of ammonium (39, 62) and half and twice the AOB (150, 600).

**The rules, fixed in advance.** They were set after a first quick look at
these cycles in #1663 (period-average runs: N2O 6.5 % against 5.9 % measured in
period 1 and 1.2 % against 0.47 % in period 2, NO 0.5-0.7 of measured). Per
model and per period, for each of N2O-EF and NO-EF, with ``gm`` the geometric
mean of model/reference over the period's cycles:

- (b1) against the authors' simulation: ``0.8 <= gm <= 1.25`` and at least
  2/3 of cycles within 30 %;
- (b2) against the measurements: for N2O ``0.8 <= gm <= 1.25`` and 2/3 within
  30 % (the 10 % N2O measurement plus 20 % for the unpublished inputs), for NO
  ``0.67 <= gm <= 1.5`` and 2/3 within 50 % (the 20 % NO measurement plus the
  runs' 24 % scatter);
- the least-squares slope of N2O-EF against HNO2 within 15 % of the
  reference's, as for the batch tests.

A rule whose verdict flips at a sensitivity value is inconclusive, not a pass
(a sensitivity run's cycles that do not reach 99 % oxidation within 4 h are
left out of its ratio; none of the verdicts depends on them).

**Results** (all 156 cycles; ``RECORDED`` holds the every-4th-cycle subset the
fast tests run, whose every verdict agrees with the all-cycle one). Each entry
is ``gm``, model/authors' simulation (b1) and model/measured (b2), with the
authors' own simulation against their data (``AUTHORS``) beside it, so that a
reader sees which misses are inherited:

==================  ==============  ==============  ==============  ===========
quantity            asm3_2step_n2o  _nhx            asmn_n2o        authors/data
==================  ==============  ==============  ==============  ===========
N2O P1, b1          0.79 miss       0.75 miss       0.73 miss
N2O P2, b1          0.95 pass       0.91 pass       0.83 pass
NO P1, b1           1.22 inconcl.   1.57 miss       0.31 miss
NO P2, b1           1.66 miss       1.78 miss       0.16 miss
N2O P1, b2          0.62 miss       0.59 miss       0.57 miss       0.78
N2O P2, b2          1.47 miss       1.41 miss       1.29 miss       1.55
NO P1, b2           1.11 inconcl.   1.43 miss       0.29 miss       0.91
NO P2, b2           2.07 miss       2.21 miss       0.20 miss       1.24
N2O slope, b1       0.76 miss       0.72 miss       0.70 miss
N2O slope, b2       0.51 miss       0.48 miss       0.47 miss       0.67
==================  ==============  ==============  ==============  ===========

So, three questions kept apart:

- *Is it the same model* (ours against the authors' simulation)? For N2O in
  period 2, yes; in period 1 ours is 0.79 of theirs, just outside the bar. NO in
  period 2 is 1.66 times theirs, which is **not explained**: it stays 1.4-1.9
  times theirs with the NO/O2 kLa ratio from 0.9 to 1.1, with the ammonium and
  AOB over their ranges, with constant air flow in place of DO control (kLa
  fixed per cycle so the mean DO matches S6), with the cycle counted to one day,
  and with N2O counted as stripped by the end of aeration; only holding nitrite
  at its maximum through the cycle moves it (to 0.58), against the paper's full
  denitrification.
- *Does the published model fit its data* (the authors' simulation against
  the measurements)? It misses N2O in both periods (0.78 and 1.55) and the
  slope (0.67): part of each of our N2O misses is the published model's.
- *Does ours fit the data*? No rule passes.

``asmn_n2o``'s NO is a fifth to a third of the rest: its ammonia oxidation
(ASMN's R9, with free-ammonia inhibition) runs slowly at these cycles' free
ammonia (up to about 14 mg N/L at pH 8.6), taking a median 1.5 h (up to 2.8 h)
to oxidize the ammonium against 0.67 h for ``asm3_2step_n2o``. With Pocquet's
own constants in that step (``K_NH3_AOB`` 0.2, ``K_O2_AOB_1`` 1.0, no
inhibition) its NO is 1.20 and 1.63 of the authors' simulation, as for
``asm3_2step_n2o``.

With 50 mg N/L of nitrite, 81 cycles need a pH below 8.1 and 27 above 8.5 to
hold their HNO2 (the paper gives 8.3 +/- 0.2), on the paper's pKa and on every
model's alike: nitrite was probably carried over between cycles, as the "mean
= maximum" HNO2 suggests. For the two ASM3 models the misses concentrate in the
cycles above 8.5 (the low-HNO2 cycles of period 2). The authors name a 4-day
low-DO period with rapid aerobic-anoxic switching whose N2O their model
underestimates; S6 does not label it, and days 37-41 (``LOW_DO_DAYS``) are the
period that fits the description. Without it, ``asm3_2step_n2o``'s period-1 N2O
is 0.80 of the simulation and 0.79 of the data; the verdicts use every cycle.

The first numbers reported for these cycles counted each cycle to 2 h or 1 d
rather than to 99 % oxidation; the 99 % definition was fixed in the plan
first. Counting on adds the N2O the models form from the hydroxylamine left
after the ammonium is gone: about +22 % on ``asm3_2step_n2o``'s period-1 N2O.

References
----------
Pocquet, M., Wu, Z., Queinnec, I. & Sperandio, M. (2016). A two pathway model
for N2O emissions by ammonium oxidizing bacteria supported by the NO/N2O
variation. Water Research 88, 948-959 (and its Supplementary Information).
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.validation.pocquet_reactor import (
    GRID,
    MODELS,
    T_K,
    X_AOB,
    aerated_phase,
    hno2_per_nitrite,
    nitrogen_contents,
    ph_for_hno2,
)

pytestmark = pytest.mark.validation

#: SI Fig. S6 and Fig. 4, per cycle in time order: time (d), mean DO (mg/L),
#: maximum HNO2 (ug N/L), the measured N2O-EF and NO-EF, and the authors'
#: simulated N2O-EF and NO-EF (g N per g NH4-N oxidized).
CYCLES = [
    (36.125, 1.61, 0.908, 0.02948, 0.000422, 0.04710, 0.000346),
    (36.198, 2.03, 0.901, 0.03608, 0.000515, 0.03427, 0.000348),
    (36.277, 1.86, 0.908, 0.03764, 0.000502, 0.03870, 0.000346),
    (36.350, 1.99, 0.900, 0.03945, 0.000507, 0.03554, 0.000348),
    (36.430, 1.72, 0.914, 0.04139, 0.000463, 0.04367, 0.000346),
    (36.503, 1.74, 0.919, 0.04770, 0.000353, 0.04286, 0.000346),
    (36.576, 1.84, 0.909, 0.04337, 0.000440, 0.03966, 0.000348),
    (36.650, 1.67, 0.916, 0.04869, 0.000489, 0.04532, 0.000346),
    (36.723, 1.86, 0.909, 0.04770, 0.000481, 0.03920, 0.000348),
    (36.796, 1.69, 0.914, 0.04840, 0.000437, 0.04454, 0.000346),
    (36.862, 1.58, 0.916, 0.06102, 0.000418, 0.04930, 0.000348),
    (36.935, 1.13, 0.907, 0.08748, 0.000428, 0.07301, 0.000338),
    (37.008, 1.19, 0.912, 0.08060, 0.000436, 0.06866, 0.000321),
    (37.081, 1.30, 0.919, 0.07516, 0.000389, 0.06221, 0.000301),
    (37.154, 1.60, 0.897, 0.06534, 0.000484, 0.04755, 0.000297),
    (37.228, 1.31, 0.885, 0.07780, 0.000429, 0.06023, 0.000336),
    (37.301, 1.39, 0.885, 0.08381, 0.000470, 0.05593, 0.000333),
    (37.380, 1.48, 0.885, 0.08229, 0.000488, 0.05164, 0.000333),
    (37.460, 1.57, 0.887, 0.07598, 0.000478, 0.04809, 0.000326),
    (37.533, 1.63, 0.888, 0.07738, 0.000479, 0.04566, 0.000326),
    (37.613, 1.58, 0.886, 0.07697, 0.000432, 0.04781, 0.000324),
    (37.686, 1.47, 0.891, 0.08315, 0.000426, 0.05304, 0.000331),
    (37.759, 1.14, 0.895, 0.09198, 0.000403, 0.07159, 0.000341),
    (37.832, 1.27, 0.900, 0.10005, 0.000436, 0.06339, 0.000338),
    (37.905, 1.44, 0.897, 0.09420, 0.000451, 0.05490, 0.000339),
    (37.985, 1.03, 0.897, 0.09923, 0.000366, 0.07894, 0.000351),
    (38.204, 0.94, 0.874, 0.08971, 0.000312, 0.08230, 0.000360),
    (38.271, 1.25, 0.891, 0.11226, 0.000390, 0.06401, 0.000338),
    (38.344, 1.40, 0.889, 0.10962, 0.000383, 0.05572, 0.000336),
    (38.424, 1.55, 0.888, 0.10261, 0.000421, 0.04868, 0.000338),
    (38.497, 1.61, 0.888, 0.09449, 0.000393, 0.04642, 0.000331),
    (38.570, 1.55, 0.892, 0.09770, 0.000419, 0.04890, 0.000331),
    (38.643, 1.55, 0.899, 0.09350, 0.000372, 0.04945, 0.000324),
    (38.716, 1.44, 0.900, 0.10286, 0.000415, 0.05427, 0.000328),
    (38.789, 1.71, 0.893, 0.09280, 0.000418, 0.04310, 0.000319),
    (38.862, 1.70, 0.896, 0.09684, 0.000379, 0.04346, 0.000321),
    (38.929, 1.80, 0.892, 0.09602, 0.000419, 0.04046, 0.000316),
    (39.002, 1.57, 0.905, 0.09882, 0.000373, 0.04857, 0.000313),
    (39.068, 1.74, 0.894, 0.09643, 0.000391, 0.04255, 0.000307),
    (39.148, 1.22, 0.900, 0.11634, 0.000337, 0.06588, 0.000336),
    (39.234, 1.62, 0.879, 0.09503, 0.000366, 0.04550, 0.000333),
    (39.327, 1.81, 0.869, 0.07697, 0.000400, 0.03890, 0.000321),
    (39.420, 1.86, 0.867, 0.07066, 0.000377, 0.03740, 0.000321),
    (39.513, 1.95, 0.866, 0.06716, 0.000390, 0.03521, 0.000321),
    (39.606, 1.95, 0.869, 0.06312, 0.000323, 0.03505, 0.000321),
    (39.699, 1.99, 0.868, 0.05933, 0.000385, 0.03436, 0.000319),
    (39.799, 1.90, 0.872, 0.06032, 0.000307, 0.03658, 0.000316),
    (39.992, 1.77, 0.860, 0.05372, 0.000260, 0.04004, 0.000323),
    (40.091, 1.65, 0.866, 0.05553, 0.000339, 0.04376, 0.000314),
    (40.184, 2.07, 0.832, 0.04939, 0.000320, 0.03123, 0.000338),
    (40.291, 2.01, 0.837, 0.04770, 0.000351, 0.03285, 0.000336),
    (40.390, 1.97, 0.846, 0.04745, 0.000335, 0.03405, 0.000319),
    (40.497, 1.91, 0.853, 0.04786, 0.000345, 0.03566, 0.000319),
    (40.603, 1.92, 0.857, 0.04910, 0.000288, 0.03568, 0.000321),
    (40.703, 1.87, 0.854, 0.04712, 0.000303, 0.03673, 0.000319),
    (40.809, 1.82, 0.860, 0.04758, 0.000301, 0.03845, 0.000314),
    (40.909, 1.89, 0.852, 0.04745, 0.000321, 0.03627, 0.000314),
    (41.015, 1.84, 0.851, 0.04630, 0.000333, 0.03746, 0.000311),
    (41.121, 1.80, 0.853, 0.04671, 0.000301, 0.03862, 0.000309),
    (41.228, 1.82, 0.853, 0.04853, 0.000352, 0.03817, 0.000304),
    (41.327, 1.85, 0.855, 0.04465, 0.000247, 0.03758, 0.000304),
    (41.434, 1.59, 0.874, 0.04840, 0.000264, 0.04644, 0.000306),
    (41.540, 1.72, 0.873, 0.04506, 0.000309, 0.04205, 0.000301),
    (41.640, 1.71, 0.873, 0.04547, 0.000299, 0.04221, 0.000301),
    (41.746, 1.68, 0.869, 0.04547, 0.000274, 0.04307, 0.000304),
    (41.852, 1.72, 0.864, 0.04547, 0.000320, 0.04178, 0.000304),
    (41.958, 1.66, 0.861, 0.04477, 0.000282, 0.04337, 0.000291),
    (42.058, 1.68, 0.850, 0.04531, 0.000288, 0.04254, 0.000289),
    (42.164, 1.61, 0.855, 0.04296, 0.000278, 0.04531, 0.000284),
    (42.264, 1.62, 0.860, 0.04518, 0.000293, 0.04505, 0.000289),
    (42.370, 1.57, 0.865, 0.04465, 0.000302, 0.04694, 0.000286),
    (42.470, 1.60, 0.874, 0.04209, 0.000273, 0.04626, 0.000287),
    (42.576, 1.52, 0.877, 0.04279, 0.000242, 0.04974, 0.000291),
    (42.676, 1.57, 0.873, 0.04127, 0.000299, 0.04755, 0.000296),
    (42.782, 1.57, 0.877, 0.04168, 0.000302, 0.04791, 0.000291),
    (42.889, 1.46, 0.872, 0.04366, 0.000264, 0.05194, 0.000291),
    (42.988, 1.56, 0.871, 0.04184, 0.000257, 0.04757, 0.000284),
    (43.088, 1.74, 0.842, 0.03735, 0.000265, 0.03984, 0.000294),
    (43.201, 2.04, 0.806, 0.03368, 0.000347, 0.03106, 0.000311),
    (43.314, 2.00, 0.807, 0.03257, 0.000305, 0.03196, 0.000304),
    (43.434, 1.97, 0.813, 0.03063, 0.000291, 0.03302, 0.000304),
    (43.547, 1.87, 0.817, 0.03162, 0.000310, 0.03577, 0.000311),
    (43.659, 1.63, 0.837, 0.03385, 0.000259, 0.04330, 0.000309),
    (43.772, 1.81, 0.829, 0.03187, 0.000281, 0.03748, 0.000309),
    (43.892, 1.73, 0.836, 0.03327, 0.000282, 0.03995, 0.000306),
    (44.005, 2.14, 0.784, 0.02766, 0.000319, 0.02837, 0.000316),
    (44.131, 2.15, 0.775, 0.02602, 0.000313, 0.02773, 0.000314),
    (44.251, 3.53, 0.654, 0.02053, 0.000433, 0.01264, 0.000369),
    (44.390, 3.19, 0.676, 0.01942, 0.000394, 0.01472, 0.000481),
    (44.669, 2.78, 0.721, 0.01678, 0.000334, 0.01855, 0.000435),
    (44.802, 2.92, 0.716, 0.01719, 0.000385, 0.01723, 0.000437),
    (44.935, 2.89, 0.715, 0.01773, 0.000348, 0.01748, 0.000447),
    (116.789, 4.03, 0.244, 0.00330, 0.000419, 0.00444, 0.000639),
    (116.927, 4.10, 0.254, 0.00347, 0.000484, 0.00443, 0.000620),
    (117.066, 3.96, 0.266, 0.00301, 0.000460, 0.00473, 0.000568),
    (117.197, 3.99, 0.273, 0.00301, 0.000573, 0.00473, 0.000587),
    (117.336, 4.04, 0.274, 0.00260, 0.000393, 0.00473, 0.000568),
    (117.467, 4.04, 0.284, 0.00276, 0.000547, 0.00488, 0.000560),
    (117.606, 3.99, 0.286, 0.00301, 0.000520, 0.00503, 0.000556),
    (117.737, 4.00, 0.288, 0.00260, 0.000527, 0.00503, 0.000548),
    (117.876, 4.01, 0.294, 0.00235, 0.000279, 0.00503, 0.000645),
    (118.008, 3.92, 0.297, 0.00248, 0.000389, 0.00517, 0.000634),
    (118.139, 4.00, 0.303, 0.00248, 0.000302, 0.00518, 0.000641),
    (118.278, 3.86, 0.310, 0.00206, 0.000321, 0.00591, 0.000610),
    (118.409, 3.89, 0.308, 0.00219, 0.000404, 0.00592, 0.000580),
    (118.541, 3.75, 0.318, 0.00235, 0.000386, 0.00606, 0.000624),
    (118.673, 3.70, 0.317, 0.00301, 0.000347, 0.00592, 0.000590),
    (118.805, 3.55, 0.334, 0.00330, 0.000398, 0.00636, 0.000624),
    (118.936, 3.74, 0.325, 0.00248, 0.000526, 0.00592, 0.000588),
    (119.068, 3.84, 0.322, 0.00219, 0.000361, 0.00577, 0.000558),
    (119.200, 3.78, 0.317, 0.00235, 0.000412, 0.00577, 0.000553),
    (119.332, 3.85, 0.318, 0.00289, 0.000510, 0.00577, 0.000471),
    (119.463, 2.98, 0.347, 0.00260, 0.000302, 0.00796, 0.000452),
    (119.727, 2.80, 0.353, 0.00441, 0.000517, 0.00873, 0.000467),
    (119.852, 2.87, 0.340, 0.00359, 0.000319, 0.00815, 0.000484),
    (119.984, 2.83, 0.344, 0.00375, 0.000385, 0.00843, 0.000496),
    (120.116, 3.09, 0.343, 0.00260, 0.000291, 0.00756, 0.000475),
    (120.241, 3.13, 0.346, 0.00400, 0.000454, 0.00755, 0.000484),
    (120.373, 3.01, 0.350, 0.00318, 0.000329, 0.00799, 0.000489),
    (120.814, 3.35, 0.268, 0.00219, 0.000257, 0.00563, 0.000550),
    (120.946, 3.62, 0.325, 0.00301, 0.000358, 0.00606, 0.000534),
    (121.077, 3.97, 0.314, 0.00276, 0.000457, 0.00533, 0.000538),
    (121.209, 3.73, 0.327, 0.00248, 0.000275, 0.00591, 0.000507),
    (121.341, 3.52, 0.344, 0.00330, 0.000307, 0.00665, 0.000531),
    (121.473, 3.47, 0.277, 0.00248, 0.000323, 0.00563, 0.000519),
    (121.749, 3.19, 0.379, 0.00400, 0.000390, 0.00798, 0.000538),
    (121.868, 3.59, 0.396, 0.00347, 0.000463, 0.00726, 0.000531),
    (121.980, 5.03, 0.285, 0.00429, 0.000687, 0.00404, 0.001189),
    (122.138, 5.32, 0.273, 0.00388, 0.000627, 0.00355, 0.001209),
    (122.296, 5.27, 0.273, 0.00375, 0.000544, 0.00369, 0.001210),
    (122.454, 3.51, 0.377, 0.00359, 0.000257, 0.00706, 0.000515),
    (122.573, 3.34, 0.387, 0.00400, 0.000579, 0.00769, 0.000504),
    (122.691, 3.34, 0.396, 0.00318, 0.000411, 0.00784, 0.000467),
    (122.803, 3.86, 0.524, 0.00850, 0.000638, 0.00857, 0.000588),
    (122.929, 4.95, 0.417, 0.00709, 0.000572, 0.00552, 0.000982),
    (123.087, 5.09, 0.399, 0.00656, 0.000582, 0.00518, 0.000996),
    (123.245, 5.03, 0.396, 0.00709, 0.000592, 0.00517, 0.000996),
    (123.403, 4.09, 0.399, 0.00763, 0.000571, 0.00649, 0.000983),
    (123.554, 3.29, 0.458, 0.00821, 0.000540, 0.00914, 0.000648),
    (123.686, 4.74, 0.431, 0.00738, 0.000778, 0.00596, 0.000758),
    (124.002, 4.31, 0.468, 0.00796, 0.000734, 0.00695, 0.000642),
    (124.134, 4.48, 0.475, 0.00796, 0.000649, 0.00681, 0.000625),
    (124.279, 3.94, 0.506, 0.00738, 0.000586, 0.00812, 0.000369),
    (124.404, 4.14, 0.509, 0.00878, 0.000632, 0.00785, 0.000545),
    (124.542, 4.42, 0.505, 0.00763, 0.000722, 0.00726, 0.000558),
    (124.681, 4.40, 0.500, 0.00751, 0.000631, 0.00725, 0.000529),
    (124.819, 4.44, 0.512, 0.00722, 0.000739, 0.00725, 0.000494),
    (124.958, 4.35, 0.533, 0.00610, 0.000493, 0.00769, 0.000489),
    (125.096, 4.19, 0.554, 0.00681, 0.000502, 0.00828, 0.000470),
    (125.228, 4.07, 0.570, 0.00656, 0.000572, 0.00873, 0.000435),
    (125.359, 4.05, 0.572, 0.00639, 0.000352, 0.00873, 0.000362),
    (125.485, 3.88, 0.586, 0.00920, 0.000503, 0.00932, 0.000424),
    (125.616, 3.60, 0.599, 0.01043, 0.000509, 0.01035, 0.000420),
    (125.748, 3.54, 0.613, 0.00936, 0.000550, 0.01080, 0.000379),
    (125.873, 3.55, 0.623, 0.00850, 0.000536, 0.01095, 0.000337),
    (125.998, 3.66, 0.631, 0.00862, 0.000513, 0.01066, 0.000581),
]
#: Fig. 4's cycles outside S6 (no DO): maximum HNO2, measured N2O-EF and NO-EF.
FIG4_WITHOUT_DO = [
    (0.367, 0.01241, 0.000445),
    (0.376, 0.01563, 0.000417),
    (0.426, 0.01076, 0.000358),
    (0.480, 0.00862, 0.000479),
    (0.491, 0.00668, 0.000306),
    (0.492, 0.00738, 0.000353),
    (0.494, 0.00878, 0.000421),
    (0.494, 0.00656, 0.000373),
    (0.519, 0.00903, 0.000409),
    (0.546, 0.00990, 0.000405),
    (0.596, 0.01076, 0.000716),
    (0.596, 0.01076, 0.000618),
    (0.596, 0.01076, 0.000632),
    (0.597, 0.01088, 0.000545),
    (0.598, 0.01019, 0.000711),
    (0.598, 0.01117, 0.000544),
    (0.601, 0.00850, 0.000642),
    (0.606, 0.00891, 0.000610),
    (0.607, 0.01117, 0.000600),
    (0.609, 0.01101, 0.000631),
    (0.611, 0.01019, 0.000592),
    (0.612, 0.00977, 0.000630),
    (0.612, 0.00751, 0.000558),
    (0.613, 0.00990, 0.000782),
    (0.615, 0.01212, 0.000641),
    (0.616, 0.00808, 0.000558),
    (0.629, 0.00821, 0.000468),
    (0.663, 0.01002, 0.000428),
    (0.669, 0.00990, 0.000439),
    (0.677, 0.01229, 0.000477),
    (0.712, 0.01324, 0.000372),
]
#: The low-DO, fast-switching days whose N2O the authors' model underestimates.
LOW_DO_DAYS = (37.0, 41.0)
#: The fast tests run every 4th cycle in time order (39 cycles, both periods).
SUBSET_STEP = 4
NH4_CYCLE = 50.0  # mg N/L fed per cycle, the middle of the feed's 39-62
SENSITIVITY = {"nh4": (39.0, 62.0), "x_aob": (150.0, 600.0)}

#: (b1) tolerance, (b2) tolerance and (b2) geometric-mean bounds per quantity.
RULES = {"n2o": (0.30, 0.30, (0.8, 1.25)), "no": (0.30, 0.50, (0.67, 1.5))}
B1_BOUNDS = (0.8, 1.25)
SLOPE_TOL = 0.15

#: The every-4th-cycle subset's verdicts and geometric means: (passes, gm) per
#: rule, ``P1``/``P2`` the periods, ``b1``/``b2`` against the authors'
#: simulation and the measurements.
RECORDED = {
    "asm3_2step_n2o": {
        "n2o.P1.b1": (False, 0.786), "n2o.P2.b1": (True, 0.948), "no.P1.b1": (False, 1.213), "no.P2.b1": (False, 1.662),
        "n2o.P1.b2": (False, 0.620), "n2o.P2.b2": (False, 1.537), "no.P1.b2": (True, 1.115), "no.P2.b2": (False, 2.205),
        "slope.b1": (False, 0.755), "slope.b2": (False, 0.509),
    },
    "asm3_2step_n2o_nhx": {
        "n2o.P1.b1": (False, 0.746), "n2o.P2.b1": (True, 0.910), "no.P1.b1": (False, 1.563), "no.P2.b1": (False, 1.766),
        "n2o.P1.b2": (False, 0.588), "n2o.P2.b2": (False, 1.475), "no.P1.b2": (False, 1.438), "no.P2.b2": (False, 2.343),
        "slope.b1": (False, 0.718), "slope.b2": (False, 0.484),
    },
    "asmn_n2o": {
        "n2o.P1.b1": (False, 0.725), "n2o.P2.b1": (True, 0.827), "no.P1.b1": (False, 0.315), "no.P2.b1": (False, 0.153),
        "n2o.P1.b2": (False, 0.571), "n2o.P2.b2": (False, 1.341), "no.P1.b2": (False, 0.289), "no.P2.b2": (False, 0.203),
        "slope.b1": (False, 0.702), "slope.b2": (False, 0.473),
    },
}
#: The rules a sensitivity value flips over all 156 cycles: inconclusive.
INCONCLUSIVE = {"asm3_2step_n2o": {"no.P1.b1", "no.P1.b2"}, "asm3_2step_n2o_nhx": set(), "asmn_n2o": set()}
#: The authors' simulation against their measurements, over all 156 cycles.
AUTHORS = {"n2o.P1": 0.783, "n2o.P2": 1.554, "no.P1": 0.911, "no.P2": 1.243, "slope": 0.674}


def cycle_columns(cycles):
    """The cycles' table as named arrays."""
    a = np.asarray(cycles, float)
    names = ("t", "do", "hno2", "n2o", "no", "n2o_sim", "no_sim")
    return {k: a[:, i] for i, k in enumerate(names)}


def cycle_emissions(model, names, cycles, *, nh4=NH4_CYCLE, x_aob=X_AOB, params=None):
    """Each cycle's N2O-EF and NO-EF in the main case, its pH, and whether its
    ammonium reached 99 % oxidation within 4 h (its EFs are taken there, or at
    4 h when it did not)."""
    c = cycle_columns(cycles)
    params = model.default_parameters() if params is None else params
    _, alk_start = names["SALK"]
    zero = dict.fromkeys(model.species, 0.0)
    share = hno2_per_nitrite(model, names)
    ph = np.array([ph_for_hno2(share, nh4, h) for h in c["hno2"]])
    C0 = jnp.stack([
        model.concentrations({**zero, "SALK": alk_start * (1.0 + nh4 / 10.5), names["SO"]: do, names["SNH"]: nh4,
                              names["XAOB"]: x_aob})
        for do in c["do"]
    ])
    traj = np.asarray(aerated_phase(model, names)(C0, params, jnp.asarray(ph), jnp.full(len(ph), T_K),
                                                  jnp.asarray(c["do"])))
    i_nh, i_n2o, n_of = model.species.index(names["SNH"]), model.species.index("SN2O"), nitrogen_contents(model)
    left = traj[:, :, i_nh] / nh4
    done = (left < 0.01).any(axis=1)
    end = np.where(done, np.argmax(left < 0.01, axis=1), len(GRID) - 1)
    last = traj[np.arange(len(end)), end]
    oxidized = nh4 - last[:, i_nh]
    n2o = last[:, i_n2o] / oxidized
    no = (np.asarray(C0) @ n_of - last @ n_of) / oxidized
    return n2o, no, ph, done


def verdicts(n2o, no, cycles, keep=None):
    """Every rule's ``(passes, gm)`` for the model's EFs on ``cycles`` (those
    ``keep`` selects, all when ``None``)."""
    c = cycle_columns(cycles)
    keep = np.ones(len(n2o), bool) if keep is None else keep
    period = np.where(c["t"] < 80.0, 1, 2)
    out = {}
    for q, model_ef in (("n2o", n2o), ("no", no)):
        tol_b1, tol_b2, gm_b2 = RULES[q]
        for p in (1, 2):
            m = keep & (period == p)
            for b, ref, tol, bounds in (("b1", c[f"{q}_sim"], tol_b1, B1_BOUNDS), ("b2", c[q], tol_b2, gm_b2)):
                ratio = model_ef[m] / ref[m]
                gm = float(np.exp(np.mean(np.log(ratio))))
                share = float(np.mean(np.abs(ratio - 1.0) <= tol))
                out[f"{q}.P{p}.{b}"] = (bounds[0] <= gm <= bounds[1] and share >= 2 / 3, gm)
    for b, ref in (("b1", c["n2o_sim"]), ("b2", c["n2o"])):
        ratio = np.polyfit(c["hno2"][keep], n2o[keep], 1)[0] / np.polyfit(c["hno2"][keep], ref[keep], 1)[0]
        out[f"slope.{b}"] = (abs(ratio - 1.0) <= SLOPE_TOL, float(ratio))
    return out


@pytest.fixture(scope="module", params=sorted(MODELS))
def subset_verdicts(request):
    model = aquakin.load_model(request.param)
    cycles = CYCLES[::SUBSET_STEP]
    n2o, no, _, done = cycle_emissions(model, MODELS[request.param], cycles)
    assert done.all()  # every cycle of the main case reaches 99 % oxidation
    return request.param, verdicts(n2o, no, cycles)


def test_sbr_cycles_land_on_the_recorded_side_of_every_rule(subset_verdicts):
    """Every rule's verdict on the every-4th-cycle subset is the recorded one
    (the module docstring gives the all-cycle table: no rule passes against
    the measurements, and only period 2's N2O reproduces the authors'
    simulation), and each geometric mean is the recorded one to 5 %. The 5 % is
    no measurement tolerance: it lets a few-percent change in a solver or
    digitizing detail through while catching a change of model that moves a
    ratio towards or across its bar, which then needs a new verdict."""
    name, got = subset_verdicts
    for rule, (passes, gm) in RECORDED[name].items():
        assert got[rule][0] == passes, f"{name} {rule}: verdict changed, gm {got[rule][1]:.3f}"
        assert got[rule][1] == pytest.approx(gm, rel=0.05), rule


def test_the_authors_simulation_misses_their_n2o():
    """The published model's own simulation (S6 lines) against the measured
    cycles, by the same geometric mean and slope: it misses N2O in both
    periods and the slope, so part of the models' N2O misses is inherited."""
    c = cycle_columns(CYCLES)
    period = np.where(c["t"] < 80.0, 1, 2)
    for q in ("n2o", "no"):
        for p in (1, 2):
            m = period == p
            gm = float(np.exp(np.mean(np.log(c[f"{q}_sim"][m] / c[q][m]))))
            assert gm == pytest.approx(AUTHORS[f"{q}.P{p}"], abs=1e-3)
    slope = np.polyfit(c["hno2"], c["n2o_sim"], 1)[0] / np.polyfit(c["hno2"], c["n2o"], 1)[0]
    assert slope == pytest.approx(AUTHORS["slope"], abs=1e-3)
    assert not (0.8 <= AUTHORS["n2o.P1"] <= 1.25) and not (0.8 <= AUTHORS["n2o.P2"] <= 1.25)


# Five solves of 156 cycles: 175 to 675 s in CI depending on the runner, too close to
# the job's 900 s limit per test (#1817).
@pytest.mark.timeout(1800)
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_cycle_and_the_sensitivity_values_give_the_recorded_verdicts(name):
    """All 156 cycles give the subset's verdicts, and a rule is inconclusive
    exactly when a sensitivity value (ammonium 39 or 62 mg N/L, AOB 150 or 600
    g COD/m3) flips it. A sensitivity run's cycles that do not reach 99 %
    oxidation within 4 h are left out of its rules and of the main run's
    comparison with it."""
    model = aquakin.load_model(name)
    names = MODELS[name]
    n2o, no, _, done = cycle_emissions(model, names, CYCLES)
    assert done.all()
    main = verdicts(n2o, no, CYCLES)
    for rule, (passes, _) in RECORDED[name].items():
        assert main[rule][0] == passes, rule
    flipped = set()
    for kwargs in [{"nh4": v} for v in SENSITIVITY["nh4"]] + [{"x_aob": v} for v in SENSITIVITY["x_aob"]]:
        n2o_s, no_s, _, done_s = cycle_emissions(model, names, CYCLES, **kwargs)
        there = verdicts(n2o_s, no_s, CYCLES, keep=done_s)
        here = verdicts(n2o, no, CYCLES, keep=done_s)
        flipped |= {rule for rule in there if there[rule][0] != here[rule][0]}
    assert flipped == INCONCLUSIVE[name]
