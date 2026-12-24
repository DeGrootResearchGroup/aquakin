"""WWTP Haarlem's phosphate uptake batches: Brdjanovic et al. (2000), Fig. 4b and
4c (p. 854), read on 2026-12-24, after the rules in ``haarlem_uptake`` were
committed (9be2d806).

Each point's time (h) and phosphate (g P/m3) is the mean of two readings of the
page at 600 dpi: marker centres by eye, and by erasing everything thinner than
the markers. The two differ by at most 0.17 g P/m3, less than half a marker's
height, which is therefore every point's error. The figure shows one run and no
error bars.
"""

import numpy as np

from tests.validation.haarlem_uptake import Batch

AEROBIC = Batch(
    "aerobic",
    hours=np.array([0.0, 0.25, 0.49, 0.76, 1.00, 1.20, 1.51, 2.04, 2.54, 3.03, 3.51]),
    phosphate=np.array([18.67, 13.66, 12.86, 11.65, 10.27, 9.83, 8.01, 4.76, 4.51, 2.04, 1.96]),
    error=np.array([0.77, 0.57, 0.57, 0.69, 0.73, 0.65, 0.61, 0.65, 0.61, 0.77, 0.84]),
)
ANOXIC = Batch(
    "anoxic",
    hours=np.array([0.0, 0.25, 0.48, 0.71, 0.99, 1.27, 1.53, 2.01, 2.49, 3.00, 3.48]),
    phosphate=np.array([16.69, 16.10, 14.86, 13.50, 12.38, 11.63, 10.74, 8.40, 7.62, 6.10, 5.13]),
    error=np.array([0.99, 0.77, 0.90, 0.90, 0.99, 0.77, 0.95, 0.73, 0.95, 0.73, 0.90]),
)
#: The volatile solids printed on both panels (g VSS/m3).
PRINTED_SOLIDS = 1900.0
