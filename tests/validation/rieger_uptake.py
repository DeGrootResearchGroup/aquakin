"""Rieger et al.'s (2001) uptake batch, the fallback ``haarlem_uptake`` names: how
its rules apply, committed before Fig. 3 of the paper (p. 3894) was opened.

What had been seen by then: the paper's text, tables and captions, and WWTP
Haarlem's result (undetermined). Of the paper's three uptake batches only one is
drawn: an anaerobic release phase on acetate (0-0.25 d), then aerobic and anoxic
uptake. Each uptake curve with measured points is one ``Batch``.

Everything in ``haarlem_uptake`` holds unchanged: the candidates, the starts, the
fit, what lets a batch judge, the classes and the conclusion. Three things it does
not settle for this sludge:

- **Where the batch starts**: the first measured phosphate once oxygen or nitrate
  is present, and no later point left out.
- **The solids.** ``UPTAKE_RATE`` was measured on Haarlem's sludge, and at Haarlem
  the solids it gives contradict the ones the figure prints. So this batch is run
  twice over all the starts: with the rule's solids, and with the paper's own
  initial COD (``PRINTED_COD``). A conclusion must be the same from both;
  otherwise there is no conclusion.
- **The temperature** is not stated for the batch, so the level's 20 C is used. The
  fitted factor on the storage rate takes it up.

It is tried once. No constant changes whatever the outcome.

The readings below were added afterwards. Neither curve has a point below ``LOW``,
so neither can judge and nothing was run.
"""

import numpy as np

from tests.validation.haarlem_uptake import COD_PER_VSS, Batch

#: The batch's initial total COD (caption of Fig. 3), g COD/m3.
PRINTED_COD = 4056.0
#: The same as volatile solids, g VSS/m3.
PRINTED_SOLIDS = PRINTED_COD / COD_PER_VSS

#: Fig. 3, read once at 300 dpi: squares by erasing everything thinner than them,
#: crosses by eye. Hours from the start of the batch; the error is half a marker's
#: height. One run, no error bars. A second reading could not matter: the lowest
#: point is 0.9 g P/m3 above ``LOW``.
AEROBIC = Batch(
    "aerobic",
    hours=24.0 * np.array([0.254, 0.292, 0.332, 0.375, 0.418, 0.458]),
    phosphate=np.array([31.0, 20.2, 14.1, 9.0, 7.3, 5.9]),
    error=np.full(6, 0.6),
)
ANOXIC = Batch(
    "anoxic",
    hours=24.0 * np.array([0.253, 0.291, 0.334, 0.375, 0.459, 0.500]),
    phosphate=np.array([32.5, 25.0, 21.9, 17.1, 12.8, 10.5]),
    error=np.full(6, 0.9),
)
