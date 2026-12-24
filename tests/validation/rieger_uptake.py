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
"""

from tests.validation.haarlem_uptake import COD_PER_VSS

#: The batch's initial total COD (caption of Fig. 3), g COD/m3.
PRINTED_COD = 4056.0
#: The same as volatile solids, g VSS/m3.
PRINTED_SOLIDS = PRINTED_COD / COD_PER_VSS
