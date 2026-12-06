`check_nitrogen()` no longer flags the anoxic reactions of a model that tracks
N2 as a state (ASM2d, ASM2d-TUD, ASM3, the ASM3 two-step models and ASM3-bioP).
It credited the nitrate those reactions reduce as N2 gas leaving the model,
although the model's own N2 state already balanced it, so it reported
imbalances of 0.07 to 0.21 g N per unit rate on balanced reactions. The credit
now applies only to a model without an N2 state, such as ASM1, whose results
are unchanged.
