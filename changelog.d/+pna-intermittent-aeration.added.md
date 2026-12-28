A new example, `examples/pna_intermittent_aeration.py`, runs the single-stage
partial-nitritation/anammox tank under an aeration cycle (on for part of each
hour) set by an `ExpressionController` whose law is a function of time. A
cycle with the continuous tank's mean kLa removes about 90 % of the nitrogen,
where continuous aeration removes 10 %.
