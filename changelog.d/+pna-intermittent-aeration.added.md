A new example, `examples/pna_intermittent_aeration.py`, runs the single-stage
partial-nitritation/anammox tank under an aeration cycle (on for part of each
hour) set by an `ExpressionController` whose law is a function of time. A
cycle with the continuous tank's mean kLa keeps its nitrogen removal; short,
strong pulses with the same mean wash out the ammonia oxidizers.
