`aquakin.core.rational.rational_system` writes a model's reaction term as an
exact rational system (rational coefficients, `fractions.Fraction`) at fixed
operating conditions, the starting point of a structural identifiability
analysis. Parameters can be held at known values, rewritten by an exact
reparameterization (`substitutions=`), and `min` / `max` are written as the
branch active at a given operating point. Twelve shipped kinetic models export,
`asm3_2step_n2o` and `asmn_n2o` included; models with a charge-balance pH or a
precipitation block are refused.
