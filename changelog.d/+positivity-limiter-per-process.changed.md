The positivity limiter now slows each process as a whole, by the depletion of
its most-depleted reactant, instead of trimming each species' net consumption
on its own. Every reaction stays balanced, so a limited model conserves COD,
nitrogen, phosphorus and every other quantity its stoichiometry balances: the
old limiter lost about 1e-3 of the flux on `asm2d` wherever a species was
below the threshold. Results of `asm2d`, `asm2d_chemp`, `wats_sewer` and the
plants built on them change wherever a species falls below the threshold; on
the A2O plant the steady state moves by at most 0.4 % in the reactors and
2.8 % in a clarifier layer, and is closer to the unlimited solution than
before.
