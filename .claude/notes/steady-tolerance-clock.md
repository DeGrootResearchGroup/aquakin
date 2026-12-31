# The tolerance of a steady state on every clock (#2016, 2026-12-31)

`tol` bounds a relative rate, so it has the unit 1/time, and one number is 86 400 times looser
on a clock in seconds than on days. Measured on the branch of #2243, whose forward runs have
1000 days on every clock. Each plant was built on the four clocks and its right-hand side
checked to agree to round-off. Errors are the largest over the states, relative to the state or to its
start where that is larger, against a run on days at `tol=1e-9`.

## The forward run at 1e-6 per clock unit

| plant | days | hours | minutes | seconds |
|---|---|---|---|---|
| ASM1 tank, 0.01 g/m³ of nitrifiers (4.465 right) | 4.465 | 4.465 | 4.470 | 7.295, `converged` |
| the same, 1e-7 g/m³: ammonia (0.2455 right) | 0.2455 | 0.2455 | 0.243 | 31.6, `converged` |
| PN/A tank of `examples/pna_sidestream.py`: anammox (9.364 right) | 10.54, not converged | 10.54, not converged | 11.79, `converged` | 146, `converged` |
| `adm1` fed acetate: butyrate (0.0150 right) | 0.01499, not converged | 0.01495 | 0.01349, `converged` | 0.00028, `converged` |
| IFAS tank: ammonia (0.6744 right) | 0.6744 | 0.6740 | 0.648 | 0.310, `converged` |
| BSM1: ammonia in tank 5 (1.733 right) | 1.733 | 1.733 | 1.713 | 0.031, `converged` |
| BSM2: nitrate in tank 5 (9.126 right; 9.109 on seconds) | 9.126 | 9.126 | 9.145 | 9.445, `converged` |

The root of BSM2 on seconds is 0.2 % off in nitrate whatever the
tolerance: `PrimaryClarifier._removal_fraction` adds an absolute 1e-3 to the flow, which is
not on the plant's clock (a separate defect, not fixed here).

The search refines its answer by two Newton steps, so it goes wrong later: right on days, hours
and minutes everywhere; on seconds the tank gives 7.22, the digester is 3 % off and BSM2's nitrate 5 %; BSM1 is right. The
natural continuation is not refined: up to 0.5 % off on minutes and
seconds (tank and digester). The arclength one is right everywhere.

## The candidates

- **1e-6 per day on any clock** (chosen): every clock gives the result of days, by construction:
  the same `converged`, and states that agree within the test. The PN/A tank and the digester
  need more than 1000 days, and say so on every clock; with `max_time` of 5000 days the PN/A tank settles
  at about 2500 days, 9.365.
- **Per residence time** (1e-6 of the state per residence time): right on every clock too, but a plant has
  several (a tank, a sludge age, a digester), and results on days move.
- **Newton step at most 1e-5 of the state**: right on every clock. Each check of a forward run needs a
  Jacobian, and up to 3 runs, and a result on days moves wherever a mode is slower than 10 days.
- **Not converged when residual × run time exceeds 0.2**: catches many errors, and accepts
  the IFAS tank on minutes (0.02), whose ammonia is 3.9 % low, and BSM2 on seconds (0.09), with a settler layer
  38 % off after a run of 1.1 days. It turns a wrong answer into none, and the
  search has no run time.

A `tol` passed by the caller stays per clock unit. Read per day too, it fails six existing tests of `test_steady_state.py`,
`test_biofilm.py` and `test_forward_run_time.py` (those files and `test_reactor_plant_parity.py` were run), which pass
a `tol` on seconds.

## The reactors

`BiofilmReactor.steady_state` at 1e-6 per clock unit was up to 0.6 % off on minutes and 2.8 % on seconds
(`asm1`, 4 layers); per day, 1e-6 or less. The axial reactors were right on every clock at their own
default of 1e-8 (first order at 10 minutes to 12.5 days, and `asm1` with a trace of nitrifiers: 5e-10 at
worst), and keep it, by choice: it was not needed. Their own 1e-8 put per day would be 1.2e-13 per second,
below the round-off of fast chemistry: `uv_h2o2` at a residence time of 600 s then stops at 2e-13 and is
not converged. The plants' 1e-6 per day would do for both `uv_h2o2` and `ozone_bromate`, but would loosen
the default of a model on days a hundredfold. In a plant the default,
1.2e-11 per second, is met by `uv_h2o2` and `ozone_bromate` in both the search and the forward run.
