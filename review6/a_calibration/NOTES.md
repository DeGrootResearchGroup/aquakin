# a_calibration: point estimation

Run scripts from any directory; `common.py` holds a three-species chain (f, k1, k2) with a closed form.

## Findings (one script each)
1. `f1_biofilm_stable.py` (+ `t_pfr.py`): `method="stable"` on a BiofilmReactor (or PlugFlowReactor) fits a plain batch.
2. `f2_untransformed_scale.py`, `f2b_scale_table.py`, `f5_wmse_weights.py`: absolute gradient tolerance returns the start.
3. `f4_integer_arrays.py`, `f4b_integer_C0_other.py`: integer C0 truncates fitted / profiled pools.
4. `f8_aic_degenerate.py` (+ `f6_one_observation_output.py`): AIC on a zero estimated noise, no warning.
5. `f3_duplicate_output.py`: a saved fit of one species observed twice loses a noise level.
6. `f7_split_batches_mse.py`: mse / wmse sum the batches' means (splitting data moves the optimum).

## Agreed
- `sweep_objective.py --closed` (solver replaced by the closed form; about 180 random cases): reported loss to 3e-6
  relative; optimum loss to 1e-6 of a scipy optimum; log-likelihood, AIC, AICc, BIC to 1e-4 and k, N exactly;
  sigma_estimate to 1e-5; standard deviations (given sigma, FD and Gauss-Newton, joint / conditional pools, on a bound)
  to 0.5 %. Factors: mse / wmse / nll / nll with estimated sigma; none / positive_log / logit; priors (density in physical
  space, no Jacobian, as documented); active bounds; 1-3 batches; NaN entries, a channel missing in one batch, a nearly
  empty batch; sigma scalar / column / full / list; pools free, bounded, with prior, fixed total; species / observation_fn /
  time-aware fn / other units; hours and days; both optimizers; through_solve / stable / forward; every free_params
  and column order. Two flagged cases were not bugs: seed 26 (f and A0 seen only as a product: inf std is right) and
  seed 208 (an output fitted exactly, sigma ~ 1e-15).
- `--save` (seeds 200-239): save / load / save / load gives bit-identical fields, intervals, draws, criteria.
- Real solves: 5 cases (seeds 0, 500-503), same tolerances.
- `sweep_plant.py`: 20 Plant.calibrate cases on one CSTR against a matrix exponential (loss to 5e-5, solver tolerance;
  optimum): batches, t_span not starting at 0, time_unit, units, NaN, sigma lists, pools, split, priors, two observables,
  a measure expression.
- Small untransformed parameters (1e-9): L-BFGS-B stays at the start but says converged=False; Gauss-Newton is right.

## Not covered
Jittered multistart statistics, dtmax / low-memory adjoint, model-declared priors, stiff shipped models beyond f2 / f5,
corrected standard deviations with estimated sigma (area b), recycle plants, fit() beyond reading, calibrate studies.
