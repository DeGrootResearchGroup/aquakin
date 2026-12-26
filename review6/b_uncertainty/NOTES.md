# b_uncertainty: notes (review round 6)

`common.py` holds the models and closed forms. `run_v060.py <tree> <script>` runs a script on another source tree
(`git archive v0.6.0 | tar x -C <tree>`); results in `out/v060.txt`.

## Findings (scripts)
1. `f_profile_null.py`, `f_profile_null3.py` (3 points: interval open), `check_profile_null_plant.py`, `sim_null_np.py` (coverage and width).
   One output, `sigma="estimate"`: the profile's threshold counts nuisance quantities the data cannot see.
2. `f_sampler_bound2.py` (chains stuck), `f_sampler_bound.py` (ZeroDivisionError): sampler with a rate on its bound. Same on v0.6.0.
3. `f_profile_bound.py`, `sim_bound_np.py`: several outputs, `sigma="estimate"`, best value on its bound: counts N - p over all outputs.

## Agreed
| What | Script | Reference | Largest disagreement |
|---|---|---|---|
| Covariance, std, dof, 90 % interval; 1-2 outputs, 1-2 batches, NaN, prior, known / estimated noise, transform | `sweep_linear.py` | exact least squares and Satterthwaite in numpy | 7e-7 |
| The same with random combinations (28 seeds: pools, fixed total, priors, time-varying sigma, hours, ridge, joint / held pools), FD and Gauss-Newton; sampler density; pool and fraction std; `identifiability` std; save and load | `sweep_combo.py` | numpy closed form, numerical derivatives | within 1e-3 (GN), 1e-2 (FD) |
| FD Hessian of an untransformed rate fitted near 0 (1e-1 to 1e-9) | `f_fd_zero.py` | Gauss-Newton | 5e-7 |
| Profile intervals, 6 cases (NaN, priors on nuisances, pools, 1-2 outputs, open side); `profile_ic` in hours with converted units | `sweep_profile.py`, `check_profile_ic.py` | scipy profile of the closed form | 6e-4 of the value (interpolation), 0.2 % |
| Sampler quantiles, 8 cases (both prior spaces, log / logit / none, bounds, priors, pools, estimated noise) | `sweep_sampler.py` | 2-D and 3-D grid integration | means within 1.7 MC errors |
| `posterior_draws`, `predictive_band`, load then draw | `check_draws.py` | exact linear posterior, Student-t interval | MC error |
| Plant fit, intervals, profile; sampler density | `sweep_plant.py`, `check_density_plant.py` | reactor on the same equations | 1e-8; 5e-9 |

- One linear case differs because its prior conflicts with the data (1.2 +/- 0.03 against 1.0): with estimated noise the objective has two minima.
- `sweep_combo.py` seed 9 prints BAD: only because `identifiability` uses no ridge (documented) and that case sets ridge = 0.01.
- `sweep_sampler.py` case 3 is bimodal and its R-hat (1.2) says so.
- `sweep_plant.py`'s same-seed chains differ (eigenvector signs); compare densities instead.

## Not covered
Coverage simulation (someone else's), several plant streams, `Plant` multi-batch draws, stable adjoint, `LaplaceConfig(dtmax)`,
mse / wmse covariance scale, stiff shipped models, `observation_fn` under the sampler, plant profile with a prior or a free pool,
two batches with a profile (not supported). In `sweep_profile.py` the "open side" case was stopped: its reference is slow.
Known and skipped: #1908, #1971, #2026, #2036, the band without fitted pools.
