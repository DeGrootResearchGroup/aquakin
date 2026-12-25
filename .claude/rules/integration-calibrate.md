---
paths:
  - "aquakin/integrate/calibrate.py"
  - "aquakin/integrate/calibration/**"
  - "aquakin/integrate/seam.py"
  - "aquakin/integrate/_linalg.py"
  - "aquakin/integrate/fit.py"
  - "aquakin/integrate/fisher.py"
  - "aquakin/integrate/profile.py"
  - "aquakin/integrate/identifiability.py"
  - "aquakin/integrate/experiment_design.py"
  - "aquakin/integrate/candidate_design.py"
  - "aquakin/integrate/discrimination.py"
  - "aquakin/integrate/_transforms.py"
  - "aquakin/plant/calibrate.py"
  - "aquakin/plant/identifiability.py"
---

# Rules — calibration internals (`aquakin/integrate/calibrate.py`, `calibration/`, and their consumers)

### Module layout

- `integrate/calibrate.py` holds only `calibrate()`, and its `__all__` lists
  only what it provides (`calibrate`, the configs and the results). **It is
  not a re-export facade, for private names or for public ones defined
  elsewhere:** import `DifferentiationConfig` and friends from `aquakin`, and a
  helper from the `integrate/calibration/` module that defines it (or, from
  `aquakin.plant`, from `integrate/seam.py`), never through `calibrate.py`, so
  no name is kept alive there for an importer. **New calibration code
  goes in the `integrate/calibration/` module for its concern** (`config`,
  `observation`, `loss`, `coords`, `result`, `problem`, `objective`,
  `multistart`, `laplace`, `driver`, `criteria`, `saved`), never back into
  `calibrate.py`. A public name defined there (`criteria`'s `aic`, ...) is
  imported by `aquakin` and `aquakin.integrate` from that module.
- `calibration/*` modules must not import `calibrate.py` (it imports them), and
  `calibration/__init__.py` stays a docstring with no imports, so `fisher.py`
  can import the pieces without a cycle. Cross-module references that are only
  type annotations go under `TYPE_CHECKING`.
- Keep `_ReactorForwardModel` in `calibrate.py`'s namespace and `_IRLS_MAX_ITER`
  with `_run_multistart`: tests monkeypatch them there.
- `aquakin.plant` takes the calibration family's private names from
  `integrate/seam.py` (rule in `plant.md`).
- **A saved fit** (`saved`): `CalibrationResult.save` and both calibrate study
  runners write through the one `save_calibration` (a plant study passes its
  channel names as `outputs=`, their units as `output_units=`), so `load_calibration` reads every one; an older
  plant study's `fit.yaml` (no `format`) is refused there but still read by the
  study readers. A new field is saved and read there, or `test_calibration_save.py`
  fails; a layout change raises `FORMAT` (an added key an older fit lacks, read with `.get` as the `units` block is, does not). `save` names vectors by `problem.model`'s
  `param_index` / `species_index` / `models`, as `_PlantParamNamespace` must offer.

### The optimizer's objective scale

- SciPy's stopping tests are absolute once the objective is below 1, so an
  `"mse"` fit on mol/L data (loss ~1e-13) used to stop at its start.
  **The optimizer sees the objective divided by `_ObjectiveBundle.loss_scale`**,
  set by `_scale_objective` in the multistart runner from the loss at each start via
  `_objective_scale` (`min(1, start loss)`, floored at `_SCALE_FLOOR` times
  `_CalibrationProblem.data_mean_square`; `"mse"` only, `data_mean_square` is
  `None` for the other losses). Both resolvers set `data_mean_square` with
  `_data_mean_square`. **`fit()` (deprecated; removed later) reuses the same two helpers** (its floor is
  the data's sum of squares, its loss being a sum); do not write another scale.
- **Only the optimizer sees the scaled objective.** The reported `loss`
  (multiplied back in `_fit_result`), the Laplace Hessian and the profile use
  the unscaled loss: do not fold the scale into `_data_term`,
  `_residual_parts` or the compiled programs (it is applied outside them, so
  it is not in `struct_key`). **Each start is scaled by its own starting loss,
  and starts are compared on the unscaled loss** (`fun * loss_scale`): a start
  then runs exactly as it would alone, so a start list returns the best of
  separate fits from its starts, whatever their order.

### Estimated noise and few data (`calibration/noise.py`)

- **The uncertainty is corrected, the fit is not** (#1886, owner's decision): with
  `sigma="estimate"`, `posterior_cov`, every `*_std` and the Hessian the result
  carries are at the noise corrected for the fitted quantities; `sigma_estimate`,
  `loss`, `log_likelihood` and the criteria stay at the RMS residual the
  likelihood is maximized at. A given `sigma` is never corrected.
- **Never form an interval with 1.96**: use Student's t at `degrees_of_freedom[name]`
  (`inf` for a given `sigma`).
- One output without priors counts fitted quantities; otherwise each output's share
  is `trace(H^-1 F_j)` from the residual Jacobian (finite differences under
  `method="fd"`, so no new AD through the solve). Counting `N - p` over several
  outputs covers 80 %, not 95 %: do not simplify to it. Fitted pools count even
  where they are held fixed.
- **An infinite std must stay visible**: a consumer that builds on `posterior_cov`
  calls `warn_undetermined_posterior`, since the covariance holds zero variance
  there; a JSON reader gives a status in words (`std_status`), not a bare null.

### Information criteria (`calibration/criteria.py`)

- `_fit_statistics` (in `_fit_result`, so reactor and plant share it) takes the
  log-likelihood as `loss - prior penalty - (N/2) log(2 pi)`, the penalty from
  `_add_prior_term`, the function the objective adds: **a new prior term goes
  there**, or the log-likelihood silently includes it.
- Both resolvers set `_CalibrationProblem.is_likelihood`, `n_observations`
  (non-NaN entries) and `observations_key` (observations and times only, not
  `sigma` or the loss, so different models' fits of one dataset compare).
- `k` = free rates + fitted IC coordinates + one noise level per output under
  `sigma="estimate"`. Only `"nll"` is a likelihood: no AIC for `"mse"`/`"wmse"`.

### `calibrate()` internal structure

`calibrate`'s tuning knobs are grouped into three public config dataclasses
(alongside `DifferentiationConfig`), so the top-level signature stays short:
`optimizer=OptimizerConfig(...)` (backend + multistart, either jittered
`n_starts` or an explicit `starts=[...]` list resolved by `_resolve_starts`,
each start moved inside the bounds by `_clip_start`, and run by
`_run_multistart(..., starts=)` through the one compiled objective; plus rate
bounds: the model-declared `bounds:` by default (`use_model_bounds=True`),
explicit absolute `bounds={name: (lo, hi)}`, and the optional `param_halfwidth`
box around `initial_params`, intersected with them; `_resolve_rate_bounds` maps
them through each transform into `_CalibrationProblem.rate_bounds`, and
`_optimizer_bounds` does the intersection. The bounds reach only SciPy, not the
compiled objective, so they are not in `struct_key`),
`laplace=` (a `bool` **or** a `LaplaceConfig(...)`), and
`free_ic=FreeICConfig(species=..., bounds=..., prior_log_std=..., fixed_total=...)`
(`bounds` one pair or a per-species dict, normalized by `_per_species_ic_bounds`
into per-pool arrays in `_CalibrationProblem.ic_bounds`; `fixed_total` fits
`m_ic - 1` log-ratio coordinates per dataset, `problem.m_ic_theta`, mapped to
pools by `problem.ic_pools` / `_simplex_pools` with the total read from the
runtime `C0`, and `_FisherSetup` mirrors it; `_optimizer_bounds` gives the
per-pool log bounds to the IC dims, or leaves them open for a split, so
`_at_bound_sides` flags a pool on its own bound and never a log-ratio; the
coordinate setup is `_resolve_ic_coords`, shared with the plant resolver, so
`Plant.calibrate` supports both; `profile_likelihood` drops the profiled species from a
bounds dict and refuses to profile a pool of a split). **`calibrate` and
`Plant.calibrate` share one driver; do not copy any of it into either entry
point.** Validation that a config can do on its own belongs in its
`__post_init__` (`OptimizerConfig` rejects an unknown `method` there, so no
entry point can skip it); the multistart checks are `_check_start_args` and the `diff` ones `_fit_ad_selectors`;
`_FitConfig.from_configs(optimizer, laplace, gradient=, ad_mode=, check_finite=,
compiled_cache=, ...)` is the only place the configs become a `_FitConfig`; and
`_run_fit(problem, fm, cfg, optimizer, ic_start, progress)` is the whole run
once the problem and forward model exist (build the objective, place the start,
check the start gradient, multistart, `_fit_result`). An entry point resolves
its own problem and forward model and nothing else. `Plant.calibrate` passes
`build_objective=` / `run_multistart=` as the names `plant/calibrate.py`
imported, because its tests stub those module names. The other
argument checks and result assembly that do not depend on the forward model are
shared helpers that `Plant.calibrate` calls too: `_check_sigma_arg` /
`_sigma_per_dataset` / `_coerce_sigma` (via `_broadcast_sigma` /
`_check_sigma_values`, shared with `_observation_noise`) / `_observed_counts` /
`_n_obs_per_output` (the `sigma` and missing-data checks, and the concentrated
likelihood's per-output counts), `_resolve_rate_bounds` (fed by
`_PlantParamNamespace.parameter_bounds` for a plant), `_initial_point` (bounds,
start clipping, the explicit start list) and `_fit_result` (fitted pools,
`at_bound` + warning, `sigma_estimate`, the Laplace posterior with
`at_bound_mask`, the `CalibrationResult`). Change them, not a copy, so the two
entry points cannot drift. The
same three configs serve `profile_likelihood`. Below that, the body is decomposed
([`integrate/calibration/`](aquakin/integrate/calibration/)). The argument
handling is resolved **once** into a `_CalibrationProblem` dataclass (datasets,
`free_indices`, resolved transforms, priors, free-IC blocks, `p0_full`) by
`_resolve_problem`, a short assembly of `_resolve_rate_params`,
`_resolve_datasets`, `_resolve_priors`, `_resolve_free_ic` and
`_resolve_rate_bounds`; the plant resolver shares `_check_start_in_domain`,
`_is_multi_dataset`, `_resolve_priors`, `_resolve_transforms` (where every fit
and Fisher path refuses repeated or unknown names) and `_check_dataset` (also `fit()`'s; its `t_obs` part is the public-in-package `check_t_obs`, which `fisher_information` and `plant_fisher_information` call too) with it rather than copying them; the fit run is then three free functions taking that
`problem`: `_build_objective` (the jit-cached objective / residual / Jacobian,
data threaded as *arguments* so a `profile_likelihood` sweep reuses one compiled
program via the shared `_SweepPoint.compiled_cache`; everything the closures bake in -- the
loss, observations, `sigma`, observation times (fingerprinted into
`_CalibrationProblem.data_key`), the free set, transforms and priors -- is in
`struct_key`, so a cache shared across different data rebuilds instead of
mis-hitting; the reactor is not keyed, so never share a cache across reactors),
`_run_multistart`, and `_laplace_posterior`, whose `_LaplaceOut` fields are
the `CalibrationResult` posterior fields (`_fit_result` splats them;
`noise_information` becomes the private `_noise_information`). Its Hessian is over the rates (pools at the MAP); with
`LaplaceConfig(include_ic=True)`, or in a pools-only fit (`n_rate == 0`: use `stack_scalars`, not `jnp.stack`;
`_check_frees_something` guards every fit and Fisher information), it is over rates + log-space pools jointly
(`joint_cov` / `joint_hessian` / `joint_names`), and `posterior_cov` becomes its
rate block (marginal over the pools); `hessian_unconstrained` stays the rate-rate block. The FD Hessian
reuses the fit's `_ObjectiveBundle.objective_value_and_grad` unless `laplace_dtmax`
changes the forward model; never write it a second objective. The standalone
`fisher_information` ([`integrate/fisher.py`](aquakin/integrate/fisher.py)) is
deliberately *not* built on `_CalibrationProblem`: a design has no observations
and each `Experiment` may carry its own reactor and observed species, which the
shared-observed-species problem cannot express. It uses the same coordinates
(rate transforms, log pools, `ic[e].<species>` names) and forward-mode AD
through `reactor.solve`; tests pin it and the joint Gauss-Newton Hessian to one
closed-form Fisher information: keep the two in step. `identifiability`
([`integrate/identifiability.py`](aquakin/integrate/identifiability.py)) is
pure NumPy (no solves); its `eig_keep` only *flags* weak directions. **One null
convention** (`integrate/_linalg.py`) serves `_laplace_covariance`,
`FisherInformation.covariance`, `_criterion` and `identifiability`: a direction
whose eigenvalue **of the matrix scaled to unit diagonal** (`_scaled_eigh`; raw
eigenvalues compare units) is at most `_NULL_RTOL` of the largest is null; a
quantity loading on it above `null_loading_tol`, read in the fitted coordinates
(`_directions_in_parameter_coordinates`, never on the scaled axes, which
stretch a weakly informed parameter), gets an infinite std (calibrate warns),
and `std()` raises `LinAlgError` itself (`np.linalg.inv` raises only on a zero
pivot). Only `bound="full"` differs: it inverts the unit-column Jacobian by
SVD, never `F` (condition squared), null at `n * eps` (`_jacobian_inverse`).
`ridge` is relative (`H + ridge diag(H)`); the FD step is `_fd_steps`.
`fisher.py`'s `_FisherSetup` holds the static part (validation, reactors,
observed columns, noise, priors) and exposes `jacobian` / `information` as pure
JAX functions of `(p, tobs_list, C0_list)`; pools are linearized at each
`C0`. The sigma/mask resolution (`_observation_noise`), the active
priors (`_information_priors`) and `_resolve_transforms` are free helpers that
`plant/identifiability.py`'s `plant_fisher_information` shares, so the reactor
and plant matrices cannot drift. The reactor `fisher_information` / `rank_experiments` take no `progress=` (one traced function, no host checkpoint between runs), and the plant-only `relative_sigma` / `sigma_floor` are documented on `Experiment.sigma`, deliberately.
Likewise `profile.py`'s sweep is factored into
`_check_profile_args` / `_cold_starts` / `_point_optimizer` / `_guarded` /
`_profile_sweep` / `_profile_result` / `_PointProgress`, which `plant_profile_likelihood` reuses
with `Plant.calibrate` as the inner fit; change them, not a copy. `optimize_experiment`
fixes `t_end` per optimized experiment so sampling times can be traced, and runs
SLSQP on `(value, jacfwd)` of the criterion over a [0, 1]-scaled design vector
(`param_draws` `vmap`ped). That program is held in `cached_jitted_solver` under
`_FisherSetup.structure_key()`: anything new `_FisherSetup.information` bakes
in must join that key, or a repeat call reuses a stale program.
`discrimination.py` shares that driver (its rivals must agree on species units and clock, `_check_same_units`), builds one `_FisherSetup` per model in
its fit's coordinates under one common noise (`sigma_estimate`, else `fit_sigma`,
kept out of `struct_key`), and keys its programs on both setups' `structure_key()`.
`fisher_information_from_fn` (in `fisher.py`) is the matrix-only path for a
forward model that is not a reactor: AD Jacobian of `fn(theta)`, the same
transforms and `FisherInformation` result, and `groups=` returning
per-candidate matrices. `candidate_design.py`'s `design_from_candidates` scores
a pool with `experiment_design.py`'s `_criterion` and `_subset_indices`, so its
values agree with `design_criterion`; a singular base selects on a ridge
(`rtol=0`). **Under modified-E (not monotone) the ridge must not choose**: the
empty design scores best on it, so `_Scorer.ranking` compares the plain
criterion once a design is determined, as the exhaustive branch does. The
relaxed solver (D, Ds, A) is projected gradient with the Frank-Wolfe gap;
`auto` enumerates up to `exhaustive_limit` designs (exchange alone stalls).
`observation_units` (calibrate / profile, and `Plant.calibrate`) is applied
before the problem is resolved, by the shared `_observation_unit_factors(columns,
units)` (one factor per observed column from `conversion_factor(declared, model
unit)`, `None` when all are 1) and `_convert_observations(observations, sigma,
factors)` (multi-batch lists, a 1-D single column, and every `sigma` form; a
scalar `sigma` becomes per-column when the factors differ; `"estimate"` /
`None` pass through). Everything downstream, including `sigma_estimate` and the
posterior, is therefore in model units; it is refused with `observation_fn`.
The plant takes each column's unit from `measures.channel_unit`.
`observation_fn` (calibrate / profile / `Experiment`) goes through the shared
`observe(ys, p, species_idx, fn, t=)` helper in `calibration/observation.py`, used by both
`_predict` and `_FisherSetup.jacobian`; a three-argument `fn(t, C, p)`
(`observation_takes_time`, by signature) gets the sample times in `t_obs`'s
unit exactly as given (`_CalibrationProblem.obs_times`; `_FisherSetup.tobs`,
converted to native time by `_FisherSetup.time_factor` only at the solve), never
native times divided back. `NaN` observations are masked in `_build_loss` /
`_build_residual` (`_build_masked_*`, only when a `NaN` is present, so the
unmasked path is unchanged); `Experiment(mask=)` sets the unmeasured entries'
sigma to `inf` in `_FisherSetup` and is part of the design `_structure_key`; it
is a defaulted field on `_CalibrationProblem` (and in `struct_key`), so plant
calibration, which builds its own problem, is unaffected.
`CalibrationResult.posterior_draws(model, ...)` is the one Laplace sampler (`predictive_band`
propagates its rows); **a new use of a fit's posterior calls `warn_unscaled_posterior`**
(`"mse"` / `"wmse"` are off scale). MCMC: `integration-sampling.md`. **The
forward-solve is a seam**: `_ReactorForwardModel` is the *only* piece that touches the fitted object
— it turns `(params, C0)` into an observed-species trajectory (via the reactor's
diffrax `solve`, or the cap-free ESDIRK adjoint on `gradient="stable_adjoint"`),
and exposes `solve_trajectory` + `with_dtmax`. Everything else is generic over
that contract. A `Plant` has a different solve contract (flat assembled state,
`plant.solve(t_span, …)`, no `.model`/`.conditions`), so **plant calibration is a
*new* forward model, not a change to the generic layer**: `plant.calibrate(...)`
([`plant/calibrate.py`](aquakin/plant/calibrate.py)) supplies a
`_PlantForwardModel` (`plant.solve` + stream reconstruction) and a
`_PlantParamNamespace` adapter, and reuses `_build_objective` / `_run_multistart`
/ `_laplace_posterior` unchanged. **Solve failures mid-fit:** `_run_multistart`
treats a start whose forward solve raises at runtime as a failed start.
`_is_solve_failure` recognizes these: equinox's runtime error, or a JAX runtime
/ `ValueError` carrying the host-callback failure that `equinox.error_if`
raises from compiled code. Such a start is skipped with one `RuntimeWarning`
and the best remaining start is kept; if none survives, a `RuntimeError` with
the `param_halfwidth` / initial-guess / `free_ic`-bounds remedies is raised,
chained to the first failure. Any other exception propagates.
`_check_start_gradient` turns a solve failure at the starting guess into a
similar error. Both reach `Plant.calibrate` through the shared functions.
