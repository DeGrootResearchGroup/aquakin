# d_design: notes (working copy)

Checked and agreed (all references are numpy matrix exponentials with complex-step
derivatives, Gauss quadrature, or enumeration; none uses aquakin)
- `sweep_fisher.py`: `fisher_information`, 24 random designs (1-3 experiments, own reactors/T,
  s/min, sigma scalar / per channel / per entry, sigma_units, masks, observation_fn with and
  without time, 3 transforms, free pools, fixed_total, model/extra priors): worst 5.6e-9.
- `sweep_plant.py`: two tanks with a recycle: steady_state_sensitivity (3 modes, influent
  scales, elasticity) 4e-6; dynamic_sensitivity (both modes, recycle flow, stream load, window
  mean) 3e-8; plant_fisher_information, 24 combinations (runs, free_ic, fixed_total, relative
  sigma with floor, masks, priors, both modes) 8e-6 or better; plant_rank_sensor_sets equals its
  sets' own information to round-off.
- `sweep_misc.py`: rank_experiments equals each candidate's own information (1e-15);
  Cramer-Rao covariance vs the Laplace covariance of a noise-free fit with a missing value,
  three sigma forms, 2e-5; sensitivity() 2e-10; fisher_information_from_fn lognormal/groups 1e-16.
- `sweep_opt.py`: optimize_experiment's reported and initial values, bounds and spacing right in
  16 cases; 6 of 16 end in a poorer local optimum with success=True.
- `sweep_disc.py`: both discrimination criteria, 6 fits, 1e-9.
- `sweep_gsa.py`: Sobol, Monte Carlo, DGSM against quadrature: agree within sampling error.
- `sweep_cand.py`: design_from_candidates vs enumeration, 120 pools: see findings 1 and 2.

Findings: f_ridge_units.py, f_subset_nuisance.py, f_optimize_design_scale.py, sweep_disc.py (crash)
- `sweep_plant_dgsm.py`: steady and dynamic (both modes) DGSM bounds, uniform and Gaussian
  inputs, against the closed form at the same Sobol points: 8e-7 or better.
- `sweep_ident.py`: identifiability(bound="full") equals the exact rational-arithmetic bound for
  collinearity down to 1e-10 (7e-7).

Findings, ranked (AQ_ROOT=<export of v0.6.0> runs the same script on the release)
1. f_null_units.py: a non-identifiable quantity gets a tiny finite std when untransformed values
   differ in size. v0.6.0: same.
2. f_ridge_units.py, sweep_ridge.py: design_from_candidates picks by a ridge that depends on units.
   v0.6.0: same.
3. f_subset_nuisance.py, nuisance.py: subset= with an undetermined nuisance: NaN or right by
   round-off; rankings out of order. v0.6.0: -inf instead of NaN (so NaN is new), also wrong.
4. f_optimize_design_scale.py: optimize_design's absolute tolerances. v0.6.0: same.
5. sweep_opt.py: optimize_experiment local optima (documentation). Same driver in v0.6.0, not run.
6. f_order_crash.py: loud crash "saveat.ts must be increasing". v0.6.0: same, more often.

Not covered: structural identifiability (the package has no such module); Morris, PRCC/SRC,
second-order Sobol, correlated or truncated inputs, max/min spacing other than min_spacing
(not offered by the package); designs on PFR / biofilm / axial reactors; param_draws with a
fit's posterior; folded steady states and cond_factor in steady_state_dgsm; plant_profile_likelihood;
compare_scenarios / kpi_comparison (read only); stiff shipped models (all references are linear
systems); the study-file route to these functions.
