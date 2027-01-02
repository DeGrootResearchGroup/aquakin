---
paths:
  - "aquakin/integrate/calibration/noise.py"
  - "aquakin/integrate/calibration/laplace.py"
  - "aquakin/integrate/calibration/result.py"
  - "aquakin/integrate/calibration/saved.py"
  - "aquakin/integrate/calibration/response.py"
  - "aquakin/integrate/calibration/fit_check.py"
  - "aquakin/integrate/calibration/driver.py"
  - "aquakin/integrate/profile.py"
  - "aquakin/integrate/discrimination.py"
  - "aquakin/study/form.py"
---

# Rules — the uncertainty a fit reports

## Estimated noise and few data (`calibration/noise.py`)

- **The uncertainty is corrected, the fit is not** (#1886, owner's decision): with
  `sigma="estimate"`, `posterior_cov`, every `*_std` and the Hessian the result
  carries are at the noise corrected for the fitted quantities; `sigma_estimate`,
  `loss`, `log_likelihood` and the criteria stay at the RMS residual the
  likelihood is maximized at. A given `sigma` is never corrected.
- **Never form an interval with 1.96, nor a profile's with 1.92**: `intervals()` and
  `noise.profile_rise_95` hold the two rules (Student's t at `degrees_of_freedom[name]`,
  `inf` for a given `sigma`). A profile's `delta=None` means "95 % for this fit"
  (`profile._threshold`, shared with the plant); scaling 1.92 by the variance alone
  covers 99 %, not 95 %.
- **The inner fits of a profile hold the profiled quantity fixed, so they leave its
  prior out**: `profile._grid_loss` adds it back (`_ProfiledPrior`), and everything
  that compares grid points or finds the threshold reads that loss, never `fit.loss`
  (#1908). The profiled quantity counts as fitted whether or not the caller lists it.
  The extra fit of `_threshold` must carry the same prior at the same centre.
- **A fitted quantity the data do not see uses up no degrees of freedom** (#2071): take
  a profile's from `noise.profiled_dof`, never by counting. Finite
  differences of a solve see a false effect of it (it changes the solver's steps), so
  `_fd_residual_jacobian` takes which ones they are from the Hessian of exact gradients.
  Decide it with `laplace._unseen`, never with `== 0`: a quantity that cancels in what is
  measured leaves round-off in the Hessian.
- **Judge a rule for a profile's interval on a steep-walled profile too**, not only on
  quadratics: `_profile_floor` checks its parabola against the profile's secant lines,
  since beside a wall it put the minimum far too deep, on any number of grid points.
- One output without priors counts fitted quantities; otherwise each output's share
  is `trace(H^-1 F_j)` from the residual Jacobian (finite differences under
  `method="fd"`, so no new AD through the solve). Counting `N - p` over several
  outputs covers 80 %, not 95 %: do not simplify to it. Fitted pools count even
  where they are held fixed.
- **An infinite std must stay visible**: a consumer that builds on `posterior_cov`
  calls `warn_undetermined_posterior`, since the covariance holds zero variance
  there; a JSON reader gives a status in words (`std_status`), not a bare null.

## A fit nothing responds to (`calibration/response.py`)

- `_fit_result` warns, and reports `converged=False`, when the data's gradient is exactly zero at the optimum and
  at the start (`nothing_responds`). It reads the gradient already computed for the
  reported loss, so an ordinary fit pays nothing. **Four cases are left out on
  purpose:** predictions that pass through the data, a NaN prediction, residuals
  that cancel (a pool started at the mean of its data; an uneven weighting of the
  predictions is differentiated to tell), and a profile's inner fit
  (`cfg.compiled_cache` is set). The prior's own gradient is
  taken out first, so a new prior term goes in `_add_prior_term` here too.

## The check of a finished fit (`calibration/fit_check.py`, #2136)

- **Both entry points and `fit()` go through `check_fit(FitCase)`**, once per call: on the kept
  best of several starts, and never in a profile's inner fits.
- It takes no derivative for granted: solves of the loss near the answer and near the start.
  Only a demonstrated fault is `"failed"`; a flat or rough start is `"could not tell"`.
- **It costs 2 solves per fitted quantity and 2 more**, up to four at once (the same bits). The
  start and the answer are free: the objective remembers the first point and the latest
  (`objective._remembering`), so ask for the answer before any other point.
- **False alarms came from stepping past a bound, a start at a corner of the loss, and
  exact data**, where a loss of the solver's error squared can halve. Try a new finding on
  those, and on parameters the data hardly see, before it may accuse a fit.
- The misfit limit (`MISFIT`) is the owner's, and is asked only of `loss="nll"` with a given
  `sigma`. It is the one finding that sees a wrong minimum far from the answer.
