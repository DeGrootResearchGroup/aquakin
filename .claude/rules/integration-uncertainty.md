---
paths:
  - "aquakin/integrate/calibration/noise.py"
  - "aquakin/integrate/calibration/laplace.py"
  - "aquakin/integrate/calibration/result.py"
  - "aquakin/integrate/calibration/saved.py"
  - "aquakin/integrate/calibration/response.py"
  - "aquakin/integrate/calibration/driver.py"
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
  reported loss, so an ordinary fit pays nothing. **Three cases are left out on
  purpose:** predictions that pass through the data, a NaN prediction, and a
  profile's inner fit (`cfg.compiled_cache` is set). The prior's own gradient is
  taken out first, so a new prior term goes in `_add_prior_term` here too.
