`Plant.dynamic_dgsm` takes `input_dist="normal"` and `input_transforms=`, as
`Plant.steady_state_dgsm` does: each range is read as the ±2σ band of a Gaussian
prior in the parameter's calibration-transform space (log-normal for a rate),
the screen samples that prior, and the Sobol bound uses the prior variance in
place of the uniform range width. The result records the constant in `poincare`,
and `convergence()` uses it.
