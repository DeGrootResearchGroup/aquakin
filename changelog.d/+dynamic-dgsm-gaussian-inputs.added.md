`aquakin.dgsm` and `Plant.dynamic_dgsm` can draw their inputs from Gaussian
priors, as `Plant.steady_state_dgsm` does: pass
`inputs=aquakin.InputDistribution("normal", transforms=[...])`. Each range is
read as the ±2σ band of a Gaussian prior in the parameter's
calibration-transform space (log-normal for a rate), the screen samples that
prior, and the Sobol bound uses the prior variance in place of the uniform
range width. The result records the constant in `poincare`, and
`convergence()` uses it.
