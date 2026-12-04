`calibrate(reactor, ..., laplace=LaplaceConfig(dtmax=...))` works for a
`BiofilmReactor`. The tighter-capped reactor for the Laplace Hessian is now a
copy of the fitted one, so it keeps the biofilm's layers and geometry; it used
to be rebuilt from the model, conditions and settings alone, which failed with a
`TypeError`.
