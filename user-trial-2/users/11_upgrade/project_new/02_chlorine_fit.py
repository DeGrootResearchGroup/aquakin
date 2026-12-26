"""Fit bulk chlorine decay to the bottle test at 12 C (report table 5)."""
import aquakin, jax.numpy as jnp
model = aquakin.load_model_from_file("models/cl2_decay.yaml")
reactor = aquakin.BatchReactor(model, aquakin.SpatialConditions.uniform(1, T=285.15))
t = jnp.array([0.0, 2.0, 4.0, 8.0, 12.0, 24.0])
y = jnp.array([[2.01], [1.88], [1.79], [1.60], [1.45], [1.09]])
fit = aquakin.calibrate(reactor, model.default_concentrations(), y, t,
                        ["bulk.k_bulk"], observed_species=["HOCl"], loss="nll", sigma=0.02,
                        priors=aquakin.PriorConfig())  # the model file's prior, applied by default in 0.6.0
print(fit.params_named, fit.params_named_std)
