"""UV/H2O2 contaminant removal at our lamp setting (report table 7)."""
import aquakin, jax.numpy as jnp
model = aquakin.load_model("uv_h2o2")
print("conditions:", model.conditions_required)
cond = aquakin.SpatialConditions.uniform(1, **{c: float(model.default_conditions().fields[c][0]) for c in model.conditions_required})
r = aquakin.BatchReactor(model, cond)
sol = r.solve(model.default_concentrations(), t_span=(0.0, 300.0))
print({k: float(v) for k, v in sol.final.items()})
