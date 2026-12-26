import aquakin, jax.numpy as jnp
m=aquakin.load_model("ozone_bromate")
print(m.summary())
print(m.default_conditions())
c=m.default_conditions().with_(pH=8.0)
s=aquakin.BatchReactor(m,c).solve(m.default_concentrations(),t_span=(0.,600.),t_eval=jnp.linspace(0,600,121))
print(s.final)
