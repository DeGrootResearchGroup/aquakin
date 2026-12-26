from coloured_gradient_pump_off_at_start import *
from aquakin.integrate.colored_jacobian import jacobian_sparsity_pattern
m = model(); p = build(m, "900*step(t-0.5)"); y = p.initial_state(); P0 = p.default_parameters()
f=lambda y: p._rhs(jnp.asarray(0.), y, P0)
for yy in (y, y+1): print(np.asarray(jax.jacfwd(f)(yy))[0])
s = p.outputs_at(0., y); print({k: float(v.Q) for k, v in s.items()})
print((jacobian_sparsity_pattern(f,y)>0).astype(int)[0], p._colored._structural_plant_pattern(jacobian_sparsity_pattern(f,y)>0).astype(int)[0])
for c in p._colored._outlet_sources(): print(c)
