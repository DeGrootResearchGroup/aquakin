"""Finding 4, the main documented use: smallest dose that meets a permit, with the shipped ozone_bromate model's unit (mol/L)
and no explicit x0. Reference: scipy brentq on a single forward solve per dose (no optimizer)."""
import os, sys
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, jax, jax.numpy as jnp, aquakin
from scipy.optimize import brentq
print(aquakin.__file__); C = aquakin.Constraint
m = aquakin.load_model("ozone_bromate"); R = aquakin.BatchReactor(m, m.default_conditions()); C0 = m.default_concentrations(); i = m.species_index
fin = jax.jit(lambda x: R.solve(C0.at[i["O3"]].set(1e-6*x[0]), t_span=(0., 600.)).C_named("BrO3-")[-1])
f = lambda x: float(fin(jnp.array([x])))
print("bromate (mol/L) at doses", {d: float(f"{f(d):.3g}") for d in (5., 20., 60., 110., 200.)})
lim = 1e-7; right = brentq(lambda d: f(d)-lim, 5., 200.); print("right largest dose", round(right, 3))
for lab, u in (("umol/L", 1e6), ("mol/L", 1.)):
    g = lambda x: u*fin(x)
    for ob, mx in ((lambda x: x[0], True), (lambda x: jnp.log(x[0]), True), (lambda x: x[0]/1000., True)):
        r = aquakin.optimize_design(ob, [(5., 200.)], maximize=mx, constraints=[C(g, upper=lim*u, name="b")])
        print(f"max dose, permit in {lab:7s} x={r.x[0]:.3f} b/limit={r.constraint_values['b']/lim/u:.3f} feasible={r.feasible} success={r.success}")
    r = aquakin.optimize_design(lambda x: x[0], [(100., 200.)], constraints=[C(g, upper=lim*u, name="b")])
    print(f"   unattainable permit in {lab}: b/limit={r.constraint_values['b']/lim/u:.2f} feasible={r.feasible} success={r.success} | right feasible=False")
    r = aquakin.optimize_design(g, [(5., 200.)])
    print(f"   minimize bromate in {lab}: x={r.x[0]:.3f} success={r.success} | right 5 (lower bound)")
