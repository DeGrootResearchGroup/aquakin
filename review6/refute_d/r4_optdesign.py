"""Finding 4. Reference: closed form. Disinfectant X (constant) kills/removes A: A(tau)=A0 exp(-k X tau).
By-product P = y*X. Same problem written in mol/L, umol/L."""
import os, sys, tempfile
sys.path.insert(0, os.environ.get("AQ_ROOT", "/home/user/aquakin"))
import numpy as np, jax.numpy as jnp, aquakin
print(aquakin.__file__); C = aquakin.Constraint
def show(tag, r, right): print(f"{tag:58s} x={r.x[0]:.4g} con={r.constraint_values} feasible={r.feasible} success={r.success} it={r.n_iter} | right {right}")
# shipped ozone_bromate, the docs example: largest dose with bromate <= 0.1 umol/L; docs answer 42.7 umol/L
m = aquakin.load_model("ozone_bromate"); R = aquakin.BatchReactor(m, m.default_conditions()); C0 = m.default_concentrations(); i = m.species_index; t = jnp.linspace(30., 600., 12)
def brom(u): return lambda x: u*R.solve(C0.at[i["O3"]].set(1e-6*x[0]), t_span=(0., 600.), t_eval=t).C_named("BrO3-")[-1]
for lab, u in (("umol/L", 1e6), ("mol/L (the model's unit)", 1.)):
    r = aquakin.optimize_design(lambda x: x[0], [(20., 200.)], maximize=True, constraints=[C(brom(u), upper=1e-7*u, name="BrO3-")], x0=[50.])
    show(f"docs example, bromate in {lab}", r, "42.7"); print("     bromate/limit", r.constraint_values["BrO3-"]/(1e-7*u))
r = aquakin.optimize_design(lambda x: x[0], [(20., 200.)], maximize=True, constraints=[C(brom(1.), upper=1e-7, name="BrO3-")], x0=[50.], constraint_tol=1e-10, tol=1e-12)
show("  mol/L with tol=1e-12, constraint_tol=1e-10", r, "42.7")
# minimize a residual in mol/L with a dose at the middle of the box: falls monotonically
r = aquakin.optimize_design(lambda x: 1e-5*jnp.exp(-x[0]), [(0., 5.)]); show("min 1e-5*exp(-x)", r, "5")
r = aquakin.optimize_design(lambda x: 10*jnp.exp(-x[0]), [(0., 5.)]); show("min 10*exp(-x)", r, "5")
