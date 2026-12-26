"""optimize_design on quantities in mol/L: SLSQP's tol (1e-6) and constraint_tol (1e-4) are absolute."""
from common import *
C=aquakin.Constraint
# by-product P = 2e-7*dose mol/L; limit 7.8e-8 mol/L (10 ug/L bromate); inactivation rises with dose. Optimum: dose = 0.39 by hand.
for nm,u in (("mol/L",1.),("ug/L",1.279e8)):
    r=aquakin.optimize_design(lambda x: 3*x[0]/(1+x[0]),[(0.,5.)],constraints=[C(lambda x:2e-7*u*x[0],upper=7.8e-8*u,name="P")],maximize=True)
    print(f"limit in {nm}: got dose {r.x[0]:.4f} P/limit {r.constraint_values['P']/(7.8e-8*u):.3f} feasible={r.feasible} success={r.success} | right dose 0.3900, P/limit 1")
# objective in mol/L: minimize residual (x-0.3)^2 * 1e-7 
for s in (1.,1e-7):
    r=aquakin.optimize_design(lambda x: s*((x[0]-.3)**2+.1),[(0.,5.)])
    print(f"objective scale {s:g}: got x {r.x[0]:.4f} success={r.success} n_iter={r.n_iter} | right 0.3000")
# with a reactor: smallest dose X (a catalyst) that brings A from 1e-5 to 1e-7 mol/L in 60 s; k=0.1 => X = ln(100)/6 = 0.7675
m=load("""
model: {name: d, version: "1.0", description: "A->B", references: []}
species: [{name: A, units: mol/L},{name: X, units: mg/L}]
conditions: [{name: T, units: K, default: 293.15}]
reactions:
  - {name: r, rate: "k*[A]*[X]", parameters: {k: {value: 0.1, units: "L/mg/s"}}, stoichiometry: {A: -1}}
""")
R=tight(m,rtol=1e-8)
for nm,u in (("mol/L",1.),("umol/L",1e6)):
    fin=lambda x: u*R.solve(jnp.array([1e-5,x[0]]),t_span=(0.,60.)).C[-1,0]
    r=aquakin.optimize_design(lambda x: x[0],[(0.01,3.)],constraints=[C(fin,upper=1e-7*u,name="A")])
    print(f"reactor, permit on A in {nm}: got dose {r.x[0]:.4f}, A = {r.constraint_values['A']/u:.2e} mol/L (limit 1e-7), feasible={r.feasible} success={r.success} n_iter={r.n_iter} | right 0.7675")
    q=aquakin.optimize_design(fin,[(0.01,3.)])
    print(f"   minimize the residual A itself in {nm}: got dose {q.x[0]:.3f} success={q.success} | right 3.000 (the upper bound, A falls with dose)")
    q=aquakin.optimize_design(lambda x: x[0],[(0.01,.5)],constraints=[C(fin,upper=1e-7*u,name="A")])
    print(f"   permit unattainable (dose at most 0.5 leaves A = 4.98e-7), in {nm}: got dose {q.x[0]:.3f}, A/limit = {q.constraint_values['A']/u/1e-7:.1f}, feasible={q.feasible} success={q.success} | right feasible=False")
