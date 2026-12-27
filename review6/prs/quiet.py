"""Batch A->nothing at slow rate, organism X' = r X from X0. dX(T)/dX0 = exp(rT) exactly, r=.5,T=12: 403.4288. Clip off, so #2076 is not in play."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,numpy as np,pathlib
from aquakin import *
pathlib.Path('q.yaml').write_text('''
model: {name: quiet, description: d, version: "1", references: []}
clip_negative_states: false
species:
  - {name: X, units: mg/L, description: x, default_concentration: 0.0}
  - {name: A, units: mg/L, description: a, default_concentration: 1.0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - {name: g, description: g, rate: "mu*[X]", stoichiometry: {X: 1}, parameters: {mu: {value: 0.5, units: "d-1"}}}
  - {name: e, description: e, rate: "k*[A]", stoichiometry: {A: -1}, parameters: {k: {value: 5.0, units: "d-1"}}}
''')
m=aquakin.load_model_from_file('q.yaml'); print(aquakin.__file__)
for x0 in (0.,1e-3,1.):
  for n,d,J in (('stable',DifferentiationConfig(),jax.jacrev),('through',DifferentiationConfig(method='through_solve'),jax.jacrev),('forward',DifferentiationConfig(mode='forward',method='through_solve'),jax.jacfwd)):
    for dt in (None,.05):
      if dt and n=='stable': continue
      r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-8,atol=1e-12,integrator=IntegratorConfig(dtmax=dt),diff=d))
      f=lambda x:r.solve(jnp.array([x,1.]),(0,12.),jnp.array([12.]),params=m.default_parameters()).C[-1,0]
      try: print(x0,n,dt,float(J(f)(x0)),'right',np.exp(6.),flush=True)
      except Exception as e: print(x0,n,dt,type(e).__name__,str(e)[:150])
