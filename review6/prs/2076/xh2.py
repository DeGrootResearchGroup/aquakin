"""adm1 batch with an organism absent (exactly 0), 60 d: does it stay exactly 0? Orders and routes."""
import warnings; warnings.simplefilter('ignore'); import sys,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import SolverSettings; TREE=aquakin.__file__.split('/')[-3]
m=aquakin.load_model('adm1'); d=m.default_concentrations(); p=m.default_parameters(); ix=m.species_index; T=60.; te=jnp.linspace(0,T,7)
o='X_h2'; J=np.asarray(jax.jacfwd(lambda C:m.dCdt(C,p,m.default_conditions().fields,0))(d.at[ix[o]].set(0.)))[ix[o]]; print(TREE,'row',{m.species[i]:J[i] for i in np.flatnonzero(J)})
for r in(1e-6,1e-4,1e-8):
  for o in('X_h2','X_ac','X_pro','X_su'):
    try: s=aquakin.BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=r)).solve(d.at[ix[o]].set(0.),params=p,t_span=(0.,T),t_eval=te); print(TREE,r,o,np.asarray(s.C[:,ix[o]]),'S_h2',float(s.C[-1,ix['S_h2']]),'S_ac',float(s.C[-1,ix['S_ac']]),flush=True)
    except Exception as e: print(TREE,r,o,type(e).__name__,str(e)[:100],flush=True)
