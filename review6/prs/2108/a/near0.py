"""One state near zero that M reads (missed): derivative of M at the end by its start value, trial step |y| against |y|+1; mismatch and number of steps repaired."""
from small import *
from small import _old,ONLY
KEEP[0]=True
import re
for lab,st in((('new head',_old),) if not hasattr(P,'_trial_direction') else (('|y|+1',_old),('|y|',new))):
    P._trial_direction=st
    for v in(1e-14,1e-11,1e-6):
        R=[]
        for ic in(CY,DN):
            DROP[:]=[(M,Sx)]; p=noS(pull(1.))(); y=p.initial_state().at[Sx].set(v); q=p.default_parameters(); s=p.solve((0.,3.),jnp.linspace(0,3,4),params=q,y0=y,rtol=1e-8,atol=1e-10)
            with collect_warnings() as w: g=np.asarray(jax.grad(lambda z:p.solve((0.,3.),jnp.array([3.]),params=q,y0=z,rtol=1e-8,atol=1e-10,integrator=ic).state[-1,M])(y)); jax.effects_barrier()
            R.append((g[Sx],[1 if 'backward steps (' in e['message'] else 'yes' for e in w if 'sparsity pattern' in e['message']])); DROP.clear()
        print(f"{TREE} {lab} S0 {v:g}: S over the run {np.asarray(s.state[:,Sx])} coloured {R[0][0]:.8g} dense {R[1][0]:.8g} repaired {R[0][1]}",flush=True)
