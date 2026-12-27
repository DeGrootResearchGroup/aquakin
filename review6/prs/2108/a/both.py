"""A trace M ~ 1e-10 whose loss is .2 M Z with Z near zero (1e-14, a washed-out or not yet present organism): the entry (M, Z) is missed and has a colour of its own. d(M/M0)/dZ0. Each trial step on its own; a step where both are silent stays silent when stages alternate between them. RIGHT: dense."""
import sys,vjp
from small import *; from small import _old,ONLY
KEEP[0]=True; MODE=sys.argv.pop(1) if len(sys.argv)>1 else ''
if MODE=='rev': vjp.patch(sysw=1e-5) if sys.argv.pop(1)=='sysw' else vjp.patch(ad=True)
for lab,st in ((('reverse check',_old),) if MODE=='rev' else (('new head',_old),) if ONLY else (('|y|+1',_old),('|y|',new))):
    P._trial_direction=st
    for M0,Z0 in((1e-10,1e-14),(1.,1e-14),(1e-10,1.)):
        R=[]
        for ic in(CY,DN):
            DROP[:]=[(M,Sx)]; p=mk(lambda t,s,d:d.at[M].add(-.2*s[M]*s[Sx])); p.remove_influent('f'); p.add_influent('f',InfluentSeries.constant(m,{'X':1.,'M':M0,'S':0.},Q=20.),to='a.in'); y=p.initial_state().at[Sx].set(Z0).at[M].set(M0); q=p.default_parameters()
            with collect_warnings() as w: g=np.asarray(jax.grad(lambda z:p.solve((0.,3.),jnp.array([3.]),params=q,y0=z,rtol=1e-8,atol=jnp.array([1e-9,1e-9*M0,1e-9*Z0]),integrator=ic).state[-1,M]/M0)(y)); jax.effects_barrier()
            R.append((g[Sx],len([1 for e in w if 'sparsity pattern' in e['message']]))); DROP.clear()
        print(f"{TREE} {lab}: M {M0:g} Z {Z0:g}: d(M/M0)/dZ0 coloured {R[0][0]:.6g} dense {R[1][0]:.6g} warnings {R[0][1]}{'   <<<< SILENT' if abs(R[0][0]-R[1][0])>1e-6*abs(R[1][0]) and not R[0][1] else ''}",flush=True)
