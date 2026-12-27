"""Can the added |kappa_j|/dt hide a missed entry that matters? Missed (M, X), coefficient k. a) many small steps (rtol 1e-12): the error allowed is 1e-9 of kappa_j a step. b) output c(X+S) + M and a rate ks that only moves X to S: its derivative is M's part alone, beside kappa ~ c. RIGHT: dense."""
import sys,vjp; MODE=sys.argv.pop(1)
from small import *; KEEP[0]=True
if MODE=='head': pass
elif MODE!='rev': vjp.patch(**({'ad':1e-4} if MODE=='ad4' else {'sysw':1e-5} if MODE=='sysw' else {MODE:True}))
else: vjp.patch()
def run_(lab,term,out,par,**ic):
    R=[]
    for col in(True,False):
        DROP[:]=[(M,X)]; p=mk(term); q=p.default_parameters(); i=p.parameter_index(par)
        with collect_warnings() as w: g=np.asarray(jax.grad(lambda z:out(p.solve((0.,8.),jnp.array([8.]),params=z,rtol=ic.get('rt',1e-7),atol=ic.get('rt',1e-7)*1e-2,integrator=IntegratorConfig(colored_jacobian=col)).state[-1]))(q)); jax.effects_barrier()
        R.append((g[i],len([1 for e in w if 'sparsity pattern' in e['message']]))); DROP.clear()
    e=abs(R[0][0]-R[1][0])/abs(R[1][0]); print(f"{TREE} {MODE} {lab}: d/d{par} got {R[0][0]:.8g} right {R[1][0]:.8g} relative error {e:.1e} warnings {R[0][1]}{'  <<<< SILENT' if e>1e-3 and not R[0][1] else ''}",flush=True)
for k in(1e-5,1e-6,1e-7): run_(f'a) rtol 1e-12, k={k:g}, out X+M',lambda t,s,d,k=k:d.at[M].add(k*s[X]),lambda s:s[X]+s[M],'trace.kx',rt=1e-12)
for c in(1.,1e6,1e8,1e10): run_(f'b) out {c:g}(X+S)+M',lambda t,s,d:(d+0*d).at[M].add(.2*s[X]).at[X].add(-.1*s[X]).at[Sx].add(.1*s[X]),lambda s,c=c:c*(s[X]+s[Sx])+s[M],'trace.ks')
