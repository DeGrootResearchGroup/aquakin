import floor; from small import *; from small import _old
import re; KEEP[0]=True; floor.DENSE[0]=True
def show(lab,p,f,q):
    floor.REC.clear(); np.asarray(jax.grad(f)(q)); A=floor.take(); A=A[A[:,6]>0]; P_=lambda c:' '.join(f'{x:.0e}' for x in np.percentile(A[:,c],[0,1,50,100])); print(f'{TREE} SIGNAL {lab}: stages {len(A)} off/own terms {P_(5)} | off/S min 1% median max: AD {P_(6)} | SYS {P_(2)} | dt {A[:,4].min():.0e}..{A[:,4].max():.0e}',flush=True)
def ev(lab,term,out,drops=((M,X),),T=8.,y=None,rt=1e-7,at=None,feed=None):
    DROP[:]=list(drops); p=mk(term)
    if feed: p.remove_influent('f'); p.add_influent('f',InfluentSeries.constant(m,feed,Q=20.),to='a.in')
    q=p.default_parameters(); y0=p.initial_state(); y0=y0 if y is None else y(y0); show(lab,p,lambda z:out(p.solve((0.,T),jnp.array([T]),params=z,y0=y0,rtol=rt,atol=rt*1e-2 if at is None else at,integrator=CY).state[-1]),q); DROP.clear()
for s in(1.,1e-6,1e-9,1e-12): ev(f'trace M~{s:g}, own colour',lambda t,s_,d:d.at[M].add(-.2*s_[X]*s_[M]),lambda s_,s=s:s_[M]/s,y=lambda y,s=s:y.at[M].set(s),at=jnp.array([1e-9,1e-9*s,1e-9]),feed={'X':1.,'M':s,'S':.3})
for M0,Z0 in((1e-10,1e-14),(1.,1e-14),(1e-10,1.)): ev(f'M {M0:g} Z {Z0:g}',lambda t,s,d:d.at[M].add(-.2*s[M]*s[Sx]),lambda s,M0=M0:s[M]/M0,drops=((M,Sx),),T=3.,y=lambda y,M0=M0,Z0=Z0:y.at[Sx].set(Z0).at[M].set(M0),at=jnp.array([1e-9,1e-9*M0,1e-9*Z0]),feed={'X':1.,'M':M0,'S':0.})
for v in(1e-14,1e-6): ev(f'near0 S0 {v:g}',lambda t,s,d:d.at[M].add(s[Sx]),lambda s:s[M],drops=((M,Sx),),T=3.,y=lambda y,v=v:y.at[Sx].set(v),feed={'X':1.,'M':1.,'S':0.})
for c in(1.,1e4,1e6,1e8): ev(f'out {c:g}(X+S)+M, X->S conserved',lambda t,s,d:d.at[M].add(.2*s[X]).at[X].add(-.1*s[X]).at[Sx].add(.1*s[X]),lambda s,c=c:c*(s[X]+s[Sx])+s[M])
for k in(1.,1e8,1e10): ev(f'exchange {k:g}',lambda t,s,d,k=k:d.at[X].add(-k*(s[X]-s[Sx])).at[Sx].add(k*(s[X]-s[Sx])).at[M].add(.2*s[X]),lambda s:s[M])
ev('very small steps, rtol 1e-12',lambda t,s,d:d.at[M].add(-.2*s[X]*s[M]),lambda s:s[M],rt=1e-12)
ev('weak entry 1e-6',lambda t,s,d:d.at[M].add(1e-6*s[X]),lambda s:s[M])
