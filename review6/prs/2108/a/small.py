"""States at or near zero with a real influence, tiny objectives, huge and tiny parameters, a small state beside others, and an entry that is only just nonzero: is a missed entry noticed? With the trial step as it is (|y|+1) and with |y| (1 where exactly 0). RIGHT: dense."""
from drop import *
from aquakin.integrate import pattern_miss as P
_old=getattr(P,'_trial_direction',None)
def new(y):
    bits=jax.lax.bitcast_convert_type(jnp.sum(y).astype(jnp.float64),jnp.uint32); key=jax.random.fold_in(jax.random.fold_in(jax.random.key(0),bits[0]),bits[1]); d=jax.random.uniform(key,y.shape,y.dtype,-1.,1.); return (d+jnp.where(d<0,-.5,.5))*jnp.where(y==0,1.,jnp.abs(y))
E={}
def ad(n,build,drops,**k):
    def f(l): DROP[:]=drops; go(l,build,**k); DROP.clear()
    E[n]=f
zS=lambda v:(lambda y:y.at[Sx].set(v))
def noS(term):
    def b():
        p=mk(term); p.remove_influent('f'); p.add_influent('f',InfluentSeries.constant(m,{'X':1.,'M':1.,'S':0.},Q=20.),to='a.in'); return p
    return b
pull=lambda k:(lambda t,s,d:d.at[M].add(k*s[Sx]))
# S starts at v and is fed nothing: M reads it.  The user asks for the derivative by ks and by S0 (through y0 not possible here), so S is given a source from ks: S' = +ks*0 ... use the start state's derivative
for v in(0.,1e-14,1e-9): ad(f'S at {v:g}, M<-S missed (k=1)',noS(lambda t,s,d:d.at[M].add(s[Sx]).at[Sx].add(v)),[(M,Sx)],y=zS(v))
for c in(1e-100,1e-290,1e100): ad(f'objective x {c:g}',lambda:mk(inner()),[(M,X)],out=lambda p,s,c=c:c*s[M])
ad('output squared deviation near 0',lambda:mk(inner()),[(M,X)],out=lambda p,s:(s[M]-.2)**2*1e-12)
for k in(1e-6,1e-8,1e-9,1e-10): ad(f'just nonzero: M<-X, k={k:g}',lambda k=k:mk(inner(k)),[(M,X)])
ad('volume 1e8, M<-X',lambda:mk(inner(),V=1e8),[(M,X)])
ad('volume 1e-3',lambda:mk(inner(),V=1e-3),[(M,X)])
ad('two drops cancelling in the product',lambda:mk(lambda t,s,d:d.at[M].add(.2*s[X]-.2*s[X]*s[Sx]/s[Sx]*(1+0*s[Sx]) if False else .2*s[X]-.4*s[Sx])),[(M,X),(M,Sx)])
def go0(lab,step):
    P._trial_direction=step
    for n,f in E.items():
        if len(sys.argv)>1 and not any(a in n for a in sys.argv[1:]): continue
        try: f(lab+n)
        except Exception as e: print(TREE,lab+n,type(e).__name__,str(e)[:200],flush=True)
def y0grad(lab,step):
    "derivative by the start state S0 = 0, 1e-14, 1e-6 of M at the end, M' += 1*S missed: closed route is dense"
    P._trial_direction=step
    for v in(0.,1e-300,1e-14,1e-6):
        R=[]
        for ic in(CY,DN):
            DROP[:]=[(M,Sx)]; p=noS(pull(1.))(); y=p.initial_state().at[Sx].set(v); q=p.default_parameters()
            with collect_warnings() as w: g=np.asarray(jax.grad(lambda z:p.solve((0.,3.),jnp.array([3.]),params=q,y0=z,rtol=1e-8,atol=1e-10,integrator=ic).state[-1,M])(y)); jax.effects_barrier()
            R.append((g[Sx],len([1 for e in w if 'sparsity pattern' in e['message']]))); DROP.clear()
        print(f"{TREE} {lab}dM/dS0 at S0={v:g}: coloured {R[0][0]:.6g} dense {R[1][0]:.6g} warnings {R[0][1]}{'   <<<< SILENT' if abs(R[0][0]-R[1][0])>1e-6*abs(R[1][0]) and not R[0][1] else ''}",flush=True)
ONLY=(('new head ',_old),) if not hasattr(P,'checked') and not hasattr(P,'_trial_direction') else None
if __name__=='__main__':
    for lab,st in ONLY or (('|y|+1: ',_old),('|y|: ',new)): y0grad(lab,st); go0(lab,st)
