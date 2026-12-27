exec(open("2108/b/pre.py").read()); break_()
import inspect
from aquakin import *
p=tiny(); q=p.default_parameters(); y0=p.initial_state(); K=[n for n in p.parameter_names() if n.endswith(".k")]; print(K); obs_t=jnp.linspace(1.,START+3,9)
ts=(0.,START+3); d=tiny()
def R(tag,mk,val=lambda r:r):
    def f():
        t0=time.time(); r,w,n=rec(mk)
        if isinstance(r,Exception): return f"RAISED {type(r).__name__} {str(r)[:400]}"
        x=val(r); o=val(mk.dense()) if hasattr(mk,"dense") else None
        return f"{'relerr %.1e'%err(x,o) if o is not None else x} warnings {n} distinct {len(set(w))} {[x[70:130] for x in w[:2]]}"
    T(tag,f)
def pair(f): 
    a=lambda:f(p,COL); a.dense=lambda:f(d,DEN); return a
out=lambda s:s.state[:,p._state_layout["late"][0]]
R("adjoint_trajectory",pair(lambda P,i:P.adjoint_trajectory([("late","A"),("late","B")],ts,obs_t,integrator=i)),lambda r:r.params_grad)
for m in("reverse","forward"): R("dynamic_sensitivity "+m,pair(lambda P,i,m=m:P.dynamic_sensitivity(output_fn=lambda s:s.state[:,P._state_layout["late"][0]],t_span=ts,t_eval=obs_t,wrt=K,mode=m,integrator=i)),lambda r:np.asarray(getattr(r,"values",r)))
true=p.solve(ts,obs_t,params=q.at[p.parameter_index(K[0])].multiply(1.2),y0=y0,rtol=1e-8); Y=np.asarray(true.unit_state("late"))[:,:2]
p2,d2=p,d
for P in(p,d): P.register_stream("effluent","late.out") if "late.out" else None
Z=np.asarray(true.stream("effluent").C)[:,:2]+0.01*np.random.default_rng(0).normal(size=(9,2)) if True else None
ch=list(sm.species)[:2]
def cal(P,i,**k): return P.calibrate(Z,obs_t,K,observed_channels=ch,t_span=ts,integrator=i,**k)
for tag,kw in (("calibrate default",{}),("gauss_newton",dict(optimizer=OptimizerConfig(method="gauss_newton"))),("laplace nll",dict(loss="nll",sigma=.01,laplace=True)),("multistart",dict(optimizer=OptimizerConfig(n_starts=3)))):
    R("calibrate "+tag,pair(lambda P,i,kw=kw:cal(P,i,**kw)),lambda r:np.asarray([float(v) for v in dict(r.params_named if hasattr(r,"params_named") else r.values).values()]) if hasattr(r,"params_named") or hasattr(r,"values") else np.asarray(r.params))
def smp(P,i):
    r=cal(P,i,loss="nll",sigma=.01,laplace=True); return P.sample_posterior(r,config=SamplerConfig(n_chains=2,n_samples=5,n_warmup=5))
R("sample_posterior",pair(smp),lambda r:np.asarray(r.samples))
R("sensor/fisher reverse",pair(lambda P,i:P.practical_identifiability(K,obs_t,observed_channels=ch,t_span=ts,integrator=i) if hasattr(P,"practical_identifiability") else 0),lambda r:str(r)[:200])
print([n for n in dir(p) if any(k in n for k in("optim","ident","fisher","design","sens"))])
print(inspect.signature(OptimizerConfig)); print(inspect.signature(SamplerConfig))
