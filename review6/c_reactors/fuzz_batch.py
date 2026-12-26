"""One reactor object reused with random settings, spans, params, conditions, units: each against LSODA."""
from nlref import *
import diffrax, sys
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0)
R=BatchReactor(M,M.default_conditions()); worst=[]
R5=BatchReactor(M,M.default_conditions(),settings=SolverSettings(integrator=IntegratorConfig(persistent_newton=True)))
N=int(sys.argv[2]) if len(sys.argv)>2 else 60
for i in range(N):
    r=R if rng.random()<.8 else R5
    r.rtol=float(rng.choice([1e-4,1e-6,1e-8])); r.order=int(rng.choice([3,5])); r.dtmax=rng.choice([None,None,0.5]); r.factormax=rng.choice([None,3.,10.])
    r.atol=rng.choice([None,None,1e-10])
    if r is R: r.solver=rng.choice([None,None,diffrax.Kvaerno4(),diffrax.Tsit5()])
    f=float(rng.choice([1.,0.2,3.])); over=rng.random()<.5
    c=SpatialConditions.uniform(f=f)
    r.conditions=c if not over else M.default_conditions()
    p=P0*rng.choice([1.,1.3,0.5],4)
    y0=rng.random(3)*rng.choice([1.,1e-3,10.]);  y0[rng.integers(3)]*=rng.choice([0.,1.])
    t0=float(rng.choice([0.,-3.,17.,1000.])); T=float(rng.choice([1.,20.,300.])); n=int(rng.choice([2,5,40]))
    te=np.sort(t0+T*rng.random(n)); te[-1]=t0+T
    if rng.random()<.5: te[0]=t0
    u=rng.choice([None,"min","h","s"]); fac={None:1,"min":1,"h":1/60,"s":60}[u]
    tev=np.clip(te*fac,t0*fac,(t0+T)*fac)
    ev=rng.random()<.3
    kw=dict(events=[Event(at_times=[(t0+T/2)*fac])]) if ev else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s=tryit(lambda:r.solve(jnp.asarray(y0),(t0*fac,(t0+T)*fac),tev,params=jnp.asarray(p),conditions=c if over else None,time_unit=u,**kw))
    lab=(i,r.rtol,r.order,r.dtmax,r.factormax,r.atol_reference_scale,type(r.solver).__name__,f,over,y0.round(5).tolist(),t0,T,n,u,ev)
    if isinstance(s,str): print("FAIL",lab,s); continue
    x=ref(y0,t0,te,p,f)
    e=np.abs(np.asarray(s.C)-x).max()/np.abs(x).max()/r.rtol
    worst.append((e,lab,float(np.abs(np.asarray(s.t)-te*fac).max())))
worst.sort(key=lambda w:-w[0])
for w in worst[:8]: print(w)
print("median err/rtol",np.median([w[0] for w in worst]), "max t err",max(w[2] for w in worst))
