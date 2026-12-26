import counter
from common import *
from counter import report,F
SIDE='main' if '/main/' in aquakin.__file__ else 'pr'
# 1. storage tank, 50 m3, fed 10, released at 15/20 m3/d
from aquakin.plant import *
from aquakin.plant import Plant
sm=load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml')
P={}
bad=0;N=0
for q in(15.,20.):
    p=Plant("s",time_unit="d"); p.add_unit(StorageTank("tank",sm,volume=50.,output_flow=q)); p.add_influent("f",InfluentSeries.constant(sm,{"A":1.},Q=10.),to="tank.in")
    for rt in (1e-4,1e-6,1e-7,1e-8,1e-10):
        N+=1
        try: 
            s=np.asarray(p.solve((0.,8.),jnp.asarray([8.]),rtol=float(rt),integrator=IntegratorConfig(max_steps=2000)).state[-1]); jax.effects_barrier(); 
            P[q,float(rt)]=s
        except Exception as e: bad+=1; print("   ",q,f"{rt:.1e}",type(e).__name__,flush=True)
print(f"storage tank: {bad} of {N} fail"); report("storage")
for q in(15.,20.):
    r=P.get((q,1e-10),None) 
    v=[P[k] for k in P if k[0]==q]; print("   q",q,"finest",v[-1],"spread over rtol<=1e-6 of each state",[f"{x:.1e}" for x in np.ptp(np.array([P[k] for k in P if k[0]==q and k[1]<=1e-6]),axis=0)])
# 2. kink
m=load_model_from_file("kink.yaml"); c=m.default_conditions(); nm=list(m.parameters)
for rt,at in((1e-4,None),(1e-6,None),(1e-10,1e-14),(1e-12,1e-12),(1e-6,1e-20)):
  for per in((False,True) if rt==1e-6 else (False,)):
    R=BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IntegratorConfig(max_steps=1500,persistent_newton=per)))
    g=np.random.default_rng(1); fail=0; E=[]
    for i in range(20):
        k0,V=10**g.uniform(-3,6,2); Ks=10**g.uniform(-24,-6); A0=[0,1e-16,1e-10,1.,1e5][i%5]; T=10**g.uniform(-3,2)
        p=np.zeros(3); p[[n.endswith("k0") for n in nm]]=k0; p[[n.endswith("V") for n in nm]]=V; p[[n.endswith("Ks") for n in nm]]=Ks
        A1=A0+(k0-V)*T
        if A1>1e-3*max(A0,V*T): A,Q=A1,V*T
        elif k0<V and T>10*A0/(V-k0): A=Ks*k0/(V-k0); Q=k0*T+A0-A
        else: continue
        try: y=np.asarray(R.solve(jnp.asarray([A0,0.,1.]),(0.,T),params=jnp.asarray(p)).C[-1]); e=max(abs(y[0]-A),abs(y[1]-Q))/(np.max(np.asarray(R.atol))+rt*max(A0,abs(A),abs(Q))); E.append(e)
        except Exception as ex: fail+=1
    print(f"kink rtol {rt:g} atol {at} persistent={per}: fail {fail}, err vs closed form (tolerances) median {np.median(E) if E else -1:.2g} max {max(E,default=-1):.3g}"); report("kink")
