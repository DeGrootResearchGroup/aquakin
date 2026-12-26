"""random linear chains (fast equilibria) in one tank, day clock; truth main default solve? -> mpmath expm"""
from common import *
import mpmath as mp, fast
from fast import tank
fast.QU=1/86400.; mp.mp.dps=60
m=aquakin.load_model_from_file("lin.yaml"); 
# load_model rates are per day; plant on d
P,_,_=tank(m,"d",[1.,0.,0.,0.,0.],86400.*0.25,[0.]*5); p0=P.default_parameters(); nm=P.parameter_names(); print(nm)
ix={k:[i for i,n in enumerate(nm) if n.endswith("."+k)][0] for k in("kf","kr","k2","k3","k4","k5")}
rng=np.random.default_rng(3); N=int(sys.argv[1]); tot={}
for i in range(N):
    hi=[6,9,12][i%3]; k={q:10**rng.uniform(-2,hi) for q in ix}; y0=10**rng.uniform(-6,3,5); T=10**rng.uniform(-2,1)
    p=p0
    for q,v in k.items(): p=p.at[ix[q]].set(v)
    a,b,c,d,e,f=[mp.mpf(k[q]) for q in("kf","kr","k2","k3","k4","k5")]; D=mp.mpf(4)
    M=mp.matrix(6,6)
    for r,row in enumerate([[-a,b,0,0,0],[a,-b-c,0,0,0],[0,c,-d,e,0],[0,0,d,-e-f,0],[0,0,0,f,0]]):
        for s,v in enumerate(row): M[r,s]=v-(D if r==s else 0)
    M[0,5]=D*1
    w,V=mp.eig(M); x=mp.lu_solve(V,mp.matrix([mp.mpf(float(v)) for v in y0]+[1])); z=V*mp.matrix([x[j]*mp.exp(w[j]*mp.mpf(float(T))) for j in range(6)]); tr=np.array([float(mp.re(z[j])) for j in range(5)])
    for rt in(1e-4,1e-6,1e-8,1e-9):
        for route in("ff","S"):
            STEPS.clear()
            try:
                if route=="ff": y=P.solve((0.,T),jnp.asarray([T]),p,y0=jnp.asarray(y0),rtol=rt,atol=rt*1e-3,forward_fast=True,integrator=I(max_steps=20000)).state[-1]
                else: y=P.solve_sensitivity(p,[nm[ix["kf"]],nm[ix["k3"]]],t_span=(0.,T),t_eval=jnp.asarray([T]),y0=jnp.asarray(y0),settings=PS(rtol=rt,atol=rt*1e-3,max_steps=20000))[1][-1]
                y=np.asarray(y); jax.effects_barrier(); st=STEPS[0]; er=float(np.max(np.abs(y-tr)/(rt*1e-3+rt*np.abs(tr))))
            except Exception as ex: y=None; st=type(ex).__name__; er=np.nan
            OUT[i,rt,route]=(y,er,st)
for rt in(1e-4,1e-6,1e-8,1e-9):
    for r in("ff","S"):
        v=[OUT[i,rt,r] for i in range(N)]; print(rt,r,"fail",sum(q[0] is None for q in v),"med err",np.nanmedian([q[1] for q in v]),"max",np.nanmax([q[1] for q in v]),"steps",sum(q[2][0] for q in v if q[0] is not None),flush=True)
save("fz")
