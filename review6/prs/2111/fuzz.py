"""random stiff problems, truth: mpmath expm (lin) / SciPy Radau tight (nl)."""
from common import *
import mpmath as mp, pickle, os
from scipy.integrate import solve_ivp
kind=sys.argv[1]; N=int(sys.argv[2]); mod=load_model_from_file(kind+".yaml"); cond=mod.default_conditions()
rng=np.random.default_rng(5); names=list(mod.parameters)
truth_f=f"truth_{kind}_{N}.pkl"; TR=pickle.load(open(truth_f,"rb")) if os.path.exists(truth_f) else {}
mp.mp.dps=60
cfgs=[(1e-4,None),(1e-6,None),(1e-10,1e-300),(1e-12,1e-20),(1e-6,1e-300)]
if kind=="nl": cfgs=[(1e-4,None),(1e-6,None),(1e-9,1e-16)]
RX=[BatchReactor(mod,cond,settings=SolverSettings(rtol=r,atol=a,integrator=IntegratorConfig(max_steps=8000))) for r,a in cfgs]
RX.append(BatchReactor(mod,cond,settings=SolverSettings(rtol=1e-6,integrator=IntegratorConfig(max_steps=8000,persistent_newton=True)))); cfgs.append((1e-6,"p"))
res={}
for i in range(N):
    C0=10**rng.uniform(-9,8,mod.n_species); hi=12 if i%2 else 4
    lp=rng.uniform(-4,hi,mod.n_params)
    if i%3==0: C0[rng.integers(mod.n_species)]=0.0
    if kind=="nl": lp[names.index("r1.k1")]-=6; lp[names.index("r3.k4")]-=6; lp[names.index("r2.Ks")]=rng.uniform(-10,3); C0=np.minimum(C0,1e5)
    p=10**lp; T=10**rng.uniform(-3,3)
    if i not in TR:
        if kind=="lin":
            g=lambda n:mp.mpf(float(p[[k for k in range(len(names)) if names[k].endswith("."+n)][0]]))
            a,b,c,d,e,f=[g(n) for n in("kf","kr","k2","k3","k4","k5")]
            M=mp.matrix([[-a,b,0,0,0],[a,-b-c,0,0,0],[0,c,-d,e,0],[0,0,d,-e-f,0],[0,0,0,f,0]])
            w,V=mp.eig(M); x=mp.lu_solve(V,mp.matrix([mp.mpf(float(v)) for v in C0])); y=V*mp.matrix([x[k]*mp.exp(w[k]*mp.mpf(T)) for k in range(5)])
            TR[i]=np.array([float(mp.re(v)) for v in y])
        else:
            fl=cond.fields if hasattr(cond,"fields") else {}
            rhs=jax.jit(lambda y:mod.dCdt(y,jnp.asarray(p),fl,0)); J=jax.jit(jax.jacfwd(lambda y:mod.dCdt(y,jnp.asarray(p),fl,0)))
            try:
                s=solve_ivp(lambda t,y:np.asarray(rhs(y)),(0,T),C0,method="Radau",jac=lambda t,y:np.asarray(J(y)),rtol=1e-11,atol=1e-17,max_step=np.inf)
                TR[i]=s.y[:,-1] if s.success else None
            except Exception: TR[i]=None
    for (r,a),R in zip(cfgs,RX):
        STEPS.clear()
        try: y=np.asarray(R.solve(jnp.asarray(C0),(0.,T),params=jnp.asarray(p)).C[-1]); jax.effects_barrier(); st=STEPS[0]; 
        except Exception as ex: y=None; st=type(ex).__name__
        if y is not None and TR[i] is not None:
            at=np.broadcast_to(np.asarray(R.atol),y.shape); e=float(np.max(np.abs(y-TR[i])/(at+r*np.maximum(np.abs(TR[i]),1e-12*C0.max() if a!=None else 0))))
        else: e=np.nan
        res[(i,r,a)]=(y,e,st)
pickle.dump(TR,open(truth_f,"wb"))
pickle.dump(res,open(f"fuzz_{kind}_{'main' if '/main/' in aquakin.__file__ else 'pr'}.pkl","wb"))
for c in cfgs:
    v=[res[(i,*c)] for i in range(N)]; print(c,"fail",sum(x[0] is None for x in v),"median err",np.nanmedian([x[1] for x in v]),"max",np.nanmax([x[1] for x in v]),"steps",sum(x[2][0] for x in v if x[0] is not None))
