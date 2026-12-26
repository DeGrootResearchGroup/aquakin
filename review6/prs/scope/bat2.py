import cure,scope
from scope import *
import aquakin.integrate._solver as sv
g=np.random.default_rng(4)
for n,k in(("precipitation_metal_phosphate_bounded",12),("precipitation_metal_phosphate",12)):
    m=load_model(n); d=np.asarray(m.default_concentrations()); te=jnp.asarray(5.*np.array([1e-4,1e-3,.01,.05,.2,.5,1.]))
    for i in range(k):
        C=d*10**g.uniform(-2,1,d.size); C[g.random(d.size)<.25]=0.; C[1]=g.choice([0.,3.])*g.random(); pH=float(g.uniform(5.5,8.5))
        if (n[14:],i) not in(("metal_phosphate",6),("metal_phosphate",5),("metal_phosphate_bounded",9)): continue
        rows=[]
        for on in(None,False,True):
            clear_model_cache(); jax.clear_caches(); M=load_model(n); cure.ON[0]=bool(on); c=M.default_conditions().with_(pH=pH); p=M.default_parameters(); base=np.asarray(BatchReactor(M,c).atol)
            f=lambda rt,at:BatchReactor(M,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IC(max_steps=60000))).solve(jnp.asarray(C),(0.,5.),te,params=p).C
            if on is None: ref=go(lambda:f(1e-10,base*1e-4)); continue
            for at in(None,1e-3):
                y=go(lambda:f(1e-4,at)); A=np.asarray(BatchReactor(M,c,settings=SolverSettings(rtol=1e-4)).atol) if at is None else at
                e=err(y[0],ref[0],1e-4,A) if y[0] is not None else None
                print(f"batch {n[14:]} #{i} pH{pH:.1f} atol {at} {'cured  ' if on else 'default'} ",y[1] if e is None else f"max err {e.max():.4g} tol {y[1]} worst at state {list(M.species)[np.unravel_index(e.argmax(),e.shape)[1]]}",flush=True)
