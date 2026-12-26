# recorded kLa that starts to vary on day 8, every public entry point against forward mode / dense
import battery as B, aquakin, numpy as np, jax, jax.numpy as jnp, warnings, sys
from aquakin import IntegratorConfig
print(aquakin.__file__); T=10.5; te=jnp.asarray([9.,10.5]); W=["asm1.muA","asm1.kh"]; out=lambda s:s.C_named("t3","SNH")
mk=lambda:B.C["recorded_kla"]()[0]; D=IntegratorConfig(colored_jacobian=False)
def tr(l,f):
    try: print(l,f(),flush=True)
    except Exception as e: print(l,type(e).__name__,str(e)[:300],flush=True)
ds=lambda **k:np.asarray(mk().dynamic_sensitivity(output_fn=out,t_span=(0,T),t_eval=te,wrt=W,rtol=1e-8,**k)).tolist()
tr("dynamic_sensitivity GOT  ",ds); tr("dynamic_sensitivity RIGHT",lambda:ds(mode="forward"))
def adj():
    p=mk(); r=p.adjoint_trajectory(("t3","SNH"),(0,T),jnp.asarray([0.,8.5,T]),rtol=1e-8); return np.asarray(r.params_grad).ravel()[[p.parameter_index(k) for k in W]].tolist()
tr("adjoint_trajectory at 10.5",adj)
dg=lambda m:np.asarray(mk().dynamic_dgsm([(.4,.6),(2.,4.)],output_fn=out,t_span=(0,T),t_eval=te,wrt=W,n_samples=2,mode=m).nu).tolist()
tr("dgsm GOT  ",lambda:dg("reverse")); tr("dgsm RIGHT",lambda:dg("forward"))
def cal(c):
    p=mk(); v=p.default_parameters(); i=p.parameter_index("asm1.muA"); j=p.parameter_index("asm1.kh"); tt=np.linspace(6,10.5,10); truth=v.at[i].multiply(1.15)
    obs=np.asarray(p.solve((0,T),tt,params=truth,rtol=1e-8).C_named("t3","SNH"))
    r=p.calibrate(obs,tt,["asm1.muA","asm1.kh"],target="t3",observed_channels=["SNH"],t_span=(0,T),integrator=IntegratorConfig(colored_jacobian=c)); q=np.asarray(r.params)
    return dict(ratio=[float(q[i]/truth[i]),float(q[j]/truth[j])],loss=float(r.loss),conv=getattr(r,"converged",None))
tr("calibrate default",lambda:cal("auto"))
