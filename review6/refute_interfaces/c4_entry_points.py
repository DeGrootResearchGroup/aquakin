"""flow_ramp5 plant of c2 (feed constant 5 d, flow doubled over one day): every public entry point at default settings.
RIGHT: finite differences of the plain forward solve at rtol 1e-9, and forward sensitivity; for the fit, the true parameters
(noise-free data made with muA*1.15) ."""
import warnings, sys, time, numpy as np, jax, jax.numpy as jnp, aquakin, c2_inputs as m
from aquakin import IntegratorConfig
case=sys.argv[1] if len(sys.argv)>1 else "flow_ramp5"
a=m.a; T=8.; te=jnp.asarray([6.5,8.]); W=["asm1.muA","asm1.kh"]; out=lambda s:s.C_named("t3","SNH")
print(aquakin.__file__,case)
def tr(l,fn):
    s=time.time()
    try: r=fn()
    except Exception as e: r=type(e).__name__+" "+str(e)[:300]
    print(l,r,"%.0fs"%(time.time()-s),flush=True)
def FD(h=1e-3):
    p=m.build(case); v=p.default_parameters(); f=lambda q:np.asarray(out(p.solve(t_span=(0,T),t_eval=te,params=q,rtol=1e-9)))
    return np.array([(f(v.at[i].multiply(1+h))-f(v.at[i].multiply(1-h)))/2/h/float(v[i]) for i in map(p.parameter_index,W)]).T.tolist()
if len(sys.argv)<3:
  tr("RIGHT fd            ",FD)
  tr("RIGHT forward mode  ",lambda:np.asarray(m.build(case).dynamic_sensitivity(output_fn=out,t_span=(0,T),t_eval=te,wrt=W,mode="forward",rtol=1e-8)).tolist())
  tr("GOT dynamic_sensitivity default",lambda:np.asarray(m.build(case).dynamic_sensitivity(output_fn=out,t_span=(0,T),t_eval=te,wrt=W,rtol=1e-8)).tolist())
def adj():
    p=m.build(case); r=p.adjoint_trajectory(("t3","SNH"),(0,T),jnp.asarray([0.,5.5,8.]),rtol=1e-8); return np.asarray(r.params_grad).ravel()[[p.parameter_index(k) for k in W]].tolist()
if len(sys.argv)<3: tr("GOT adjoint_trajectory (8 d row)",adj)
def dg(mode):
    r=m.build(case).dynamic_dgsm([(.4,.6),(2.,4.)],output_fn=out,t_span=(0,T),t_eval=te,wrt=W,n_samples=4,mode=mode); return np.asarray(r.nu).tolist()
if len(sys.argv)<3: tr("GOT dynamic_dgsm nu default",lambda:dg("reverse"))
if len(sys.argv)<3: tr("RIGHT dynamic_dgsm nu forward",lambda:dg("forward"))
def cal(c):
    p=m.build(case); v=p.default_parameters(); i=p.parameter_index("asm1.muA"); tt=np.linspace(4,8,9)
    truth=v.at[i].multiply(1.15); j=p.parameter_index("asm1.KNH_A"); obs=np.asarray(p.solve(t_span=(0,T),t_eval=tt,params=truth,rtol=1e-8).C_named("t3","SNH"))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r=p.calibrate(obs,tt,["asm1.muA","asm1.KNH_A"],target="t3",observed_channels=["SNH"],t_span=(0,T),integrator=IntegratorConfig(colored_jacobian=c))
    return dict(fit=[float(np.asarray(r.params)[k]) for k in (i,j)],truth=[float(truth[i]),float(truth[j])],loss=float(r.loss),converged=getattr(r,"converged",None),n=getattr(r,"n_iter",None),warn=[str(x.message)[:120] for x in w])
tr("GOT calibrate default",lambda:cal("auto"))
tr("RIGHT calibrate dense",lambda:cal(False))
