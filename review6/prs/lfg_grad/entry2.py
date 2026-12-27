"""Late wastage into a storage tank, late recycle: every entry point against forward mode, the dense backward or the true rate."""
from plants import *; import time
print(aquakin.__file__); T=31.5; te=jnp.array([30.8,T]); W=["asm1.muH","asm1.bH"]
def tr(l,f):
    t=time.time()
    try: print(l,f(),"%.0fs"%(time.time()-t),flush=True)
    except Exception as e: print(l,type(e).__name__,str(e)[:300].replace("\n"," "),flush=True)
for n,u,s in (("storage","late","XB_H"),("clarifier_loop","t0","XB_H")):
    mk=lambda:P[n]()[0]; out=lambda z:z.C_named(u,s); print("==",n)
    ds=lambda **k:np.asarray(mk().dynamic_sensitivity(output_fn=out,t_span=(0,T),t_eval=te,wrt=W,rtol=1e-7,**k)).tolist()
    tr("dynamic_sensitivity GOT  ",ds); tr("dynamic_sensitivity RIGHT forward",lambda:ds(mode="forward"))
    def adj(c="auto"):
        p=mk(); r=p.adjoint_trajectory((u,s),(0,T),jnp.asarray([0.,30.8,T]),rtol=1e-7,integrator=IntegratorConfig(colored_jacobian=c)) if c!="auto" else p.adjoint_trajectory((u,s),(0,T),jnp.asarray([0.,30.8,T]),rtol=1e-7); return np.asarray(r.params_grad).ravel()[[p.parameter_index(k) for k in W]].tolist()
    tr("adjoint_trajectory",adj)
    if n=="storage":
        def cal(c):
            p=mk(); v=p.default_parameters(); i=[p.parameter_index(k) for k in W]; tt=np.linspace(30.4,T,6); tv=v.at[i[0]].multiply(1.15).at[i[1]].multiply(.9); ob=np.asarray(p.solve((0,T),tt,params=tv,rtol=1e-8).C_named(u,s))
            r=p.calibrate(ob,tt,W,target=u,observed_channels=[s],t_span=(0,T),integrator=IntegratorConfig(colored_jacobian=c)); q=np.asarray(r.params); return dict(fitted_over_true=[float(q[k]/tv[k]) for k in i],loss=float(r.loss),converged=r.converged)
        tr("calibrate default",lambda:cal("auto"))
