import warnings,numpy as np,jax.numpy as jnp,aquakin
from aquakin.plant import InfluentSeries
from aquakin.plant.bsm import build_bsm1
m=aquakin.load_model("asm1"); S=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def mk(T,**k): p=build_bsm1(m,use_takacs=False); p.add_influent("feed",m.influent(S,Q=18446.,T=T,**k)); return p
def n(tag,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=type(e).__name__+" "+str(e)[:150]
    w=[str(x.message) for x in W if issubclass(x.category,aquakin.ParameterSetWarning)]; print(tag,"| temperature warnings",len(w),"|",(w[0][:330] if w else ""),"|",r,flush=True)
p=mk(288.15); te=jnp.array([.05,.1]); y0=p.initial_state()
n("solve at 15 C",lambda:p.solve((0,.1),t_eval=te).state.shape)
s=p.solve((0,.1),t_eval=te); ob=jnp.stack([p.stream(s,"effluent").C_named("SNH")],1)
n("calibrate at 15 C",lambda:mk(288.15).calibrate(ob,te,["asm1.muA"],observables=[("effluent",["SNH"])],t_span=(0.,.1),y0=y0,optimizer=aquakin.OptimizerConfig(max_iter=2)).params_named["asm1.muA"])
OP=aquakin.OptimizerConfig(max_iter=2); O=dict(observables=[("effluent",["SNH"])],t_span=(0.,.1),y0=y0)
n("calibrate, feed without T",lambda:mk(None).calibrate(ob,te,["asm1.muA"],optimizer=OP,**O).params_named["asm1.muA"])
n("calibrate laplace nll",lambda:mk(288.15).calibrate(ob,te,["asm1.muA"],optimizer=OP,loss="nll",sigma=.1,laplace=True,**O).params_named["asm1.muA"])
n("calibrate, 3 starts",lambda:mk(288.15).calibrate(ob,te,["asm1.muA"],optimizer=aquakin.OptimizerConfig(max_iter=2,n_starts=3),**O).params_named["asm1.muA"])
n("calibrate, textbook params",lambda:mk(288.15).calibrate(ob,te,["asm1.muA"],optimizer=OP,params=m.default_parameters(),**O).params_named["asm1.muA"])
n("solve_sensitivity",lambda:mk(288.15).solve_sensitivity(None,["asm1.muA"],t_span=(0.,.1),t_eval=te) and None)
P=aquakin.plant
n("Fisher forward",lambda:P.plant_fisher_information(mk(288.15),[("effluent",["SNH"])],te,["asm1.muA"],sigma=.1,t_span=(0.,.1),y0=y0) and None)
