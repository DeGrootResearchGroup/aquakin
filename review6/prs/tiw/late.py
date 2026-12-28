import warnings, os, numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin.plant import *
import aquakin.plant.bsm.bsm2 as b2
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.influent import InfluentSeries
def W(name,f):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=f()
    except Exception as e: r=None; print("  EXC",name,type(e).__name__,str(e)[:200])
  print("##",name,[(x.category.__name__,os.path.basename(x.filename),x.lineno) for x in w],flush=True); return r
a=aquakin.load_model("adm1"); m3=aquakin.load_model("asm3"); m=aquakin.load_model("asm1")
def dig(T,**k):
  p=Plant("d",time_unit="d"); p.add_unit(ADM1DigesterUnit("dig",a,volume=3400.,input_port_names=["in"],conditions={"T":T})); p.add_influent("f",a.influent(Q=170.),to="dig.in"); return p
t=jnp.array([.5,1.])
for T in (308.15,298.15):
  p=dig(T); P=p.default_parameters()
  W(f"solve {T}",lambda:p.solve((0.,1.),t_eval=t)); W("steady",p.steady_state)
  W("calibrate",lambda:p.calibrate(jnp.array([[1.5],[1.5]]),t,["adm1.k_m_ac"],observables=[("dig",["S_gas_ch4"])],optimizer=aquakin.OptimizerConfig(max_iter=2)))
  W("sensitivity",lambda:p.solve_sensitivity(P,["adm1.k_m_ac"],t_span=(0.,1.)))
  W("grad",lambda:jax.grad(lambda x:p.solve((0.,.5),params=P.at[0].set(x),t_eval=t[:1]).state[-1,0])(float(P[0])))
  W("jit",lambda:jax.jit(lambda x:p.solve((0.,.5),y0=p.initial_state()*x,params=P,t_eval=t[:1]).state[-1,0])(1.0))
  W("compiled",lambda:p.compile().solve((0.,1.),t_eval=t)); print(len(p.check().warnings))
W("peak at a step",lambda:(lambda q:q.add_influent("f",InfluentSeries(t=jnp.array([0.,1.,1.,2.]),Q=jnp.ones(4),C=m3.default_concentrations()[None]*0+jnp.array([[7. if (s=="SALK" and i==1) else .001 for s in m3.species] for i in range(4)]),model=m3),to="t.in"))((lambda q:(q.add_unit(CSTRUnit("t",m3,volume=100.,input_port_names=["in"],conditions={"T":293.15})),q)[1])(Plant("q",time_unit="d"))))
feed={"SI":30.,"SS":69.5,"XS":202.32,"XB_H":28.,"SNH":31.56,"SALK":7.}
q=build_bsm1(); mm=q.units["tank1"].model; q.add_influent("f",mm.influent(feed,Q=18446.),to=q.influent_endpoint)
W("bsm1 plain",lambda:q.solve((0.,.2),t_eval=jnp.array([.2]))); print(q.check().warnings); q.to_spec("tiw/new.yaml")
h=build_bsm1(); h.add_influent("f",h.units["tank1"].model.influent(feed,Q=18446.*24),to=h.influent_endpoint); print([x[:260] for x in h.check().warnings])
b=b2.build_bsm2(); b.add_influent("f",b2.bsm2_constant_influent(b.units["tank1"].model),to=b.influent_endpoint); W("bsm2",lambda:b.solve((0.,.1),t_eval=jnp.array([.1]))); print(b.check().warnings)
