import warnings, numpy as np, jax.numpy as jnp, aquakin, os, traceback
ROOT=os.path.dirname(os.path.dirname(aquakin.__file__))
simple=aquakin.load_model_from_file(ROOT+"/tests/fixtures/simple_model.yaml"); R=aquakin.BatchReactor(simple,simple.default_conditions())
asm=aquakin.load_model("asm1"); B=aquakin.BatchReactor(asm,asm.default_conditions()); C=asm.default_concentrations()
O=aquakin.OptimizerConfig
def go(tag,f,want):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=f(); out=f"conv={r.converged} n={r.n_iter} loss={r.loss:.4g} p={ {k:round(v,5) for k,v in r.params_named.items()} } msg={r.message[:60]}"
    except Exception as e: out="EXC "+type(e).__name__+" "+str(e)[:200]
  told=any("no observation responds" in str(x.message) for x in w)
  print(("ok  " if told==want else "*** "),tag,"told" if told else "quiet",out,[(os.path.basename(x.filename),x.lineno) for x in w if "no observation" in str(x.message)],flush=True)
t=jnp.array([1.,2.,4.,8.]); k=0.1; clean=np.exp(-k*np.asarray(t))
noise=np.array([.02,-.03,.01,.01]); d=(clean+noise)[:,None]
fit=lambda data,free=["A_to_B.k"],C0=[1.,0.],obs=["A"],T=t,**kw: aquakin.calibrate(R,jnp.array(C0),jnp.asarray(data),T,free,observed_species=obs,**{"laplace":False,**kw})

import time, aquakin.integrate.calibration.driver as D
org=D.nothing_responds
def timed(*a):
  t0=time.perf_counter(); r=org(*a); print("   check took %.3f s"%(time.perf_counter()-t0)); return r
D.nothing_responds=timed
go("ordinary",lambda:fit(d),False); go("ordinary again",lambda:fit(d),False)
T3=jnp.array([.5,1.,1.5,2.]); Y=np.asarray(B.solve(C,t_span=(0.,2.),t_eval=T3).C_named("SNH"))
free=["muA","muH","KS","bH","Y_H"]
for i in range(2): go("asm1, five free, model priors",lambda:aquakin.calibrate(B,C,jnp.asarray(Y*.9)[:,None],T3,free,observed_species=["SNH"],loss="nll",sigma=.5,laplace=False),False)
go("asm1 unresponsive",lambda:aquakin.calibrate(B,C,jnp.full((4,1),31.),T3,free,observed_species=["SI"],loss="nll",sigma=.5,laplace=False),True)
D.nothing_responds=org
# a switch time under a step
import tempfile
src=open(ROOT+"/tests/fixtures/simple_model.yaml").read().replace('"k * [A]"','"k * [A] * step(t - t_on)"').replace("    stoichiometry:","      t_on:\n        value: 3.0\n        units: \"s\"\n        bounds: [0.1, 7.0]\n    stoichiometry:").replace('bounds: [1.0e-3, 10.0]\n    stoich','bounds: [1.0e-3, 10.0]\n    stoich')
p=tempfile.mktemp(suffix=".yaml"); open(p,"w").write(src)
try:
  m=aquakin.load_model_from_file(p); rr=aquakin.BatchReactor(m,m.default_conditions())
  y=np.exp(-.1*np.maximum(np.asarray(t)-1.5,0))[:,None]
  go("switch time under step()",lambda:aquakin.calibrate(rr,jnp.array([1.,0.]),y,t,["A_to_B.t_on"],observed_species=["A"],laplace=False),True)
except Exception as e: print(type(e).__name__,str(e)[:300])
# pools at the mean, plant
from aquakin.plant import Plant,CSTRUnit
q=Plant("q",time_unit="d"); q.add_unit(CSTRUnit("tank",asm,volume=1000.,input_port_names=["in"],conditions={"T":293.15})); q.add_influent("f",asm.influent({"SI":30.,"SS":60.,"SNH":30.},Q=300.),to="tank.in")
go("plant, ordinary",lambda:q.calibrate(jnp.array([[30.],[28.],[25.]]),jnp.array([.5,1.,2.]),["asm1.muH"],observables=[("tank.out",["SNH"])]),False)
go("plant, two outputs, one responds",lambda:q.calibrate(jnp.array([[30.,25.],[28.,25.],[25.,25.]]),jnp.array([.5,1.,2.]),["asm1.muH"],observables=[("tank.out",["SNH","SI"])]),False)
go("plant, inert",lambda:q.calibrate(jnp.array([[25.],[25.],[25.]]),jnp.array([.5,1.,2.]),["asm1.muH"],observables=[("tank.out",["SI"])]),True)
