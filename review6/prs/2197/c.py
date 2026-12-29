exec(open("2197/a.py").read().split('if __name__')[0])
truth={"s.a":.75,"s.b":.1}
p=mk(); y0=jnp.zeros(p.initial_state().shape); us=["sta","stb"]; O=[(u+".out","A") for u in us]
y1=p.state_from_named({"sta":{"A":.4}},base=y0); sol=p.solve((0.,10.),t_eval=T,params=p.parameter_values(truth),y0=y1); D=np.stack([np.asarray(sol.C_named(u,"A")) for u in us],1)
def go(tag,**k):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: f=p.calibrate(D,T,["s.a","s.b"],t_span=(0.,10.),y0=y0,observables=O,**k)
    except Exception as e: return print(tag,"RAISES",type(e).__name__,str(e)[:250],flush=True)
  print(tag,{n:round(float(f.params[p.parameter_index(n)]),4) for n in ("s.a","s.b")},"loss",float(f.loss),"it",getattr(f,"n_iterations",None),getattr(f,"free_ic",getattr(f,"ic_named",None)),[str(x.message)[:90] for x in w if "calibrate" in str(x.message)],flush=True); return f
seen=[]
from aquakin.integrate.calibration.config import FreeICConfig
for me in ("lbfgsb","gauss_newton"): go("free_ic "+me,free_ic=FreeICConfig([("sta","A")]),optimizer=aquakin.OptimizerConfig(method=me))
D=np.stack([np.asarray(p.solve((0.,10.),t_eval=T,params=p.parameter_values(truth),y0=y0).C_named(u,"A")) for u in us],1)
go("n_starts 3",optimizer=aquakin.OptimizerConfig(n_starts=3))
go("two datasets")if 0 else None
from aquakin.plant import plant_profile_likelihood
D2=D+.01*np.random.default_rng(1).normal(size=D.shape)
with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter("always")
  try:
    q=plant_profile_likelihood(p,D2,T,["s.a","s.b"],profile_param="s.a",grid=np.linspace(.66,.86,9),t_span=(0.,10.),y0=y0,observables=O)
    print("profile",q.ci if hasattr(q,"ci") else q,[str(x.message)[:120] for x in w]); print(np.asarray(getattr(q,"profile_loss",getattr(q,"nll",[]))))
  except Exception as e: print("profile",type(e).__name__,str(e)[:300])
