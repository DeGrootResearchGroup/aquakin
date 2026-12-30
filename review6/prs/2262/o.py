exec(open("2262/n.py").read().split('p=dig(); y=')[0])
warnings.simplefilter("ignore")
# continuation from a hard point, sweeps along wastage, and the washout warning
from aquakin.plant.bsm import build_bsm1,build_bsm1_closed_loop
D=lambda a,b:float(np.max(np.abs(np.asarray(a)-np.asarray(b))/(np.abs(np.asarray(b))+1e-6)))
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
p=build_bsm1(asm); p.add_influent("feed",asm.influent(F,Q=18446.)); n=[x for x in p.parameter_names() if x.endswith("muA")][0]; P0=p.default_parameters(); i=p.parameter_index(n); y0=p.initial_state()
import inspect; print([k for k in inspect.signature(p.steady_state).parameters])
for v in (.5,.4,.3,.25,.22,.2,.15,.1):
  t=time.time(); 
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); r=p.steady_state(params=P0.at[i].set(v))
  e=p.solve((0.,3000.),y0=y0,params=P0.at[i].set(v),t_eval=np.array([1500.,3000.])).state; print(f"muA {v}: {r.method} conv {r.converged} its {r.iterations} {time.time()-t:.1f}s XB_A",float(p.named_state(r.state)["tank5"]["XB_A"]),"in time",float(p.named_state(e[0])["tank5"]["XB_A"]),float(p.named_state(e[1])["tank5"]["XB_A"]),[str(x.message)[:90] for x in w],flush=True)
from aquakin.integrate.steady import continuation_solve,arclength_continuation_solve
f=lambda y,q:p.derivative(y,params=q) if 0 else None
