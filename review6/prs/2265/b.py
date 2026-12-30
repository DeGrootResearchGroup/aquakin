# which states of each unit kind the plant's check passes over; then false alarms on plants and models
exec(open("2265/a.py").read().split("def model(")[0]); sys.path.insert(0,".")
from aquakin.plant import *; from aquakin.plant import Plant; from aquakin.plant.bsm import *
from aquakin.plant.negative_check import check_plant_states,SolveStart
from aquakin.plant.a2o import build_a2o,a2o_influent,a2o_warm_start
a1=bsm2_asm1_model(); ad=aquakin.load_model("adm1"); F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def bs2(): p=build_bsm2(a1,ad,do_control=False); p.add_influent("feed",bsm2_constant_influent(a1)); return p,p._coerce_params(bsm2_parameters(a1,ad)),bsm2_warm_start(p)
def bs1(n="asm1",f=build_bsm1): m=aquakin.load_model(n); p=f(m); p.add_influent("feed",m.influent({k:v for k,v in F.items() if k in m.species},Q=18446.)); return p,p.default_parameters(),p.initial_state()
def a2(): m=aquakin.load_model("asm2d"); p=build_a2o(m); p.add_influent("feed",a2o_influent(m)); return p,p.default_parameters(),a2o_warm_start(p)
for name,mkp in (("bsm2",bs2),("bsm1 loop",lambda:bs1("asm1",build_bsm1_closed_loop)),("a2o",a2)):
  p,q,y=mkp(); y=np.abs(np.asarray(y))+1e-9; miss={}
  for u in p._unit_order:
    at,size=p._state_layout[u]
    for k in range(size):
      z=y.copy(); z[at+k]=-10*max(1.,y[at+k]); _,n=run("",lambda:check_plant_states(p,"x",np.stack([y,z]),SolveStart(y,1e-6,1e-6)),0)
      if not n: miss.setdefault(type(p.units[u]).__name__+" "+(getattr(getattr(p.units[u],"model",None),"name","") or ""),set()).add(p.units[u].state_layout().entries[k].name if hasattr(p.units[u],"state_layout") else k)
  print(name,"passed over:",{k:sorted(v)[:14] for k,v in miss.items()},flush=True)
for name,mkp in (("bsm1",bs1),("bsm1 loop",lambda:bs1("asm1",build_bsm1_closed_loop)),("bsm1 n2o",lambda:bs1("asmn_n2o",build_bsm1_closed_loop)),("bsm2",bs2),("a2o",a2)):
  p,q,y=mkp()
  for T in (.02,.3,5.):
    for tag,y0 in (("usual",y),("own initial",p.initial_state())): run(f"{name} {tag} {T} d",lambda:p.solve((0.,T),t_eval=np.array([T]),y0=y0,params=q))
  run(f"{name} forward_fast",lambda:p.solve((0.,2.),t_eval=np.array([2.]),y0=y,params=q,integrator=aquakin.IntegratorConfig(colored_jacobian=True)))
