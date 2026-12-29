exec(open("2101/c.py").read().split("# derivatives of")[0])
import inspect
N=[0,0]; old=diffrax.diffeqsolve
def wrap(*a,**k):
  r=old(*a,**k)
  try: jax.debug.callback(lambda x,y:N.__setitem__(slice(None),[N[0]+int(np.max(x)),N[1]+int(np.max(y))]),r.stats["num_accepted_steps"],r.stats["num_rejected_steps"])
  except Exception: pass
  return r
diffrax.diffeqsolve=wrap
IC=aquakin.IntegratorConfig; print([f for f in inspect.signature(IC).parameters])
p=mk("100*step(t-5)",HydraulicDelayUnit("d",m,tau=.5)); y0=p.initial_state()
for n in (3,8,12,16,25): 
  T(f"budget {n}",lambda:p.solve((0.,8.),t_eval=jnp.array([8.]),y0=y0,integrator=IC(max_steps=n)).state.shape); T(f"budget {n} fast",lambda:p.solve((0.,8.),t_eval=jnp.array([8.]),y0=y0,integrator=IC(max_steps=n),forward_fast=True).state.shape)
def ev():
  E=aquakin.Event
  o=[]
  for at in ([5.],[5.-3e-14],[5.+3e-14],[4.,5.,6.]):
    s=p.solve((0.,8.),t_eval=jnp.array([5.,8.]),y0=y0,events=[E(at_times=at)]); o.append("%.0e"%abs(float(s.stream("d.out").Q[-1])-100*(1-np.exp(-6.))))
  return o
T("events at the switch",ev)
from aquakin.plant.bsm import build_bsm1
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def bsm(Q,T_,**k):
  p=build_bsm1(m,use_takacs=False); p.add_influent("feed",InfluentExpression(model=m,Q=Q,C={k:v for k,v in F.items()}) if 0 else m.influent(F,Q=18446.)); return p
def plug(expr,T_=10.,n=0,kla="240*step(0.5-mod(t,0.1)*10)"):
  p=Plant("p",time_unit="d"); p.add_unit(SetpointSplitter("pump",m,{"on":expr},remainder_port="out")); p.add_unit(CSTRUnit("a",m,1000.,["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.))); p.add_unit(IdealClarifier("c",m,underflow_Q=400.)); p.add_unit(MixerUnit("x",input_port_names=["f","r"],model=m)); p.add_influent("feed",m.influent(F,Q=3000.),to="pump"); p.connect("pump.on","x.f"); p.connect("x.out","a.in"); p.connect("a.out","c.inlet"); p.connect("c.underflow","x.r"); return p
for e in ("1000","1000+1000*step(t-3)","2000*step(mod(t,0.5)-0.25)","2000*step(mod(t,0.02)-0.01)","1e6*step(t-3)-1e6*step(t-3.001)"):
  for k,v in {"o3":{},"o5":dict(integrator=IC(order=5)),"loose":dict(rtol=1e-4,atol=1e-3),"fast":dict(forward_fast=True)}.items():
    def g():
      q=plug(e); y=q.initial_state(); q.solve((0.,.01),t_eval=jnp.array([.01]),y0=y,**v); N[:]=[0,0]; t=time.time(); s=np.asarray(q.solve((0.,10.),t_eval=jnp.array([10.]),y0=y,**v).state)[-1]; jax.effects_barrier(); n=list(N); r=np.asarray(q.solve((0.,10.),t_eval=jnp.array([10.]),y0=y,rtol=1e-9).state)[-1]; return f"steps {n} err {np.max(np.abs(s-r)/(np.abs(r)+1e-3*np.max(np.abs(r)))):.0e}"
    T(f"sludge plant {e} {k}",g)
