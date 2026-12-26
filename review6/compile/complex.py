"""A closed-loop hourly plant (DO loop, feedback dose, pump on a signal, heat balance): compiled vs live vs built-that-way, before and after edits.
RIGHT after an edit: the plant built with the edited value."""
import warnings; warnings.simplefilter("ignore")
import sys; import numpy as np, jax, jax.numpy as jnp, aquakin, traceback
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression
from aquakin.integrate.events import Event
print(aquakin.__file__)
A=aquakin.load_model("asm1"); F=24.
def tank(n,V,aer=None,T=293.15): return CSTRUnit(name=n,model=A,volume=V,input_port_names=["in"],conditions={"T":T},aeration=aer)
def build(do=2.,kla=None,setp=1.,T=None,heat=True,Vb=1500.,pump=0.5,feedT=288.15,Qx=1.):
    p=Plant("p",time_unit="h")
    p.add_unit(MixerUnit("mix",["fresh","ras","ir"],A)); p.add_unit(DosingUnit("dose",reagent=Reagent.from_species(A,SS=400000.),setpoint=setp,measured_species="SNO",sensor="anox",gain=-1.0,flow_max=1.0))
    p.add_unit(tank("anox",1000.)); p.add_unit(tank("aer",Vb,Aeration(do_setpoint=do) if kla is None else Aeration(kla=kla)))
    p.add_unit(ExpressionController("pc",expression="100+20*[SNO]",signal_name="pump",model=A) if False else tank("post",200.))
    p.add_unit(SetpointSplitter("irs",A,{"ir":f"{1500*pump}*(1+0.3*sin(2*pi*t/24))"},"out"))
    p.add_unit(IdealClarifier("clar",A,underflow_Q=400.) if False else tank("x",50.))
    p.add_unit(SetpointSplitter("ws",A,{"ras":300.},"out"))
    for a,b in(("mix.out","dose"),("dose","anox"),("anox","aer"),("aer","post"),("post","irs"),("irs.ir","mix.ir"),("irs.out","x"),("x","ws"),("ws.ras","mix.ras")): p.connect(a,b)
    comp={"SS":70.,"XS":200.,"XB_H":30.,"XB_A":1.,"SNH":30.,"SND":7.,"XND":10.,"SALK":7.,"XI":50.,"SI":30.}
    p.add_influent("f",InfluentExpression(A,Q=f"{18000*Qx}*(1+0.3*sin(2*pi*t))",composition=comp,T=feedT),to="mix.fresh")
    if heat: p.set_temperature_model(HeatBalanceTemperature())
    if T: p.set_temperature(T)
    p.effluent_endpoint="ws.out"; return p
def R():
    import inspect; c=[m for m in dir(Reagent) if not m.startswith("_")]; print(c); raise SystemExit
te=jnp.linspace(0,6.,7)
def num(p,**k):
    s=p.solve((0.,6.),t_eval=te,**k); o=[np.asarray(s.state).ravel()]
    for e in("dose.out","irs.ir","ws.out"): z=p.stream(s,e); o+=[np.asarray(z.Q),np.asarray(z.C).ravel(),np.asarray(z.T)]
    for q in("COD","N"): b=p.mass_balance(s,components=(q,))[q]; o.append(np.array([b.inflow,b.outflow,b.accumulation]))
    try: o.append(np.array([p.evaluate(s).aeration_energy_kwh_d]) )
    except Exception as e: o.append(np.zeros(0)); num.err=repr(e)[:200]
    return np.concatenate(o)
def rel(a,b): return "shape" if a.shape!=b.shape else float(np.max(np.abs(a-b)/(np.abs(a)+1e-6*np.max(np.abs(a)))))
b0=num(build()); print("eval err",getattr(num,"err",None))
edits={
 "do_setpoint":(lambda p:setattr(p.units["aer"],"aeration",Aeration(do_setpoint=1.)),dict(do=1.)),
 "loop opened":(lambda p:setattr(p.units["aer"],"aeration",Aeration(kla=5.)),dict(kla=5.)),
 "dose setpoint":(lambda p:setattr(p.units["dose"],"setpoint",3.),dict(setp=3.)),
 "set_temperature":(lambda p:p.set_temperature(12.),dict(T=12.)),
 "volume":(lambda p:setattr(p.units["aer"],"volume",3000.),dict(Vb=3000.)),
 "heat model off":(lambda p:p.set_temperature_model(AlgebraicTemperature()),dict(heat=False)),
 "influent T":(lambda p:setattr(p.influents["f"],"T",283.15),dict(feedT=283.15)),
 "influent Q":(lambda p:setattr(p.influents["f"],"Q","750*1.5*(1+0.3*sin(2*pi*t/24))"),None),
}
for k,(f,kw) in edits.items():
    try:
        p=build(); c=p.compile(); c2=p.compile(); f(p); c0=num(c); r=num(p); d=num(p.compile()); w=num(build(**kw)) if kw else num(build(Qx=1.5))
        print(f"{k:16s} compiled-before {rel(b0,c0)} live-fresh {rel(w,r)} recompiled-fresh {rel(w,d)} moved {rel(b0,w)}",flush=True)
    except Exception as e: traceback.print_exc(limit=-3); print(k,"RAISES",str(e)[:200],flush=True)
p=build(); c=p.compile()
q={"tank":0}; names=[n for n in p.parameter_names() if not n.startswith("asm1")]; print(names)
