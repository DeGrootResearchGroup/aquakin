"""Constant feed; the aeration or a pump follows a schedule. Four asm1 tanks, gradient of SNH in tank 4 at 12 d, default against dense, as c2."""
import sys, c2_inputs as m, aquakin, numpy as np
from aquakin.plant import ExpressionController, SetpointSplitter, MixerUnit
a=m.a; F=lambda t,q:aquakin.InfluentSeries(t=np.array(t,float),Q=np.array(q,float),C=np.array([m.c(m.F0)]*len(t)),model=a)
def build(case):
    p=aquakin.Plant("p",time_unit="d"); kind,law=CASES[case]
    if kind=="kla": p.add_unit(ExpressionController("sched",signal_name="kla_all",law=law))
    if kind=="pump": p.add_unit(MixerUnit("mix",model=a,input_port_names=["f","r"]))
    for i in range(4):
        p.add_unit(aquakin.CSTRUnit(f"t{i}",a,volume=300.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla_signal="kla_all") if kind=="kla" else aquakin.Aeration(kla=120.)))
    if kind=="feed": p.add_influent("f",law(),to="t0.in")
    elif kind=="pump": p.add_unit(SetpointSplitter("sp",a,{"r":law},remainder_port="out")); p.add_influent("f",F([0,60],[1000,1000]),to="mix.f"); p.connect("mix","t0"); p.connect("t3","sp"); p.connect("sp.r","mix.r")
    else: p.add_influent("f",F([0,60],[1000,1000]),to="t0.in")
    for i in range(3): p.connect(f"t{i}",f"t{i+1}")
    return p
CASES={"kla_ramp10":("kla","120 - 80*clip(t-10,0,1)"),"kla_step10":("kla","120 - 80*step(t-10)"),"kla_ramp2":("kla","120 - 80*clip(t-2,0,1)"),
 "pump_ramp10":("pump","500 + 1500*clip(t-10,0,1)"),"pump_step10":("pump","500 + 1500*step(t-10)"),
 "feed_flow_15min_step10":("feed",lambda:F([0,10,10+1/96,60],[1000,1000,1500,1500])),"feed_flow_ramp2":("feed",lambda:F([0,2,3,60],[1000,1000,1500,1500]))}
s=open("c2_inputs.py").read().split('if __name__')[1].replace("T=8.","T=11.5").replace("p=build(case)","p=build(case)")
import warnings, jax, jax.numpy as jnp
from aquakin import IntegratorConfig
exec("if __name__"+s)
