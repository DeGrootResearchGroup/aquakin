"""A volume, a kLa and a clarifier's underflow edited after a solve: the next solve must equal a plant built with them."""
import warnings; warnings.simplefilter("ignore")
import jax.numpy as jnp, aquakin
from aquakin.plant import *
A=aquakin.load_model("asm1")
def P(V=1000.,k=100.,u=100.):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",A,volume=V,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=k)))
    p.add_unit(IdealClarifier("cl",A,underflow_Q=u)); p.connect("tank.out","cl.inlet")
    p.add_influent("f",InfluentSeries.constant(A,Q=300.,SS=60.,SNH=30.,XS=100.,XB_A=1.,SALK=7.),to="tank.in"); return p
def out(p):
    s=p.solve(t_span=(0.,2.)); return [float(s.stream("cl.underflow").C_named(x)[-1]) for x in ("SNH","XB_H","SO")]
p=P(); print("start",out(p))
p.units["tank"].volume=400.; print("volume",out(p),"built",out(P(V=400.)))
p.units["tank"].aeration=Aeration(kla=20.); print("kla",out(p),"built",out(P(V=400.,k=20.)))
p.units["cl"].underflow_Q=50.; print("flow",out(p),"built",out(P(V=400.,k=20.,u=50.)))
