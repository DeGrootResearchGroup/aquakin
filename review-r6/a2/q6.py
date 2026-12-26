from q5 import *
print("=======q6")
for u in ("deg C","oC","degree C","Celsius","deg. C","°C ","degF","-","kelvin","deg K","℃","Kelvins"):
    P(f"T units {u!r}, arrhenius",lambda: dc(load(b(rate="arrhenius(k,50000)*[A]",cond=f"  - {{name: T, units: '{u}', default: 20.0}}"))[0])[0])
print("exact at 20 C",-2*4*math.exp(-50000/8.314462618/293.15))
def plu(u,T):
    m,_=load(b(rate="arrhenius(k,50000)*[A]",cond=f"  - {{name: T, units: '{u}', default: 20.0}}"))
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"T":T})); p.add_influent("f",m.influent({"A":4.},Q=100.,T=303.15),to="t.in"); 
    y=p.initial_state(); return np.asarray(p.derivative(y,p.default_parameters(),t=0.))
print("exact 30C", -8*math.exp(-50000/8.314462618/303.15))
P("plant deg C",lambda:plu("deg C",20.)); P("plant degC",lambda:plu("degC",20.))
# expression using {T} raw - other temperature names with different scales
P("raw {T} exp",lambda: dc(load(b(rate="k*1.07**({T}-20)*[A]",cond="  - {name: T, units: K, default: 293.15}"))[0]))
P("Temp cond, degC, correction 293.15",lambda: dc(load(b(rate="kt*[A]",par="  kt: {value: 1.0, units: 1/d, temperature: {theta: 1.07, ref_T: 293.15, condition: Temp}}",cond="  - {name: Temp, units: degC, default: 20.0}"))[0]))
P("2 temps: T K and T_b degC",lambda: dc(load(b(rate="kt*[A]*arrhenius(1,0)",par="  kt: {value: 1.0, units: 1/d, temperature: {theta: 1.07, ref_T: 10, condition: Tb}}",cond="  - {name: Tb, units: degC, default: 20.0}\n  - {name: T, units: K, default: 283.15}"))[0])); print(4*1.07**10)
def pl2():
    m,_=load(b(rate="kt*[A]",par="  kt: {value: 1.0, units: 1/d, temperature: {theta: 1.07, ref_T: 20, condition: Temp}}",cond="  - {name: Temp, units: degC, default: 20.0}"))
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"],conditions={"Temp":20.})); p.add_influent("f",m.influent({"A":4.},Q=100.,T=303.15),to="t.in"); 
    y=p.initial_state(); return np.asarray(p.derivative(y,p.default_parameters(),t=0.))
P("plant with a condition named Temp, inflow 30 C",pl2); print("if follows",4*1.07**10,"if not 4")
# spatial varying conditions
m,_=load(b(rate="arrhenius(k,50000)*[A]"))
from aquakin import SpatialConditions
sc=SpatialConditions(fields={"T":jnp.linspace(283.15,303.15,11)})
P("batch given varying cond",lambda: aquakin.BatchReactor(m,sc).solve(C,t_span=(0,.1)).C[-1])
m5,_=load(b(rate="k*{T}/300*[A]"))
sc=SpatialConditions(fields={"T":jnp.linspace(270.,330.,101)})
r=aquakin.PlugFlowReactor(m5,sc,n_points=101,length=1.0,velocity=1.0)
P("PFR ramp",lambda: float(r.solve(C).C[-1][0])); print("exact",4*math.exp(-2))
sc2=SpatialConditions(fields={"T":jnp.array([270.]*50+[330.]*51)})
P("PFR step",lambda: (np.asarray(aquakin.PlugFlowReactor(m5,sc2,n_points=101,length=1.0,velocity=1.0).solve(C).C[:,0])[[50,-1]])); print("exact",4*math.exp(-2*.9*.5),4*math.exp(-2*(.9*.495+1.1*.505)))
# parameters= dict etc
import inspect; print(inspect.signature(aquakin.BatchReactor.solve))
P("params dict",lambda: aquakin.BatchReactor(m5,m5.default_conditions()).solve(C,params={"k":1.},t_span=(0,.1)).C[-1])
P("params wrong len",lambda: aquakin.BatchReactor(m5,m5.default_conditions()).solve(C,params=jnp.ones(2),t_span=(0,.1)).C[-1])
