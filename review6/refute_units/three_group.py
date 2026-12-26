"""Finding 3 with ordinary calls: Plant.set_temperature, a zone's volume / aeration, then to_spec -> from_spec. Compare parameters and conditions of each member."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
import aquakin.plant as ap
m=aquakin.load_model("asm1")
p=Plant("p",time_unit="d")
p.add_unit(ap.ActivatedSludgeTank("basin",m,zones=[ap.TankZone("anox",500.),ap.TankZone("aer",1000.,aerated=True,kla=100.)],conditions={"T":293.15},internal_recycle=2000.))
p.add_influent("in",InfluentSeries.constant(m,dict(SS=60.,XS=150.,SNH=30.,XB_H=30.,XB_A=1.,SALK=7.),Q=1000.),to="basin.in")
def info(p): return {n:(getattr(u,"volume",None),dict(getattr(u,"conditions",{})),getattr(getattr(u,"aeration",None),"kla",None),getattr(u,"output_port_flows",None)) for n,u in p.units.items()}
def nh(p): 
    r=p.steady_state(); return r.converged, float(p.states_by_unit(r.state)["basin_aer"][m.species_index["SNH"]])
rt=lambda p:Plant.from_spec(p.to_spec())
print("before",nh(p),"reloaded",nh(rt(p)))
p.set_temperature(10.); print("set_temperature 10 C:",nh(p),"reloaded",nh(rt(p)),info(rt(p))["basin_aer"][1])
print("spec conditions", p.to_spec()["units"]["basin"]["conditions"])
p.set_temperature(20.); p.units["basin_aer"].aeration=aquakin.Aeration(kla=5.); print("zone kla 5:",nh(p),"reloaded",nh(rt(p)))
p.units["basin_aer"].aeration=aquakin.Aeration(kla=100.); p.units["basin_recycle"].output_port_flows["internal_recycle"]=9000.; print("pump 9000",info(p)["basin_recycle"],info(rt(p))["basin_recycle"])
