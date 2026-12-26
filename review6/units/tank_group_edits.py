"""An ActivatedSludgeTank edited after it is on a plant: (a) a zone's unit, then to_spec; (b) the tank object, then solve.
Series of two first-order tanks A->B, k=2/d, Q=1000: RIGHT closed form A = A0/(1+k V1/Q)/(1+k V2/Q)."""
from common import *
m=tiny(k=2.0,kh=0.0)
def build(V2=500.,rec=None):
    p=Plant("p",time_unit="d")
    b=ap.ActivatedSludgeTank("basin",m,zones=[ap.TankZone("z1",500.),ap.TankZone("z2",V2)],conditions={"T":293.15},internal_recycle=rec)
    p.add_unit(b); p.add_influent("in",InfluentSeries.constant(m,{"A":100.},Q=1000.),to="basin.in"); return p,b
def A(p): return float(p.steady_state().state[p.state_names.index("basin_z2.A")] if False else p.states_by_unit(p.steady_state().state)["basin_z2"][0])
cf=lambda V2:100/(1+2*.5)/(1+2*V2/1000)
p,b=build(); print("built",A(p),"closed form",cf(500))
p.units["basin_z2"].volume=2000.; print("zone edited: solve",A(p),"RIGHT",cf(2000))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); sp=p.to_spec()
print("   warnings:",[str(x.message)[:100] for x in w]); print("   spec zones",sp["units"]["basin"]["zones"])
import tempfile
q=Plant.from_spec(sp,models={"tiny":m}) if "models" in __import__("inspect").signature(Plant.from_spec).parameters else Plant.from_spec(sp)
print("   reloaded spec GOT",A(q),"RIGHT",cf(2000))
p,b=build(); b.zones=(ap.TankZone("z1",500.),ap.TankZone("z2",2000.)); print("tank object edited: GOT",A(p),"RIGHT",cf(2000)); print(p.to_spec()["units"]["basin"]["zones"])
p,b=build(rec=1000.); a=A(p); b.internal_recycle=20000.; p2,_=build(rec=20000.); print("recycle edited: GOT",A(p),"RIGHT",A(p2),"(was",a,")")
