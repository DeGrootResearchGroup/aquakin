"""Finding 2 by hand on one RHS call: an empty settler fed Q*C must gain Q*C/(A*h) in the layer feed_layer, and nowhere else."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
from aquakin.plant.streams import Stream
m=tiny(0.,0.); C=m.concentrations({"X":3000.}) if hasattr(m,"concentrations") else None
C=np.zeros(m.n_species); C[2]=3000.
mk=lambda **k: TakacsClarifier("cl",m,area=100.,height=4.,underflow_Q=500.,particulate_species=["X","XI"],**k)
P=lambda u: jnp.asarray(u._setpoint_vector()) if hasattr(u,"_setpoint_vector") else None
def rhs(u,s):
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_influent("in",InfluentSeries.constant(m,{"X":3000.},Q=1000.),to="cl.inlet")
    return p, np.asarray(p._rhs(0.0,s,p.default_parameters())) if hasattr(p,"_rhs") else None
s0=jnp.zeros(len(mk().initial_state()))
def grow(p):  # layer gains over a very short solve
    r=p.solve((0.,1e-6),t_eval=jnp.array([0.,1e-6]),y0=s0); return (np.asarray(r.state)[-1]/1e-6).reshape(10,-1)[:,0]
def plant(u):
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_influent("in",InfluentSeries.constant(m,{"X":3000.},Q=1000.),to="cl.inlet"); return p
hand=1000*3000/(100*.4)
u=mk(); p=plant(u); print("built 5",grow(p).round(0),"hand",hand,"in layer 5")
u.feed_layer=2; print("edited to 2",grow(p).round(0),"hand in layer 2"); print(" spec writes",p.to_spec()["units"]["cl"].get("feed_layer"))
u.feed_layer=99
try: grow(p); print("feed_layer=99 accepted silently (constructor refuses)")
except Exception as e: print("99:",type(e).__name__,e)
# other settings: long solve edited versus separately constructed
def eff(p): 
    r=p.solve((0.,20.),t_eval=jnp.array([0.,20.])); return float(np.asarray(p.stream(r,"cl.overflow").C)[-1,2])
from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS as D
print("defaults",eff(plant(mk(tss_factors={"X":.75,"XI":.75}))))
for k,v,b in (("feed_layer",2,{}),("tss_factors",{"X":1.5,"XI":1.5},{"tss_factors":{"X":.75,"XI":.75}}),("settling_params",dict(D,X_threshold=50.),{"interface_flux":"takacs"}),("settling_params",dict(D,X_threshold=1.),{"interface_flux":"takacs"}),("settling_params",dict(D,v0=200.),{}),):
    q=plant(mk(**b)); a0=eff(q); setattr(q.units["cl"],k,v); print(k,v if not isinstance(v,dict) else "","before",a0,"edited",eff(q),"built so",eff(plant(mk(**{**b,k:v}))))
