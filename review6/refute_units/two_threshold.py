"""Finding 2, X_threshold on one RHS: the takacs clarification flux is min(own, below) only where the layer below exceeds X_threshold."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS as D
m=tiny(0.,0.)
def mk(th): return TakacsClarifier("cl",m,area=100.,height=4.,underflow_Q=500.,particulate_species=["X","XI"],interface_flux="takacs",tss_factors={"X":1.,"XI":1.},settling_params=dict(D,X_threshold=th))
def d(u):
    p=Plant("p",time_unit="d"); p.add_unit(u) if u.name not in p.units else 0
    p.add_influent("in",InfluentSeries.constant(m,{"X":3000.},Q=1000.),to="cl.inlet"); return p
prof=np.array([9000,6000,4000,3000,2900,2900,1500,1500,300,20.])
def grow(p):
    y=np.zeros((10,2)); y[:,0]=prof; r=p.solve((0.,1e-7),t_eval=jnp.array([0.,1e-7]),y0=jnp.asarray(y.ravel())); return ((np.asarray(r.state)[-1]-y.ravel())/1e-7).reshape(10,-1)[:,0].round(0)
p=d(mk(3000.)); print("3000 built ",grow(p)); p.units["cl"].settling_params["X_threshold"]=50.; print("edited to 50",grow(p)); print("built 50    ",grow(d(mk(50.))))
v=lambda X:max(0,min(D["vmax"],D["v0"]*(np.exp(-D["rh"]*(X-D["fns"]*3000))-np.exp(-D["rp"]*(X-D["fns"]*3000)))))*X
print("hand: flux between layers 7(1500)->6(2900): threshold 3000 gives own",v(1500.),"; threshold 50 gives min",min(v(1500.),v(2900.)),"so layer 6 changes by",(min(v(1500.),v(2900.))-v(1500.))/.4)
