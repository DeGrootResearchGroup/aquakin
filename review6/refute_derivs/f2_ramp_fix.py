"""Finding 2 with a ramp over 1% of the tank just below full (same end states). RIGHT dV/d[release,volume]=[0,.9]. Also steady V (45)."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *; import aquakin.plant.storage as ST
def split(self,V,Q_in,params):
    Vm=self._size("volume",params); Qr=self._release_request(V,params); b=.01*Vm
    w=jnp.where(Q_in>Qr,jnp.clip((V-self.full_fraction*Vm+b)/b,0.,1.),0.)
    rel=ST.limited_release(V,self.empty_fraction*Vm-b,b,Qr,Q_in); return (1-w)*rel,w*Q_in,(1-w)*Q_in
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
for fix in (0,1):
    if fix: ST.StorageTank._flow_split=split
    pl=Plant("p",time_unit="s"); pl.add_unit(StorageTank("store",m,volume=50.,output_flow=7.,size_parameters=True)); pl.add_influent("feed",m.influent({"A":1.},Q=10.),to="store.in")
    V=lambda s:s.state[-1:,-1]; n=["store.output_flow","store.volume"]
    for T in (10.,20.):
        print("fix",fix,"T",T,"V",float(V(pl.solve((0.,T)))[0]),*[np.asarray(pl.dynamic_sensitivity(output_fn=V,wrt=n,mode=md,t_span=(0.,T))).round(4) for md in("forward","reverse")],flush=True)
    s=pl.steady_state(); print(" steady V",float(s.state[-1]),s.converged)
