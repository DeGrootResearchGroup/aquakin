"""A StorageTank that fills during the run: derivatives with respect to its release flow and its size are wrong.

Tank of 50 m3 starting at 25 m3, fed 10, releasing q=7: it reaches its full level 0.9*50 = 45 at
t_f = 20/(10-q) = 6.67 and holds it there. So at t=10: V = 0.9*Vmax, dV/dq = 0, dV/dVmax = 0.9;
bypassed volume = 10*(10-t_f), d/dq = -10*20/(10-q)^2 = -22.22. (closed form; FD of the solve agrees)
"""

from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import Plant, StorageTank, plant_fisher_information
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
pl=Plant("p",time_unit="s")
pl.add_unit(StorageTank("store",m,volume=50.0,output_flow=7.0,size_parameters=True))
pl.add_influent("feed",m.influent({"A":1.0},Q=10.0),to="store.in")
V=lambda s: s.state[-1:, -1]
n=["store.output_flow","store.volume"]
p=pl.default_parameters()
ts=dict(t_span=(0.,10.))
def fd(i,h): 
    f=lambda d: float(V(pl.solve((0.,10.),params=p.at[i].add(d),rtol=1e-9))[0]); return (f(h)-f(-h))/2/h
print("V(10) =",float(V(pl.solve((0.,10.)))[0]))
print("RIGHT dV/d[release, volume] = [0, 0.9];  FD:",[fd(pl.parameter_index(k),h) for k,h in zip(n,(.01,.01))])
for mode in("forward","reverse"): print("GOT  ",mode,np.asarray(pl.dynamic_sensitivity(output_fn=V,wrt=n,mode=mode,**ts)))
