"""Two rates of very different size, fit in min on a model per s; band = analytic at own params, spread vs linear theory."""
import warnings,tempfile,numpy as np,aquakin,jax.numpy as jnp
from pathlib import Path
warnings.simplefilter('ignore'); print(aquakin.__file__); d=Path(tempfile.mkdtemp())
(d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 10.0},{name: B, units: g/m3, default_concentration: 1.0e+6}]
parameters: {k: {value: 1.0e-3, units: 1/s}, z: {value: 1.0e+3, units: g/m3/s}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1}},{name: q, rate: "z", stoichiometry: {B: 1}}]
''')
m=aquakin.load_model_from_file(d/'m.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); C0=m.default_concentrations(); t=np.array([5.,10.,20.,30.])
y=np.c_[10*np.exp(-1e-3*60*t),1e6+1e3*60*t]
f=aquakin.calibrate(r,C0,y,t,['k','z'],loss='nll',sigma=[.05,5e3],laplace=True,time_unit='min',transforms={'k':'none','z':'none'},optimizer=aquakin.OptimizerConfig(bounds={'k':(1e-4,1e-2),'z':(1e2,1e4)}))
b=f.predictive_band(r,C0,t,n_draw=2000,percentiles=(15.865,84.135)); k,z=(float(f.params_named[n]) for n in f.params_named)
s=dict(f.params_named_std); print('fit',k,z,s)
print('A half width',(b.hi-b.lo)[:,0]/2,'RIGHT',10*60*t*np.exp(-k*60*t)*list(s.values())[0]); print('B half width',(b.hi-b.lo)[:,1]/2,'RIGHT',60*t*list(s.values())[1])
print('median A',b.median[:,0],'RIGHT',10*np.exp(-k*60*t))
