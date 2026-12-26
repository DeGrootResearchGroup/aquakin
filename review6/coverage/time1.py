from models import *
import time, numpy as np
m=load(DECAY); r=aquakin.BatchReactor(m, aquakin.SpatialConditions.uniform(1,T=293.15)); 
t=np.linspace(1,8,8); y=10*np.exp(-.3*t); rng=np.random.default_rng(0)
from aquakin import *
for opt in ("lbfgsb","gauss_newton"):
  for lap in ("fd","gauss_newton"):
    for i in range(3):
        t0=time.time(); f=calibrate(r,[10.,0],y+.5*rng.standard_normal(8),t,["r1.k"],transforms={"r1.k":"positive_log"},observed_species=["A"],loss="nll",sigma=.5,optimizer=OptimizerConfig(method=opt),laplace=LaplaceConfig(method=lap)); print(opt,lap,round(time.time()-t0,2),f.params_named,f.params_named_std,f.intervals())
