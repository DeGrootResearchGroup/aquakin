import warnings, inspect, numpy as np, jax.numpy as jnp, aquakin, time
warnings.simplefilter("ignore")
from aquakin.plant import bsm
from aquakin.plant.bsm import *
from aquakin.plant.bsm import build_bsm1
import aquakin.plant.bsm.bsm1 as b1, aquakin.plant.bsm.bsm2 as b2
from aquakin.plant.bsm.evaluation import evaluate_bsm2
inf=b2.bsm2_constant_influent
p=b2.build_bsm2(bypass=b2.InfluentBypass(15000.))
f=inf(p.units["tank1"].model)
p.add_influent("feed",f,to=p.influent_endpoint)
s=p.solve((0.,1.),t_eval=jnp.linspace(0,1,25))
for port in (None,"settler.overflow"):
  e=evaluate_bsm2(p,s,effluent_port=port); print(port,{k:round(float(v),3) for k,v in vars(e).items() if np.ndim(v)==0 and isinstance(v,(float,int)) or hasattr(v,"dtype") and np.ndim(v)==0},flush=True)
  print(getattr(e,"effluent_averages",None))
