"""BSM2 with an influent bypass: BOD and EQI of the combined effluent by its port, by a registered name for the same stream, and through a unit after it. RIGHT: all three the same as the default."""
import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax.numpy as jnp
from aquakin.plant import *; import aquakin.plant.bsm as B, aquakin.plant.bsm.bsm2 as b2, inspect
a,d=B.bsm2_asm1_model(),aquakin.load_model('adm1')
sig=inspect.signature(b2.build_bsm2); k=[x for x in sig.parameters if 'bypass' in x]; print(k)
p=b2.build_bsm2(asm1_model=a,adm1_model=d,**{"bypass":b2.InfluentBypass(threshold=10000.)}); p.add_influent('feed',B.bsm2_constant_influent(a)); 
p.register_stream('final','effluent_mix.out'); p.register_stream('treated','settler.overflow')
y=p.initial_state(); s=PlantSolution(t=jnp.array([0.,1.]),state=jnp.stack([y,y]),plant=p,params=p.default_parameters())
for e in (None,"effluent",'effluent_mix.out','final','settler.overflow','treated','bypass_split.bypass'):
    try: ev=B.evaluate_bsm2(p,s,effluent_port=e); print(os.environ['TREE'],e,'BOD',round(float(ev.effluent['BOD']),3),'EQI',round(float(ev.eqi),1),flush=True)
    except Exception as x: print(os.environ['TREE'],e,type(x).__name__,str(x)[:200],flush=True)
