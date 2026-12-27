import warnings; warnings.simplefilter('ignore')
import aquakin as A,copy,pickle,json,yaml,dataclasses,numpy as np,jax.numpy as jnp
from aquakin.plant.cost import CostFactors,operating_cost
d=lambda f,**k:{n:p.default for n,p in operating_cost(energy_kwh_per_d=100.,sludge_kg_tss_per_d=10.,factors=f,**k).prices.items()}
print('none',d(None)); print('all',d(CostFactors()))
g=CostFactors(energy_price=.12,currency='CAD'); print('equal to default given',d(g))
for n,f in (('replace',dataclasses.replace(g,biogas_value=.2)),('copy',copy.deepcopy(g)),('pickle',pickle.loads(pickle.dumps(g))),('asdict round trip',CostFactors(**dataclasses.asdict(g))),('np',CostFactors(energy_price=np.float64(.1))),('jax',CostFactors(energy_price=jnp.asarray(.1))),('int',CostFactors(energy_price=1))): print(n,d(f,co2e_per_d=1.))
c=operating_cost(energy_kwh_per_d=100.,factors=g); print(repr(g)); print(c); print(json.dumps(dataclasses.asdict(c))[:300]); print(yaml.safe_dump(dataclasses.asdict(c))[:60]); hash(c); hash(g); print(g==CostFactors(currency='CAD'))
try: print(yaml.safe_dump(dataclasses.asdict(g)))
except Exception as e: print('yaml.safe_dump(asdict(CostFactors))',type(e).__name__,str(e)[:100])
try: print(yaml.safe_dump({'p':g.biogas_value}))
except Exception as e: print('yaml',type(e).__name__)
