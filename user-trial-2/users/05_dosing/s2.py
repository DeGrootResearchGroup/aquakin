import aquakin, jax.numpy as jnp
from aquakin.plant import *
m=aquakin.load_model("asm2d")
d=dict(zip(m.parameters,map(float,m.default_parameters())))
for k in d:
    if k.startswith(('i','f','k','b','mu','q','KP','KMAX','KALK')): print(k,round(d[k],5),end='; ')
print()
for v,u in zip(m.species,getattr(m,'species_units',m.species)): print(v,u,end=' ')
print()
s=m.influent(dict(SF=75.,SA=20.,SI=25.,SNH4=30.,SPO4=4.,SALK=.0044,XI=50.,XS=100.,XH=10.),Q=2e4,T=291.15); print(s)
s2=m.influent(dict(SF=75.,SA=20.,SI=25.,SNH4=30.,SPO4=4.,SALK=.0044,XI=50.,XS=100.,XH=10.,XTSS=110),Q=2e4,T=291.15); print(s2)
C=jnp.ravel(s.C)
for f in ("derived_COD","derived_TKN","derived_TSS","derived_BOD"):
    try: print(f,getattr(aquakin,f)(m,C))
    except Exception as e: print(f,type(e),e)
print([n for n in dir(aquakin) if 'TP' in n or 'channel' in n.lower()])
try: print(Reagent.from_species(m,SALK=-1.,XMeOH=1000.))
except Exception as e: print(type(e),e)
try: print(Reagent.from_species(m,SA=913000.))
except Exception as e: print(type(e),e)
try: characterize_influent(m,flow=2e4,total_cod=280.,tkn=38.,ammonia=28.,alkalinity=220.)
except Exception as e: print(type(e),e)
