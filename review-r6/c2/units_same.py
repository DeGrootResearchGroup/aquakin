import aquakin, itertools
from aquakin.plant.catalog import shipped_models, model_info
info={m:{s['name']:s.get('unit') for s in model_info(m)['species']} for m in shipped_models()}
print(list(info))
import collections
by=collections.defaultdict(lambda: collections.defaultdict(list))
for m,s in info.items():
    for n,u in s.items(): by[n][u].append(m)
for n,u in by.items():
    if len(u)>1: print(n,dict(u))
import yaml
c={m:model_info(m)['conditions'] for m in info}
b2=collections.defaultdict(lambda: collections.defaultdict(list))
for m,cs in c.items():
    for x in cs: b2[x['name']][(x.get('unit'),x.get('default'))].append(m)
print({k:dict(v) for k,v in b2.items()})
