import yaml,warnings; warnings.simplefilter('ignore')
from aquakin.plant import Plant
for n in ('bsm1','bsm2'):
    f=f'aquakin/projects/{n}/flowsheet.yaml'; a=yaml.safe_load(open(f)); q=Plant.from_spec(f).to_spec()
    for u,v in a['units'].items():
        if v['kind']=='clarifier': w=q['units'][u]; print(n,u,'\n file',list(v),'\n save',list(w)); print(' equal values',{k:v[k] for k in v if w.get(k)!=v[k]},{k for k in w if k not in v})
