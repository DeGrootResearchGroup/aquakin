import yaml,subprocess,warnings; warnings.simplefilter('ignore')
from aquakin.plant import Plant
for n in ('bsm1','bsm2'):
    f=f'aquakin/projects/{n}/flowsheet.yaml'; a=yaml.safe_load(open(f)); b=yaml.safe_load(subprocess.check_output(['git','show','origin/main:'+f])); p=Plant.from_spec(f); q=p.to_spec()
    print(n,'same content as main',a==b,'| clarifier order as saved', [list(a['units'][u])==list(q['units'][u]) for u in a['units'] if a['units'][u]['kind']=='clarifier'])
