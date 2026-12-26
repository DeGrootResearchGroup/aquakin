import yaml,warnings,numpy as np,aquakin
from pathlib import Path
warnings.simplefilter('ignore'); from aquakin.plant.measures import measure_map
def ch(f,c): 
    m=aquakin.load_model_from_file(f); return float(np.asarray(m.default_concentrations())@np.asarray(measure_map(m,[c]).W)[:,0])
for n,s in (('asm2d','XTSS'),('asm3','XSS')):
    d=yaml.safe_load(Path(f'own/own_{n}.yaml').read_text()); [x.update(lumped_tss=True) for x in d['species'] if x['name']==s]; Path('own/l.yaml').write_text(yaml.safe_dump(d)); print(n,'TSS page only',ch(f'own/own_{n}.yaml','TSS'),'with lumped_tss',ch('own/l.yaml','TSS'))
d=yaml.safe_load(Path('../../v060/aquakin/models/adm1.yaml').read_text()); d['model']['name']='a'; Path('own/a.yaml').write_text(yaml.safe_dump(d)); print('adm1 copy unedited COD',ch('own/a.yaml','COD'))
