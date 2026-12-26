import re,aquakin,warnings,numpy as np
from aquakin.plant import *
from aquakin.plant.metrics import derived_TSS
import glob
NEW='pkg060' not in aquakin.__file__
for n in ('asm1','asm2d','asm3','asm3_2step','asmn_n2o','asm3_2step_n2o','wats_sewer','adm1'):
    s=open(f'pkg060/aquakin/models/{n}.yaml').read()
    s=re.sub(r'\{name: T,(?![^}]*units)','{name: T, units: %s,'%('degC' if 'wats' in n else 'K'),s)
    s=re.sub(r'(?m)^( *)- name: T *\n(?!(?:\1  .*\n)*?\1  units)',r'\1- name: T\n\1  units: K\n',s)
    open(f'forks/{n}.yaml','w').write(s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=aquakin.load_model_from_file(f'forks/{n}.yaml')
        except Exception as e: print(n,str(e)[:300]);continue
        C=m.default_concentrations();o={}
        for ch in('TSS','TKN','NOx','TN','COD','BOD'):
            try: o[ch]=round(float((np.asarray(aquakin.plant.measures.measure_map(m,[ch]).W).reshape(-1)*np.asarray(C)).sum()),3)
            except Exception as e:o[ch]=str(e)[:60]
        for f in('derived_TSS','derived_TKN'):
            try:o[f]=round(float(getattr(aquakin.plant.metrics,f)(C,m)),3)
            except Exception as e:o[f]=str(e)[:60]
    print(n,o,[str(x.message)[:90] for x in w if 'unclosed' not in str(x.message)])
