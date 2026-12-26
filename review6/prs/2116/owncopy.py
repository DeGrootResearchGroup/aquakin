"""0.6.0's own models kept as a user's file, edited exactly as the Upgrading page says; channels vs 0.6.0."""
import sys,yaml,warnings,numpy as np,aquakin,json
from pathlib import Path
new='v060' not in aquakin.__file__; src=Path('../../v060/aquakin/models'); D=Path('own'); D.mkdir(exist_ok=True)
from aquakin.plant.measures import measure_map
OX={'SNO','SNO2','SNO3','SNOX'}; GAS={'SN2','SN2O'}; DG={'S_h2','S_ch4','SH2','SCH4'}
out={}
for n in ('asm1','asm2d','asm2d_tud','asm3','asm3_2step','asm3_2step_n2o','asm3_biop','asmn_n2o','adm1'):
    d=yaml.safe_load((src/f'{n}.yaml').read_text())
    if 'extends' in d: d['extends']='own_'+d['extends']+'.yaml'
    d['model']['name']='own_'+n
    if new:
        names={s['name'] for s in d.get('species',[])}
        for c in d.get('conditions',[]):
            if c['name']=='T' : c['units']='K'
        for s in d.get('species',[]):
            if s['name'] in GAS or (s['name']=='SNO' and 'SNO3' in names|({'SNO3'} if n=='asm3_2step_n2o' else set())): s['nitrogen_form']='gas'
            elif s['name'] in OX: s['nitrogen_form']='oxidized'
            if s['name'] in DG: s['dissolved_gas']=True
    f=D/f'own_{n}.yaml'; f.write_text(yaml.safe_dump(d,sort_keys=False))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=aquakin.load_model_from_file(f); C=np.asarray(m.default_concentrations()); r={}
            for c in ('COD','TKN','NOx','TN','TP','TSS'):
                try: r[c]=round(float(C@np.asarray(measure_map(m,[c]).W)[:,0]),5)
                except Exception as e: r[c]=type(e).__name__
        except Exception as e: r=str(e)[:300]
    out[n]=r; print(n,r); [print('    W',str(x.message)[:260]) for x in w]
