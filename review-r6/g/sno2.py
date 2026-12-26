import aquakin, yaml, numpy as np, warnings
from pathlib import Path
warnings.simplefilter('ignore')
d=Path('work/sno'); a=yaml.safe_load((d/'flowsheet.yaml').read_text())
b=yaml.safe_load((d/'flowsheet.yaml').read_text()); b['units']['nitrate_control']['measured_species']='NOx'; b['units']['influent']['composition']['SNO3']=b['units']['influent']['composition'].pop('SNO')
(d/'right.yaml').write_text(yaml.safe_dump(b,sort_keys=False))
m=aquakin.load_model('asmn_n2o')
seed={'XB_H':2300.,'XB_AOB':110.,'XB_NOB':50.,'XI':1100.,'XP':450.,'XS':60.,'SI':30.,'SS':2.,'SO':1.,'SNO3':8.,'SNO2':.3,'SNH':2.,'SND':.7,'XND':4.,'SALK':4.}
for f in ('flowsheet.yaml','right.yaml'):
    p=aquakin.Plant.from_spec(d/f); y=p.initial_state(overrides={f'tank{i}':m.concentrations(seed) for i in range(1,6)})
    s=p.solve((0.,60.),t_eval=np.array([60.]),y0=y); e=p.stream(s,p.effluent_endpoint)
    print(f,'internal recycle',round(float(p.signals_at(60.,s.state[-1])['bsm1_Qa'])),'NOx tank2',round(float(s.C_named('tank2','SNO3')[-1]+s.C_named('tank2','SNO2')[-1]),2),'effluent',{k:round(float(e.C_named(k)[-1]),3) for k in('SNO3','SNO2','SN2O','SNH')})
