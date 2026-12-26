"""Editor: BSM1 closed loop drawn for asm1, moved to asmn_n2o."""
from h import *
import aquakin, numpy as np
from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop
from sw import switch
d=W/'sno'; shutil.rmtree(d,ignore_errors=True); d.mkdir()
a=aquakin.load_model('asm1'); p=build_bsm1_closed_loop(a)
p.add_influent('influent',a.influent({'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SNO':3.0,'SND':6.95,'XND':10.59,'SALK':7.},Q=18446.,T=293.15))
p.write_spec(d/'flowsheet.yaml') if hasattr(p,'write_spec') else p.to_spec(d/'flowsheet.yaml')
e=ed(d/'flowsheet.yaml'); switch(e,'tank3','asm1','asmn_n2o')
print('left on asm1',[u for u,x in e.doc.units.items() if x.settings.get('model')=='asm1'])
for i in range(1,6):
    sel(e,f'tank{i}'); print(f'tank{i}',ap(e,f'tank{i}',conditions__pH='7.0'),e._check_unit(f'tank{i}'))
sel(e,'clarifier'); print('clarifier form suggests',show(e)['particulate_species']); e.apply_form(rows(e)); print(e._check_unit('clarifier'),{k:e.doc.units['clarifier'].settings.get(k) for k in('particulate_species','tss_factors')})
print({k:e.doc.units['nitrate_control'].settings[k] for k in('model','measured_species','setpoint')},'feed SNO',e.doc.units['influent'].settings['composition'].get('SNO'))
print('unit errors',[(u,x) for u in e.doc.units if (x:=e._check_unit(u))]); print('PLANT',e._check_plant()); e.save(); print(e.state.message)
q=aquakin.Plant.from_spec(d/'flowsheet.yaml'); print(q.units['nitrate_control'].measured_species, q.check())
