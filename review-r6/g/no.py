"""BSM1's closed loop on asmn_n2o: the nitrate loop's default species 'SNO' is nitric oxide there."""
import warnings, aquakin, numpy as np
from aquakin.plant.bsm import *
from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop
m=aquakin.load_model('asmn_n2o'); print('SNO is:',m.species_descriptions['SNO'] if hasattr(m,'species_descriptions') else '')
feed={'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.}
seed={'XB_H':2300.,'XB_AOB':110.,'XB_NOB':50.,'XI':1100.,'XP':450.,'XS':60.,'SI':30.,'SS':2.,'SO':1.,'SNO3':8.,'SNO2':.3,'SNH':2.,'SND':.7,'XND':4.,'SALK':4.}
for kw in ({},{'nitrate_species':'NOx'}):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        p=build_bsm1_closed_loop(m,**kw); p.add_influent('feed',m.influent(feed,Q=18446.,T=293.15)); rep=p.check()
        y0=p.initial_state(overrides={f'tank{i}':m.concentrations(seed) for i in range(1,6)})
        s=p.solve((0.,100.),t_eval=np.array([99.,100.]),y0=y0)
    e=p.stream(s,p.effluent_endpoint)
    Qa=float(p.signals_at(100.,s.state[-1])['bsm1_Qa'])
    print(kw or 'default','check',str(rep)[:200],'| warnings',[str(x.message)[:150] for x in w])
    print('  Qa',round(Qa),'tank2 SNO %.4g NO3 %.3f NO2 %.3f'%tuple(float(s.C_named('tank2',k)[-1]) for k in('SNO','SNO3','SNO2')),'| effluent',{k:round(float(e.measure(k)[-1] if hasattr(e,'measure') else 0),3) for k in('NOx','TN')} if hasattr(e,'measure') else {k:round(float(e.C_named(k)[-1]),3) for k in('SNO3','SNO2','SNO','SN2O','SNH')})
