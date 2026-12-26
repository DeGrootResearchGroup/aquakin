import warnings, numpy as np, aquakin, yaml
from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop
from aquakin_ui.forms import with_model
warnings.simplefilter('ignore')
a=aquakin.load_model('asm1'); m=aquakin.load_model('asmn_n2o')
feed={'SI':30.,'SS':69.5,'XI':51.2,'XS':202.32,'XB_H':28.17,'SNO':3.,'SNH':31.56,'SND':6.95,'XND':10.59,'SALK':7.}
info={'species':[{'name':s} for s in m.species]}
print(with_model({'model':'asm1','measured_species':'SNO','setpoint':1.0},'asmn_n2o',info), with_model({'model':'asm1','composition':{'SNO':3.}},'asmn_n2o',info))
seed={'XB_H':2300.,'XB_AOB':110.,'XB_NOB':50.,'XI':1100.,'XP':450.,'XS':60.,'SI':30.,'SS':2.,'SO':1.,'SNO3':8.,'SNO2':.3,'SNH':2.,'SND':.7,'XND':4.,'SALK':4.}
def go(lab,fd,**kw):
    p=build_bsm1_closed_loop(m,**kw); p.add_influent('f',m.influent(fd,Q=18446.,T=293.15)); print(lab,'check',str(p.check())[:120].replace('\n',' '))
    s=p.solve((0.,60.),t_eval=np.array([60.]),y0=p.initial_state(overrides={f'tank{i}':m.concentrations(seed) for i in range(1,6)}))
    e=p.stream(s,p.effluent_endpoint); print('  Qa',round(float(p.signals_at(60.,s.state[-1])['bsm1_Qa'])),{k:round(float(e.C_named(k)[-1]),4) for k in('SNH','SNO3','SNO2','SN2O')},flush=True)
go('SNO loop, SNO feed',feed); f2=dict(feed); f2['SNO3']=f2.pop('SNO'); go('NOx loop, SNO3 feed',f2,nitrate_species='NOx')
go('SNO loop, SNO3 feed',f2)
