"""WAS digested through ASM1toADM1: 10 000 g COD/m3 of the sludge held by an organism added to asm1, against the same COD as XB_H."""
import warnings, aquakin, numpy as np, cust
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.interfaces import ASM1toADM1
from aquakin.plant.digester import ADM1DigesterUnit
warnings.simplefilter('always')
adm=aquakin.load_model('adm1'); x=aquakin.load_model_from_file(str(cust.D/'asm1x.yaml'))
for lab,b in (('all in XB_H',{'XB_H':30000.}),('a third in XB_X',{'XB_H':20000.,'XB_X':10000.})):
    p=aquakin.Plant('d',time_unit='d')
    p.add_unit(ADM1DigesterUnit(name='dig',model=adm,volume=2000.,input_port_names=['inlet']))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        p.add_influent('feed',x.influent({'XS':5000.,'XI':10000.,'XND':300.,'SNH':50.,'SALK':20.,**b},Q=100.,T=308.15),to='dig.inlet',translator=ASM1toADM1(x,adm))
        c=p.check(); s=p.solve((0.,150.),t_eval=np.linspace(0,150,31))
    from aquakin.plant.biogas import digester_gas
    try: g=float(np.asarray(digester_gas(p,s).ch4)[-1])
    except Exception as e: g=str(e)[:80]
    mb=p.mass_balance(s); print(lab,'CH4 kg/d',g,'COD imbalance %.3f N %.3f'%(mb['COD'].relative_imbalance,mb['N'].relative_imbalance),'check issues',[i.detail[:70] for i in c.unit_issues if 'interface' in i.detail or 'transl' in i.detail],'warnings',[str(q.message)[:80] for q in w if 'rate root' not in str(q.message)])
