"""DosingUnit feedback with its default gains, same plant and same job on asm1 (SALK mol/m3) and asm3 (kmol/m3)."""
import aquakin, numpy as np, warnings
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.dosing import DosingUnit, Reagent
warnings.simplefilter('always')
for n,f,ox,nh,feed in (('asm1',1.,'SO','SNH',{'SS':60.,'XS':100.,'XB_A':60.,'XB_H':1500.,'SNH':40.}),('asm3',1e-3,'SO2','SNH4',{'SS':60.,'XS':100.,'XA':60.,'XH':1500.,'SNH4':40.}),('asm2d',1e-3,'SO2','SNH4',{'SF':60.,'XS':100.,'XAUT':60.,'XH':1500.,'SNH4':40.,'SPO4':4.})):
    m=aquakin.load_model(n); feed=dict(feed,SALK=3.*f)
    for gain in ((None,) if n=='asm1' else (None,1000.)):
        p=aquakin.Plant('a',time_unit='d')
        p.add_unit(DosingUnit('dose',Reagent.from_species(m,{'SALK':1000.*f}),setpoint=2.*f,measured_species='SALK',sensor='t',**({} if gain is None else {'Kp':gain})))
        p.add_unit(CSTRUnit(name='t',input_port_names=['in'],model=m,volume=1000.,conditions={'T':293.15},aeration=Aeration(kla=400.,species=ox)))
        p.connect('dose','t'); p.add_influent('feed',m.influent(feed,Q=1000.,T=293.15),to='dose.in')
        s=p.solve((0.,20.),t_eval=np.linspace(0,20,5)); print(n,'Kp',gain or 'default',' alkalinity mol/m3',np.round(np.asarray(s.C_named('t','SALK'))/f,2),nh,np.round(np.asarray(s.C_named('t',nh)),2),'issues',[i.detail[:120] for i in p.check().unit_issues])
