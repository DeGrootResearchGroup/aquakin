from h import *
d=W/'dose'; shutil.rmtree(d,ignore_errors=True); d.mkdir(); e=ed(); e.state.spec_path=str(d/'flowsheet.yaml')
def drop(k): e.on_dropped({'kind':k,'position':{'x':0,'y':0}}); return e.state.selected
f=drop('influent'); ap(e,f,Q='1000'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='model'][0]; e.reshape_form(r,i,'asm3'); setsp(e,SS='60',XS='100',XA='60',XH='1500',SNH4='40',SALK='0.003')
u=drop('dosing'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='reagent.model'][0]; e.reshape_form(r,i,'asm3'); print([ (x['key'],x['value'],x['placeholder'],x['suffix']) for x in rows(e) if x['key'] in('setpoint','Kp','Ti','measured_species')])
r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='setpoint'][0]; e.reshape_form(setr(e,reagent__composition=[{'species':'SALK','value':'1'}]),i,'0.002'); print([(x['key'],x['value'],x['placeholder'],x['suffix']) for x in rows(e) if x['key'] in('Kp','Ti','measured_species','setpoint')]); e.apply_form(setr(e,measured_species='SALK',sensor='cstr1')); print(e.state.sel_errors, e.state.message)
c=drop('cstr'); print(c,ap(e,c,volume='1000')); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='aeration.mode'][0]; e.reshape_form(r,i,'kla'); ap(e,c,aeration__value='400',stream__out='effluent')
e.on_connect({'source':f,'sourceHandle':'out','target':u,'targetHandle':'in'}); e.on_connect({'source':u,'sourceHandle':'out','target':c,'targetHandle':'in'})
print('checks',[(x,e._check_unit(x)) for x in e.doc.units],e._check_plant()); e.save()
import aquakin,numpy as np
p=aquakin.Plant.from_spec(d/'flowsheet.yaml'); s=p.solve((0.,20.),t_eval=np.array([20.])); print('day 20 SALK',float(s.C_named(c,'SALK')[-1]),'SNH4',float(s.C_named(c,'SNH4')[-1]))
