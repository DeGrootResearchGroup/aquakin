from h import *
import aquakin, numpy as np
def base(n):
    d=tank(n); e=ed(d/'flowsheet.yaml')
    e.on_dropped({'kind':'expression_controller','position':{'x':0,'y':0}}); x=e.state.selected; ap(e,x,signal_name='kla1',law='clip(sp, 0, 240)',constants=[{'name':'sp','value':'50'}],model='')
    sel(e,'tank'); r=rows(e); i=[j for j,q in enumerate(r) if q['key']=='aeration.mode'][0]; e.reshape_form(r,i,'kla_signal'); ap(e,'tank',aeration__value='kla1'); return d,e,x
def run(d,t='x'):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            p=aquakin.Plant.from_spec(d/'flowsheet.yaml'); s=p.solve((0.,5.),t_eval=np.array([5.])); print('  RUN',t,'SO',float(s.C_named('tank','SO')[-1]),'SNH',float(s.C_named('tank','SNH')[-1]))
        except Exception as x: print('  RUN',t,type(x).__name__,str(x)[:300])
    print('  warn',[str(z.message)[:160] for z in w])
def ok():
    d,e,x=base('g0'); e.save(); print(chk(e)[0]); run(d)
def missing():
    d,e,x=base('g1'); ap(e,x,signal_name='klaZ'); print('check',chk(e)[0],e.unit_errors()); e.save(); run(d,'missing signal')
def dup():
    d,e,x=base('g2'); e.on_dropped({'kind':'expression_controller','position':{'x':0,'y':0}}); y=e.state.selected; ap(e,y,signal_name='kla1',law='sp',constants=[{'name':'sp','value':'200'}],model=''); print('check',chk(e)[0]); e.save(); run(d,'dup')
def unknown_in_law():
    d,e,x=base('g3'); ap(e,x,law='clip(sp*nosuch, 0, 240)'); print('check',e._check_unit(x),chk(e)[0]); e.save(); run(d,'unknown in law')
def unwired():
    d=tank('g4'); e=ed(d/'flowsheet.yaml'); e.on_dropped({'kind':'cstr','position':{'x':0,'y':0}}); u=e.state.selected; ap(e,u,volume='10'); print('unwired tank',chk(e)[0], e.state.unfed if hasattr(e.state,'unfed') else ''); e.save(); print(e.state.message[-60:]); run(d,'unwired'); 
    print('findings', e.plant_findings(e._check_plant()))
def nofeed():
    d=tank('g5'); e=ed(d/'flowsheet.yaml'); e.on_remove({'nodes':[],'edges':['feed.out->tank.in']}); print(chk(e)[0]); e.save(); run(d,'edge removed')
def rename():
    pass
for f in (ok,missing,dup,unknown_in_law,unwired,nofeed): T(f)
