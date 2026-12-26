from h import *
import aquakin, numpy as np
def ctrl():
    d=tank('c1'); e=ed(d/'flowsheet.yaml')
    e.on_dropped({'kind':'sensor','position':{'x':0,'y':0}}); s=e.state.selected; print(s,show(e))
    print(ap(e,s,signal_name='o2',tau='0.01',model='asm1',measured='SO')); e.on_connect({'source':'tank','sourceHandle':'out','target':s,'targetHandle':'measured'}); print(e.state.message)
    e.on_dropped({'kind':'pi_controller','position':{'x':0,'y':0}}); c=e.state.selected; print(show(e))
    print(ap(e,c,model='',measured_species='',measured_signal='o2',setpoint='2',Kp='25',Ti='0.01',Tt='0.005',offset='100',out_min='0',out_max='360',signal_name='kla1'),e._check_unit(c),e.doc.units[c].settings)
    sel(e,'tank'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='aeration.mode'][0]; e.reshape_form(r,i,'kla_signal'); print('tank aer',e.doc.units['tank'].settings['aeration'],show(e).get('aeration.value')); print(ap(e,'tank',aeration__value='kla1'),chk(e))
    # rename the signal at the source only
    ap(e,c,signal_name='klaX'); print('renamed',chk(e)); e.undo(); print(chk(e)[0])
    ap(e,'tank',aeration__value='kla1'); 
    e.save(); print(e.state.message); p=aquakin.Plant.from_spec(d/'flowsheet.yaml'); s1=p.solve((0.,5.),t_eval=np.array([5.])); print('SO',float(s1.C_named('tank','SO')[-1]))
    # delete the sensor
    e.on_remove({'nodes':[s],'edges':[]}); print('deleted sensor',chk(e)); e.undo(); print(chk(e)[0], len(e.doc.connections))
    # two units same signal
    e.on_dropped({'kind':'expression_controller','position':{'x':0,'y':0}}); x=e.state.selected; print(show(e)); print(ap(e,x,signal_name='kla1',law='clip(sp, 0, 240)',constants=[{'name':'sp','value':'50'}],model=''),e._check_unit(x),chk(e))
    print(ap(e,x,signal_name='u2',law='clip(sp*{o2}, 0, 240)'),e._check_unit(x),chk(e)[0])
def split():
    d=tank('s1'); e=ed(d/'flowsheet.yaml'); 
    e.on_dropped({'kind':'setpoint_splitter','position':{'x':0,'y':0}}); u=e.state.selected; print(show(e))
    e.on_connect({'source':'tank','sourceHandle':'out','target':u,'targetHandle':'in'})
    for v in ['set: 200, waste: 10','set: 200*(1+0.1*sin(2*pi*t)), waste: 10','set: clip(100*t, 0, 200)','set: 200; waste: 10','set: 200, set: 300','set 200','set: ','set: -5','rest: 5']:
        print(repr(v),ap(e,u,output_port_flows=v),e.doc.units[u].settings.get('output_port_flows'),e._check_unit(u),e.state.confirm_open); e.cancel_apply() if e.state.confirm_open else 0
    print(ap(e,u,output_port_flows='set: Q0',constants=[{'name':'Q0','value':'200'}]),e._check_unit(u))
    print(ap(e,u,output_port_flows='',constants=[]),e.doc.units[u].settings,e.doc.ports(u),e._check_unit(u))
    e.on_dropped({'kind':'splitter','position':{'x':0,'y':0}}); u=e.state.selected; print(show(e))
    for v in ['out1: 0.3, out2: 0.6','out1: 1/3, out2: 2/3','out1: 0.3, out2: 0.7','a: 30, b: 70','out1: 0.3, out1: 0.7']:
        print(repr(v),ap(e,u,output_port_ratios=v),e.doc.units[u].settings.get('output_port_ratios'),e._check_unit(u))
def recyc():
    d=project('bsm1','r1'); e=ed(d/'flowsheet.yaml'); a=e.doc.to_spec(); print([c for c in a['connections'] if not isinstance(c,str)]); print(chk(e))
    print({k:v for k,v in a['units'].items() if v['kind'] in ('setpoint_splitter','splitter','mixer','pi_controller')})
def aer():
    d=tank('a1'); e=ed(d/'flowsheet.yaml'); 
    for mode,val in (('do_setpoint','2'),('kla',''),('kla','0'),('none',None),('do_setpoint',''),('do_setpoint','1.5')):
        sel(e,'tank'); r=rows(e); i=[j for j,x in enumerate(r) if x['key']=='aeration.mode'][0]; e.reshape_form(r,i,mode); shown=show(e).get('aeration.value'); 
        if val is not None: print(ap(e,'tank',aeration__value=val))
        print(mode,'shown after switch',shown,'now',e.doc.units['tank'].settings.get('aeration'),e._check_unit('tank'),chk(e)[0])
def tr():
    d=project('bsm2','b2'); e=ed(d/'flowsheet.yaml'); a=e.doc.to_spec(); ex=[c for c in a['connections'] if not isinstance(c,str)]; print(ex)
    print(chk(e)); c=[c for c in e.doc.connections if c[2]=='digester'][0]; from aquakin_ui.document import edge_id
    e.on_remove({'nodes':[],'edges':[edge_id(c)]}); e.on_connect({'source':c[0],'sourceHandle':c[1],'target':c[2],'targetHandle':c[3]}); print('rewired',chk(e))
    c=[k for k,v in e.doc.extras.items() if 'seed' in v]; print('seeds',c)
for f in (ctrl,split,recyc,aer,tr): T(f)
