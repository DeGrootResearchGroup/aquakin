"""callables, records, dosing, control loops, sensors: pattern against dense, solve, check"""
from edge import *
def ctl(v):
    p=Plant('w',time_unit='d'); kw={}
    a=Aeration(kla_signal='k') if v!='dose' else Aeration(kla=100.)
    [p.add_unit(tank(n,A,ports=('in','rec') if n=='a' else ('in',),aer=a)) for n in 'ab']
    if v=='chain': p.add_unit(DosingUnit('d',Reagent.from_species(A,{'SS':4e5}),flow_signal='q')); p.connect('a','d'); p.connect('d','b')
    elif v=='dose': p.add_unit(DosingUnit('d',Reagent.from_species(A,{'SS':4e5}),setpoint=1.,sensor='b',measured_species='SNO',Kp=.1,Ti=.5)); p.connect('a','d'); p.connect('d','b')
    else: p.connect('a','b')
    p.add_unit(RatioSplitter('s',A,{'out':.6,'back':.4})); p.connect('b','s'); p.connect('s.back','a.rec'); p.add_influent('feed',feed(),to='a.in')
    if v=='recorded': p.add_unit(RecordedSignal('r',signal_name='k',record=SignalRecord([0.,.2,.4],[0.,0.,240.])))
    if v in('pi','cascade','sensor'):
        if v=='sensor' or v=='cascade': p.add_unit(Sensor('m',model=A,measured='SO',signal_name='do',tau=.01,order=2)); p.connect('b','m.measured')
        p.add_unit(PIController('c',A if v=='pi' else None,**({'measured_species':'SO'} if v=='pi' else {'measured_species':None,'measured_signal':'do'}),setpoint=2.,Kp=20.,Ti=.05,Tt=.02,offset=100.,out_min=0.,out_max=240.,signal_name='k'))
        if v=='pi': p.connect('b','c.measured')
    if v in('expr','chain','timelaw'):
        p.add_unit(ExpressionController('c',model=A,signal_name='k',law={'timelaw':'100*step(t-0.3)*[SNH]'}.get(v,'clip(120+40*([SNH]-1),0,240)'))); p.connect('b','c.'+p.units['c'].input_ports[0])
    if v=='chain': p.add_unit(ExpressionController('c2',model=A,signal_name='q',law='0.01*step([SNH]-1e4)*[SNH]')); p.connect('a','c2.'+p.units['c2'].input_ports[0])
    return p
def call(v):
    p=Plant('w',time_unit='d'); [p.add_unit(tank(n,A,ports=('in','rec') if n=='a' else ('in',),aer=Aeration(kla=100.))) for n in 'ab']; p.connect('a','b')
    p.add_unit(SetpointSplitter('s',A,{'back':'400*step(t-0.3)'},remainder_port='out')); p.connect('b','s'); p.connect('s.back','a.rec'); p.add_influent('feed',feed() if v!='series' else InfluentSeries(t=jnp.array([0.,1.]),Q=jnp.array([1000.,1200.]),C=jnp.stack([feed().C[0]]*2),model=A),to='a.in'); return p
for n,f,vs in(('ctl',ctl,['pi','sensor','expr','timelaw','chain','dose','recorded']),('call',call,['kla','flow','step','series'])):
    for v in vs:
        if sys.argv[1:] and v not in sys.argv[1:]: continue
        go(f'{n} {v:9} check',lambda:(lambda r:(r.ok,r.recycles,len(r.warnings)))(f(v).check()))
        go(f'{n} {v:9} pattern',lambda:chk(f(v),t=.35)); p=None
        def s():
            global p; p=f(v); return sol(p)
        go(f'{n} {v:9} solve',s); go(f'{n} {v:9} grad',lambda:gr(p)); jax.clear_caches()
