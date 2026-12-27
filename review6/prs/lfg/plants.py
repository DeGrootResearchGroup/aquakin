import warnings; warnings.simplefilter("ignore")
import os,sys,time; S='/tmp/claude-0/s/258095737608/scratchpad'
import numpy as np, jax, jax.numpy as jnp, diffrax
STEPS=[]; _o=diffrax.diffeqsolve
def _w(*a,**k):
    s=_o(*a,**k); jax.debug.callback(lambda n,r: STEPS.append((int(n),int(r))),s.stats['num_steps'],s.stats['num_rejected_steps']); return s
if os.environ.get('COUNT'): diffrax.diffeqsolve=_w
import aquakin
from aquakin import IntegratorConfig
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries, InfluentExpression
from aquakin.plant.mixer import SetpointSplitter
from aquakin.plant.catalog import build_unit, load_model_file
import aquakin.plant.bsm as bsm, aquakin.plant.bsm.bsm1 as b1, aquakin.plant.bsm.bsm2 as b2
TREE=aquakin.__file__.split('/')[-3]
sys.path.append(S+'/pr/lfg2'); 
F={'SI':30.,'SS':69.5,'XI':51.2,'XS':202.3,'XB_H':28.,'SNH':31.6,'SND':6.9,'XND':10.6,'SALK':7.,'SO':1.}
KINDS=['cstr','activated_sludge_tank','mbr','ifas','clarifier','primary_clarifier','ideal_clarifier','thickener','mixer','splitter','setpoint_splitter','threshold_splitter','delay','storage','uv','chlorine_contact','sbr','digester','headspace_digester','pi_controller','expression_controller','sensor','recorded_signal']
def tank(n,m,v=600.,ports=('in',),aer=None):
    c={k:x for k,x in {'T':293.15,'pH':7.}.items() if k in m.conditions_required}
    return CSTRUnit(n,m,volume=v,input_port_names=list(ports),conditions=c,aeration=aer)
def kind(k):
    """feed -> tank a -> unit -> tank b -> split: part leaves, part returns to a. A signal unit reads b and sets a's aeration."""
    from tests.catalog_cases import BUILDABLE,MODEL_FILES
    ms={a:load_model_file(b) for a,b in MODEL_FILES.items()}; st=dict(BUILDABLE[k]); 
    st={**st,**{'clarifier':dict(underflow_Q=300.),'ideal_clarifier':dict(underflow_Q=300.),'storage':dict(output_flow=900.),'setpoint_splitter':dict(output_port_flows={'set':300.}),'threshold_splitter':dict(threshold=1200.)}.get(k,{})}
    p=Plant('w',time_unit='d'); sig=k in('pi_controller','expression_controller','sensor','recorded_signal')
    if sig:
        a=aquakin.load_model('asm1'); aer=Aeration(kla_signal=st.get('signal_name') if k in('pi_controller','expression_controller') else None) if False else None
        u=build_unit(k,'u',st,models=ms); name=st['signal_name']
        if k=='sensor': a_=Aeration(kla=120.)
        else: a_=Aeration(kla_signal=name)
        for n in 'ab': p.add_unit(tank(n,a,aer=a_))
        p.add_unit(u); m=a; p.connect('a','b')
        for q in getattr(u,'input_ports',[]): p.connect('b',f'u.{q}')
        out='b'
    else:
        u=build_unit(k,'u',st,models=ms); m=getattr(u,'model')
        for n in 'a': p.add_unit(tank(n,m,ports=('in','rec'),aer=Aeration(kla=120.) if m.name.startswith('asm1') else None))
        p.add_unit(u); p.connect('a',f'u.{u.input_ports[0]}')
        p.add_unit(tank('b',m,ports=tuple(u.output_ports) if u.output_ports else ('x',)))
        for o in u.output_ports: p.connect(f'u.{o}',f'b.{o}')
        for o in u.input_ports[1:]: p.add_influent('extra_'+o,m.influent(F,Q=50.),to=f'u.{o}')
    if not sig:
        p.add_unit(RatioSplitter('s',m,{'out':.6,'back':.4})); p.connect('b','s'); p.connect('s.back','a.rec')
    if m.name.startswith('asm1'): f=m.influent(F,Q=1000.)
    else:
        f=InfluentSeries.constant(m,{s:float(v)*1.2+1e-3 for s,v in zip(m.species,m.default_concentrations())},Q=100.)
    p.add_influent('feed',f,to='a.in'); return p,None,dict()
def make(c):
    if c in KINDS: return kind(c)
    if c.startswith('bsm1'):
        if c=='bsm1cl': p=b1.build_bsm1_closed_loop()
        elif c=='bsm1bench': p=b1.build_bsm1_closed_loop(sensors='benchmark')
        elif c=='bsm1asm2d': p=b1.build_bsm1(aquakin.load_model('asm2d'))
        else: p=b1.build_bsm1()
        m=p.units['tank1'].model
        if c=='bsm1asm2d': 
            f=a2o_influent(m)
        elif c=='bsm1bench': f=aquakin.plant.influent.load_bsm1_influent('dry',m)
        else: f=InfluentExpression(m,Q='18446*(1+0.3*sin(2*pi*t))',composition=F) 
        p.add_influent('feed',f); return p,None,{}
    if c.startswith('bsm2'):
        kw=dict(bsm2={},bsm2cl=dict(do_control=True),bsm2full=dict(do_control=True,reject=b2.RejectStorage(),temperature_model=HeatBalanceTemperature()),bsm2delay=dict(hydraulic_delay=bsm.HydraulicDelay(tau=.05)) )[c]
        try: p=b2.build_bsm2(**kw)
        except TypeError: p=b2.build_bsm2(hydraulic_delay=.01)
        m=[u for n,u in p.units.items() if 'tank' in n][0].model; p.add_influent('feed',bsm.bsm2_constant_influent(m)); return p,(bsm.bsm2_warm_start(p) if c in('bsm2','bsm2cl') else None),{}
    if c=='a2o': p=build_a2o(); m=p.units['anaer1'].model if 'anaer1' in p.units else next(iter(p.units.values())).model; p.add_influent('feed',a2o_influent(m)); return p,a2o_warm_start(p),{}
    raise SystemExit(c)
BIG=['bsm1','bsm1cl','bsm1bench','a2o','bsm1asm2d','bsm2','bsm2cl','bsm2full','bsm2delay']
