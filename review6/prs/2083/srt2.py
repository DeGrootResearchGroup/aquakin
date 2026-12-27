"""Sludge age and evaluate().sludge of several layouts on held states (no solve). RIGHT: my own: TSS in tanks and activated-sludge settlers / TSS leaving by wastage and by the activated-sludge effluent (g/d)."""
import warnings; warnings.simplefilter('ignore')
import os,aquakin,jax.numpy as jnp,numpy as np,inspect
from aquakin.plant import *; from aquakin.plant.results import PlantSolution
import aquakin.plant.bsm as B, aquakin.plant.bsm.bsm2 as b2
T=os.environ['TREE']; a=B.bsm2_asm1_model(); SOL=[a.species_index[s] for s in ('XS','XI','XB_H','XB_A','XP')]
def held(p): y=p.initial_state(); return PlantSolution(t=jnp.array([0.,1.]),state=jnp.stack([y,y]),plant=p,params=p.default_parameters())
def tss(s): return .75*np.asarray(s.C)[0,SOL].sum()*float(np.asarray(s.Q)[0])
def right(p,s,tanks,settlers,eff,waste):
    m=sum(.75*np.asarray(s.unit_state(n))[0,SOL].sum()*float(p.units[n].volume) for n in tanks)+sum(float(p.units[n].solids_mass(s.unit_state(n)[0])) for n in settlers); return m/(tss(p.stream(s,eff))+tss(p.stream(s,waste)))
def show(n,p,s,r):
    try: m=p.sludge_age(s); x=getattr(m,'SRT',None) or getattr(m,'srt',None) or [f for f in vars(m)]
    except Exception as e: x=type(e).__name__+' '+str(e)[:120]
    ev=p.evaluate(s); print(T,n,'RIGHT',round(r,4),'sludge_age',x,'evaluate',ev.sludge.get('SRT'),[q[:120] for q in ev.notes if 'sludge' in q],flush=True)

def by(): p=b2.build_bsm2(asm1_model=a,adm1_model=aquakin.load_model('adm1'),bypass=b2.InfluentBypass(threshold=10000.)); p.add_influent('feed',B.bsm2_constant_influent(a)); return p
T5=[f'tank{i}' for i in range(1,6)]
for n in ('outfall mixer','delay pipe','cstr polishing tank'):
    p=by(); u={'outfall mixer':lambda:MixerUnit('x',['in'],a),'delay pipe':lambda:HydraulicDelayUnit('x',a,.01),'cstr polishing tank':lambda:CSTRUnit('x',a,volume=500.,input_port_names=['in'],conditions={'T':288.15})}[n]
    try: p.add_unit(u())
    except Exception as e: print(n,type(e).__name__,str(e)[:100]); continue
    x=p.units['x']; p.connect('effluent_mix.out','x.'+x.input_ports[0]); p.effluent_endpoint='x.'+x.output_ports[0]; p.register_stream('effluent',p.effluent_endpoint) if False else None
    try: p.named_streams['effluent']=p.effluent_endpoint
    except Exception as e: pass
    s=held(p); show('BSM2 bypass + '+n,p,s,right(p,s,T5,['settler'],'settler.overflow',p.named_streams['wastage']))
p=Plant('two',time_unit='d'); p.add_unit(ThresholdSplitter('fs',a,1.) if False else SetpointSplitter('fs',a,{'l':4000.},'r')); p.add_influent('f',B.bsm2_constant_influent(a),to='fs.'+p.units['fs'].input_ports[0])
for k in 'lr':
    p.add_unit(CSTRUnit('t'+k,a,volume=2000.,input_port_names=['in','ras'],conditions={'T':288.15},aeration=Aeration(kla=100.))); p.add_unit(TakacsClarifier('c'+k,a,1000.,4.,underflow_Q=3000.)); p.add_unit(SetpointSplitter('u'+k,a,{'was':50.},'ras'))
    p.connect('fs.'+k,f't{k}.in'); p.connect(f't{k}.out',f'c{k}.inlet'); p.connect(f'c{k}.underflow',f'u{k}.'+p.units['u'+k].input_ports[0]); p.connect(f'u{k}.ras',f't{k}.ras')
p.add_unit(MixerUnit('e',['l','r'],a)); p.add_unit(MixerUnit('w',['l','r'],a))
for k in 'lr': p.connect(f'c{k}.overflow',f'e.{k}'); p.connect(f'u{k}.was',f'w.{k}')
p.register_stream('effluent','e.out'); p.register_stream('wastage','w.out'); p.effluent_endpoint='e.out'; s=held(p); show('two trains',p,s,right(p,s,['tl','tr'],['cl','cr'],'e.out','w.out'))
