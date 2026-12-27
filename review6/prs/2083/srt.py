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
    try: x=float(p.sludge_age(s))
    except Exception as e: x=type(e).__name__+' '+str(e)[:120]
    ev=p.evaluate(s); print(T,n,'RIGHT',round(r,4),'sludge_age',x,'evaluate',ev.sludge.get('SRT'),[q[:120] for q in ev.notes if 'sludge' in q],flush=True)
p=B.build_bsm1(a); p.add_influent('feed',B.bsm2_constant_influent(a),to=p.influent_endpoint); s=held(p); show('BSM1',p,s,right(p,s,[f'tank{i}' for i in range(1,6)],['clarifier'],'clarifier.overflow','underflow_split.waste'))
for n,k in (('BSM2',{}),('BSM2 bypass',dict(bypass=b2.InfluentBypass(threshold=10000.)))):
    p=b2.build_bsm2(asm1_model=a,adm1_model=aquakin.load_model('adm1'),**k); p.add_influent('feed',B.bsm2_constant_influent(a)); s=held(p); w=p.named_streams.get('wastage'); show(n,p,s,right(p,s,[f'tank{i}' for i in range(1,6)],['settler'],'settler.overflow',w))
