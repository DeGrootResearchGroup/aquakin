"""unit x model table; run on HEAD, or on v0.6.0 with PYTHONPATH=v060. Writes table_<tag>.jsonl as it goes."""
import sys, json, warnings, numpy as np, aquakin, jax.numpy as jnp
from pathlib import Path
tag=sys.argv[1]; G=Path('/tmp/claude-0/s/454775769116/scratchpad/g'); out=open(G/f'table_{tag}.jsonl','w')
print(aquakin.__file__)
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.mbr import *; from aquakin.plant.mbr import MBRUnit
from aquakin.plant.ifas import IFASUnit
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import InterfaceSettling
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.separators import IdealThickener
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.streams import Stream
from aquakin.plant.measures import measure_map
MODELS=['asm1','asm1_ammonia_limitation','asmn_n2o','asm2d','asm2d_chemp','asm2d_tud','asm3','asm3_2step','asm3_2step_anammox','asm3_2step_comammox','asm3_2step_n2o','asm3_2step_n2o_nhx','asm3_biop','wats_sewer','adm1','precipitation_struvite_calcite','precipitation_metal_phosphate','ozone_bromate','uv_h2o2',G/'models/asm1x.yaml',G/'models/kg.yaml',G/'models/kgall.yaml',G/'models/mol.yaml']
def parts(m):
    try:
        from aquakin.core.phases import particulate_species; return list(particulate_species(m))
    except ImportError: return [s for s in m.species if s.startswith('X')]
def cond(m):
    d=m.condition_defaults; return dict(d() if callable(d) else d)
OX=('SO','SO2','S_O')
for name in MODELS:
    try: m=aquakin.load_model_from_file(str(name)) if isinstance(name,Path) else aquakin.load_model(name)
    except Exception as x: print(name,'LOAD',str(x)[:200]); continue
    C=jnp.asarray(m.default_concentrations()); P=parts(m); ox=next((o for o in OX if o in m.species_index),None); row={'model':m.name,'oxygen':ox and [ox,m.species_units[ox]]}
    try: w=np.asarray(measure_map(m,['TSS']).W)[:,0]; row['TSS']=float(np.asarray(C)@w)
    except Exception as x: row['TSS']=None
    def rec(k,f):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter('always')
            try: r=f()
            except Exception as x: r='refused: '+str(x).split('\n')[0][:110]
        row[k]=r if not W else [r,'warn: '+str(W[0].message)[:90]]
    def solidsleft(u,port): # particulates that pass a separator as if dissolved
        pass
    aer=None if ox is None else Aeration(do_setpoint=2.,species=ox)
    ph=[SBRPhase('f',.1,feed=True),SBRPhase('r',.1,kla=100. if ox else 0.),SBRPhase('s',.1,settle=True),SBRPhase('d',.1,decant=True)]
    rec('cstr default species',lambda: CSTRUnit('u',m,1e3,['in'],conditions=cond(m),aeration=Aeration(do_setpoint=2.)) and 'ok')
    rec('mbr rejects',lambda: 'all' if (lambda u: sorted(u.particulate_species or P)==sorted(P))(MBRUnit('u',m,1e3,**{k:v for k,v in (('Q_permeate',100.),('Q_waste',10.),('permeate_Q',100.),('waste_Q',10.),('underflow_Q',10.)) if k in MBRUnit.__dataclass_fields__},conditions=cond(m))) else 'subset')
    rec('ifas',lambda: IFASUnit('u',m,1e3,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,conditions=cond(m)) and 'ok')
    def sb():
        kw=dict(phases=ph,full_volume=1e3,feed_flow=1.,decant_flow=1.,settling=InterfaceSettling(400.,200.),conditions=cond(m))
        if ox: kw['oxygen_species']=ox
        if 'feed' in SBRUnit.__dataclass_fields__: kw['feed']='batch'
        u=SBRUnit('u',m,**kw); return 'settles '+str(int(np.sum(np.asarray(u._particulate_mask if hasattr(u,'_particulate_mask') else 0))))+f' of {len(P)}'
    rec('sbr',sb)
    for lab,kw in (('default list',{}),('own particulates',{'particulate_species':P})):
        def tk():
            u=TakacsClarifier('u',m,area=1500.,height=4.,underflow_Q=100.,**kw); return round(float(jnp.sum(u._factors_arr*C[u._part_idx_arr])),2)
        rec('takacs TSS counted, '+lab,tk)
    for lab,cls,key,a in (('primary',PrimaryClarifier,'settling_species',{'volume':900.}),('ideal',IdealClarifier,'particulate_species',{'underflow_Q':100.})):
        def se():
            u=cls('u',model=m,**a); L=list(getattr(u,key)); miss=[p for p in P if p not in L]; return 'left out: '+','.join(miss) if miss else 'all'
        rec(lab+' default list',se)
    for lab,kw in (('default',{}),('own particulates',{'settling_species':tuple(P)}),('own + state',{'settling_species':tuple(P),'tss_species':(m.lumped_tss,)} if getattr(m,'lumped_tss',None) else None)):
        if kw is None: continue
        def th():
            u=IdealThickener('u',m,5.,**kw); o=u.compute_outputs(0.,jnp.zeros(0),{'inlet':Stream(Q=jnp.asarray(100.),C=C,model=m)},jnp.asarray([5.,98.]))[u.underflow_port]
            from aquakin.plant._constants import grams_per_m3_factors
            return 'underflow %.2f %%'%(float(np.asarray(o.C)@w)*({'kg':1e3}.get((m.species_units[P[0]] or '')[:2],1.))/1e4)
        rec('thickener 5 %, '+lab,th)
    rec('digester',lambda: ADM1DigesterUnit('u',m,1e3) and 'ok')
    out.write(json.dumps(row)+'\n'); out.flush(); print(m.name,flush=True)
