"""every aerated / separating unit on every activated-sludge model, one day from the model's own composition: HEAD against 0.6.0."""
import sys, json, warnings, numpy as np, aquakin
from aquakin.plant.cstr import CSTRUnit, Aeration
from aquakin.plant.mbr import MBRUnit
from aquakin.plant.ifas import IFASUnit
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import InterfaceSettling
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.primary_clarifier import PrimaryClarifier
from aquakin.plant.influent import InfluentExpression
import os; KINDS=os.environ.get('KINDS','setpoint,mbr,ifas,sbr,takacs,primary').split(',')
OUT=open(f'/tmp/claude-0/s/454775769116/scratchpad/g/ver_{sys.argv[1]}.jsonl','a'); print(aquakin.__file__)
for n in (sys.argv[2:] or ('asm1',)):
    m=aquakin.load_model(n); ox=next(o for o in('SO','SO2','S_O') if o in m.species_index); d=m.condition_defaults; c=dict(d() if callable(d) else d)
    P=[s for s in m.species if s.startswith('X')]; C=np.asarray(m.default_concentrations()); feed={s:float(v) for s,v in zip(m.species,C)}
    for kind in KINDS:
        try:
            p=aquakin.Plant('p',time_unit='d'); a=Aeration(kla=100.,species=ox)
            if kind=='setpoint': u=CSTRUnit('u',m,1000.,['in'],conditions=c,aeration=Aeration(do_setpoint=1.5,species=ox)); port,out='in','out'
            elif kind=='mbr': u=MBRUnit('u',m,1000.,waste_flow=100.,conditions=c,aeration=a); port,out='feed','permeate'
            elif kind=='ifas': u=IFASUnit('u',m,1000.,['in'],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,conditions=c,aeration=a); port,out='in','out'
            elif kind=='sbr': 
                ph=[SBRPhase('f',.1,feed=True),SBRPhase('r',.1,kla=100.),SBRPhase('s',.1,settle=True),SBRPhase('d',.1,decant=True)]
                kw={'feed':'batch'} if 'feed' in SBRUnit.__dataclass_fields__ else {}
                u=SBRUnit('u',m,phases=ph,full_volume=1000.,feed_flow=3000.,decant_flow=3000.,settling=InterfaceSettling(400.,200.),conditions=c,particulate_species=P,oxygen_species=ox,**kw); port,out='feed','effluent'
            elif kind=='takacs': u=TakacsClarifier('u',m,area=300.,height=4.,underflow_Q=700.,particulate_species=P); port,out='inlet','overflow'
            else: u=PrimaryClarifier('u',m,300.,settling_species=tuple(P)); port,out='inlet','effluent'
            p.add_unit(u)
            inf=m.influent(feed,Q=2000.) if kind!='sbr' else InfluentExpression(m,Q='3000*(1-step(mod(t,0.4)-0.1))',composition=feed)
            p.add_influent('feed',inf,to='u.'+port)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); s=p.solve((0.,.77),t_eval=np.array([.3,.35,.77])); e=p.stream(s,'u.'+out)
            r={'C':np.asarray(e.C)[-1].tolist(),'Q':float(e.Q[-1]),'sp':list(m.species),'w':[str(x.message)[:100] for x in w]}
        except Exception as x: r={'err':type(x).__name__+str(x)[:200]}
        OUT.write(json.dumps([n,kind,r])+'\n'); OUT.flush()
