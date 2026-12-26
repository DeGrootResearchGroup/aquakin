"""SBR run and an event run saved, reopened in this and (arg 'r') a fresh process: evaluate, stream averages, mass balance vs the live solution. RIGHT: the live solution's figures (checked by hand in ok_sbr scripts) """
import sys,os,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from plants import *; import pathlib,shutil
m=mod('asm1'); D=pathlib.Path(__file__).parent/'saved_runs'; C={'T':288.15}
PH=[SBRPhase('fill',.1,feed=True),SBRPhase('react',.15,kla=240.),SBRPhase('settle',.05,settle=True),SBRPhase('decant',.1,decant=True),SBRPhase('waste',.01,waste=True),SBRPhase('idle',.09)]
def sbr():
    p=aquakin.Plant('p',time_unit='d'); p.add_unit(SBRUnit('sbr',m,PH,full_volume=1500.,decant_flow=4500.,feed_flow=None,waste_flow=2000.,settling=InterfaceSettling(400.,200.),initial_fraction=.5,conditions=C,feed='continuous',initial_concentrations=m.concentrations(SEED))); p.add_influent('f',m.influent(FEED,Q=1000.),to='sbr.feed'); p.register_stream('effluent','sbr.effluent'); p.register_stream('wastage','sbr.waste'); return p
def ev():
    p=line(m,m.influent(FEED,Q=1000.)); fl=[(u,e) for u,es in p.state_names().items() for e in es]; i=fl.index(('aerobic','XB_H')); return p,[aquakin.Event(at_times=[.5],apply=lambda t,y,q:y.at[i].multiply(.5),name='x')]
S=aquakin.EvaluationSettings(indices=True)
def show(p,s): 
    e=p.evaluate(s,settings=S); mb=p.mass_balance(s)
    return dict(eff={k:v['mean'] for k,v in e.effluent.items()},load={k:v['load'] for k,v in e.effluent.items()},sl=e.sludge,en=e.energy,notes=e.notes,mb={k:(c.inflow,c.outflow,c.gas,c.accumulation,c.imbalance) for k,c in mb.components.items()})
if len(sys.argv)<2:
    shutil.rmtree(D,ignore_errors=True); D.mkdir(); O={}
    for k,(n) in {'fine':501,'mid':51,'coarse':9}.items():
        p=sbr(); s=p.solve((0.,2.),jnp.linspace(0,2,n)); O['sbr_'+k]=show(p,s); s.save(D/('sbr_'+k),streams=['effluent','wastage'])
    for k,n in {'fine':401,'coarse':21}.items():
        p,E=ev(); s=p.solve((0.,2.),jnp.linspace(0,2,n),y0=seedmlss(p,m,SEED),events=E); O['ev_'+k]=show(p,s); s.save(D/('ev_'+k),streams=['effluent','wastage'])
    pickle.dump(O,open(D/'o.pkl','wb'))
    for k,v in O.items(): print(k,v)
else:
    O=pickle.load(open(D/'o.pkl','rb'))
    for k in O:
        p=sbr() if k[0]=='s' else ev()[0]; p.solve((0.,.001)); from aquakin.study.restore import saved_solution; s,_=saved_solution(p,D/k,None,'','')
        n=show(p,s)
        for a in ('eff','load','sl','en'):
            for q in O[k][a]:
                u,v=O[k][a][q],n[a].get(q)
                if isinstance(u,float) and abs(u-v)>1e-6*abs(u): print(k,a,q,'live',u,'reopened',v)
        print(k,n['notes']); print('  live mb',O[k]['mb']['COD'],'\n  back mb',n['mb']['COD'])
