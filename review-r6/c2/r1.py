from h import *
import aquakin, numpy as np, re
from aquakin.study import run_study, write_trajectory
from aquakin_ui.results import analysis_view, steady_table
d=tank('res'); f=d/'flowsheet.yaml'; f.write_text(f.read_text().replace('Q: 1000.0','Q: "1000 + 400*sin(2*pi*t)"').replace('effluent: tank.out','effluent: tank.out'))
P=aquakin.Plant.from_spec(f); t=np.linspace(0.1,2.0,12); pp=P.parameter_values({'asm1.muA':0.6,'asm1.KNH_A':1.0}); s=P.solve((0.,2.),t_eval=t,params=pp); st=P.stream(s,'effluent',pp)
rng=np.random.default_rng(1)
FIT=dict(free=['asm1.muA','asm1.KNH_A'],observables=[{'stream':'effluent','channels':['SNH','SNO']}],t_span=[0,2.0])
S={
 'fisher':dict(kind='fisher',t_obs=[0.5,1.0,1.5,2.0],sigma=[0.5,0.5],**FIT),
 'rank':dict(kind='rank',free=['asm1.muA','asm1.bA'],t_obs=[0.5,1.0,2.0],t_span=[0,2.0],criterion='A',candidates=[{'name':'nh4','sigma':0.3,'observables':[{'stream':'effluent','channels':['SNH']}]},{'name':'no3','sigma':0.3,'observables':[{'stream':'effluent','channels':['SNO']}]},{'name':'flow','sigma':0.3,'observables':[{'stream':'effluent','channels':['Q']}]}],base={'name':'on','sigma':1.0,'observables':[{'stream':'effluent','channels':['SNH','SNO']}]}),
 'cal':dict(kind='calibrate',data='data.csv',estimate_sigma=True,laplace=True,transforms={'asm1.muA':'positive_log','asm1.KNH_A':'positive_log'},parameters={'asm1.muA':0.8},**FIT),
 'prof':dict(kind='profile',data='data.csv',sigma=[0.5,0.5],profile='asm1.muA',grid=[0.5,0.55,0.6,0.65,0.7],transforms={'asm1.KNH_A':'positive_log'},free=['asm1.muA','asm1.KNH_A'],observables=FIT['observables'],t_span=[0,2.0]),
 'sim':dict(kind='simulate',time={'t_span':[0,10],'t_eval':{'start':0,'stop':10,'num':201}},streams=['effluent'],observables=[{'stream':'effluent','channels':['TSS','TN','SNH','Q','T']}]),
 'simh':dict(kind='simulate',time={'t_span':[0,48],'t_eval':{'start':0,'stop':48,'num':49},'time_unit':'h'},streams=['effluent'],observables=[{'stream':'effluent','channels':['SNH','Q']}]),
 'ev':dict(kind='evaluate',simulation='sim',window=[3,10],channels=['TN','SNH'],limits=[{'stream':'effluent','channel':'SNH','max':1.0},{'stream':'effluent','channel':'TN','max':30.0,'basis':'percentile','q':95},{'stream':'effluent','channel':'SNH','max':1.0,'basis':'time_above','allowed':0.05}]),
 'evh':dict(kind='evaluate',simulation='simh',window=[24,48],channels=['SNH']),
 'sc':dict(kind='scenarios',sweep={'asm1.muA':{'start':0.4,'stop':0.8,'num':3},'tank.kla':[60.0,120.0]},window=[3,10],limits=[{'stream':'effluent','channel':'SNH','max':2.0}],time={'t_span':[0,10],'t_eval':{'start':0,'stop':10,'num':101}},streams=['effluent']),
 'post':dict(kind='posterior',fit='cal',n_draws=60,n_warmup=40,n_chains=2),
}
import sys
only=sys.argv[1:] or list(S)
for n,x in S.items():
    p=d/'studies'/n; p.mkdir(parents=True,exist_ok=True); (p/'study.yaml').write_text(yaml.safe_dump({'study':x}))
    if x.get('data'): write_trajectory(p/'data.csv',t,{'effluent.SNH':np.asarray(st.C_named('SNH'))+0.3*rng.standard_normal(12)*0.3,'effluent.SNO':np.asarray(st.C_named('SNO'))+0.3*rng.standard_normal(12)})
wk=InProcessWorker()
for n in only:
    print('########',n,flush=True); t0=time.time()
    try: r=run_study(d/'studies'/n); print('state',r.state,r.reasons)
    except Exception as x: print('ERR',type(x).__name__,str(x)[:500]); continue
    print('t',round(time.time()-t0,1))
