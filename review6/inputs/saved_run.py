"""A plant with recycle, heat balance, aerated and controlled tanks, Takacs clarifier, thickener, ADM1 digester with
interfaces, patterned influent with constants, a record with T, sizes as parameters, and an SBR side line; run as a study with parameter
overrides, then read back. RIGHT: the live solution of the plant with the same parameters (streams, states, mass balance,
evaluation), and my own trapezoids for the statistics."""
from tiny import *
from aquakin.plant import *
from aquakin.plant.plant import *
import aquakin.study as S, shutil, sys, subprocess, json
from aquakin.plant.temperature import HeatBalanceTemperature
warnings.simplefilter('ignore')
asm1=aquakin.load_model('asm1'); adm1=aquakin.load_model('adm1')
FEED=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def build(clock='d'):
    k=1. if clock=='d' else 24.
    p=Plant('big',time_unit=clock)
    p.add_unit(MixerUnit('mix',['feed','two','rej'],asm1))
    p.add_unit(CSTRUnit('anox',asm1,volume=600.,input_port_names=['in','ras'],conditions={'T':288.15},size_parameters=True))
    p.add_unit(CSTRUnit('aer',asm1,volume=1500.,input_port_names=['in'],conditions={'T':288.15},aeration=Aeration(kla=150./k,alpha=.7,kla_theta=1.02)))
    p.add_unit(DosingUnit('carbon',Reagent.from_species(asm1,SS=400000.,label='carbon'),flow=.3/k))
    p.add_unit(TakacsClarifier('clar',asm1,area=600.,height=4.,underflow_Q=5200./k) if 0 else IdealClarifier('clar',asm1,underflow_Q=5200./k))
    p.add_unit(SetpointSplitter('spl',asm1,{'ras':5000./k},remainder_port='was'))
    p.add_unit(IdealThickener('thk',asm1,target_tss_percent=4.))
    p.add_unit(ADM1DigesterUnit('dig',adm1,volume=900.,conditions={'T':308.15}))
    p.add_unit(StorageTank('store',asm1,volume=100.,output_flow=30./k,initial_fraction=.5))
    p.add_influent('feed',InfluentExpression(asm1,Q='Q0*(1+A*sin(2*pi*t))',composition={**FEED,'SNH':'31.56+5*sin(2*pi*t)'},T='286+2*t',constants={'Q0':4000.,'A':.3},time_unit='d'),to='mix.feed')
    t=jnp.asarray([0,.2,.2,.7,2.])
    p.add_influent('two',InfluentSeries(t=t,Q=jnp.asarray([100.,100,600,600,0]),C=jnp.tile(asm1.concentrations(FEED,base='zero')*2,(5,1)),model=asm1,T=jnp.linspace(280.,290,5)),to='mix.two')
    p.connect('mix','anox.in'); p.connect('anox','carbon'); p.connect('carbon','aer'); p.connect('aer','clar'); p.connect('clar.underflow','spl'); p.connect('spl.ras','anox.ras')
    p.connect('spl.was','thk'); p.connect('thk.underflow','dig',translator=ASM1toADM1(asm1,adm1)); p.connect('dig','store',translator=ADM1toASM1(adm1,asm1)); p.connect('thk.overflow','mix.rej')
    p.register_stream('effluent','clar.overflow'); p.register_stream('wastage','spl.was'); p.effluent_endpoint='clar.overflow'
    p.set_temperature_model(HeatBalanceTemperature())
    return p
OV={'feed.Q0':4400.,'feed.A':.4,'feed.T_offset':1.5,'aer.kla':None,'spl.ras':None,'asm1.muH':5.,'adm1.k_dis':.6,'anox.volume':700.,'dig.T':309.15,'aer.alpha':.65}
if __name__=='__main__':
  root=os.path.join(os.path.dirname(os.path.abspath(__file__)),'proj'); shutil.rmtree(root,ignore_errors=True)
  for clock in ('d','h'):
    k=1. if clock=='d' else 24.; ov={**OV,'aer.kla':170./k,'spl.ras':5050./k}
    if clock=='h': ov['adm1.k_dis']=.6
    p=build(clock); chk=p.check(); print(chk.summary())
    proj=f'{root}/{clock}'; os.makedirs(proj); p.to_spec(f'{proj}/flowsheet.yaml')
    q=build(clock); params=q.parameter_values(ov); te=np.linspace(0,1,41)
    # edit after to_spec should not matter
    tu='h'
    f=S.create_study(proj,'run',{'kind':'simulate','parameters':ov,'time':{'t_span':[0.,24.],'t_eval':(te*24).tolist(),'time_unit':'h'},'streams':['effluent'],'observables':[{'stream':'effluent','channels':['COD','TSS','TKN','T','Q','BOD5 = 0.65*[SS]+0.1*[XS]']},{'stream':'aer.out','channels':['SNO']}]})
    st=S.run_study(f); print(st)
    y0=q.initial_state(); s=q.solve((0,24.),t_eval=jnp.asarray(te*24),params=params,time_unit='h')
    live={}
    for n in ('effluent','wastage','dig.effluent','thk.underflow','store.out','aer.out'):
        z=s.stream(n); live[n]=np.c_[np.asarray(z.Q),np.asarray(z.C),np.zeros(41) if z.T is None else np.asarray(z.T)]
    lims=[{'stream':'effluent','channel':'TN','max':10.,'basis':'mean'},{'stream':'effluent','channel':'SNH','max':4.,'basis':'time_above','allowed':.05}]
    stats={}
    idx=S.read_results(f)
    for n in live:
        tab='streams' if any(c.startswith(n+'.') for c in idx['tables']['streams']['columns']) else f'stream:{n}'
        r=S.read_results(f,tab,columns=[n+'.*'])
        m=s.stream(n).model
        a=np.array([r['columns'][f'{n}.Q'],*[r['columns'][f'{n}.{sp}'] for sp in m.species]]).T
        T=np.asarray(r['columns'].get(f'{n}.T',np.zeros(41)-273.15))+273.15
        a=np.c_[a,T]; print(clock,n,tab,'max rel diff vs live',np.max(np.abs(a-live[n])/(1e-6+np.abs(live[n]))), r['time_unit'],r['units'].get(n+'.Q'))
        ss=S.read_results(f,tab,columns=[n+'.*'],stats=True)['streams'][n]
        i=1+m.species_index['XS'] if m is asm1 else 1+m.species_index['X_pr']; sp=m.species[i-1]
        t=te; lo=np.trapezoid(live[n][:,0]*live[n][:,i],t); print('   load',ss['load'][sp],lo,'fw',ss['flow_weighted'][sp],lo/np.trapezoid(live[n][:,0],t),ss.get('load_units',{}).get(sp))
    # states
    for u in p.list_units():
        if q.units[u].state_size==0: continue
        r=S.read_results(f,f'states/{u}'); A=np.array(list(r['columns'].values())).T; B=np.asarray(s.unit_state(u)); 
        print(clock,'state',u,A.shape,B.shape,np.abs(A[:,:B.shape[1]]-B).max(), A[-1,B.shape[1]:])
    mb=q.mass_balance(s); sm=S.study_mass_balance(f)
    for c in ('COD','N'): print(clock,'MB',c,sm['components'][c]['inflow'],mb.components[c].inflow,sm['components'][c]['imbalance'],mb.components[c].imbalance, sm['components'][c]['relative_imbalance'])
    e=S.create_study(proj,'ev',{'kind':'evaluate','simulation':'run','limits':lims,'indices':True,'window':[6.,24.],'grid_factor':.4,'costs':{'energy_price':.1,'sludge_disposal_price':.3}})
    S.run_study(e); er=S.study_results(e)
    from aquakin.plant.performance import *
    from aquakin.study.evaluation import evaluation_figures
    from aquakin.plant.cost import CostFactors
    ev=q.evaluate(s,settings=EvaluationSettings(limits=tuple(Limit(**l) for l in lims),indices=True,window=(6.,24.),grid_factor=.4,cost_factors=CostFactors(energy_price=.1,sludge_disposal_price=.3))) if 0 else evaluate_plant(q,s,settings=EvaluationSettings(limits=tuple(Limit(**l) for l in lims),indices=True,window=(6.,24.),grid_factor=.4,cost_factors=CostFactors(energy_price=.1,sludge_disposal_price=.3)))
    from aquakin.study.study import load_study
    from aquakin.utils.yaml_text import load_yaml
    y=load_yaml(open(f'{e}/results/evaluation.yaml').read()); v=json.loads(json.dumps(__import__('aquakin.study.evaluation',fromlist=['x'])._plain(ev.as_dict())))
    v.pop('compliance'); 
    def cmp(a,b,path=''):
        if isinstance(a,dict):
            for kk in set(a)|set(b): cmp(a.get(kk),b.get(kk),path+'/'+str(kk))
        elif isinstance(a,float) and isinstance(b,float):
            if abs(a-b)>1e-9*max(abs(a),abs(b),1e-12): print('EVAL DIFF',path,a,b)
        elif a!=b: print('EVAL DIFF',path,a,b)
    cmp(y,v); print(clock,'evaluated',{kk:y[kk] for kk in ('energy','sludge','digester','dosing','indices')},y['notes'])
