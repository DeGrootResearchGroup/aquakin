"""Every fitting, profiling, design and sampling entry point called with whole numbers (numpy int, list, jax int) and with floats: must be equal."""
import warnings,tempfile,sys,numpy as np,jax.numpy as jnp,aquakin,traceback
from pathlib import Path
from aquakin.plant import *
import aquakin.plant as AP
warnings.simplefilter('ignore'); print(aquakin.__file__); d=Path(tempfile.mkdtemp()); L=aquakin
(d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 10.0},{name: B, units: g/m3, default_concentration: 1.0}]
parameters: {k: {value: 1.0, units: 1/d, transform: positive_log, bounds: [0.01, 50.0]}, q: {value: 1.0, units: 1/d, transform: positive_log, bounds: [0.01, 50.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}},{name: s, rate: "q*[B]", stoichiometry: {B: -1}}]
''')
m=L.load_model_from_file(d/'m.yaml'); r=L.BatchReactor(m,m.default_conditions()); T=np.array([1,2,3,5]); 
def f(k,q,a,b): t=T.astype(float); A=a*np.exp(-k*t); return np.c_[A,b*np.exp(-q*t)+a*k/(q-k)*(np.exp(-k*t)-np.exp(-q*t))]
Yf=f(.45,.7,55.,3.5); Y=np.rint(Yf).astype(int)
kinds={'float':lambda x:np.asarray(x,float),'npint':lambda x:np.asarray(x,int),'list':lambda x:np.asarray(x,int).tolist(),'jaxint':lambda x:jnp.asarray(np.asarray(x,int)),'floatlist':lambda x:np.asarray(x,float).tolist(),'int32':lambda x:np.asarray(x,np.int32)}
def flat(o):
    out=[]
    def g(x):
        if x is None or isinstance(x,(str,bool)): return
        if isinstance(x,dict): [g(x[k]) for k in x]; return
        if isinstance(x,(list,tuple)): [g(y) for y in x]; return
        try: out.extend(np.ravel(np.asarray(x,float)).tolist())
        except Exception: pass
    g(o); return np.array(out)
p=Plant('p',time_unit='d'); p.add_unit(CSTRUnit('t',m,volume=100.,input_port_names=['in'],conditions={})); p.add_influent('f',m.influent({'A':50.,'B':5.},Q=30.),to='t.in'); py=[60,2]; pp=np.r_[1,1]; Tpl=np.rint(np.asarray(p.solve((0.,5.),y0=jnp.array([60.,2.]),params=jnp.array([.45,.7]),t_eval=jnp.asarray(T.astype(float))).state)).astype(int)
O=L.OptimizerConfig(n_starts=1); IC=lambda s,c:L.FreeICConfig(s,bounds=(c(1).item() if hasattr(c(1),'item') else 1,c(200).item() if hasattr(c(200),'item') else 200))
C0=[50,4]; P0=[1,1]; fr=['k','q']; pf=['m.k','m.q']; X=L.Experiment
E={
'calibrate':lambda c:(lambda z:(z.params,z.ic_named,z.params_named_std,z.loss))(L.calibrate(r,c(C0),c(Y),c(T),fr,initial_params=c(P0),loss='nll',sigma=1,laplace=True,free_ic=IC(['A'],c),optimizer=O)),
'calibrate bounds':lambda c:(lambda z:(z.params,z.loss))(L.calibrate(r,c(C0),c(Y),c(T),fr,initial_params=c(P0),loss='nll',sigma='estimate',optimizer=L.OptimizerConfig(n_starts=1,bounds={'k':(c(1).item() if hasattr(c(1),'item') else 1,3),'q':(1,3)}))),
'calibrate 2 batches':lambda c:(lambda z:(z.params,z.ic_named))(L.calibrate(r,[c(C0),c([20,1])],[c(Y),c(np.rint(f(.45,.7,20.,1.)))],[c(T),c(T)],fr,initial_params=c(P0),loss='mse',free_ic=IC(['A','B'],c),optimizer=O)),
'fixed total':lambda c:(lambda z:(z.params,z.ic_named))(L.calibrate(r,c(C0),c(Y),c(T),fr,initial_params=c(P0),loss='mse',free_ic=L.FreeICConfig(['A','B'],fixed_total=True),optimizer=O)),
'fit':lambda c:L.fit(r,c(C0),c(Y),c(T),fr,initial_params=c(P0)).params,
'profile rate':lambda c:(lambda z:(z.loss,z.ci))(L.profile_likelihood(r,c(C0),c(Y),c(T),fr,profile_param='k',grid=np.linspace(.3,.7,5),sigma=1,initial_params=c(P0),free_ic=IC(['A'],c),optimizer=O)),
'profile pool':lambda c:(lambda z:(z.loss,z.ci))(L.profile_likelihood(r,c(C0),c(Y),c(T),fr,profile_ic='A',grid=c([48,52,56,60]),sigma='estimate',initial_params=c(P0),free_ic=IC(['A','B'],c),optimizer=O)),
'fisher':lambda c:(lambda z:z.matrix)(L.fisher_information(r,X(C0=c(C0),t_obs=c(T),sigma=1),fr,params=c([1,2]),free_ic=L.FreeICConfig(['A']))),
'rank':lambda c:[(s.index,s.value) for s in L.rank_experiments(r,[X(C0=c(C0),t_obs=c(T),sigma=1),X(C0=c([9,0]),t_obs=c(T),sigma=1)],fr,params=c([1,2]))],
'optimize_experiment':lambda c:(lambda z:(z.value,[(e.t_obs,e.C0) for e in z.experiments]))(L.optimize_experiment(r,[X(C0=c(C0),t_obs=c(T),sigma=1)],fr,params=c([1,2]),time_bounds=(0,8),initial_bounds={'A':(c(5).item() if hasattr(c(5),'item') else 5,80)})),
'sample_posterior':lambda c:L.sample_posterior(result=L.calibrate(r,c(C0),c(Y),c(T),fr,initial_params=c(P0),loss='nll',sigma=1,laplace=L.LaplaceConfig(include_ic=True),free_ic=IC(['A'],c),optimizer=O),reactor=r,config=L.SamplerConfig(n_chains=2,n_draws=30,n_warmup=30)).draws,
'band':lambda c:(lambda z:(z.predictive_band(r,c(C0),c(T),n_draw=5).median))(L.calibrate(r,c(C0),c(Y),c(T),fr,initial_params=c(P0),loss='nll',sigma=1,laplace=True,optimizer=O)),
'Plant.calibrate':lambda c:(lambda z:(z.params,z.ic_named,z.loss))(p.calibrate(c(Tpl),c(T),pf,target='t',y0=c(py),params=c(pp),loss='nll',sigma=1,free_ic=L.FreeICConfig(['t.A'],bounds=(1,200)))),
'Plant.calibrate no ic':lambda c:(lambda z:(z.params,z.loss))(p.calibrate(c(Tpl),c(T),pf,target='t',y0=c(py),params=c(pp),loss='nll',sigma=1)),
'Plant 2 runs':lambda c:(lambda z:(z.params,z.ic_named))(p.calibrate([c(Tpl),c(Tpl)],[c(T),c(T)],pf,target='t',y0=[c(py),c(py)],params=c(pp),loss='nll',sigma=1)),
'plant profile':lambda c:(lambda z:(z.loss,z.ci))(plant_profile_likelihood(p,c(Tpl),c(T),pf,profile_param='m.k',grid=np.linspace(.3,.7,5),target='t',y0=c(py),params=c(pp),sigma=1)),
'plant fisher':lambda c:plant_fisher_information(p,[('t',['A','B'])],c(T),pf,y0=c(py),params=c([1,2]),sigma=1).matrix,
'plant rank':lambda c:[(s.index,s.value) for s in plant_rank_sensor_sets(p,[SensorSet([('t',['A','B'])],sigma=1),SensorSet([('t',['A'])],sigma=1)],c(T),['m.k'],params=c([1,2]),y0=c(py))],
'plant solve/steady':lambda c:(p.solve((0,5),y0=c(py),params=c([1,2]),t_eval=c(T)).state,p.steady_state(c([1,2])).state),
'reactor solve':lambda c:r.solve(jnp.asarray(c(C0)),params=jnp.asarray(c([1,2])),t_span=(0,5),t_eval=jnp.asarray(c(T))).C,
}
only=sys.argv[1:]; DUMP={}
for n,g in E.items():
    if only and not any(o in n for o in only): continue
    res={}
    for k,c in kinds.items():
        try: res[k]=flat(g(c))
        except Exception as e: res[k]=type(e).__name__+' '+str(e).replace('\n',' ')[:110]
    b=res['float']; s=[]; DUMP[n]=b
    for k,v in res.items():
        if k=='float': continue
        s.append(k+(' same' if isinstance(v,np.ndarray) and isinstance(b,np.ndarray) and v.shape==b.shape and np.array_equal(v,b,equal_nan=True) else f' maxrel {np.nanmax(np.abs(v-b)/np.maximum(np.abs(b),1e-12)):.1e} <<<' if isinstance(v,np.ndarray) and isinstance(b,np.ndarray) and v.shape==b.shape else f' {v} <<<'))
    print(f'{n:22}',(b[:4].round(5).tolist() if isinstance(b,np.ndarray) else b),'|',' ; '.join(s),flush=True)

np.save('dump_'+Path(aquakin.__file__).parent.parent.name,DUMP,allow_pickle=True)
