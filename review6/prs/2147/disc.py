"""optimize_discrimination: designs against a grid / multi-start, order, spacing, window, message; starts disturbed. One JSON line per run."""
import sys,json,time,warnings,tempfile,numpy as np,jax.numpy as jnp,aquakin,itertools,aquakin.integrate.experiment_design as ED,aquakin.integrate.discrimination as DI
from pathlib import Path
warnings.simplefilter('ignore'); tag=Path(aquakin.__file__).parent.parent.name; d=Path(tempfile.mkdtemp()); E=aquakin.Experiment
# record which result object the returned design came from
LOG={}
_o=ED._slsqp_design
def wrap(vg,x0,scales,sign,layout,window,mi,tol):
    x,res=_o(vg,x0,scales,sign,layout,window,mi,tol); LOG.update(value=sign*float(vg(x)[0]),resfun=[float(res.fun*s) for s in scales] if isinstance(scales,tuple) else [sign*float(vg(np.clip(res.x,0,1))[0])],status=int(res.status),x=np.asarray(x),resx=np.asarray(res.x)); return x,res
DI._slsqp_design=wrap
B='''
model: {name: %s}
species: [{name: S, units: g/m3, default_concentration: 20.0},{name: P, units: g/m3, default_concentration: 0.0}]
parameters: {k: {value: %s, units: %s, transform: positive_log, bounds: [1.0e-4, 1000.0]}, K: {value: 5.0, units: g/m3, transform: positive_log, bounds: [0.01, 1000.0]}}
reactions: [{name: r, rate: "%s", stoichiometry: {S: -1, P: 1}}]
'''
(d/'a.yaml').write_text(B%('a','8.0','g/m3/d','k*[S]/(K+[S])')); (d/'b.yaml').write_text(B%('b','1.0','1/d','k*[S]*K/K'))
ma,mb=(aquakin.load_model_from_file(d/f'{q}.yaml') for q in 'ab'); ra,rb=(aquakin.BatchReactor(q,q.default_conditions()) for q in (ma,mb)); C=jnp.array([20.,0.]); tt=np.linspace(.2,3,8); Y=np.asarray(ra.solve(C,t_span=(0.,3.),t_eval=jnp.asarray(tt)).C)[:,:1]+np.random.default_rng(0).normal(0,.3,(8,1))
fa=aquakin.calibrate(ra,C,Y,tt,['k','K'],observed_species=['S'],loss='nll',sigma=.3,laplace=True); fb=aquakin.calibrate(rb,C,Y,tt,['k'],observed_species=['S'],loss='nll',sigma=.3,laplace=True); A,Bm=(ra,fa),(rb,fb)
def score(times,c,C0=C): return aquakin.rank_discrimination(A,Bm,[E(C0,np.asarray(q,float),sigma=.3) for q in times],criterion=c)
cases={
 'one sample, 0-10':(1,(0.,10.),0.,None),'two, 0-10, gap .5':(2,(0.,10.),.5,None),'three, 2-30, gap 1':(3,(2.,30.),1.,None),'four, 0-200, gap .2':(4,(0.,200.),.2,None),'four, .5-60, gap 2':(4,(.5,60.),2.,None),'three+dose, 0-20, gap .3':(3,(0.,20.),.3,{'S':(2.,60.)}),'full window, 5, 0-4 gap 1':(5,(0.,4.),1.,None)}
crits=('buzzi_ferraris','hunter_reiner')
for n,(k,w,gap,ib) in cases.items():
  for c in crits:
    st=np.linspace(w[0]+.05*(w[1]-w[0]),w[1]-.05*(w[1]-w[0]),k) if 'full' not in n else np.arange(5.)
    best=None
    if k<=2 or n.startswith('three,'):
        g=np.unique(np.r_[np.linspace(*w,41 if k==1 else 25),w[0]+(w[1]-w[0])*.5**np.arange(0,9),np.linspace(w[0],min(w[1],w[0]+4),17)]); q=[z for z in itertools.combinations(g,k) if k==1 or min(np.diff(z))>=gap]
        if len(q)>1500: q=[q[i] for i in np.random.default_rng(0).choice(len(q),1500,replace=False)]
        best=score(q,c)[0].value
    for e in (0.,1e-12,1e-9,1e-6,'trap','late'):
        s0=st.copy(); 
        if e=='trap': s0=np.array([w[0]+i*gap*(1+1e-9) if gap else w[0]+.01*i*(w[1]-w[0]) for i in range(k)])
        elif e=='late': s0=np.array([w[1]-(k-1-i)*(gap*(1+1e-9) or .01*(w[1]-w[0])) for i in range(k)])
        elif e: s0=np.clip(st*(1+e*np.random.default_rng(3).uniform(-1,1,k)),*w)
        if e in(1e-12,1e-9,1e-6) and 'full' in n: continue
        try:
            t0=time.perf_counter(); z=aquakin.optimize_discrimination(A,Bm,E(C,s0,sigma=.3),criterion=c,design=aquakin.DesignConfig(time_bounds=w,min_spacing=gap,initial_bounds=ib)); u=np.asarray(z.experiments[0].t_obs)
            chk=aquakin.rank_discrimination(A,Bm,[z.experiments[0]],criterion=c)[0].value
            bad=[]; 
            if np.any(np.diff(u)<gap*(1-1e-9)-1e-12) or np.any(np.diff(u)<0): bad.append('spacing')
            if u[0]<w[0]-1e-12 or u[-1]>w[1]+1e-12: bad.append('window')
            if abs(chk-z.value)>1e-6*max(1,abs(z.value)): bad.append(f'value {z.value} vs rescored {chk}')
            if z.value<z.initial_value-1e-9: bad.append('worse than start')
            if not any(abs(f-LOG['value'])<=1e-6*max(1,abs(LOG['value'])) for f in LOG['resfun']): bad.append(f"result object of another design: its {LOG['resfun']} returned {LOG['value']}")
            print(json.dumps(dict(case=n,crit=c,start=str(e),tree=tag,value=round(float(z.value),6),grid=best and round(best,6),ok=z.success,msg=z.message[:40],nit=z.n_iter,s=round(time.perf_counter()-t0,1),t=np.round(u,4).tolist(),C0=round(float(z.experiments[0].C0[0]),3),bad=bad)),flush=True)
        except Exception as x: print(json.dumps(dict(case=n,crit=c,start=str(e),tree=tag,err=type(x).__name__+str(x)[:200])),flush=True)
