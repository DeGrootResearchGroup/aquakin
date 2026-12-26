"""Time and evaluation count of a design search. argv: case. Prints one JSON line."""
import sys,time,json,warnings,tempfile,numpy as np,jax,jax.numpy as jnp,aquakin,aquakin.integrate.experiment_design as ED
import aquakin.integrate.discrimination as DI
from pathlib import Path
warnings.simplefilter('ignore'); case=sys.argv[1]; tag=Path(aquakin.__file__).parent.parent.name; N=dict(ev=0,search=0,rounds=0,tev=0.)
_o=ED._slsqp_design
def wrap(vg,x0,scales,*a):
    def v(x):
        s=time.perf_counter(); r=vg(x); jax.block_until_ready(r); N['ev']+=1; N['tev']+=time.perf_counter()-s; return r
    return _o(v,x0,scales,*a)
N['batch']=0
if hasattr(ED,'_DesignProgram'):
    def wrap(p,x0,*a):
        def v(x):
            s=time.perf_counter(); r=p.value_and_grad(x); jax.block_until_ready(r); N['ev']+=1; N['tev']+=time.perf_counter()-s; return r
        def b(X):
            s=time.perf_counter(); r=p.values(X); jax.block_until_ready(r); N['batch']+=1; N['tev']+=time.perf_counter()-s; return r
        return _o(ED._DesignProgram(b,v),x0,*a)
ED._slsqp_design=wrap; DI._slsqp_design=wrap
_m=ED.minimize
def mm(*a,**k): N['search']+=1; return _m(*a,**k)
ED.minimize=mm
if hasattr(ED,'_moved_samples'):
    _ms=ED._moved_samples
    def ms(*a): N['rounds']+=1; return _ms(*a)
    ED._moved_samples=ms
E=aquakin.Experiment; d=Path(tempfile.mkdtemp())
(d/'oz.yaml').write_text('''
model: {name: oz}
species: [{name: O3, units: umol/L, default_concentration: 50.0},{name: D, units: umol/L, default_concentration: 15.0},{name: M, units: umol/L, default_concentration: 1000.0}]
parameters: {k1: {value: 0.01, units: L/umol/s, transform: positive_log, bounds: [1.0e-4, 1.0]}, k2: {value: 2.0e-6, units: L/umol/s, transform: positive_log, bounds: [1.0e-8, 1.0e-3]}}
reactions: [{name: fast, rate: "k1*[O3]*[D]", stoichiometry: {O3: -1, D: -1}},{name: slow, rate: "k2*[O3]*[M]", stoichiometry: {O3: -1, M: -1}}]
''')
def oz(): m=aquakin.load_model_from_file(d/'oz.yaml'); return m,aquakin.BatchReactor(m,m.default_conditions()),jnp.array([50.,15.,1000.])
kw=dict(time_bounds=(0.,7200.),min_spacing=10.,initial_bounds={'O3':(20.,150.)}); fr=['k1','k2']; ob=dict(sigma=1.,observed_species=['O3'])
m,r,C=oz()
def f():
    if case in('n6','n8','n24'): n=int(case[1:]); return aquakin.optimize_experiment(r,E(C,np.linspace(60.,600.,n),**ob),fr,**{**kw,**({'min_spacing':5.} if n==24 else {})})
    if case=='n24wide': return aquakin.optimize_experiment(r,E(C,np.linspace(60.,86000.,24),**ob),fr,**{**kw,'time_bounds':(0.,86400.)})
    if case=='n24A': return aquakin.optimize_experiment(r,E(C,np.linspace(60.,600.,24),**ob),fr,criterion='A',**{**kw,'min_spacing':5.})
    if case=='n24nogap': return aquakin.optimize_experiment(r,E(C,np.linspace(60.,6000.,24),**ob),fr,time_bounds=(0.,7200.))
    if case=='3x10': return aquakin.optimize_experiment(r,[E(C*jnp.array([s,1.,1.]),np.linspace(60.,600.,10),**ob) for s in (.6,1.,2.)],fr,**kw)
    if case=='draws20': g=np.random.default_rng(0); p=np.asarray(m.default_parameters())*np.exp(.3*g.normal(size=(20,2))); return aquakin.optimize_experiment(r,E(C,np.linspace(60.,600.,8),**ob),fr,param_draws=p,**kw)
    if case=='base': return aquakin.optimize_experiment(r,E(C,np.linspace(60.,600.,8),**ob),fr,base=[E(C,np.linspace(100.,900.,8),**ob)],**kw)
    if case=='asm1': return aquakin.optimize_experiment(R1,E(C1,np.linspace(.01,.3,8),sigma=.5,observed_species=['SS','SO','XB_H']),['muH','bH'],time_bounds=(0.,1.),min_spacing=.005)
    if case=='bromate': return aquakin.optimize_experiment(R2,E(C2,np.linspace(30.,600.,8),sigma=1e-7,observed_species=['O3','BrO3-']),['O3_Br_direct.k1','O3_OBr_oxidation.k2'],time_bounds=(0.,3600.),min_spacing=10.)
    if case=='study':
        from aquakin.study import run_study; import yaml,shutil; g=d/'studies/s'; shutil.rmtree(g,ignore_errors=True); g.mkdir(parents=True); (g/'study.yaml').write_text(yaml.safe_dump({'study':dict(kind='design',reactor={'model':'../../oz.yaml'},observed=['O3'],free=fr,sigma=1.,time_bounds=[0.,7200.],min_spacing=10.,initial_bounds={'O3':[20.,150.]},experiments=[{'initial':{'O3':50.},'t_obs':np.linspace(60,600,8).tolist()}])})); run_study(g); return yaml.safe_load((g/'results/design.yaml').read_text())
    if case=='discr': return aquakin.optimize_discrimination((r,F1),(rb,F2),E(C,np.linspace(60.,600.,8),**ob),design=aquakin.DesignConfig(time_bounds=(0.,7200.),min_spacing=10.,initial_bounds={'O3':(20.,150.)}))
if case=='asm1': M1=aquakin.load_model('asm1'); R1=aquakin.BatchReactor(M1,M1.default_conditions()); C1=M1.concentrations({'SO':8.,'SS':20.,'SNH':10.,'XB_H':500.,'XB_A':50.})
if case=='bromate': M2=aquakin.load_model('ozone_bromate'); R2=aquakin.BatchReactor(M2,M2.default_conditions()); C2=M2.default_concentrations()
if case=='discr':
    (d/'b.yaml').write_text((d/'oz.yaml').read_text().replace('name: oz','name: b').replace('k1*[O3]*[D]','k1*[O3]*[D]/(1+0.02*[O3])')); mb=aquakin.load_model_from_file(d/'b.yaml'); rb=aquakin.BatchReactor(mb,mb.default_conditions()); tt=np.linspace(30,2000,10); Y=np.asarray(r.solve(C,t_span=(0.,2000.),t_eval=jnp.asarray(tt)).C)[:,:1]; F1,F2=(aquakin.calibrate(q,C,Y+np.random.default_rng(1).normal(0,1,Y.shape),tt,fr,observed_species=['O3'],loss='nll',sigma=1.,laplace=True) for q in (r,rb))
out=[]
for i in range(2):
    N.update(batch=0,ev=0,search=0,rounds=0,tev=0.); s=time.perf_counter(); z=f(); out.append(round(time.perf_counter()-s,2)); c=dict(N)
v=z if isinstance(z,dict) else dict(value=float(z.value),success=z.success,t=np.round(np.asarray(z.experiments[0].t_obs),3).tolist()[:6])
print(json.dumps(dict(case=case,tree=tag,first=out[0],repeat=min(out[1:]),**{k:(round(x,2) if isinstance(x,float) else x) for k,x in c.items()},value=v.get('value',v.get('optimum')),ok=v.get('success',v.get('converged')),t=v.get('t'))),flush=True)
