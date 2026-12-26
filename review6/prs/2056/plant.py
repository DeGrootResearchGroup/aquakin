"""Plant profile of a control-law constant (kla gain c.g) with a prior, one and two channels, sigma given / estimated; and a profile study with a model-declared prior, reopened. RIGHT: matrix exponential + SciPy."""
import sys,warnings,tempfile,shutil,yaml,numpy as np,jax.numpy as jnp,aquakin
from pathlib import Path
from scipy.optimize import minimize_scalar,brentq
from scipy.linalg import expm
from aquakin.plant import *
warnings.simplefilter('ignore'); print(aquakin.__file__); R=Path(tempfile.mkdtemp())/'p'; (R/'models').mkdir(parents=True)
(R/'models/m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 1.0},{name: B, units: g/m3, default_concentration: 0.0}]
parameters: {k: {value: 0.1, units: 1/d, transform: positive_log, bounds: [0.001, 5.0], prior: {mean: 0.13, std: 0.01}}, k2: {value: 0.05, units: 1/d, transform: positive_log, bounds: [0.001, 5.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}},{name: q, rate: "k2*[B]", stoichiometry: {B: -1}}]
''')
m=aquakin.load_model_from_file(R/'models/m.yaml')
p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={},aeration=Aeration(species="A",kla_signal="s",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="s",law="g",constants={"g":.2})); p.connect("t.out","c.measured"); p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in"); to=np.linspace(1.,15.,15)
def cf(k,g,k2=.05): M=np.array([[-.1-k-g,0,.1+4*g],[k,-.1-k2,0],[0,0,0]]); return np.array([(expm(M*t)@[1.,0,1.])[:2] for t in to])
D=cf(.1,.2)+.03*np.random.default_rng(0).normal(size=(15,2)); grid=np.linspace(.1,.34,17)
for n in (1,2):
  for sig in (.03,'estimate'):
    for pr in (None,(.25,.01)):
        L=lambda k,g:((7.5*np.log(((cf(k,g)-D)[:,:n]**2).sum(0))).sum() if sig=='estimate' else .5*((cf(k,g)-D)[:,:n]**2).sum()/.03**2)+(0 if pr is None else .5*((g-pr[0])/pr[1])**2)
        P=lambda g:minimize_scalar(lambda x:L(np.exp(x),g),bounds=(-6,1),method='bounded',options=dict(xatol=1e-9)).fun
        b=minimize_scalar(P,bounds=(.1,.34),method='bounded',options=dict(xatol=1e-8)); dl=np.array([P(g) for g in grid]); dl-=dl.min()
        try:
            r=plant_profile_likelihood(p,D[:,:n],to,['m.k'],grid=grid,profile_param='c.g',observables=[('t',['A','B'][:n])],sigma=sig,priors=None if pr is None else aquakin.PriorConfig(extra={'c.g':pr},use_model=False))
            e=[None if (P(x)-b.fun)<r.delta else brentq(lambda g:P(g)-b.fun-r.delta,min(x,b.x),max(x,b.x)) for x in (.02,1.5)]
            print(n,'ch sigma',sig,'prior',pr,'max|d loss|',f'{np.abs(r.delta_loss-dl).max():.1e}','GOT ci',r.ci,'RIGHT',e,'delta',float(r.delta))
        except Exception as x: print(n,sig,pr,type(x).__name__,str(x)[:200])
# study
from aquakin.study import run_study,study_results,check_study,read_results
p.to_spec(R/'flowsheet.yaml')
for up in (False,True):
    d=R/f'studies/s{up}'; d.mkdir(parents=True); (d/'d.csv').write_text('t,t.A,t.B\n'+'\n'.join(f'{a},{x!r},{y!r}' for a,(x,y) in zip(to,D.tolist()))+'\n'); g=np.linspace(.06,.18,17)
    (d/'study.yaml').write_text(yaml.safe_dump({'study':dict(kind='profile',profile='m.k',free=['m.k','m.k2'],observables=[{'stream':'t','channels':['A','B']}],data='d.csv',sigma=.03,use_priors=up,grid=g.tolist())}))
    try:
        run_study(d); q=yaml.safe_load((d/'results/profile.yaml').read_text())
        L=lambda k,k2:.5*((cf(k,.2,k2)-D)**2).sum()/.03**2+(.5*((k-.13)/.01)**2 if up else 0); P=lambda k:minimize_scalar(lambda x:L(k,np.exp(x)),bounds=(-7,1),method='bounded',options=dict(xatol=1e-9)).fun; b=minimize_scalar(P,bounds=(.05,.2),method='bounded',options=dict(xatol=1e-8))
        print('study use_priors',up,q,'RIGHT',[brentq(lambda k:P(k)-b.fun-1.92,x,b.x) if x<b.x else brentq(lambda k:P(k)-b.fun-1.92,b.x,x) for x in (.03,.3)],'reopened',study_results(d)['summary']['ci'],check_study(d).state,read_results(d,'profile')['columns'].keys())
    except Exception as x: print('study',up,type(x).__name__,str(x)[:300])
