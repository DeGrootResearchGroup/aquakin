"""An ActivatedSludgeTank 'basin' observed at its own port 'basin.out': which studies and Python calls take the name?
Control: 'basin_recycle.out', the member port it stands for. Stand-alone; needs only aquakin."""
import warnings,tempfile,sys,yaml,csv,numpy as np,jax.numpy as jnp,aquakin
from pathlib import Path
from aquakin.plant import *
import aquakin.plant as AP
from aquakin.study import run_study
warnings.simplefilter('ignore'); print(aquakin.__file__); R=Path(tempfile.mkdtemp())/'p'; (R/'models').mkdir(parents=True)
(R/'models/m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 0.0},{name: B, units: g/m3, default_concentration: 0.0}]
parameters: {k: {value: 2.0, units: 1/d, transform: positive_log, bounds: [0.01, 50.0]}, q: {value: 1.0, units: 1/d, transform: positive_log, bounds: [0.01, 50.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}},{name: s, rate: "q*[B]", stoichiometry: {B: -1}}]
''')
m=aquakin.load_model_from_file(R/'models/m.yaml')
p=Plant('w',time_unit='d'); p.add_unit(ActivatedSludgeTank('basin',m,zones=[TankZone('a',50.),TankZone('b',50.)],internal_recycle=100.)); p.add_influent('feed',m.influent({'A':50.},Q=100.),to='basin.in'); p.to_spec(R/'flowsheet.yaml')
G,C='basin.out','basin_recycle.out'; T=np.array([.2,.5,1.,2.]); s=p.solve((0.,2.),t_eval=jnp.asarray(T)); Y=np.asarray(p.stream(s,C).C)+np.random.default_rng(0).normal(0,.2,(4,2)); fr=['m.k','m.q']; O=aquakin.OptimizerConfig(n_starts=1)
def say(n,f):
    r=[]
    for name in (G,C):
        try: r.append('accepts '+str(f(name)))
        except Exception as e: r.append(f'REFUSES {type(e).__name__}: '+str(e)[:230])
    print(f'{n:34} | {G}: {r[0]}\n{"":34} | {C}: {r[1]}',flush=True)
def study(n,mk):
    def f(port):
        d=R/'studies'/f'{n}_{port.split(".")[0]}'; d.mkdir(parents=True); q=mk(port)
        if 'data' in q: (d/'d.csv').write_text(f't,{port}.A,{port}.B\n'+'\n'.join(f'{t!r},{a!r},{b!r}' for t,(a,b) in zip(T.tolist(),Y.tolist()))+'\n')
        (d/'study.yaml').write_text(yaml.safe_dump({'study':q})); run_study(d); fs=sorted(x.name for x in (d/'results').iterdir()); y=d/'results'/('fit.yaml' if 'fit.yaml' in fs else 'summary.yaml')
        return yaml.safe_load(y.read_text()).get('fitted') if y.name=='fit.yaml' and y.exists() else fs[:3]
    say('study '+n,f)
ob=lambda P:[{'stream':P,'channels':['A','B']}]
tm={'t_span':[0,2],'t_eval':T.tolist()}
study('simulate, streams',lambda P:dict(kind='simulate',streams=[P],time=tm))
study('simulate, observables',lambda P:dict(kind='simulate',observables=ob(P),time=tm))
study('simulate, steady',lambda P:dict(kind='simulate',streams=[P],observables=ob(P)))
study('scenarios',lambda P:dict(kind='scenarios',scenarios={'x':{'m.k':3.}},streams=[P],observables=ob(P),time=tm))
study('fisher',lambda P:dict(kind='fisher',observables=ob(P),free=fr,t_obs=T.tolist(),sigma=.2))
study('fisher reverse',lambda P:dict(kind='fisher',observables=ob(P),free=fr,t_obs=T.tolist(),sigma=.2,sensitivity='reverse'))
study('calibrate',lambda P:dict(kind='calibrate',observables=ob(P),free=fr,data='d.csv',sigma=.2,laplace=True))
study('profile',lambda P:dict(kind='profile',observables=ob(P),free=fr,data='d.csv',sigma=.2,profile='m.k',grid=[1.8,2.,2.2]))
study('rank',lambda P:dict(kind='rank',free=fr,t_obs=T.tolist(),candidates=[{'name':'c','observables':ob(P),'sigma':.2}]))
study('posterior',lambda P:dict(kind='posterior',fit=f'calibrate_{P.split(".")[0]}',n_chains=2,n_draws=20,n_warmup=20))
o=lambda P:[(P,['A','B'])]; J=jnp.asarray(T)
say('plant.stream(solution, name)',lambda P:round(float(p.stream(s,P).C[-1,0]),3))
say('plant_fisher_information',lambda P:np.round(np.asarray(plant_fisher_information(p,o(P),J,fr,sigma=.2).matrix)[0,0],3))
say('Plant.calibrate(observables=)',lambda P:np.round(p.calibrate(Y,J,fr,observables=o(P),loss='nll',sigma=.2,optimizer=O).params,4))
say('Plant.calibrate(target=)',lambda P:np.round(p.calibrate(Y,J,fr,target=P,observed_channels=['A','B'],loss='nll',sigma=.2,optimizer=O).params,4))
say('plant_profile_likelihood',lambda P:plant_profile_likelihood(p,Y,J,fr,profile_param='m.k',grid=np.array([1.8,2.,2.2]),observables=o(P),sigma=.2).mle)
say('plant_rank_sensor_sets',lambda P:round(plant_rank_sensor_sets(p,[SensorSet(o(P),sigma=.2)],J,fr)[0].value,3))
