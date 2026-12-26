"""Real reactor and plant: three parallel decays; candidates that do not see every rate."""
import itertools,warnings,tempfile,numpy as np,jax.numpy as jnp,aquakin,inspect
from pathlib import Path
warnings.simplefilter('ignore'); print(aquakin.__file__); d=Path(tempfile.mkdtemp())
(d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 0.0},{name: B, units: g/m3, default_concentration: 0.0},{name: C, units: g/m3, default_concentration: 0.0}]
parameters: {ka: {value: 0.5, units: 1/d, transform: positive_log}, kb: {value: 0.3, units: 1/d, transform: positive_log}, kc: {value: 0.2, units: 1/d, transform: positive_log}, kd: {value: 0.1, units: 1/d, transform: positive_log}}
reactions: [{name: a, rate: "ka*[A]", stoichiometry: {A: -1}},{name: b, rate: "(kb+kd)*[B]", stoichiometry: {B: -1}},{name: c, rate: "kc*[C]", stoichiometry: {C: -1}}]
''')
m=aquakin.load_model_from_file(d/'m.yaml'); r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-9)); X=aquakin.Experiment; t=np.array([1.,2.,4.]); sg=.1
print(inspect.signature(X)); mk=lambda a,b,c:X(C0=jnp.array([a,b,c]),t_obs=t,sigma=sg,observed_species=['A','B','C'])
C=dict(all=(5.,5.,5.),noC=(8.,5.,0.),onlyA=(3.,0.,0.),AB=(6.,2.,0.),noA=(0.,9.,9.),nothing=(0.,0.,0.)); names=list(C)
info=lambda a,k:np.sum((k*t*a*np.exp(-k*t)/sg)**2)   # information on log k
want={n:info(C[n][0],.5) for n in names}
for c in ('D','A','E','modified_E'):
    w={n:({'D':np.log(v),'A':1/v,'E':v,'modified_E':1.}[c] if v>0 else {'D':-np.inf,'A':np.inf,'E':0.,'modified_E':np.inf}[c]) for n,v in want.items()}; orders=set(); err=0
    for p in itertools.islice(itertools.permutations(names),0,720,37):
        S=aquakin.rank_experiments(r,[mk(*C[n]) for n in p],['ka','kb','kc','kd'],criterion=c,subset=['ka']); orders.add(tuple(p[s.index] for s in S if want[p[s.index]]>0)+('|',)+tuple(sorted(p[s.index] for s in S if want[p[s.index]]==0)) if c!='modified_E' else tuple(sorted(p[s.index] for s in S[-2:])))
        err=max(err,max([abs(s.value-w[p[s.index]])/max(1,abs(w[p[s.index]])) for s in S if np.isfinite(w[p[s.index]])])); bad=[(p[s.index],s.value) for s in S if not np.isfinite(w[p[s.index]]) and s.value!=w[p[s.index]]]
    print(c,'orders',orders,'max err',f'{err:.1e}','bad',bad)
S=aquakin.rank_experiments(r,[mk(*C[n]) for n in names],['ka','kb','kc','kd'],subset=['kb']); print('subset kb, seen only as kb+kd:',[(names[s.index],s.value) for s in S])
S=aquakin.rank_experiments(r,[mk(*C[n]) for n in names],['ka','kb','kc','kd'],subset=['ka'],base=[mk(1.,0.,0.)]); print('with a base',[(names[s.index],round(s.value,4),round(s.improvement,4),round(np.log(want[names[s.index]]+info(1.,.5)),4)) for s in S])
# optimize: best single-time design for ka alone is t=1/ka=2; here 3 free times
for c in ('D','A','E'):
    o=aquakin.optimize_experiment(r,[mk(5.,0.,0.)],['ka','kb','kc','kd'],criterion=c,subset=['ka'],time_bounds=(.2,8.)); print('optimize',c,[x for x in np.round(np.asarray(o.experiments[0].t_obs),4)],'RIGHT all at 2.0 value',{'D':np.log(3*(.5*2*5*np.exp(-1)/sg)**2),'A':1/(3*(5*np.exp(-1)/sg)**2),'E':3*(5*np.exp(-1)/sg)**2}[c],'GOT',[getattr(o,k) for k in ('optimum','value','criterion_value') if hasattr(o,k)][:1])
# plant
from aquakin.plant import *
p=Plant('p',time_unit='d'); p.add_unit(CSTRUnit('t',m,volume=100.,input_port_names=['in'],conditions={})); p.add_influent('f',m.influent({'A':5.,'B':5.,'C':5.},Q=50.),to='t.in')
sets=[SensorSet([('t',x)],sigma=.1,name=n) if 'name' in inspect.signature(SensorSet).parameters else SensorSet([('t',x)],sigma=.1) for n,x in (('ABC',['A','B','C']),('A',['A']),('AC',['A','C']),('B',['B']),('BC',['B','C']))]; nm=['ABC','A','AC','B','BC']
for c in ('D','A','E'):
    res=set()
    for q in ((0,1,2,3,4),(3,1,4,0,2),(4,3,2,1,0)):
        S=plant_rank_sensor_sets(p,[sets[i] for i in q],t,['m.ka','m.kb','m.kc','m.kd'],subset=['m.ka'],criterion=c); res.add(tuple((nm[q[s.index]],float(f'{s.value:.6g}')) for s in S))
    print('plant',c,res)
D=0.5;k=.5
tt=t; import math
h=1e-5; An=lambda k:5*D/(D+k)*(1-np.exp(-(D+k)*tt)); g=(An(k*math.exp(h))-An(k*math.exp(-h)))/(2*h)/.1; print('plant RIGHT D',math.log((g**2).sum()))
