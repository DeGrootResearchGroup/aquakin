"""A tank fed 1 g/m3, residence time 12 d, decay 2 per day times theta^(T-293.15) at T = 293.15 K (factor 1), plant clock in hours, 12 h. RIGHT: closed form."""
import warnings,numpy as np,jax.numpy as jnp,aquakin,sys; warnings.simplefilter('ignore')
from aquakin.plant import *
print(aquakin.__file__)
Y='''model: {{name: d{i}, version: "1.0", description: x, references: []}}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 1.0}}
conditions:
  - {{name: T, description: t, units: K, default: 293.15}}
reactions:
  - {{name: r1, description: d, rate: "k*theta**({{T}}-293.15)*[A]", parameters: {{k: {{value: 2.0, units: 1/d}}, theta: {{value: 1.07{u}}}}}, stoichiometry: {{A: -1}}}}
'''
D=10/120/24;  # the influent flow is per day, the clock of the model
kh=2/24.; L=D+kh; right=D/L+(1-D/L)*np.exp(-L*12); print('RIGHT',round(right,6))
for i,u in enumerate(['"-"','""',None,'dimensionless','unitless','"1"','none','gVSS/gCOD']):
    open(f'd{i}.yaml','w').write(Y.format(i=i,u='' if u is None else ', units: '+u))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m=aquakin.load_model_from_file(f'd{i}.yaml'); p=Plant('w',time_unit='h'); p.add_unit(CSTRUnit('t',model=m,volume=120.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('f',InfluentSeries.constant(m,{'A':1.0},Q=10.),to='t.in')
            s=p.solve((0.,12.),t_eval=jnp.array([12.]),y0=jnp.array([1.])); print(f'{str(u):16} time_unit {m.time_unit!s:5} A {float(s.state[-1,0]):.6f}','| warnings',[str(x.message)[:110] for x in w if 'x64' not in str(x.message) and 'unclosed' not in str(x.message)],'| check',[str(p.check())[:330]])
        except Exception as e: print(u,type(e).__name__,str(e)[:250])
