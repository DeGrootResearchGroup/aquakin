import sys,numpy as np,aquakin,jax.numpy as jnp,itertools
import aquakin.integrate.experiment_design as ed
new=ed._design_scale; div=lambda v0,*,logarithmic: abs(v0) if v0 else 1.0
open('work/fs.yaml','w').write('''model: {name: fs, version: "1", description: ozone fast and slow demand}
species:
  - {name: O3, units: mmol/m3, default_concentration: 100.0}
  - {name: D, units: mmol/m3, default_concentration: 15.0}
  - {name: M, units: mmol/m3, default_concentration: 1000.0}
conditions: [{name: pH, units: "-", default: 7.0}]
parameters:
  k1: {value: 0.01, units: m3/mmol/s}
  k2: {value: 2.0e-6, units: m3/mmol/s}
reactions:
  - {name: fast, rate: "k1*[O3]*[D]", stoichiometry: {O3: -1, D: -1}}
  - {name: slow, rate: "k2*[O3]*[M]", stoichiometry: {O3: -1, M: -1}}
''')
m=aquakin.load_model_from_file('work/fs.yaml');r=aquakin.BatchReactor(m,m.default_conditions());C0=m.default_concentrations()
orig=ed._slsqp_design
def G(c):
    def f(vg,x0,scale,sign,*a): return orig(vg,x0,max(1.0,float(np.abs(np.asarray(vg(x0)[1])).max())/c),sign,*a)
    return f
for n,(lo,hi),st,gap in itertools.product((4,8),((1.,1800.),),((5.,900.),(20.,1700.),(1.,400.)),(5.,30.)):
    out=[]
    for nm,s in(('g/1',1.),('g/10',10.),('g/30',30.)):
        ed._slsqp_design=G(s)
        try:
            o=aquakin.optimize_experiment(r,aquakin.Experiment(C0,jnp.linspace(*st,n),observed_species=['O3'],sigma=1.0),['k1','k2'],criterion='D',time_bounds=(lo,hi),min_spacing=gap)
            out.append(f'{nm}: {o.initial_value:.2f}->{o.value:.3f} ok={o.success}')
        except Exception as e: out.append(f'{nm}: RAISED {type(e).__name__} '+('saveat.ts must be increasing' if 'saveat' in str(e) else str(e)[:120]))
    print(n,st,gap,' | '.join(out),flush=True)
