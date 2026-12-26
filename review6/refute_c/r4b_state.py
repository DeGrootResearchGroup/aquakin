"""A STATE-defined excursion: A -> B -> C, alarm when B rises above f of its (closed-form) peak. Is it caught at default settings, and
how narrow must the excursion be to be missed? Then ozone-like second dose: B(t) far below, dose event, B again."""
from m import *
def chain(k1,k2):
    t=f'''model: {{name: abc, version: "1.0", description: "chain", references: []}}
species:
''' + "".join(f'  - {{name: {s}, description: d, units: mol/L, default_concentration: {v}}}\n' for s,v in (("A",1.),("B",.1),("C",.1)))+f'''conditions: []
reactions:
  - {{name: a, description: d, rate: "k1*[A]", parameters: {{k1: {{value: {k1}, units: "1/h"}}}}, stoichiometry: {{A: -1, B: 1}}}}
  - {{name: b, description: d, rate: "k2*[B]", parameters: {{k2: {{value: {k2}, units: "1/h"}}}}, stoichiometry: {{B: -1, C: 1}}}}
'''
    f=tempfile.NamedTemporaryFile("w",suffix=".yaml",delete=False); f.write(t); f.close(); return aq.load_model_from_file(f.name)
from scipy.optimize import brentq
for k1,k2 in ((.3,.1),(5.,.02),(50.,.5)):
    m=chain(k1,k2); B=lambda t:k1/(k2-k1)*(np.exp(-k1*t)-np.exp(-k2*t)); tp=np.log(k1/k2)/(k1-k2); pk=B(tp)
    for o in (3,5):
      out=[]
      r=aq.BatchReactor(m,aq.SpatialConditions(fields={}),settings=aq.SolverSettings(integrator=aq.IntegratorConfig(order=o)))
      for f in (.9,.97,.99,.997,.999,.9999):
        th=float(f*pk); on=brentq(lambda t:B(t)-th,0,tp); off=brentq(lambda t:B(t)-th,tp,100*tp+100)
        s=r.solve(jnp.array([1.,0.,0.]),(0.,48.),events=[aq.Event(cond_fn=lambda t,y,p,th=th:y[1]-th,direction=1,name="x")]); out.append((f,"ok" if len(s.events_log)==1 and abs(s.events_log[0][0]-on)<2e-2*tp else f"GOT {s.events_log} right {on:.3f}-{off:.3f}"))
      print(k1,k2,"order",o,out)
