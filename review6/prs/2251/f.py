exec(open("2251/a.py").read().split("if __name__")[0])
import types
def w(tag,f):
  with warnings.catch_warnings(record=True) as c:
    warnings.simplefilter("always")
    try: r=f()
    except Exception as e: r=None; print("RAISES",tag,type(e).__name__,str(e)[:300])
  u=[x for x in c]; print(tag,"->",len(u),*[f"\n     {x.category.__name__} {x.filename.split('/')[-1]}:{x.lineno} {str(x.message)[:420]}" for x in u],flush=True); return r
def fill(p):
  q=mk()
  p.__dict__.update({k:v for k,v in q.__dict__.items()}); return p
class Sub(Plant):
  def initial_state(self): return 2*super().initial_state()
class Many(Plant):
  def initial_state(self): return super().initial_state()
  def rhs(self,*a,**k): return super().rhs(*a,**k)
  def default_parameters(self,*a,**k): return super().default_parameters(*a,**k)
class SolveO(Plant):
  def solve(self,*a,**k): return super().solve(*a,**k)
class Prop(Plant):
  @property
  def total_volume(self): return 1.
class Grand(Sub): pass
class Mix: 
  def initial_state(self): return 3*super().initial_state()
class M2(Mix,Plant): pass
class Priv(Plant):
  def _build_topology(self,*a,**k): return super()._build_topology(*a,**k)
def build(C):
  p=C("p",time_unit="d"); src=mk()
  for u in src.units.values(): p.add_unit(u)
  p.connect("mix.out","anox.in"); p.connect("anox.out","aer.in"); p.connect("aer.out","clar.inlet"); p.connect("clar.underflow","spl.in"); p.connect("spl.ras","mix.ras")
  p.add_influent("feed",m.influent(F,Q=500.),to="mix.feed"); return p
w("plain Plant",lambda:sv(build(Plant)))
for C in (Sub,Many,SolveO,Prop,Grand,M2,Priv):
  p=build(C); w(C.__name__+" solve",lambda:sv(p)); 
p=build(Sub); w("again 1",lambda:sv(p)); w("again 2",lambda:sv(p)); setattr(p.units["aer"],"volume",900.); w("after an edit",lambda:sv(p))
for k,f in {"steady":lambda p:p.steady_state(max_iter=60,fallback=False),"compile":lambda p:p.compile(),"derivative":lambda p:p.derivative(p.initial_state()),"sens":lambda p:p.solve_sensitivity(p.default_parameters(),[n for n in p.parameter_names() if n.endswith("muH")][:1],t_span=(0.,1.),t_eval=TE,y0=Plant.initial_state(p))}.items():
  p=build(Sub); w("first "+k,lambda:f(p))
def cal(p):
  n=[x for x in p.parameter_names() if x.endswith("muH")][0]
  return p.calibrate(np.full((2,1),5.),TE,[n],t_span=(0.,1.),observables=[("clar.overflow",["SNH"])],optimizer=None) if 0 else p.calibrate(np.full((2,1),5.),TE,[n],t_span=(0.,1.),observables=[("clar.overflow",["SNH"])])
p=build(Sub); w("calibrate",lambda:cal(p))
p=build(Sub); w("copy",lambda:sv(copy.deepcopy(p)))
p=build(Plant); p.initial_state=types.MethodType(lambda s:2*Plant.initial_state(s),p); w("assigned",lambda:sv(p))
p=build(Plant); sv(p); p.initial_state=lambda:2*Plant.initial_state(p); w("assigned after a solve",lambda:sv(p))
s=w("solve",lambda:sv(build(Plant))); c=s.plant
for n in ("add_unit","connect","set_temperature","solve","steady_state","nonsense","_nonsense","calibrate"):
  try: print(n,type(getattr(c,n)).__name__)
  except AttributeError as e: print(n,"AttributeError:",e)
print(copy.deepcopy(c) is not None, pickle.loads(pickle.dumps(c)) is not None if 0 else "")
b=object.__new__(type(c)); print("bare hasattr",hasattr(b,"x"))
class D(aquakin.Plant):
  "adds a helper only"
  def helper(self): return 1
w("adds only",lambda:sv(build(D)))
sys.stdout.flush()
