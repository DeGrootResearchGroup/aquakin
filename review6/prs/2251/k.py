# which overridden methods a solve / steady state / fit actually called (count only, no change of result)
exec(open("2251/f.py").read().split('w("plain Plant"')[0])
names=[n for n in vars(Plant) if n[0]!="_" and callable(getattr(Plant,n))]; hits={}
def wrap(n):
  f=getattr(Plant,n)
  def g(self,*a,**k): hits[n]=hits.get(n,0)+1; return f(self,*a,**k)
  return g
C=type("C",(Plant,),{n:wrap(n) for n in names if n not in("add_unit","connect","add_influent")})
def cal(p):
  n=[x for x in p.parameter_names() if x.endswith("muH")][0]
  return p.calibrate(np.full((2,1),5.),TE,[n],t_span=(0.,1.),observables=[("clar.overflow",["SNH"])])
warnings.simplefilter("ignore")
for tag,f in {"solve":sv,"steady":lambda p:p.steady_state(max_iter=60,fallback=False),"calibrate":cal,"evaluate":lambda p:p.evaluate(sv(p)) if 0 else None}.items():
  p=build(C); hits.clear(); f(p); print(tag,sorted(hits))
