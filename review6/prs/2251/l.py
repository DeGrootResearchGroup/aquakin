exec(open("2251/f.py").read().split('w("plain Plant"')[0])
def cal(p,**k):
  n=[x for x in p.parameter_names() if x.endswith("muH")][0]
  return p.calibrate(np.full((2,1),5.),TE,[n],t_span=(0.,1.),observables=[("clar.overflow",["SNH"])],**k)
Y=Plant.initial_state(build(Plant)); P=Plant.default_parameters(build(Plant))
p=build(Sub); w("y0 given",lambda:sv(p,y0=Y)); w("then not given",lambda:sv(p)); w("fresh: y0, steady",lambda:build(Sub).steady_state(y0=Y,max_iter=60,fallback=False)); w("y0, forward_fast",lambda:build(Sub).solve((0.,1.),t_eval=TE,y0=Y,diff=aquakin.DifferentiationConfig(mode="forward",method="fast")) if 0 else None)
class Conv(Plant):
  def solve(self,span=(0.,1.),**k): k.setdefault("t_eval",TE); return super().solve(span,**k)
p=build(Conv); r=w("own solve with defaults",lambda:p.solve()); w("  a fit of it",lambda:cal(p)); w("  steady of it",lambda:p.steady_state(max_iter=60,fallback=False))
p=build(Plant); a=sv(p); p.initial_state=lambda:2*Plant.initial_state(p); b=w("assigned after a solve",lambda:sv(p)); w("  again",lambda:sv(p)); del p.initial_state; w("  deleted",lambda:sv(p)); eq("  same as before",num(sv(p)),num(a))
class Par(Plant):
  def default_parameters(self,*a,**k): return 1.1*super().default_parameters(*a,**k)
p=build(Par); w("own default_parameters",lambda:sv(p,y0=Y)); w("  params given",lambda:sv(build(Par),y0=Y,params=P)); g=w("  gradient",lambda:jax.grad(lambda q:build(Par).solve((0.,1.),t_eval=jnp.array([1.]),y0=Y,params=q).state[-1,3])(P))
s=sv(build(Sub),y0=Y); w("reading the solution",lambda:(s.stream("clar.overflow").C,s.mass_balance() if hasattr(s,"mass_balance") else 0,s.to_dataframe() if hasattr(s,"to_dataframe") else 0,s.plant.parameter_names()))
w("evaluate, to_spec, list_units",lambda:(build(D2:=type("D2",(Plant,),{"to_spec":lambda self,*a,**k:Plant.to_spec(self,*a,**k)})).to_spec(),))
for C in (Plant,Sub):
  c=build(C).compile()
  try: z=pickle.loads(pickle.dumps(c)); print("pickle",C.__name__,"ok")
  except Exception as e: print("pickle",C.__name__,type(e).__name__,str(e)[:120])
c2=w("deepcopy of a compiled Sub, solved",lambda:copy.deepcopy(build(Sub).compile()).solve((0.,1.),t_eval=TE)); eq("deepcopy result",num(c2),num(sv(build(Plant))))
print("BAD",bad)
