# shipped plants: each solve inside a trace of something else, then outside on the same plant, against a plant solved only outside
import warnings,sys; exec(open("2262/l.py").read().split("p=P[which]()")[0].replace("which=sys.argv[1]; out={}; N=int(sys.argv[2])","which=sys.argv[1]"))
from aquakin.plant.a2o import a2o_warm_start
def new(): p=P[which](); q=p._coerce_params(getattr(p,"_b",p.default_parameters())); y={'bsm2':bsm2_warm_start,'a2o':a2o_warm_start}.get(which,lambda p:p.initial_state())(p); return p,q,y
T=jnp.array([.05,.1]); FF=aquakin.IntegratorConfig()
def kinds(p,q,y):
  i=p.parameter_names()[0]
  return {"solve":lambda:p.solve((0.,.1),t_eval=T,params=q,y0=y).state,"solve no y0":lambda:p.solve((0.,.1),t_eval=T,params=q).state,"steady":lambda:p.steady_state(params=q,y0=y,fallback=False,check_washout=False).state,"steady default":lambda:p.steady_state(params=q,y0=y).state,
  "events":lambda:p.solve((0.,.1),t_eval=T,params=q,y0=y,events=[aquakin.Event(at_times=[.03],apply=lambda t,s,pp:s*1.01)]).state,"through solve":lambda:p.solve((0.,.1),t_eval=T,params=q,y0=y,diff=aquakin.DifferentiationConfig(method="through_solve")).state}
ref={k:np.asarray(f()) for k,f in kinds(*new()).items()}
for k in ref:
  p,q,y=new(); f=kinds(p,q,y)[k]; r=[]
  for tag,g in (("jit",lambda:jax.jit(lambda s:f()*s)(1.)),("outside",f),("vmap",lambda:jax.vmap(lambda s:f()*s)(jnp.array([1.,2.]))[0]),("grad",lambda:(jax.grad(lambda s:(f()*s).sum())(1.)-ref[k].sum())*0+(f() if True else 0)),("jit again",lambda:jax.jit(lambda s:f()+0*s)(1.))):
    try: x=np.asarray(g()); d=float(np.max(np.abs(x-ref[k])/(np.abs(ref[k])+1e-9*np.abs(ref[k]).max()))); r.append(f"{tag} {'same' if d==0 else '%.0e'%d}")
    except Exception as e: r.append(f"{tag} RAISES {type(e).__name__} {str(e)[:60]}")
  print(which,k,r,flush=True)
