# digester chains (acetate; start-ups after a failure), small tanks at two clocks, sweeps, and true washouts forced through the fallback
exec(open("2198/a.py").read().split('if __name__')[0].replace("f=1. if tu","f=1. if 1 or tu")); warnings.simplefilter("ignore")
import dataclasses
def tm(p,y,q,T,f=1.):
  s=p.solve((0.,T*f),y0=y,params=q,t_eval=np.array([T*f/2,T*f]),integrator=aquakin.IntegratorConfig(max_steps=100000),atol=jnp.maximum(1e-4*jnp.abs(y),1e-15)).state; return np.asarray(s[-1]),np.asarray(s[0])
D=lambda x,y:float(np.max(np.abs(np.asarray(x)-y)/(np.abs(y)+1e-4*np.abs(y).max())))
def ch(tag,p,steps,T=3000.,f=1.,**k):
  y=None
  for name,edit in steps:
    q=p.default_parameters() if not isinstance(edit,dict) else p.parameter_values(edit)
    if callable(edit): edit(p); q=p.default_parameters()
    y=p.initial_state() if y is None else y; t=time.time()
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      try: r=p.steady_state(params=q,y0=y,**k)
      except Exception as e: print(tag,name,"RAISES",str(e)[:150],flush=True); return
    dt=time.time()-t
    try: e,h=tm(p,y,q,T,f); d=D(r.state,e); v=("right" if d<3e-2 else "OFF %.2g"%d)+("" if D(h,e)<3e-2 else " (time still moving)")
    except Exception as x: v="time: "+str(x)[:60]
    print(f"{tag:26s} {name:16s} {r.method:12s} conv {str(bool(r.converged)):5s} {v} {dt:.0f}s",[type(x.message).__name__ for x in w if "NotGrow" in type(x.message).__name__ or "Washed" in type(x.message).__name__],flush=True); y=r.state
def setQ(Q):
  def e(p):
    for n in p.influents: p.influents[n]=dataclasses.replace(p.influents[n],Q=p.influents[n].Q*0+Q)
  return e

from scipy.integrate import BDF
def bdf(p,y,T,tol):
  q=p.default_parameters(); G=jax.jit(lambda z:p.derivative(z,params=q)); J=jax.jit(jax.jacfwd(lambda z:p.derivative(z,params=q))); y=np.asarray(y); o=BDF(lambda t,z:np.asarray(G(jnp.asarray(z))),0.,y,T,rtol=tol,atol=np.maximum(1e-4*np.abs(y),1e-14*np.abs(y).max()),jac=lambda t,z:np.asarray(J(jnp.asarray(z)))); out=[]; nx=1.; s0=time.time()
  while o.status=="running" and time.time()-s0<100:
    o.step()
    if o.t>nx: out.append((round(o.t),o.y.copy())); nx=o.t*3
  return o,out
def c(Q): p=Plant("c",time_unit="d"); p.add_unit(CSTRUnit("t",asm,100.,["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.))); p.add_influent("feed",asm.influent({"SS":60.,"SNH":30.,"SALK":7.,"SO":8.},Q=Q),to="t.in"); return p
p=c(20.); y=p.steady_state().state; setQ(80.)(p); y=p.steady_state(y0=y).state; setQ(800.)(p); y=p.steady_state(y0=y).state; setQ(20.)(p); r=p.steady_state(y0=y); I=[asm.species_index[k] for k in("XB_H","XB_A","SS","SNH","SO")]; g=lambda z:[float(f"{v:.3g}") for v in np.asarray(z)[I]]
print("start",g(y)); print("found",r.method,r.converged,r.time,g(r.state),"rate",float(jnp.max(jnp.abs(p.derivative(r.state)))))
for tol in (1e-5,1e-8): o,h=bdf(p,y,3000.,tol); print("time",tol,o.status,o.t,[(t,g(z)) for t,z in h],g(o.y))
ev=np.linalg.eigvals(np.asarray(jax.jacfwd(lambda z:p.derivative(z))(r.state))); print("growth at found",ev.real.max()); r2=p.steady_state(y0=p.initial_state()); print("from the usual start",g(r2.state))
p=dig(feed=dict(S_ac=0.,X_ch=10.,X_pr=10.,X_li=5.,S_cat=.04)); y=None
for Q in (100.,800.,2000.,100.): setQ(Q)(p); r=p.steady_state(y0=p.initial_state() if y is None else y); ys=y; y=r.state
I=[adm.species_index[k] for k in("X_ac","X_h2","X_pro","X_c4","S_ac")]; print("digester back",r.method,r.converged,r.time,g(r.state)); o,h=bdf(p,ys,3000.,1e-5); print("time",o.status,o.t,[(t,g(z)) for t,z in h],g(o.y))
