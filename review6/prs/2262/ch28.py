# chains: normal -> hard -> normal from the last answer (default options), each step against a solve in time (BDF) from the same start
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); from scipy.integrate import BDF
G=jax.jit(lambda z,q:p.derivative(z,params=q)); JJ=jax.jit(jax.jacfwd(lambda z,q:p.derivative(z,params=q)))
def ix(s): return [i for i,n in enumerate(names) if n.endswith(s)]
def bdf(y,q,T=3000.):
  y=np.asarray(y); fl=1e-6*np.abs(y).max(); s0=time.time()
  at=np.maximum(1e-4*np.abs(y),1e-28*np.abs(y).max())
  o=BDF(lambda t,z:np.asarray(G(jnp.asarray(z),q)),0.,y,T,rtol=1e-5,atol=at,jac=lambda t,z:np.asarray(JJ(jnp.asarray(z),q)))
  while o.status=="running" and time.time()-s0<60: o.step()
  return o.y,o.status,o.t
def nm(x):
  n=p.named_state(jnp.asarray(x)); u="tank5" if "tank5" in n else "aer3"; return {k:float(f"{float(v):.4g}") for k,v in n[u].items() if k in("XB_H","XB_AOB","XB_NOB","SNH","XPAO","XAUT","XH","SNH4","SO","SO2")}
D=lambda x,y:float(np.max(np.abs(np.asarray(x)-y)/(np.abs(y)+1e-4*np.abs(y).max())))
base=p._coerce_params(base)
def S(suffix,f): 
  q=base
  for i in ix(suffix): q=q.at[i].set(f(float(base[i])))
  assert ix(suffix),suffix; return q
C={"bsm1":lambda:[(f"muA x{a}",S(".muA",lambda v:v*a)) for a in (.7,.6,.5,.4,.3)]+[(f"T {d:+d} K",S(".T",lambda v:v+d)) for d in (-10,-14)]+[(f"kla x{a}",S(".kla",lambda v:v*a)) for a in (.3,.1,.02)]+[(f"underflow +{w}",S("underflow_Q",lambda v:v+w)) for w in (1500.,4000.)],
"n2o":lambda:[(f"kla x{a}",S(".kla",lambda v:v*a)) for a in (.1,)]+[(f"T {d:+d} K",S(".T",lambda v:v+d)) for d in (-12,)]+[(f"underflow +{w}",S("underflow_Q",lambda v:v+w)) for w in (2000.,)],
"a2o":lambda:[(f"kla x{a}",S(".kla",lambda v:v*a)) for a in (.2,)]+[(f"T {d:+d} K",S(".T",lambda v:v+d)) for d in (-10,)]+[(f"underflow +{w}",S("underflow_Q",lambda v:v+w)) for w in (800.,1500.)],
"bsm2":lambda:[(f"kla x{a}",S(".kla",lambda v:v*a)) for a in (.1,)]+[(f"T {d:+d} K",S(".T",lambda v:v+d)) for d in (-8,)]}
if __name__=="__main__":
  t=time.time(); n0=p.steady_state(params=base,y0=y0); print(which,"normal",n0.method,n0.converged,f"{time.time()-t:.0f}s",flush=True)
  for tag,q in C[which]():
    for step,y,qq in (("hard",n0.state,q),("back",None,base)):
      if y is None: y=h.state
      t=time.time()
      with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=p.steady_state(params=qq,y0=y)
        except Exception as e: print(f"  {tag:16s} {step} RAISES {type(e).__name__} {str(e)[:120]}",flush=True); r=None
      if r is None: break
      dt=time.time()-t; e,st,tt=bdf(y,qq); d=D(r.state,e)
      print(f"  {tag:16s} {step} {r.method:12s} conv {str(bool(r.converged)):5s} {'right' if d<3e-2 else 'OFF %.2g'%d} {dt:.0f}s time {st} {tt:.0f}",nm(e) if d>=3e-2 else "",("found",nm(r.state)) if d>=3e-2 else "",[type(x.message).__name__ for x in w][:3],flush=True)
      if step=="hard": h=r
