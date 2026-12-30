# decide single cases of l.py by a solve in time: which index list, how long
idx=[int(x) for x in __import__("sys").argv[4].split(",")]
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a,b=[pickle.load(open(f"2262/l_{which}_{t}.pkl","rb")) for t in ("b2262","p2262")]
T0=float(sys.argv[3])
def nm(x):
  n=p.named_state(jnp.asarray(x)); u="tank5" if "tank5" in n else "aer3"; return {k:float(f"{float(v):.4g}") for k,v in n[u].items() if k in("XB_H","XB_AOB","XB_NOB","SNH","XPAO","XAUT","XH","SNH4","SO","SO2")}

from scipy.integrate import BDF
G=jax.jit(lambda z,q:p.derivative(z,params=q)); JJ=jax.jit(jax.jacfwd(lambda z,q:p.derivative(z,params=q)))
idn={int(v):f"{u}.{s}" for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()}
for i in idx:
  B=b[i]; q=jnp.asarray(B[5]); m=np.abs(B[6]).max()
  def run(y,rt,T=3000.):
    o=BDF(lambda t,z:np.asarray(G(jnp.asarray(z),q)),0.,np.asarray(y),T,rtol=rt,atol=1e-6*m*rt/1e-5*.1,jac=lambda t,z:np.asarray(JJ(jnp.asarray(z),q))); s0=time.time()
    while o.status=="running" and time.time()-s0<60: o.step()
    return o.y,o.status,o.t
  d=lambda x,y:float(np.max(np.abs(np.asarray(x)-y)/(np.abs(y)+1e-5*np.abs(y).max())))
  E={rt:run(B[6],rt) for rt in (1e-4,1e-5,1e-6,1e-8)}
  for rt,(y,st,t) in E.items(): print(i,"time rtol",rt,st,f"{t:.4g}",nm(y),"new off",round(d(B[3],y),4),"max rate/size",float(np.max(np.abs(np.asarray(G(jnp.asarray(y),q)))/np.maximum(np.abs(y),1e-6*m))),flush=True)
  y=E[1e-6][0]; o=np.argsort(-np.abs(B[3]-y)/(np.abs(y)+1e-5*m))[:8]; print("   differ",[(idn.get(int(k)),round(float(B[3][k]),4),round(float(y[k]),4)) for k in o])
  for tag,z in (("new",B[3]),("time",y)): print("   growth at",tag,sorted(np.linalg.eigvals(np.asarray(JJ(jnp.asarray(z),q))).real)[-3:],"rate",float(np.max(np.abs(np.asarray(G(jnp.asarray(z),q)))/np.maximum(np.abs(z),1e-6*m))))
  r=np.random.default_rng(0)
  for e in (1e-3,1e-2): z,_,_=run(B[3]*(1+e*r.uniform(-1,1,B[3].size)),1e-6); print("   from new moved",e,"-> off new",d(B[3],z),"off time",d(y,z),flush=True)
  for k in (dict(),dict(dt0=1e-4),dict(growth_cap=1.5),dict(max_iter=2000,growth_cap=1.2)): v=p.steady_state(params=q,y0=jnp.asarray(B[6]),fallback=False,check_washout=False,**k); print("   search",k,v.converged,v.iterations,"off time",d(v.state,y),"off new",d(v.state,B[3]),flush=True)
  import aquakin.integrate.steady as S
  for tolr in (.02,.005):
    S.PTC_ERROR_TOL=tolr; p2=P[which](); v=p2.steady_state(params=q,y0=jnp.asarray(B[6]),fallback=False,check_washout=False,max_iter=3000); print("   search error tol",tolr,v.converged,v.iterations,"off time",d(v.state,y),"off new",d(v.state,B[3]),flush=True)
