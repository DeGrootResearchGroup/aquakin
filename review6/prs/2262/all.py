# decide single cases of l.py by a solve in time: which index list, how long

exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a,b=[pickle.load(open(f"2262/l_{which}_{t}.pkl","rb")) for t in ("b2262","p2262")]
T0=float(sys.argv[3])
def nm(x):
  n=p.named_state(jnp.asarray(x)); u="tank5" if "tank5" in n else "aer3"; return {k:float(f"{float(v):.4g}") for k,v in n[u].items() if k in("XB_H","XB_AOB","XB_NOB","SNH","XPAO","XAUT","XH","SNH4","SO","SO2")}

from scipy.integrate import BDF
G=jax.jit(lambda z,q:p.derivative(z,params=q)); JJ=jax.jit(jax.jacfwd(lambda z,q:p.derivative(z,params=q))); T={}
for i in b:
  A,B=a[i],b[i]
  if B[0] is None: continue
  q=jnp.asarray(B[5]); fl=1e-6*np.abs(B[6]).max(); s0=time.time()
  try:
    o=BDF(lambda t,z:np.asarray(G(jnp.asarray(z),q)),0.,np.asarray(B[6]),T0,rtol=1e-5,atol=fl*.1,jac=lambda t,z:np.asarray(JJ(jnp.asarray(z),q)))
    while o.status=="running" and time.time()-s0<60: o.step()
  except Exception as e: print(i,"BDF",str(e)[:80],flush=True); continue
  d=lambda x:float(np.max(np.abs(np.asarray(x)-o.y)/(np.abs(o.y)+1e-5*np.abs(o.y).max())))
  dd=(d(A[3]),d(B[3])); L=[("conv " if c[0] else "notconv ")+("right" if e<3e-2 else "off") for c,e in zip((A,B),dd)]; k=f"main {L[0]} | new {L[1]}"+("" if o.status=="finished" else f" [time {o.status}]"); T[k]=T.get(k,0)+1
  if L[1]!="conv right": print(i,k,"off",dd,f"t {o.t:.4g}","\n   main",nm(A[3]),"\n   new",nm(B[3]),"\n   time",nm(o.y),flush=True)
print(which,"FINAL",T,flush=True)
