# decide single cases of l.py by a solve in time: which index list, how long
idx=[int(x) for x in __import__("sys").argv[4].split(",")]
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a,b=[pickle.load(open(f"2262/l_{which}_{t}.pkl","rb")) for t in ("b2262","p2262")]
T0=float(sys.argv[3])
def nm(x):
  n=p.named_state(jnp.asarray(x)); u="tank5" if "tank5" in n else "aer3"; return {k:float(f"{float(v):.4g}") for k,v in n[u].items() if k in("XB_H","XB_AOB","XB_NOB","SNH","XPAO","XAUT","XH","SNH4","SO","SO2")}

from scipy.integrate import BDF
for i in idx:
  A,B=a[i],b[i]; q=jnp.asarray(B[5]); g=jax.jit(lambda z:p.derivative(z,params=q)); J=jax.jit(jax.jacfwd(lambda z:p.derivative(z,params=q))); fl=1e-6*np.abs(B[6]).max(); s0=time.time()
  o=BDF(lambda t,z:np.asarray(g(jnp.asarray(z))),0.,np.asarray(B[6]),T0,rtol=1e-5,atol=fl*.1,jac=lambda t,z:np.asarray(J(jnp.asarray(z)))); n=0; nx=1.
  d=lambda x,y:float(np.max(np.abs(np.asarray(x)-y)/(np.abs(y)+1e-5*np.abs(y).max())))
  print("--",which,i,"main conv",A[0],"new conv",B[0],flush=True)
  while o.status=="running" and time.time()-s0<float(sys.argv[5]):
    o.step(); n+=1
    if o.t>=nx or n%5000==0: print(f"  t {o.t:.4g} steps {n} main off {d(A[3],o.y):.3g} new off {d(B[3],o.y):.3g}",nm(o.y),f"{time.time()-s0:.0f}s",flush=True); nx=max(o.t*3,nx)
  print("  end",o.status,f"t {o.t:.5g} steps {n} main off {d(A[3],o.y):.3g} new off {d(B[3],o.y):.3g}",nm(o.y),flush=True)
