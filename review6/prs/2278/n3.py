exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a=pickle.load(open(f"2262/l_{which}_p2262.pkl","rb")); idn={int(v):f"{u}.{s}" for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()}
for i in (30,44,47,9,15):
  A=a[i]; q,y=jnp.asarray(A[5]),jnp.asarray(A[6]); fl=np.asarray(p.compile()._steady_scale_floor(y,None))
  for k in ({},{"max_iter":2000},{"tol":1e-5}):
    t=time.time(); r=p.steady_state(params=q,y0=y,fallback=False,check_washout=False,**k); s=np.asarray(r.state); F=np.abs(np.asarray(p.derivative(r.state,params=q)))/np.maximum(np.abs(s),fl); o=np.argsort(-F)[:3]; print(i,k,"conv",bool(r.converged),"its",int(r.iterations),f"res {float(r.residual):.2e}","off before",f"{float(np.max(np.abs(s-A[3])/(np.abs(A[3])+1e-6*np.abs(A[3]).max()))):.1e}",[(idn.get(int(j),int(j)),f"rate {F[j]:.1e} y {s[j]:.2e} floor {fl[j]:.1e} was {A[3][j]:.2e}") for j in o],flush=True)
  if i in (30,): t=time.time(); r=p.steady_state(params=q,y0=y); print("   default options",r.method,bool(r.converged),f"{time.time()-t:.0f}s")
