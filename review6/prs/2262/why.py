# a true washout the new search refuses: which of the tests of a root says no
idx=[int(x) for x in __import__("sys").argv[4].split(",")]
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); b=pickle.load(open(f"2262/l_{which}_p2262.pkl","rb"))
import aquakin.integrate.steady as S
og,on=S.root_growth_rate,S.relative_newton_step
def g(*a,**k): r=og(*a,**k); jax.debug.print("     growth {x}",x=r); return r
def nn(*a,**k): r=on(*a,**k); jax.debug.print("     newton {x}",x=r); return r
if len(sys.argv)<6: S.root_growth_rate,S.relative_newton_step=g,nn
for i in idx:
  B=b[i]; q=jnp.asarray(B[5]); y=jnp.asarray(B[6])
  for k in (dict(fallback=False,check_washout=False),)+() if len(sys.argv)>6 else (dict(fallback=False,check_washout=False),dict(fallback=False,check_washout=False,tol=1e-8),dict(fallback=False,check_washout=False,tol=1e-5),{}):
    t=time.time(); r=p.steady_state(params=q,y0=y,**k); jax.effects_barrier(); print(i,k,r.method,"conv",r.converged,"its",r.iterations,"res",r.residual,f"{time.time()-t:.1f}s",flush=True)
  # the growing mode at the end the search judged, and at the root itself
  import aquakin.plant.steady_solve as ss
  S.root_growth_rate,S.relative_newton_step=og,on
  rhs=lambda z:p.derivative(z,params=q); J=jax.jit(jax.jacfwd(rhs)); found=p.steady_state(params=q,y0=y,fallback=False,check_washout=False,tol=1e-8)
  keep=[]; S.root_growth_rate=lambda J_,y_,f,start=None:(jax.debug.callback(lambda a:keep.append(np.asarray(a)),y_),og(J_,y_,f,start=start))[1]
  p2=P[which](); p2.steady_state(params=q,y0=y,fallback=False,check_washout=False); jax.effects_barrier(); z=keep[-1]
  idn={int(v):f"{u}.{s}" for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()}
  for tag,s in (("judged",z),("root",np.asarray(found.state))):
    ev,V=np.linalg.eig(np.asarray(J(jnp.asarray(s)))); j=np.argmax(ev.real); o=np.argsort(-np.abs(V[:,j]))[:5]; print("  ",tag,"largest",ev[j],[(idn.get(int(k),int(k)),float(f"{abs(V[k,j]):.2g}"),float(s[k])) for k in o],flush=True)
