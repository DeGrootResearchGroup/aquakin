exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a=pickle.load(open(f"2262/l_{which}_p2262.pkl","rb")); fl=[];d=0.;ns=0;c=0
for i,A in a.items():
  if A[0] is None: continue
  c+=1; r=p.steady_state(params=jnp.asarray(A[5]),y0=jnp.asarray(A[6]),fallback=False,check_washout=False); s=np.asarray(r.state)
  if bool(r.converged)!=A[0]: fl.append((i,A[0],bool(r.converged),float(r.residual)))
  elif A[0]: d=max(d,float(np.max(np.abs(s-A[3])/(np.abs(A[3])+1e-6*np.abs(A[3]).max()))))
  ns+=int(r.iterations)!=A[1]
print(which,"cases",c,"flips",fl,"largest state change",d,"other iteration count",ns,flush=True)
if which=="bsm1":
  ref=p.steady_state(fallback=False,check_washout=False).state
  for t,z in {"x0.01":y0*.01,"zeros":y0*0,"ones":y0*0+1.}.items():
    r=p.steady_state(y0=z,fallback=False,check_washout=False); print("  start",t,r.converged,float(np.max(np.abs(np.asarray(r.state-ref))/(np.abs(np.asarray(ref))+1e-6))))
  k=[n for n in names if n.endswith("muA")][0]; i=p.parameter_index(k); q=base.at[i].set(.2); r=p.steady_state(params=q,fallback=False,check_washout=False); xb=float(p.named_state(r.state)["tank5"]["XB_A"]); b=p.steady_state(params=base,y0=r.state,fallback=False,check_washout=False); print("  washed out",r.converged,"XB_A",xb,"-> back at the usual muA from there",b.converged,float(p.named_state(b.state)["tank5"]["XB_A"]),b.iterations)
  j=jax.jit(jax.vmap(lambda v:p.steady_state(params=base.at[i].set(v),fallback=False,check_washout=False).state))(jnp.array([.5,.2])); print("  vmap",float(np.max(np.abs(np.asarray(j[0]-ref))/(np.abs(np.asarray(ref))+1e-6)))); g=jax.grad(lambda v:p.steady_state(params=base.at[i].set(v),fallback=False,check_washout=False).state.sum())(.5); h=[float(p.steady_state(params=base.at[i].set(.5+e),fallback=False,check_washout=False).state.sum()) for e in (1e-4,-1e-4)]; print("  grad",float(g),(h[0]-h[1])/2e-4)
