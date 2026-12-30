exec(open("2263/b.py").read().split("f=R[which]")[0])
import aquakin.integrate.dispersed_flow as df, weakref
cl=[0]; oc=jax.clear_caches
def cc(): cl[0]+=1; oc()
jax.clear_caches=cc
same=which=="same"; r1=df.DispersedFlowReactor(m,C,df.AxialGeometry(1.,5),5.,dispersion_number=1.); W=[]
for k in range(N):
  r=r1 if same else df.DispersedFlowReactor(m,C,df.AxialGeometry(1.+.01*k,5),5.,dispersion_number=1.)
  try: r.steady_state(c0*(1+.001*k))
  except Exception as e: print("STOPPED at",k,type(e).__name__,str(e)[:150]); break
  if not same: W.append(weakref.ref(r))
  del r
  if k%10==0 or k==N-1: print(which,k,st(),"releases",n[0],"everything",cl[0],"reactors alive",sum(w() is not None for w in W),flush=True)
if W:
  gc.collect(); L=[w() for w in W if w() is not None]; print("alive after collect",len(L))
  if L:
    import types
    x=L[0]; fr=[x]; seen={id(x),id(L),id(fr)}
    for d in range(7):
      nx=[]
      for o in fr:
        for q_ in gc.get_referrers(o):
          if id(q_) in seen or isinstance(q_,types.FrameType) or q_ is fr or q_ is nx or q_ is L: continue
          seen.add(id(q_)); nx.append(q_); print("  "*d,type(q_).__name__,getattr(q_,"__qualname__",""),(list(q_)[:3] if isinstance(q_,dict) else "")if d>1 else "") 
      fr=nx[:6]
