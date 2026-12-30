exec(open("2198/a.py").read().split('if __name__')[0])
warnings.simplefilter("ignore")
def off(p,r,T,y0,**k):
  e=np.asarray(p.solve((0.,T),y0=y0,t_eval=np.array([T]),**k).state[-1]); a=np.asarray(r.state); return float(np.max(np.abs(a-e)/(np.abs(e)+1e-4*np.abs(e).max())))
show=[("dig","X_ac")]; K=dict(fallback=False,check_washout=False)
p=dig(); y=p.initial_state(); good=p.steady_state(**K).state
D=lambda a,b:float(np.max(np.abs(np.asarray(a)-np.asarray(b))/(np.abs(np.asarray(b))+1e-6)))
bad=nc=0
for s in range(40):
  r=p.steady_state(y0=moved(p,s,.5),**K); nc+=not r.converged; bad+=bool(r.converged) and D(r.state,good)>1e-3
print("digester moved 50%: other state",bad,"not conv",nc,"of 40 (healthy or not is checked below)")
for s in range(40):
  z=moved(p,s,.5); r=p.steady_state(y0=z,**K)
  if D(r.state,good)>1e-3: print("  seed",s,"X_ac",float(p.named_state(r.state)["dig"]["X_ac"]),"off from time",off(p,r,3000.,z))
for tu in ("h","min","s"):
  q=dig(tu=tu); b=0;n=0;m=0
  for s in range(12): r=q.steady_state(y0=moved(q,s,.2),**K); n+=not r.converged; b+=D(r.state,good)>1e-3; m=max(m,D(r.state,good))
  print("digester clock",tu,"of 12: not conv",n,"away from the right one",b,"by at most",m,flush=True)
from aquakin.plant.bsm import build_bsm1,build_bsm1_closed_loop
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
p=build_bsm1(asm); p.add_influent("feed",asm.influent(F,Q=18446.)); y0=p.initial_state(); ref=p.steady_state(**K)
print("BSM1 from its own answer",D(p.steady_state(y0=ref.state,**K).state,ref.state),p.steady_state(y0=ref.state,**K).iterations,"max_iter 5:",p.steady_state(max_iter=5,**K).converged)
for t,z in {"x0.01":y0*.01,"zeros":y0*0,"x10":y0*10,"ones":y0*0+1.}.items():
  r=p.steady_state(y0=z,**K); print("BSM1 start",t,"conv",r.converged,"its",r.iterations,"vs right",D(r.state,ref.state),"tank5 SNH",float(p.named_state(r.state)["tank5"]["SNH"]),flush=True)
for k in (dict(dt0=1e-6),dict(dt0=100.),dict(growth_cap=2.),dict(growth_cap=100.),dict(dt_max=10.),dict(tol=1e-10),dict(tol=1e-3),dict(scale_floor=1.),dict(nonneg=False)): r=p.steady_state(**k,**K); print("BSM1",k,"conv",r.converged,"its",r.iterations,"vs right",D(r.state,ref.state),flush=True)
n=[x for x in p.parameter_names() if x.endswith("muA")][0]; P0=p.default_parameters(); i=p.parameter_index(n); j=int(p.named_state(jnp.arange(y0.size,dtype=float))["tank5"]["SNH"])
g=lambda v:p.steady_state(params=P0.at[i].set(v),**K).state[j]; v=float(P0[i]); a=float(jax.grad(g)(v)); h=(float(g(v+1e-4))-float(g(v-1e-4)))/2e-4; print("grad",a,"diff",h,"jit",float(jax.jit(g)(v)),float(g(v)),"vmap",np.asarray(jax.vmap(g)(jnp.array([v,v*1.1]))),[float(g(v)),float(g(v*1.1))],flush=True)
S=p.steady_state_sensitivity(lambda y,q:y[j] if 0 else y[j],[n]) if 0 else None
