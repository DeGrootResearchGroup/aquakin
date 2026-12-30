# loops of routes: does the number of memory maps and the memory level off? one route per process
exec(open("2263/a.py").read().split("n0=[0,0]")[0])
import gc
which,N=sys.argv[1],int(sys.argv[2]); n=[0]; o=tr.release_traces
def rt(): n[0]+=1; o()
tr.release_traces=rt
def st(): return sum(1 for _ in open("/proc/self/maps")),int(open("/proc/self/statm").read().split()[1])*4096//2**20
C=aquakin.SpatialConditions.uniform(1,T=293.15); T=jnp.array([.5,1.]); th=[None]
p=mk(); q=p.default_parameters(); y=p.initial_state(); i=p.parameter_index([k for k in p.parameter_names() if k.endswith("muH")][0]); v=float(q[i]); K=dict(fallback=False,check_washout=False)
from aquakin.integrate.steady import *
r0=aquakin.BatchReactor(m,C); c0=m.default_concentrations(); P0=m.default_parameters(); D=np.asarray(p.solve((0.,1.),t_eval=T).state)[:,:1]
def biof(k): 
  s=np.array([not a.startswith("X") for a in m.species]); b=aquakin.BiofilmReactor(m,C,n_layers=3,thickness=5e-4*(1+.01*k),area_per_volume=200.,diffusivity=1e-4,boundary_layer=1e-4,feed=c0,dilution_rate=2.,soluble_mask=s); return b
def cal(k):
  z=mk(100.+k); return z.calibrate(D,np.array([.5,1.]),[p.parameter_names()[i]],t_span=(0.,1.),observables=[("t.out",["SS"])]).params
def dfl(k):
  import aquakin.integrate.dispersed_flow as df
  r=df.DispersedFlowReactor(m,C,df.AxialGeometry(1.+.01*k,5),5.,dispersion_number=1.); return r.steady_state(c0).C if hasattr(r,"zz") else np.asarray(r.steady_state(c0).profile)
R={"calibrate new plants":cal,"new dispersed steady":dfl,"grad steady":lambda k:jax.grad(lambda z:p.steady_state(params=q.at[i].set(z),**K).state.sum())(v*(1+.001*k)),
 "grad solve":lambda k:jax.grad(lambda z:p.solve((0.,1.),t_eval=T,params=q.at[i].set(z)).state[-1].sum())(v*(1+.001*k)),
 "vmap solve":lambda k:jax.vmap(lambda z:p.solve((0.,1.),t_eval=T,params=q.at[i].set(z)).state[-1].sum())(jnp.array([v,v*(1+.001*k)])),
 "new plants steady":lambda k:mk(100.+k).steady_state(**K),
 "new plants":lambda k:mk(100.+k).solve((0.,1.),t_eval=T),
 "new plants sens":lambda k:(lambda z:z.solve_sensitivity(q,[p.parameter_names()[i]],t_span=(0.,1.),t_eval=T,y0=y))(mk(100.+k)),
 "reactor grad":lambda k:jax.grad(lambda z:r0.solve(c0,params=z,t_span=(0.,1.),t_eval=T).C.sum())(P0*(1+.001*k)),
 "new reactors":lambda k:aquakin.BatchReactor(m,aquakin.SpatialConditions.uniform(1,T=290.+.1*k),).solve(c0*(1+.001*k),params=P0,t_span=(0.,1.),t_eval=T),
 "new biofilms steady":lambda k:biof(k).steady_state(c0,P0,warmup=0.),"new biofilms":lambda k:biof(k).solve(c0,params=P0,t_span=(0.,.1)),
 "reactor vmap":lambda k:jax.vmap(lambda z:r0.solve(c0*z,params=P0,t_span=(0.,1.),t_eval=T).C.sum())(jnp.array([1.,1.+k*.01]))}
f=R[which]; t=time.time(); L=[]
for k in range(N):
  try: jax.block_until_ready(jax.tree.leaves(f(k)) if which not in("x",) else 0)
  except Exception as e: print(which,"STOPPED at",k,type(e).__name__,str(e)[:160]); break
  if k%max(1,N//5)==0 or k==N-1: L.append((k,*st()))
print(f"{which:22s}",L,"releases",n[0],f"{time.time()-t:.0f}s",flush=True)
