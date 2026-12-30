import warnings,sys; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time,gc; from aquakin.integrate import trace_release as tr,_cache as ca
which,N=sys.argv[1],int(sys.argv[2]); n=[0,0]; o,oc=tr.release_traces,jax.clear_caches
def rt(): n[0]+=1; o()
def cc(): n[1]+=1; oc()
tr.release_traces=rt; jax.clear_caches=cc
st=lambda:(sum(1 for _ in open("/proc/self/maps")),int(open("/proc/self/statm").read().split()[1])*4096//2**20)
C=lambda T=293.15:aquakin.SpatialConditions.uniform(1,T=T); L=lambda s:aquakin.load_model(s)
m=L("asm1"); c=m.default_concentrations(); P=m.default_parameters()
def biof(k):
  s=np.array([not a.startswith("X") for a in m.species]); return aquakin.BiofilmReactor(m,C(),n_layers=3,thickness=5e-4*(1+.01*k),area_per_volume=200.,diffusivity=1e-4,boundary_layer=1e-4,feed=c,dilution_rate=2.,soluble_mask=s)
def tol(name): 
  x=L(name); return lambda k:aquakin.BatchReactor(x,x.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-6*(1+.01*k))).solve(x.default_concentrations(),(0.,.01))
r0=aquakin.BatchReactor(m,C())
R={"asm1 tolerances":tol("asm1"),"n2o tolerances":tol("asmn_n2o"),"adm1 tolerances":tol("adm1"),
 "t_eval lengths":lambda k:r0.solve(c,(0.,1.),np.linspace(.01,1,2+k)),
 "biofilm geometry":lambda k:biof(k).solve(c,params=P,t_span=(0.,.1)),
 "dispersed geometry":lambda k:aquakin.DispersedFlowReactor(m,C(),aquakin.AxialGeometry(1.+.01*k,5),5.,dispersion_number=1.).solve(c,(0.,.01),inlet=c),
 "cycle of 40 tolerances":lambda k:tol("asm1")(k%40),"cycle of 32 tolerances":lambda k:tol("asm1")(k%32)}
f=R[which]; t=time.time(); O=[]; last=t
for k in range(N):
  try: f(k)
  except Exception as e: print(which,"STOPPED at",k,type(e).__name__,str(e)[:140]); break
  if k%max(1,N//6)==0 or k==N-1: O.append((k,*st(),round(time.time()-t))); 
print(f"{which:24s}",O,"releases",n,"kept",len(ca._SOLVER_CACHE),flush=True)
