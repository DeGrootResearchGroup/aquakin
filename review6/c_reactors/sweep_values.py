"""PFR, track, CFD, tanks, biofilm film-diffusion values vs SciPy / closed forms."""
from nlref import *
rng=np.random.default_rng(3)
def rel(a,b): return f"{float(np.abs(np.asarray(a)-b).max()/np.abs(b).max()):.1e}"
for order in (3,5):
  st=SolverSettings(rtol=1e-8,integrator=IntegratorConfig(order=order))
  for n in (1,2,7):
    g=np.linspace(0,8.,n); fv=rng.uniform(0,4,n); y0=rng.random(3); u=.5
    f=(lambda x:fv[0]) if n==1 else (lambda x:np.interp(x*u,g,fv))
    c=SpatialConditions(fields={"f":jnp.asarray(fv)}); r=PlugFlowReactor(M,c,9,8.,u,settings=st); s=r.solve(jnp.asarray(y0)); x=np.linspace(0,8,9)
    print("pfr",order,n,rel(s.C,ref(y0,0,x/u,P0,f,brk=g/u)))
    r.rtol=1e-4; r.solve(jnp.asarray(y0)); r.rtol=1e-8; r.velocity=1.0; print("   after velocity set",rel(r.solve(jnp.asarray(y0)).C,ref(y0,0,x,P0,(lambda x:fv[0]) if n==1 else (lambda x:np.interp(x,g,fv)),brk=g)))
  for n in (2,5,40):
    t=np.sort(rng.uniform(-5,30,n)); fv=rng.uniform(0,4,n)*(rng.random(n)>.4); y0=rng.random(3)*1e-3
    s=ParticleTrackReactor(M,Track(t=jnp.asarray(t),fields={"f":jnp.asarray(fv)}),n_save=11,settings=st).solve(jnp.asarray(y0)); ts=np.linspace(t[0],t[-1],11)
    print("track",order,n,rel(s.C,ref(y0,t[0],ts,P0,lambda x:np.interp(x,t,fv),brk=t)))
  C=rng.random((6,3)); C[2]=0; C[3]*=1e-5; fc=rng.uniform(0,4,6)
  for dt in (1e-3,1.,50.):
    R=CFDReactor(M,settings=st); o=R.step(C,{"f":fc},dt); e=np.array([ref(C[i],0,[dt],P0,fc[i])[0] for i in range(6)]); print("cfd",order,dt,rel(o,e),"small cell",rel(o[3],e[3]),"sum of 10 substeps",end=" ")
    q=C
    for _ in range(10): q=R.step(q,{"f":fc},dt/10)
    print(rel(q,e))
# tanks vs scipy, per-tank conditions, time-varying inlet, t0 != 0, time_unit
fT=np.array([1.,0.,2.,.5]); tau=5.
def tk(t,y):
    y=y.reshape(4,3); inn=np.array([1+(t>3)*1.-(t>4)*1.,.2*np.sin(t)**2,.1]); up=np.vstack([inn,y[:-1]])
    return (np.array([rhs(t,y[i],P0,fT[i]) for i in range(4)])+4/tau*(up-y)).ravel()
te=np.array([1.,3.,3.5,4.,9.,20.]); y0=np.array([1.,0,.3]); out=[]; y=np.tile(y0,4); t=1.
out={1.:y}
for b in te[1:]:
    y=solve_ivp(tk,(t+1e-13,b-1e-13),y,method="Radau",rtol=1e-10,atol=1e-13).y[:,-1]; t=b; out[b]=y
e=np.array([out[x] for x in te])
for order in (3,5):
  for cj in (True,False):
    T=TanksInSeries(M,SpatialConditions(fields={"f":jnp.asarray(fT)}),4,tau,settings=SolverSettings(rtol=1e-8,integrator=IntegratorConfig(order=order,colored_jacobian=cj)))
    a=T.solve(y0,(1.,20.),te,inlet={"A":"1+step(t-3)-step(t-4)","B":"0.2*sin(t)**2","C":.1}).profile.reshape(6,-1)
    b=T.solve(y0,(1/60,20/60),te/60,inlet={"A":"1+step(t-3/60)-step(t-4/60)","B":"0.2*sin(60*t)**2","C":.1},time_unit="h").profile.reshape(6,-1)
    print("tanks",order,cj,rel(a,e),rel(b,e))
# biofilm: first-order decay in a film, clamped bulk, steady flux: eta = tanh(phi)/phi with film resistance
m=fx("simple_model"); L=1e-3; D=1e-4; k=.1*86400
Lb=2e-4; phi=L*np.sqrt(k/D); print("phi",phi)
for n in (10,20,40,80):
    B=BiofilmReactor(m,m.default_conditions(),n_layers=n,thickness=L,area_per_volume=100.,diffusivity=D,boundary_layer=Lb,feed=jnp.array([1.,0.]),dilution_rate=5e4,biofilm_reactions=["A_to_B"],settings=SolverSettings(rtol=1e-9))
    q=np.sqrt(k*D)*np.tanh(phi); kl=D/Lb; J=1/(1/q+1/kl); bulk=5e4/(5e4+100*J)
    s=B.steady_state(jnp.array([1.,0.]),m.default_parameters(),rtol=1e-10); tr=B.solve(jnp.array([1.,0.]),(0.,2000.)); print("biofilm",n,float(s.C[0,0])/bulk-1,float(tr.C[-1,0])/bulk-1)
