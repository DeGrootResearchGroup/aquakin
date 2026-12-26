from common import *
from scipy.integrate import solve_ivp
import numpy as np
def ref(m,p,C0,T,te):
    fl=m.default_conditions().fields; f=jax.jit(lambda y:m.dCdt(y,p,fl,0)); J=jax.jit(jax.jacfwd(lambda y:m.dCdt(y,p,fl,0)))
    s=solve_ivp(lambda t,y:np.asarray(f(y)),(0,T),C0,method="Radau",jac=lambda t,y:np.asarray(J(y)),t_eval=te,rtol=1e-12,atol=1e-16); return s.y.T
for n,T,te in(("osc",360.,np.linspace(5,360,72)),("rob",1e6,np.geomspace(1e-3,1e6,40))):
    m=load_model_from_file(n+".yaml"); p=m.default_parameters(); C0=m.default_concentrations(); r=ref(m,p,np.asarray(C0),T,te)
    for rt in(1e-4,1e-6,1e-8):
        for at in(None,rt*1e-6 if n=="osc" else rt*1e-8,rt*10):
            o=[go(lambda:BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x))).solve(C0,(0.,T),jnp.asarray(te),params=p).C) for x in(False,True)]
            A=np.asarray(BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at)).atol); line(f"{n} atol {'def' if at is None else f'{at:.0e}'}",rt,r,*o,A)
m=load_model_from_file("sw.yaml"); nm=list(m.parameters)
def right(te,p0,s,V,A0,ts):
    """Ks->0: A grows at (supply-V) while positive or supply>V, else 0; by fine exact piecewise integration."""
    g=np.unique(np.concatenate([np.linspace(0,te[-1],400001),te,ts])); sup=p0+s*(np.maximum(g-ts[0],0)-np.maximum(g-ts[1],0)-np.maximum(g-ts[2],0)+np.maximum(g-ts[3],0))
    A=np.zeros_like(g); A[0]=A0; h=np.diff(g); net=(sup[1:]+sup[:-1])/2-V
    a=A0
    for i in range(len(h)): a=max(a+net[i]*h[i],0.); A[i+1]=a
    S=np.concatenate([[0],np.cumsum((sup[1:]+sup[:-1])/2*h)]); return np.interp(te,g,A),np.interp(te,g,A0+S-A)
for Ks in(1e-6,1e-10,1e-14,1e-18):
  for quiet in(1.,100.,3000.):
    ts=np.array([quiet,quiet+1,quiet+3,quiet+4]); te=np.concatenate([quiet+np.linspace(.2,8,14)]); s=5.; V=2.; p0=1.
    p=np.zeros(len(nm)); v=dict(p0=p0,s=s,t1=ts[0],t2=ts[1],t3=ts[2],t4=ts[3],V=V,Ks=Ks,one=1.)
    for i,x in enumerate(nm): p[i]=v[x.split(".")[-1]]
    A,P=right(te,p0,s,V,.5,ts); r=np.stack([A,P,te],1)
    for rt in(1e-4,1e-6,1e-8):
        for at in(None,1e-12):
            if at and rt==1e-4: continue
            o=[go(lambda:BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at,integrator=IC(x,max_steps=20000))).solve(jnp.array([.5,0.,0.]),(0.,te[-1]),jnp.asarray(te),params=jnp.asarray(p)).C) for x in(False,True)]
            at2=np.asarray(BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=rt,atol=at)).atol)
            line(f"supply switch Ks={Ks:g} quiet={quiet:g} at={at}",rt,r,*o,np.maximum(at2,3e-7 if rt>=1e-6 else 3e-7))
