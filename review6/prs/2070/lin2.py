"""Derivatives of a linear organism that is absent, against the matrix exponential. S may go negative? it starts high, X small."""
import sys,warnings,time; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,pathlib
from scipy.linalg import expm
from aquakin import *; from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model_from_file(str(pathlib.Path(__file__).parent/"org.yaml")); I=IntegratorConfig; DC=DifferentiationConfig; iX=m.species_index["X"]
mu,b,ke=.6,.1,500.
def Amat(D=0.,mu=mu,b=b): return np.array([[-D,-1.5*mu,0,0,0],[0,mu-b-D,0,0,0],[0,.5*mu+.2*b,-D,0,0],[0,0,0,-ke-D,ke],[0,0,0,ke,-ke-D]])
def exact(D,X0,Xin,T,mu=mu):
    A=np.zeros((6,6)); A[:5,:5]=Amat(D,mu); A[:5,5]=D*np.array([50.,Xin,0,1.,0]); return (expm(A*T)@np.r_[50.,X0,0,1.,0,1.])[:5]
def dex(D,X0,Xin,T,w,h=1e-4):
    f={"start":lambda e:exact(D,X0+e,Xin,T),"feed":lambda e:exact(D,X0,Xin+e,T),"mu":lambda e:exact(D,X0,Xin,T,mu+e)}[w]; return (f(h)-f(-h))/2/h   # start, feed: linear, so exact; mu: to 1e-8
bad=0
def show(l,g,w):
    global bad; g,w=np.asarray(g,float),np.asarray(w,float); r=np.abs(g-w).max()/max(np.abs(w).max(),1e-9); fl="" if r<2e-4 or (np.abs(w).max()<1e-12 and np.abs(g).max()<1e-9) else "   <<<<"; bad+=bool(fl); print(f"{l:64s} GOT {np.round(g[:3],6)} RIGHT {np.round(w[:3],6)} rel {r:.1e}{fl}",flush=True)
ROUTES=[("stable",DC(),jax.jacrev),("through",DC(method="through_solve"),jax.jacrev),("fwd",DC(mode="forward",method="through_solve"),jax.jacfwd)]
T=12.
if "reactor" in sys.argv:
  for X0 in (0.,1e-3):
    for o in (3,5):
      for n,d,J in ROUTES:
        r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-8,atol=1e-12,integrator=I(order=o,dtmax=.05 if n!="stable" else None),diff=d)); f=lambda x,q:r.solve(jnp.array([50.,x,0,1.,0]),(0,T),jnp.array([T]),params=jnp.asarray(m.default_parameters()).at[0].set(q)).C[-1]
        try:
            show(f"batch X0={X0} order {o} {n} by start",J(lambda x:f(x,mu))(X0),dex(0,X0,0,T,"start")); show(f"batch X0={X0} order {o} {n} by mu",J(lambda q:f(X0,q))(mu),dex(0,X0,0,T,"mu"))
        except Exception as e: print("RAISED",o,n,type(e).__name__,str(e)[:200])
if "plant" in sys.argv:
  D=.25
  for X0,Xin in ((0.,0.),):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",m,volume=400.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",InfluentExpression(m,Q=100.,composition={"S":"50+5*sin(20*t)","X":"xin","A":1.0},constants={"xin":Xin}),to="t.in"); v=p.default_parameters(); y0=jnp.array([50.,X0,0,1.,0]); nm=p.parameter_names(); ix=dict(feed=p.parameter_index([k for k in nm if k.endswith("xin")][0]),mu=p.parameter_index([k for k in nm if k.endswith("g.mu")][0]))
    f=lambda x,q,**k:p.solve((0,T),jnp.array([T]),params=q,y0=y0.at[iX].set(x),rtol=1e-8,atol=1e-12,**k).state[-1]
    for col in (False,True):
      for o in (3,5):
        for n,d,J in ROUTES:
          if col and o==5: continue
          k=dict(integrator=I(order=o,colored_jacobian=col),diff=d); l=f"plant X0={X0} Xin={Xin} o{o} col={col} {n} by "
          try:
            show(l+"start",J(lambda x:f(x,v,**k))(X0),dex(D,X0,Xin,T,"start"))
            for w in ("feed","mu"): show(l+w,J(lambda q:f(X0,v.at[ix[w]].set(q),**k))(v[ix[w]]),dex(D,X0,Xin,T,w))
          except Exception as e: print("RAISED",l,type(e).__name__,str(e)[:200])
    for c in ("staggered","simultaneous"):
        try:
            _,ys,S=p.solve_sensitivity(v,[nm[ix["feed"]],nm[ix["mu"]]],wrt_initial=["t.X"],t_span=(0,T),y0=y0,settings=PlantSensitivitySettings(rtol=1e-8,atol=1e-12,corrector=c)); S=np.asarray(S)[-1]
            for j,w in enumerate(("feed","mu","start")): show(f"plant X0={X0} Xin={Xin} solve_sensitivity {c} by {w}",S[:,j],dex(D,X0,Xin,T,w))
        except Exception as e: print("RAISED",c,type(e).__name__,str(e)[:250])
    # steady state: growth must be below washout: mu - b = .5 > D: use mu=.2 so X*=D Xin/(D+b-mu)
    v2=v.at[ix["mu"]].set(.2); ss=lambda q:jnp.asarray(p.steady_state(params=q,y0=y0).state); A=Amat(D,.2); so=lambda xin,q:-np.linalg.solve(Amat(D,q),D*np.array([50.,xin,0,1.,0])); show(f"steady value Xin={Xin}",ss(v2),so(Xin,.2))
    for w in ("feed","mu"):
        h=1e-6; ex=(so(Xin+h,.2)-so(Xin-h,.2))/2/h if w=="feed" else (so(Xin,.2+h)-so(Xin,.2-h))/2/h
        for n,J in (("rev",jax.jacrev),("fwd",jax.jacfwd)):
            try: show(f"steady_state {n} Xin={Xin} by {w}",J(lambda q:ss(v2.at[ix[w]].set(q)))(v2[ix[w]]),ex)
            except Exception as e: print("RAISED steady",n,type(e).__name__,str(e)[:200])
if "axial" in sys.argv:
  N=30; tau=5.
  def ex(X0,xin,mu,T):
    n=5; M=np.zeros((N*n+1,)*2); k=N/tau
    for i in range(N):
        M[i*n:i*n+n,i*n:i*n+n]=Amat(k,mu)
        if i: M[i*n:i*n+n,(i-1)*n:i*n]=k*np.eye(n)
        else: M[:n,-1]=k*np.array([50.,xin,0,1.,0])
    return (expm(M*T)@np.r_[np.tile([50.,X0,0,1.,0],N),1.])[(N-1)*n:N*n]
  for X0,Xin in ((0.,0.),):
    for col in (False,True):
      for n,d,J in ROUTES:
        r=TanksInSeries(m,SpatialConditions.uniform(1,T=293.15),N,tau,settings=SolverSettings(rtol=1e-8,atol=1e-12,integrator=I(colored_jacobian=col),diff=d)); T2=6.
        f=lambda x,xi,q:r.solve(jnp.array([50.,x,0,1.,0]),(0,T2),jnp.array([T2]),params=jnp.asarray(m.default_parameters()).at[0].set(q),inlet={"S":"50+5*sin(20*t)","X":xi,"A":1.}).C[-1]
        try:
            if n==ROUTES[0][0]: show(f"tanks value X0={X0} Xin={Xin} col={col}",f(X0,Xin,mu),ex(X0,Xin,mu,T2))
            h=1e-4
            for w,J1,e in (("start",lambda:J(lambda x:f(x,Xin,mu))(X0),lambda s:ex(X0+s*h,Xin,mu,T2)),("inlet",lambda:J(lambda x:f(X0,x,mu))(Xin),lambda s:ex(X0,Xin+s*h,mu,T2)),("mu",lambda:J(lambda q:f(X0,Xin,q))(mu),lambda s:ex(X0,Xin,mu+s*h,T2))): show(f"tanks X0={X0} Xin={Xin} col={col} {n} by {w}",J1(),(e(1)-e(-1))/2/h)
        except Exception as e: print("RAISED tanks",X0,Xin,col,n,type(e).__name__,str(e)[:200].replace("\n"," "))
print("flagged",bad)
