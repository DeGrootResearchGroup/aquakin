# small bistable systems: which steady state does the search end in, against a tight solve in time
import warnings; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np,time; from scipy.integrate import solve_ivp
from aquakin.plant import ptc_forward
def haldane(p,sx=1.,tu=1.):
  def f(y,_):
    S,X=y[0],y[1]/sx; mu=p["m"]*S/(p["K"]+S+S*S/p["Ki"]); return jnp.array([p["D"]*(p["S0"]-S)-mu*X/p["Y"],(mu-p["D"])*X*sx])/tu
  return f
def two(p):  # two competitors, each inhibited by the other's product: priority effect
  def f(y,_):
    S,a,b=y; g=S/(p["K"]+S); ma=p["m"]*g/(1+(b/p["i"])**2); mb=1.05*p["m"]*g/(1+(a/p["i"])**2); D=p["D"]
    return jnp.array([D*(p["S0"]-S)-ma*a/.5-mb*b/.5,(ma-D)*a,(mb-D)*b])
  return f
def ph(p):  # fast acid state beside a slow biomass
  def f(y,_):
    S,X,q=y; h=1/(1+(q/p["Kh"])**4); mu=p["m"]*S/(p["K"]+S)*h; return jnp.array([p["D"]*(p["S0"]-S)-mu*X/.1,(mu-p["D"])*X,p["fast"]*(S-q)])
  return f
R=np.random.default_rng(0)
def run(tag,f,starts,T,**k):
  g=jax.jit(lambda y:ptc_forward(f,None,y,max_iter=400,**k)); h=jax.jit(lambda y:f(y,None)); J=jax.jit(jax.jacfwd(lambda y:f(y,None)))
  wrong=[];nc=0;its=[];edge=0
  for y0 in starts:
    y,r,n,c=g(jnp.asarray(y0)); its.append(int(n))
    s=solve_ivp(lambda t,y:np.asarray(h(y)),(0,T),y0,method="LSODA",rtol=1e-9,atol=1e-12,jac=lambda t,y:np.asarray(J(y))).y[:,-1]
    if not bool(c): nc+=1; continue
    if np.max(np.abs(np.asarray(y)-s)/(np.abs(s)+1e-3*np.abs(s).max()))>.05: wrong.append((np.round(y0,3),np.round(np.asarray(y),3),np.round(s,3)))
  print(f"{tag:34s} n {len(starts)} wrong {len(wrong)} not conv {nc} its med {np.median(its):.0f} max {max(its)}",flush=True); 
  for w in wrong[:3]: print("      start",w[0],"found",w[1],"in time",w[2])
p=dict(m=1.,K=1.,Ki=5.,D=.4,S0=20.,Y=.5)
def st(n,hi,lo=1e-3): return [np.array([R.uniform(0,h) for h in hi]) for _ in range(n)]
S=st(200,(20.,10.)); run("haldane",haldane(p),S,3000.)
run("haldane, per second",haldane(p,tu=86400.),S,3000.*86400,tol=1e-6/86400); run("haldane, X x1000",haldane(p,sx=1e3),[s*[1,1e3] for s in S],3000.)
run("haldane, X /1000",haldane(p,sx=1e-3),[s*[1,1e-3] for s in S],3000.); run("haldane dt0 10",haldane(p),S,3000.,dt0=10.)
run("two competitors",two(dict(K=1.,m=1.,i=2.,D=.3,S0=20.)),st(200,(20.,10.,10.)),3000.)
run("two competitors, near equal",two(dict(K=1.,m=1.,i=2.,D=.3,S0=20.)),[np.array([5.,a,a*R.uniform(.7,1.4)]) for a in R.uniform(.1,8,200)],3000.)
for fast in (1.,1e2,1e4): run(f"fast inhibitor {fast:g}",ph(dict(K=.1,m=.5,Kh=4.,D=.05,S0=20.,fast=fast)),st(100,(20.,2.,20.)),6000.)
