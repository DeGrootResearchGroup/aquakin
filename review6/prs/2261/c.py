# a profile whose grid nears 1: the loss it reports against the least loss any allowed b gives (by a scan of plain solves)
exec(open("2261/a.py").read().split('t={"s.a"')[0]); from scipy.optimize import minimize_scalar
import logging
def case(tag,truth,noise,grid,params=None,seed=0):
  p=mk(); y0=jnp.zeros(p.initial_state().shape); un=["sta","stb"]
  D=data(p,truth,un,0.,y0)+noise*np.random.default_rng(seed).normal(size=(6,2))
  kw={"params":p.parameter_values(params)} if params else {}
  def L(a,b):
    s=p.solve((0.,10.),t_eval=T,params=p.parameter_values({"s.a":a,"s.b":b}),y0=y0); M=np.stack([np.asarray(s.C_named(u,"A")) for u in un],1); return .5*np.sum(((M-D)/noise)**2)+D.size*np.log(noise)
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=plant_profile_likelihood(p,D,T,["s.a","s.b"],profile_param="s.a",grid=np.array(grid),sigma=noise,t_span=(0.,10.),y0=y0,observables=[(u+".out","A") for u in un],**kw)
    except Exception as e: print(tag,"RAISES",str(e)[:150]); return
  best=[]
  for a in grid:
    if a>=1.: best.append(L(a,0.)); continue
    q=minimize_scalar(lambda b:L(a,b),bounds=(0.,1.-a),method="bounded",options=dict(xatol=1e-5)); best.append(min(q.fun,L(a,1.-a-1e-12)))
  l=np.asarray(r.loss); off=l[0]-best[0]; print(tag,"\n  grid   ",grid,"\n  profile",np.round(l-l.min(),3),"\n  allowed",np.round(np.array(best)-min(best),3),"\n  b",[round(float(f.params_named["s.b"]),3) for f in r.fits],"ci",r.ci,"mle",r.mle,"\n  warnings",len(w),sorted({str(x.message)[:90] for x in w}),flush=True)
case("sharp",{"s.a":.75,"s.b":.1},.01,[.7,.75,.8,.85,.9,.95,.99])
case("noisy, b .2",{"s.a":.75,"s.b":.2},.05,[.6,.65,.7,.75,.8,.85,.9,.95,1.])
case("noisy, b .2, start b 0",{"s.a":.75,"s.b":.2},.05,[.6,.65,.7,.75,.8,.85,.9,.95,1.],params={"s.a":.7,"s.b":0.})
case("noisy, b .3",{"s.a":.65,"s.b":.3},.05,[.5,.55,.6,.65,.7,.75,.8,.85,.9])
