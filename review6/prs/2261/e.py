exec(open("2261/a.py").read().split('t={"s.a"')[0])
# another splitter's fraction profiled or fitted beside; three free fractions near the limit; a profile over a rate
import itertools
def two(tag,truth,who,grid,names,noise=.03,**kw):
  p=mk((.3,.3),True); y0=jnp.zeros(p.initial_state().shape); un=["sta","stb","s2ta","s2tb"]; D=data(p,truth,un,noise,y0)
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: r=plant_profile_likelihood(p,D,T,names,profile_param=who,grid=np.array(grid),sigma=noise,t_span=(0.,10.),y0=y0,observables=[(u+".out","A") for u in un],**kw)
    except Exception as e: print(tag,"RAISES",type(e).__name__,str(e)[:200]); return
  print(tag,np.round(r.loss-np.nanmin(r.loss),3),"ci",r.ci,"mle",r.mle,[None if f is None else [round(float(f.params_named[n]),3) for n in names if n!=who] for f in r.fits],sorted({str(x.message)[:90] for x in w}),flush=True)
t={"s.a":.75,"s.b":.2,"s2.a":.6,"s2.b":.35}; al=list(t)
two("two splitters, one profiled",t,"s.a",[.65,.7,.75,.8,.85,.95],al); two("a rate profiled, fractions free",t,mk().parameter_names()[0],[.05,.08,.1,.12,.2],al+[mk().parameter_names()[0]])
prof("three free, near limit, noisy",{"s.a":.5,"s.b":.25,"s.c":.2},[.4,.5,.55,.6,.7,.8],start=(.25,.25,.25),noise=.05,sigma=.05)
prof("same, 3 starts",{"s.a":.5,"s.b":.25,"s.c":.2},[.4,.5,.55,.6,.7,.8],start=(.25,.25,.25),noise=.05,sigma=.05,optimizer=aquakin.OptimizerConfig(n_starts=3))
prof("three free, estimate",{"s.a":.5,"s.b":.25,"s.c":.2},[.4,.5,.55,.6,.7],start=(.25,.25,.25),noise=.05,sigma="estimate")
