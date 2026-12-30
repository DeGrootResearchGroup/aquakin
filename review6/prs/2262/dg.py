# digester chains (acetate; start-ups after a failure), small tanks at two clocks, sweeps, and true washouts forced through the fallback
exec(open("2198/a.py").read().split('if __name__')[0].replace("f=1. if tu","f=1. if 1 or tu")); warnings.simplefilter("ignore")
import dataclasses
def tm(p,y,q,T,f=1.):
  s=p.solve((0.,T*f),y0=y,params=q,t_eval=np.array([T*f/2,T*f]),integrator=aquakin.IntegratorConfig(max_steps=100000),atol=jnp.maximum(1e-4*jnp.abs(y),1e-15)).state; return np.asarray(s[-1]),np.asarray(s[0])
D=lambda x,y:float(np.max(np.abs(np.asarray(x)-y)/(np.abs(y)+1e-4*np.abs(y).max())))
def ch(tag,p,steps,T=3000.,f=1.,**k):
  y=None
  for name,edit in steps:
    q=p.default_parameters() if not isinstance(edit,dict) else p.parameter_values(edit)
    if callable(edit): edit(p); q=p.default_parameters()
    y=p.initial_state() if y is None else y; t=time.time()
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      try: r=p.steady_state(params=q,y0=y,**k)
      except Exception as e: print(tag,name,"RAISES",str(e)[:150],flush=True); return
    dt=time.time()-t
    try: e,h=tm(p,y,q,T,f); d=D(r.state,e); v=("right" if d<3e-2 else "OFF %.2g"%d)+("" if D(h,e)<3e-2 else " (time still moving)")
    except Exception as x: v="time: "+str(x)[:60]
    print(f"{tag:26s} {name:16s} {r.method:12s} conv {str(bool(r.converged)):5s} {v} {dt:.0f}s",[type(x.message).__name__ for x in w if "NotGrow" in type(x.message).__name__ or "Washed" in type(x.message).__name__],flush=True); y=r.state
def setQ(Q):
  def e(p):
    for n in p.influents: p.influents[n]=dataclasses.replace(p.influents[n],Q=p.influents[n].Q*0+Q)
  return e
ch("acetate digester",dig(),[("normal",setQ(100.)),("Q x4",setQ(400.)),("Q x10",setQ(1000.)),("back",setQ(100.)),("Q /2",setQ(50.))])
ch("sludge digester",dig(feed=dict(S_ac=0.,X_ch=10.,X_pr=10.,X_li=5.,S_cat=.04)),[("normal",setQ(100.)),("Q x8",setQ(800.)),("Q x20",setQ(2000.)),("back",setQ(100.))])
for tu,f in (("d",1.),("h",24.)):
  def c(Q): p=Plant("c",time_unit=tu); p.add_unit(CSTRUnit("t",asm,100.,["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.))); p.add_influent("feed",asm.influent({"SS":60.,"SNH":30.,"SALK":7.,"SO":8.},Q=Q),to="t.in"); return p
  ch(f"aerated tank, clock {tu}",c(20.),[("normal",setQ(20.)),("Q x4",setQ(80.)),("Q x40",setQ(800.)),("back",setQ(20.)),("Q x0.5",setQ(10.))],f=f)
  ch(f"tank, fallback forced {tu}",c(20.),[("Q x40",setQ(800.)),("Q x41",setQ(820.)),("back",setQ(20.))],f=f,max_iter=1)
