import warnings,sys,os,numpy as np,jax.numpy as jnp,aquakin
from aquakin.plant import *
from aquakin.plant import Plant
root=os.path.dirname(os.path.dirname(aquakin.__file__)); m=aquakin.load_model_from_file(root+"/tests/fixtures/simple_model.yaml"); T=np.linspace(1,10.,6)
def mk(start=(.3,.3),two=False,ports=3):
  p=Plant("p",time_unit="s")
  for k in (("s","s2") if two else ("s",)):
    fr=dict(zip("abcd",[*start,1-sum(start)])); p.add_unit(RatioSplitter(k,m,fr))
    for o in fr: p.add_unit(CSTRUnit(f"{k}t{o}",m,100.,["in"],conditions={"T":293.15})); p.connect(f"{k}.{o}",f"{k}t{o}.in")
    p.add_influent("f"+k,m.influent({"A":1.},Q=50.),to=k+".in")
  return p
def fit(tag,truth,start=(.3,.3),free=None,two=False,noise=0.,method="lbfgsb",bounds=None,params=None,obs_ports=None,quiet=False,**kw):
  p=mk(start,two); y0=jnp.zeros(p.initial_state().shape); names=free or [f"s.{x}" for x in "abcd"[:len(start)]]
  sol=p.solve((0.,10.),t_eval=T,params=p.parameter_values(truth),y0=y0); units=obs_ports or [f"{k}t{x}" for k in (("s","s2") if two else ("s",)) for x in "abcd"[:len(start)]]
  D=np.stack([np.asarray(sol.C_named(u,"A")) for u in units],1); D=D+noise*np.random.default_rng(0).normal(size=D.shape)
  b=None if bounds is None else bounds
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: f=p.calibrate(D,T,names,t_span=(0.,10.),y0=y0,observables=[(u+".out","A") for u in units],optimizer=aquakin.OptimizerConfig(method=method,**({} if b is None else {"bounds":b})),**({"params":p.parameter_values(params)} if params else {}),**kw)
    except Exception as e: print(f"{tag:46s} {method[:6]} RAISES {type(e).__name__} {str(e)[:200]}",flush=True); return
  v={n:round(float(f.params[p.parameter_index(n)]),4) for n in names}; ok=all(abs(v[n]-truth.get(n,v[n]))<2e-3 for n in names)
  s=[str(x.message)[:110] for x in w if "calibrate" in str(x.message)]
  if not (quiet and ok): print(f"{tag:46s} {method[:6]} {v} loss {float(f.loss):.2g} {'right' if ok else 'NOT the truth'} {getattr(f,'params_named_std',None)} {s}",flush=True)
  return ok
if __name__=="__main__":
  for me in ("lbfgsb","gauss_newton"):
    fit("issue",{"s.a":.75,"s.b":.1},method=me)
    fit("two splitters",{"s.a":.75,"s.b":.1,"s2.a":.1,"s2.b":.8},free=["s.a","s.b","s2.a","s2.b"],two=True,method=me)
    fit("three fractions",{"s.a":.6,"s.b":.05,"s.c":.3},start=(.25,.25,.25),method=me)
    fit("a held at .6 in params",{"s.a":.6,"s.b":.35},free=["s.b"],params={"s.a":.6,"s.b":.1},method=me)
    fit("a held .6, data want b .7 (misfit)",{"s.a":.1,"s.b":.7},free=["s.b"],params={"s.a":.6,"s.b":.1},method=me)
    fit("a held .6, b .1, c fitted",{"s.a":.6,"s.b":.1,"s.c":.25},start=(.25,.25,.25),free=["s.c"],params={"s.a":.6,"s.b":.1},method=me)
    fit("lower bounds past 1",{"s.a":.75,"s.b":.1},start=(.5,.3),params={"s.a":.65,"s.b":.32},bounds={"s.a":(.6,1.),"s.b":(.3,1.)},method=me)
    fit("lower bound b>=.3, truth .75/.1",{"s.a":.75,"s.b":.1},start=(.3,.35),bounds={"s.a":(0.,1.),"s.b":(.3,1.)},method=me)
    fit("no room: a>=.8, b>=.3",{"s.a":.75,"s.b":.1},bounds={"s.a":(.8,1.),"s.b":(.3,1.)},method=me)
    fit("priors on both",{"s.a":.75,"s.b":.1},priors=aquakin.PriorConfig(use_model=False,extra={"s.a":(.3,.5),"s.b":(.3,.5)}),method=me)
    fit("noise .02, laplace",{"s.a":.75,"s.b":.1},noise=.02,method=me,laplace=True)
    fit("only a's tank measured",{"s.a":.75,"s.b":.1},obs_ports=["sta"],method=me)
    fit("4 starts",{"s.a":.75,"s.b":.1},method=me)
    fit("positive_log",{"s.a":.75,"s.b":.1},transforms={"s.a":"positive_log","s.b":"positive_log"},method=me)
    fit("logit" ,{"s.a":.75,"s.b":.1},transforms={"s.a":"logit","s.b":"logit"},method=me)
    fit("edge, c = 0",{"s.a":.7,"s.b":.3},method=me)
    fit("b = 0",{"s.a":.95,"s.b":0.},method=me)
