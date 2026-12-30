import warnings,sys,tempfile,time; warnings.simplefilter("ignore")
import aquakin,jax,jax.numpy as jnp,numpy as np; from pathlib import Path
from aquakin import NegativeStateWarning as NW
def run(tag,f,verbose=1):
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); t=time.time()
    try: r=f()
    except Exception as e: print(f"{tag:44s} RAISES {type(e).__name__} {str(e)[:120]}",flush=True); return None,None
  n=[x for x in w if issubclass(x.category,NW)]; 
  if verbose: print(f"{tag:44s} {'WARNS '+str(len(n)) if n else 'silent'}",[(x.filename.split('/')[-1],x.lineno,str(x.message)[:230]) for x in n[:1]],flush=True)
  return r,n
def model(body,clip=False):
  f=Path(tempfile.mkdtemp())/"m.yaml"; f.write_text(body.replace("CLIP","clip_negative_states: true\n" if clip else "")); return aquakin.load_model_from_file(f)
RX='  - {{name: {n}, description: a, rate: "{r}", parameters: {{k: {{value: {k}, units: "1/s"}}}}, stoichiometry: {{{s}}}}}\n'
def mk(name,sp,rx,clip=False):
  return model(f'model: {{name: {name}, version: "1.0", description: "x"}}\nCLIPspecies:\n'+"".join(f'  - {{name: {a}, description: a, units: "g/m3", default_concentration: {v}}}\n' for a,v in sp.items())+'conditions:\n  - {name: T, description: unused, units: K, default: 293.15}\nreactions:\n'+"".join(RX.format(n=n,r=r,k=k,s=s) for n,r,k,s in rx),clip)
if __name__=="__main__":
  # runaways of my own: square loss, growth on own negative, competing square
  P={"square loss + feed":({"A":1.,"B":0.},[("a","k*[A]",1.,"A: -1, B: 1"),("b","k*[B]*[B]",1e4,"B: -1")]),
     "autocatalytic":({"A":1.,"X":1e-3},[("a","k*[A]*[X]",50.,"A: -1, X: 1"),("d","k*[X]",5.,"X: -1")]),
     "zero order":({"A":1.,"B":0.},[("z","k",.1,"A: -1, B: 1")]),
     "second order AB":({"A":1.,"B":.7,"C":0.},[("z","k*[A]*[B]",1e3,"A: -1, B: -1, C: 1")]),
     "square alone":({"A":1.},[("z","k*[A]*[A]",1e5,"A: -1")]),
     "brusselator-like":({"A":1.,"B":0.,"C":0.},[("r1","k*[A]",.04,"A: -1, B: 1"),("r2","k*[B]*[C]",1e4,"B: -1, A: 1"),("r3","k*[B]*[B]",3e7,"B: -1, C: 1")])}
  for name,(sp,rx) in P.items():
    for clip in (False,True):
      m=mk("m"+str(len(name)),sp,rx,clip); c=m.default_concentrations(); T=np.geomspace(1e-3,1e4,30); out={}
      for rt in (1e-2,1e-4):
        for at in (1e-1,1e-2,1e-4):
          ig=[aquakin.IntegratorConfig(),aquakin.IntegratorConfig(persistent_newton=True),aquakin.IntegratorConfig(order=5)]
          for j,g in enumerate(ig):
            r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=rt,atol=at,integrator=g)); s,n=run("",lambda:r.solve(c,(0.,1e4),T),0)
            if s is None: k="raised"
            else:
              e=np.asarray(s.C)[-1]; bad=(np.abs(e).max()>3) or not np.isfinite(e).all() or e.min()<-.3; k=("blown" if bad else "fine")+(" WARNS" if n else " silent"); 
              if k in("blown silent","fine WARNS"): out.setdefault("eg "+k,(rt,at,j,np.round(e,4).tolist()))
            out[k]=out.get(k,0)+1
      print(f"{name:20s} clip {clip}",out,flush=True); jax.clear_caches()
