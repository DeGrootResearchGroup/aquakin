import warnings, os, sys, numpy as np, jax.numpy as jnp, aquakin
from aquakin.integrate.calibration.config import LaplaceConfig
warnings.simplefilter("ignore")
root=os.path.dirname(os.path.dirname(aquakin.__file__)); m=aquakin.load_model_from_file(root+"/tests/fixtures/decay_chain.yaml"); R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=1e-9,atol=1e-12))
T=np.array([2.,5.,9.,14.,20.]); C0=m.default_concentrations(); W=np.array([.02,-.03,.02,.01,-.02]); W2=np.array([-.01,.02,.01,-.03,.015])
sol=R.solve(C0,(0.,20.),jnp.asarray(T)); A=np.asarray(sol.C_named("A")); B=np.asarray(sol.C_named("B"))
E=dict(loss="nll",sigma="estimate",priors=None)
def fit(tag,obs,free,**kw):
  for me in ("fd","gauss_newton"):
    k={**E,"transforms":dict.fromkeys(free,"positive_log"),**kw}
    try:
      f=aquakin.calibrate(R,C0,np.asarray(obs),T,free,laplace=LaplaceConfig(method=me),**k)
      print(f"{tag:52}",me[:5],"std",{n:float("%.3g"%v) for n,v in f.params_named_std.items()},"dof",{n:round(float(v),2) for n,v in f.degrees_of_freedom.items()},"p",{n:float("%.4g"%v) for n,v in f.params_named.items()},"sig",np.array2string(np.asarray(f.sigma_estimate),precision=2),flush=True)
    except Exception as e: print(tag,me,type(e).__name__,str(e)[:200],flush=True)
PC=aquakin.PriorConfig
for nz in (1e-2,1.,1e-7/.02):
  y=(A+W*nz)[:,None]; tag=f"noise {.02*nz:.0e}, k3 unseen, prior k3 sd"
  for sd in (.02,.2,2.): fit(f"{tag} {sd}",y,["k1","k3"],observed_species=["A"],priors=PC(use_model=False,extra={"k3":(.2,sd)}))
# a precise output beside a noisy one, k2 seen by the noisy one only
for p in (1.,1e-3,1e-6):
  for q in (1.,10.,40.): fit(f"A noise {.02*p:.0e}, B noise {.02*q:.1g}, k2 only in B",np.column_stack([A+W*p,B+W2*q]),["k1","k2"],observed_species=["A","B"])
