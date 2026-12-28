import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin, os, inspect
import aquakin.plant.bsm.bsm2 as b2
def r(tag,f):
  try: print(tag,f(),flush=True)
  except Exception as e: print(tag,type(e).__name__+": "+str(e)[:420].replace("\n"," "),flush=True)
asm=b2.bsm2_asm1_model(); adm=aquakin.load_model("adm1")
def go(params):
  p=b2.build_bsm2(asm,adm); p.add_influent("f",b2.bsm2_constant_influent(asm),to=p.influent_endpoint)
  pr=params(p); s=p.steady_state(params=pr); n=p.named_state(s.state); d=next(k for k in n if "digest" in k)
  st=p.stream if False else None
  i=p.parameter_index("asm1.i_XB"); return "i_XB %.4g converged %s digester S_IN %.6f tank5 SNH %.5f"%(float(pr[i]),s.converged,float(n[d]["S_IN"]),float(n["tank5"]["SNH"]))
r("defaults",lambda:go(lambda p:p.default_parameters()))
r("defaults, i_XB .08",lambda:go(lambda p:p.default_parameters().at[p.parameter_index("asm1.i_XB")].set(.08)))
r("bsm2_parameters",lambda:go(lambda p:b2.bsm2_parameters(asm,adm)))
# plug flow
R=os.path.dirname(os.path.dirname(aquakin.__file__)); src=open(R+"/tests/fixtures/simple_model.yaml").read().replace('"k * [A]"','"k * [A] * {T} / 293.15"').replace("simple_decay","tdecay")
open("upg2/t.yaml","w").write(src); m=aquakin.load_model_from_file("upg2/t.yaml"); N="A_to_B.k"
c=aquakin.SpatialConditions({"T":jnp.linspace(293.15,393.15,9)}); f=aquakin.PlugFlowReactor(m,c,length=2.,velocity=.25,n_points=9)
i=list(m.parameters).index(N) if not hasattr(m,"parameter_index") else m.parameter_index(N) if callable(m.parameter_index) else m.parameter_index[N]
prof=f.solve(jnp.array([1.,0.]),params=m.default_parameters().at[i].set(.2)); y=np.asarray(prof.C)[1:,:1]; T=np.arange(1,9.)
D=aquakin.DifferentiationConfig
for tag,kw in (("diff left out",{}),("stable",{"diff":D(method="stable")}),("through_solve",{"diff":D(method="through_solve")})):
  r("plug flow warming, k=0.2, "+tag,lambda:(lambda q:(q.params_named,q.converged))(aquakin.calibrate(f,jnp.array([1.,0.]),y,jnp.asarray(T),[N],observed_species=["A"],laplace=False,**kw)))
