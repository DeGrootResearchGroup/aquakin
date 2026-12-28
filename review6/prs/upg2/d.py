import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
a=aquakin.load_model("asm1"); p=Plant("p",time_unit="d")
p.add_unit(CSTRUnit("t",a,volume=1000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=60.,do_sat=8.))); p.add_influent("f",a.influent({"SI":30.,"SS":60.,"XS":200.,"SNH":30.,"XB_H":28.,"SALK":7.},Q=300.),to="t.in")
T=jnp.array([1.,2.,4.,7.,10.]); W=["asm1.kh","asm1.bA"]
i=p.parameter_index("asm1.kh"); j=p.parameter_index("asm1.bA"); P=p.default_parameters().at[i].set(0.)
k=a.species_index
def sol(P): 
  s=p.solve((0.,10.),t_eval=T,params=P,rtol=1e-10,atol=1e-10); n=np.stack([np.asarray(s.C_named("t",x)) for x in ("SS","SNH")],1); return n.ravel()
J=np.stack([(sol(P.at[i].set(1e-4))-sol(P))/1e-4,(sol(P.at[j].set(float(P[j])*1.0001))-sol(P.at[j].set(float(P[j])*.9999)))/(float(P[j])*2e-4)],1)
C=np.linalg.inv(J.T@J); print("finite difference std",np.sqrt(np.diag(C)))
from aquakin.plant import plant_fisher_information
f=plant_fisher_information(p,observables=[("t",["SS","SNH"])],t_obs=T,free_params=W,sigma=[1.,1.],transforms={w:"none" for w in W},params=P,t_span=(0.,10.))

d=[x for x in dir(f) if not x.startswith("_")]; print(d)
M=np.asarray(f if not hasattr(f,"fim") else f.fim)
for n in d:
  v=getattr(f,n)
  if getattr(v,"shape",None)==(2,2): print(n,"-> std",np.sqrt(np.diag(np.linalg.inv(np.asarray(v)))))
  if "std" in n and not callable(v): print(n,v)
