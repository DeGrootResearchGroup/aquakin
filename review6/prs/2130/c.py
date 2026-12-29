import warnings; warnings.simplefilter("ignore")
import numpy as np,aquakin,itertools
from aquakin.plant.interfaces import ASM1toADM1
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1"); r=np.random.default_rng(1); 
for ixb in (.08,.07,.05,.02):
  p=a.default_parameters(); n=0
  for i in range(60):
    C=np.asarray(a.concentrations({"XB_H":10**r.uniform(1,4),"XB_A":10**r.uniform(0,3),"XP":10**r.uniform(0,3),"XS":10**r.uniform(-2,3),"SALK":7.}))
    try: o=[ASM1toADM1(source_model=a,target_model=d,frlibac=v) for v in (.68,.3)]
    except Exception as e: print(e); break
    import inspect
    if i==0 and ixb==.08: print(inspect.signature(o[0].translate))
    x,y=[np.asarray(z.translate(C,params=p.at[a.param_index["iXB" if "iXB" in a.param_index else "i_XB"]].set(ixb),digester_pH=7.)) if "params" in inspect.signature(z.translate).parameters else np.asarray(z.translate(C,digester_pH=7.)) for z in o]; n+=not np.array_equal(x,y)
  print(ixb,n)
