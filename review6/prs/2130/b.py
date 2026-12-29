import warnings; warnings.simplefilter("ignore")
import numpy as np,aquakin
from aquakin.plant.interfaces import ASM1toADM1
a=aquakin.load_model("asm1"); d=aquakin.load_model("adm1"); r=np.random.default_rng(1); n=0
for i in range(300):
  C=np.asarray(a.default_concentrations())*10**r.uniform(-4,3,len(a.species)); C=np.where(r.random(len(C))<.3,0,C)
  x,y=[np.asarray(ASM1toADM1(source_model=a,target_model=d,frlibac=v).translate(C,digester_pH=7.)) for v in (.68,.3)]; n+=not np.array_equal(x,y)
print("frlibac counts in",n,"of 300 random states")
