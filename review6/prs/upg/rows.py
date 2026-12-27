import sys, time, warnings, numpy as np, jax.numpy as jnp, aquakin
warnings.simplefilter("ignore")
from aquakin.plant import Aeration, CSTRUnit, Plant
print(aquakin.__file__)
m=aquakin.load_model("asm1"); i=m.species_index["XB_A"]; n=m.species_index["SNH"]
p=Plant("t"); p.add_unit(CSTRUnit("tank",m,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
p.add_influent("feed",m.influent({"SI":30.,"SS":60.,"XS":200.,"SNH":30.,"XB_H":5.,"SALK":7.},Q=1000.,T=293.15),to="tank.in")
y0=p.initial_state().at[i].set(0.)
for nm,o in {"default":{}, "order5":{"integrator":aquakin.IntegratorConfig(order=5)}, "fast":{"forward_fast":True}}.items():
  for r in (1e-4,1e-6):
    for T in (1000.,3000.):
      s=p.solve((0.,T),y0=y0,t_eval=jnp.array([T]),rtol=r,**o).state[-1]; print(nm,r,T,"SNH %.3f XBA %.3g"%(s[n],s[i]),flush=True)
