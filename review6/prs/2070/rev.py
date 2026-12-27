"""Tangents of an absent organism, forward mode through the solve. RIGHT: XB_A is 0 for every value of the parameter, so dXB_A = 0, and dSNH from a central difference of the ez solve."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin import *; from aquakin.plant import *
print(aquakin.__file__); a=load_model("asm1"); IC=IntegratorConfig
P=Plant("tank",time_unit="d"); P.add_unit(CSTRUnit("tank",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
F=dict(SI=30.,SS=60.,XS=200.,SNH=30.,XB_H=5.,SALK=7.); P.add_influent("feed",InfluentSeries.constant(a,F,Q=1000.),to="tank.in"); A=a.species_index["XB_A"]; N=a.species_index["SNH"]; y0=P.initial_state().at[A].set(0.); p=P.default_parameters()
te=jnp.array([0.,30.,100.,300.,1000.,3000.]); np.set_printoptions(precision=5,linewidth=200)
ks=[P.parameter_index(n) for n in ("asm1.muH","asm1.bH","asm1.muA")]
print("RIGHT dSNH(end) [muH bH muA] = -0.02267 4.35153 0 (central differences on ez)")
for tend in (100.,300.,1000.,3000.):
  for me in ("stable","through_solve"):
    for o in (3,5):
      for rt in (1e-4,1e-6):
        try: g=jax.grad(lambda q:P.solve((0.,tend),y0=y0,params=q,rtol=rt,integrator=IC(order=o),diff=DifferentiationConfig(mode="reverse",method=me)).state[-1,N])(p); print(tend,me,"order",o,rt,np.asarray(g)[ks],flush=True)
        except Exception as e: print(tend,me,o,rt,type(e).__name__,str(e)[:120],flush=True)
