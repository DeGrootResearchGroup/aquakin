"""Tangents of an absent organism, forward mode through the solve. RIGHT: XB_A is 0 for every value of the parameter, so dXB_A = 0, and dSNH from a central difference of the ez solve."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin
from aquakin import *; from aquakin.plant import *
print(aquakin.__file__); a=load_model("asm1"); IC=IntegratorConfig
P=Plant("tank",time_unit="d"); P.add_unit(CSTRUnit("tank",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
F=dict(SI=30.,SS=60.,XS=200.,SNH=30.,XB_H=5.,SALK=7.); P.add_influent("feed",InfluentSeries.constant(a,F,Q=1000.),to="tank.in"); A=a.species_index["XB_A"]; N=a.species_index["SNH"]; y0=P.initial_state().at[A].set(0.); p=P.default_parameters()
te=jnp.array([0.,30.,100.,300.,1000.,3000.]); np.set_printoptions(precision=5,linewidth=200)
for nm in ("asm1.muH","asm1.bH","asm1.muA"):
    k=P.parameter_index(nm); h=1e-3*float(p[k]); s=lambda q,**o:P.solve((0.,3000.),y0=y0,t_eval=te,params=q,**o).state
    fd=(np.asarray(s(p.at[k].add(h),rtol=1e-9))-np.asarray(s(p.at[k].add(-h),rtol=1e-9)))/2/h
    print(nm,"RIGHT dSNH",fd[:,N],"dXB_A",fd[:,A])
    for me in ("through_solve","stable"):
        for o in (3,5):
            for rt in (1e-4,1e-6):
                try: y,d=jax.jvp(lambda q:s(q,rtol=rt,integrator=IC(order=o),diff=DifferentiationConfig(mode="forward",method=me)),(p,),(jnp.zeros_like(p).at[k].set(1.),)); print("  ",me,"order",o,rt,"dSNH",np.asarray(d[:,N]),"dXB_A",np.asarray(d[:,A]),"X",np.asarray(y[:,A]).max())
                except Exception as e: print("  ",me,o,rt,type(e).__name__,str(e)[:150])
