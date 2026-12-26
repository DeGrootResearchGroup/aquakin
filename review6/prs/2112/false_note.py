"""Alone: asm3_2step tank with a CORRECT feed (XSS = its particulates' TSS), started from the model's own defaults."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.performance import evaluate_plant
print(aquakin.__file__)
for mn in ("asm3_2step","asm3"):
    m=aquakin.load_model(mn); feed=dict(SS=60.,XS=100.,XI=50.,XH=30.,SNH4=25.,SALK=7.,XSS=139.5)
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",m,1000.,["in","ras"],aeration=Aeration(kla=120.,species="SO2"),conditions={"T":293.15})); 
    p.add_unit(IdealClarifier("c",m,underflow_Q=1000.,particulate_species=[s for s in m.species if s.startswith("X")])); p.add_unit(SetpointSplitter("s",m,{"waste":30.},remainder_port="ras"))
    p.add_influent("f",InfluentSeries.constant(m,Q=1000.,**feed),to="t.in"); p.connect("t","c"); p.connect("c.underflow","s"); p.connect("s.ras","t.ras"); p.register_stream("effluent","c.overflow"); p.register_stream("wastage","s.waste")
    print(mn,"check().warnings",p.check().warnings)
    for T in (5.,30.,200.):
        sol=p.solve((0,T),t_eval=jnp.linspace(0,T,51)); print("  ",T,"d notes",[n for n in evaluate_plant(p,sol).notes if "solids" in n])
