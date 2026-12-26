from common import *
m=aquakin.load_model("precipitation_metal_phosphate_bounded"); C=m.concentrations({"S_Fe3":5.,"S_PO4":4.})
Q=Plant("l",time_unit="d"); Q.add_unit(CSTRUnit("t",model=m,volume=1000.,input_port_names=["i"],conditions={"pH":6.,"T":298.15}))
Q.add_influent("f",InfluentSeries.constant(m,{n:float(C[i]) for n,i in m.species_index.items()},Q=50.),to="t.i")
for t0 in(0.,10.,100.,1000.):
    for ff in(True,False): run(f"t0={t0:g} forward_fast={ff}",lambda:Q.solve((t0,t0+2.),jnp.asarray([t0+2.]),Q.default_parameters(),y0=C,forward_fast=ff,integrator=I(max_steps=30000)).state,rep=False)
