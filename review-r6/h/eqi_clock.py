"""One tank on a day clock and an hour clock: effluent_quality_index(stream) called directly."""
import warnings; warnings.simplefilter("ignore")
import jax.numpy as jnp, aquakin
from aquakin.plant import Plant, CSTRUnit, InfluentSeries
from aquakin.plant.metrics import effluent_quality_index as eqi
m=aquakin.load_model("asm1")
for c,k in (("d",1.),("h",24.)):
    p=Plant("p",time_unit=c); p.add_unit(CSTRUnit("t",m,volume=1000.,input_port_names=["in"],conditions={"T":293.15}))
    p.add_influent("f",InfluentSeries.constant(m,Q=500.,SS=60.,SNH=30.,XS=200.,SALK=7.,units={"Q":"m3/d"}),to="t.in")
    s=p.solve(t_span=(0.,2*k),t_eval=jnp.linspace(0,2*k,21)); e=s.stream("t.out")
    print(c,"stream.time_unit",e.time_unit,"EQI",float(eqi(e)),"with time_unit=",float(eqi(e,time_unit=c)))
