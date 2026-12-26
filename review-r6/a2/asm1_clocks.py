"""asm1 in one aerated tank, HRT 12 d, the same plant on a day clock and a seconds clock.
The residual of each returned state, per DAY and relative to the state, says how steady it is."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, aquakin
from aquakin.plant import Plant, CSTRUnit
from aquakin.plant.influent import InfluentSeries
m=aquakin.load_model("asm1")
for c,k in (("d",1.),("h",24.),("min",1440.),("s",86400.)):
    out={}
    for how in ("steady_state","run_to_steady_state"):
        pl=Plant("p",time_unit=c)
        pl.add_unit(CSTRUnit("t",m,volume=1200.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.plant.Aeration(kla=100./k,do_sat=8.)))
        pl.add_influent("f",InfluentSeries.constant(m,Q=100.,SS=60.,XS=200.,SNH=30.,XB_H=5.,XB_A=0.5,SALK=7.,units={"Q":"m3/d"}),to="t.in")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); r=getattr(pl,how)()
        y=np.asarray(r.state)
        d=dict(zip(m.species,y)); print(f"{c:4s}{how:20s} conv={r.converged} "+" ".join(f"{s}={d[s]:.3f}" for s in("SS","SNH","SNO","XB_H","XB_A")),[str(x.message)[:90] for x in w])
