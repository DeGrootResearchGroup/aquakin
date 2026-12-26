"""Save hourly and daily plants with every per-day default left alone (argument: output folder)."""
import warnings; warnings.simplefilter("ignore")
import sys, pathlib, aquakin
from aquakin.plant import *
from aquakin.plant.sbr import SBRUnit, SBRPhase
from aquakin.plant.settling import LayeredSettling
from aquakin.plant.dosing import DosingUnit
D=pathlib.Path(sys.argv[1]); D.mkdir(exist_ok=True); A=aquakin.load_model("asm1"); M=aquakin.load_model("adm1")
F=dict(SS=60.,SNH=30.,XS=100.,XB_H=30.,XB_A=2.,SALK=7.)
def feed(m,Q,**c): return InfluentSeries.constant(m,Q=Q,**c)
for clock,k in (("h",24.),("d",1.)):
    def sbr(**s):
        p=Plant("sbr",time_unit=clock); p.add_unit(SBRUnit("sbr",A,phases=[SBRPhase("fill",.1*k,feed=True,mixed=True),SBRPhase("react",.2*k,kla=100./k),SBRPhase("settle",.03*k,settle=True),SBRPhase("decant",.02*k,decant=True)],full_volume=1000.,feed_flow=4000./k,decant_flow=20000./k,settling=LayeredSettling(area=100.,**s),particulate_species=["XI","XS","XB_H","XB_A","XP","XND"],feed="storage",storage_volume=1500.,conditions={"T":293.15}))
        p.add_influent("f",feed(A,400./.35,**F),to="sbr.feed"); return p
    def tank(**a):
        p=Plant("tank",time_unit=clock); p.add_unit(CSTRUnit("t",A,volume=1000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(**a))); p.add_influent("f",feed(A,1000.,**F),to="t.in"); return p
    P={"sbr":sbr(),"sbr_given":sbr(v_settle=240./k),"tank_do":tank(do_setpoint=2.),"tank_kla":tank(kla=100./k)}
    for n,p in P.items():
        try: p.to_spec(D/f"{n}_{clock}.yaml"); print("saved",n,clock)
        except Exception as e: print(n,clock,type(e).__name__,str(e)[:200])
