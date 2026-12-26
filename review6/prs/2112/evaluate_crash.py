"""Alone: evaluate a one-tank asm3 plant whose reactor is an MBR, an IFAS tank or an SBR. RIGHT: main's figures (no error)."""
import warnings; warnings.simplefilter("ignore")
import aquakin, jax.numpy as jnp
from aquakin.plant import *
from aquakin.plant.performance import evaluate_plant
print(aquakin.__file__); m=aquakin.load_model("asm3"); c={"T":293.15}; a=Aeration(kla=120.,species="SO2")
U={"MBR":lambda:MBRUnit("r",m,1000.,aeration=a,waste_flow=50.,conditions=c,input_port="in",permeate_port="out"),
"IFAS":lambda:IFASUnit("r",m,1000.,["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,aeration=a,conditions=c),
"SBR":lambda:SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=1500.,decant_flow=1500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=c,feed="storage",storage_volume=600.,input_port="in",output_port="out",oxygen_species="SO2")}
for k,f in U.items():
    p=Plant("p",time_unit="d"); p.add_unit(f()); p.add_influent("f",InfluentSeries.constant(m,Q=300.,SS=60.,XS=100.,XI=50.,XH=30.,SNH4=25.,SALK=7.,XSS=139.5),to="r.in"); p.register_stream("effluent","r.out")
    sol=p.solve((0,2.),t_eval=jnp.linspace(0,2,81))
    try: print(k,"evaluated:",evaluate_plant(p,sol).effluent["means"] if "means" in evaluate_plant(p,sol).effluent else evaluate_plant(p,sol).effluent)
    except Exception as e: print(k,"GOT",type(e).__name__,e)
