import sys, pathlib, shutil, numpy as np, warnings, pickle
old = sys.argv[1]=="old"
if old: sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/e/old")
import aquakin; print(aquakin.__file__)
from aquakin.plant import *
from aquakin.plant.bsm import *
import aquakin.plant as ap, aquakin.plant.bsm as bsm
W=pathlib.Path("/tmp/claude-0/s/454775769116/scratchpad/e/work/specs")
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
def rhs(p):
    y=np.array(p.initial_state()); rng=np.random.default_rng(1); 
    pr=p.default_parameters(); f=p._make_rhs(pr) if hasattr(p,'_make_rhs') else None
    return y
if old:
    shutil.rmtree(W,ignore_errors=True); W.mkdir(parents=True)
    asm1=aquakin.load_model("asm1")
    def save(n,p,feed=True,**k):
        try:
            if feed: p.add_influent("feed",asm1.influent(F,Q=18446.0,**k),to=getattr(p,"influent_endpoint",None))
            p.to_spec(W/n/"flowsheet.yaml")
        except Exception as e: print(n,type(e).__name__,str(e)[:200])
    save("bsm1",build_bsm1(asm1)); save("bsm1T",build_bsm1(asm1),T=283.15); save("bsm1cl",build_bsm1_closed_loop(asm1)); 
    try: save("bsm1sens",build_bsm1_closed_loop(asm1,sensors="benchmark"))
    except Exception as e: print("sens",e)
    from aquakin.study import new_project
    new_project(W/"bsm2","bsm2")
    def simple(n,unit,**kw):
        p=Plant(n,time_unit=kw.pop("tu","d")); p.add_unit(unit)
        p.add_influent("feed",asm1.influent(F,Q=1000.0,**kw),to=unit.name); 
        try: p.to_spec(W/n/"flowsheet.yaml")
        except Exception as e: print(n,type(e).__name__,str(e)[:200])
    T={"T":288.15}
    def t(n,mk,**k):
        try: simple(n,mk(),**k)
        except Exception as e: print(n,type(e).__name__,str(e)[:300])
    t("cstr",lambda:CSTRUnit("u",asm1,volume=1000.0,input_port_names=["in"],conditions=T,aeration=Aeration(kla=240.0)))
    t("cstrpi",lambda:CSTRUnit("u",asm1,volume=1000.0,input_port_names=["in"],conditions=T,aeration=Aeration(do_setpoint=2.0)))
    t("cstrh",lambda:CSTRUnit("u",asm1,volume=1000.0,input_port_names=["in"],conditions=T,aeration=Aeration(do_setpoint=2.0)),tu="h")
    t("mbr",lambda:MBRUnit("u",asm1,volume=1000.0,conditions=T,waste_flow=50.0,aeration=Aeration(kla=240.0)))
    t("ifas",lambda:IFASUnit("u",asm1,volume=1000.0,specific_surface_area=500.0,fill_fraction=0.4,biofilm_thickness=4e-4,input_port_names=["in"],conditions=T,aeration=Aeration(kla=240.0)))
    t("sbr",lambda:SBRUnit("u",asm1,phases=[SBRPhase("fill",0.1,feed=True),SBRPhase("react",0.3,kla=240.0),SBRPhase("settle",0.1,settle=True),SBRPhase("decant",0.1,decant=True)],full_volume=1000.0,decant_flow=5000.0,feed="storage",feed_flow=5000.0,storage_volume=900.0,settling=InterfaceSettling(v_settle=400.0,area=200.0),conditions=T))
    t("prim",lambda:PrimaryClarifier("u",asm1,volume=900.0))
    t("tak",lambda:TakacsClarifier("u",asm1,area=100.0,height=4.0,underflow_Q=300.0))
