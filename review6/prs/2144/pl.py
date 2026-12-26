"""plants shared by 2111 and 1983 checks: name -> (plant, y0, params, T)"""
from aquakin.plant import *
from aquakin.plant import Plant
import aquakin, jax, jax.numpy as jnp, numpy as np
sys_path=None
AV={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
def bsm1(profile="dry",closed=False):
    from aquakin.plant.bsm import build_bsm1,load_bsm1_influent,bsm1_warm_start
    from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop
    m=aquakin.load_model("asm1"); p=(build_bsm1_closed_loop if closed else build_bsm1)(model=m)
    p.add_influent("feed",load_bsm1_influent(profile,m),to="inlet_mix.fresh")
    y=bsm1_warm_start(p); return p,y,p.default_parameters()
def a2o(fe=None,**ov):
    m=aquakin.load_model("asm2d"); p=build_a2o(m,ferric=FerricDose(flow=fe) if fe else None)
    p.add_influent("feed",a2o_influent(m,overrides=ov or None)); return p,a2o_warm_start(p),p.default_parameters()
def bsm2(dyn=True):
    from aquakin.plant.bsm import bsm2_warm_start,build_bsm2
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model,bsm2_parameters,bsm2_constant_influent
    from aquakin.plant.influent import load_bsm2_influent
    a,d=bsm2_asm1_model(),aquakin.load_model("adm1"); p=build_bsm2(asm1_model=a,adm1_model=d)
    p.add_influent("feed",load_bsm2_influent("dry",a) if dyn else bsm2_constant_influent(a,T=15.)); return p,bsm2_warm_start(p),bsm2_parameters(a,d)
def pna():
    net=aquakin.load_model("asm3_2step_anammox"); sol=[s for s,ph in net.species_phases.items() if ph=="particulate"]
    p=Plant("pna",time_unit="d")
    p.add_unit(CSTRUnit(name="reactor",model=net,volume=3000.,input_port_names=["in","ras"],conditions={"T":303.15},aeration=Aeration(kla_signal="kla",species="SO2"),output_port="out"))
    p.add_unit(ExpressionController("cyc",model=None,signal_name="kla",law="kon*step(on*P-mod(t,P))",constants={"kon":16.,"on":.25,"P":1/24}))
    p.add_unit(IdealClarifier("settler",net,underflow_Q=100.,particulate_species=sol)); p.add_unit(RatioSplitter("split",net,{"waste":.1,"ras":.9}))
    p.connect("reactor.out","settler"); p.connect("settler.underflow","split"); p.connect("split.ras","reactor.ras")
    p.add_influent("feed",InfluentSeries.constant(net,{"SNH4":500.,"SALK":.065},Q=100.,base="zero"),to="reactor.in")
    y=p.initial_state(overrides={"reactor":net.concentrations({"XAOB":100.,"XNOB":10.,"XAMX":150.,"SO2":.3,"SALK":.065},base="zero")}); return p,y,p.default_parameters()
PL={"bsm1":(lambda:bsm1(),2.),"bsm1storm":(lambda:bsm1("storm"),12.),"bsm1cl":(lambda:bsm1("rain",True),1.),"a2o":(lambda:a2o(),20.),"a2oFe":(lambda:a2o(5.,SPO4=15.,SA=20.),20.),"bsm2":(lambda:bsm2(),3.),"bsm2c":(lambda:bsm2(False),50.),"pna":(pna,3.)}
