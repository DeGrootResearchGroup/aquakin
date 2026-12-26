from h import *
import aquakin.plant.design as de, dataclasses, re
from aquakin.plant.bsm import build_bsm1
from aquakin.plant.metrics import *
A=aquakin.load_model("asm1")
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
PS=["XI","XS","XB_H","XB_A","XP","XND"]
def plant(m,u,names=("underflow_split","waste")):
    k=1. if u=="d" else 1/24
    p=Plant("c",time_unit=u); p.add_unit(CSTRUnit("tank",m,volume=6000.,input_port_names=["in","ras"],conditions={"T":293.15},aeration=Aeration(kla=240.*k)))
    p.add_unit(IdealClarifier("settler",m,underflow_Q=18000.*k,particulate_species=PS)); p.add_unit(RatioSplitter("underflow_split",m,{"waste":.02,"ras":.98}))
    p.connect("tank.out","settler"); p.connect("settler.underflow","underflow_split"); p.connect("underflow_split.ras","tank.ras")
    p.add_influent("feed",InfluentSeries.constant(m,F,Q=18446.),to="tank.in"); return p
for u,span in(("d",40.),("h",960.)):
  with item("4 clock "+u):
    p=plant(A,u); s=p.solve(t_span=(0.,span),t_eval=jnp.linspace(span*.9,span,5)); m=de.sludge_metrics(p,s)
    x=s.stream("settler.overflow"); print("  SRT %.4g HRT %.4g FM %.4g wasted %.4g"%(m.SRT,m.HRT,m.FM,m.solids_wasted),"EQI %.5g"%effluent_quality_index(x),"SNH",float(x.C_named("SNH")[-1]))
    e=p.evaluate(s); print("  eval",str(e.as_dict())[:900])
with item("12 hourly DO defaults"):
    p=Plant("c",time_unit="h"); p.add_unit(CSTRUnit("tank",A,volume=6000.,input_port_names=["in"],conditions={"T":293.15},initial_concentrations=A.default_concentrations(),aeration=Aeration(do_setpoint=2.)))
    p.add_influent("feed",InfluentSeries.constant(A,F,Q=18446.),to="tank.in"); s=p.solve(t_span=(0.,48.),t_eval=jnp.linspace(0,48,5)); print("  DO",np.asarray(s.C_named("tank","SO")), "SNH",float(s.C_named("tank","SNH")[-1])); a=p.units["tank"].aeration; print("  ",[(k,getattr(a,k,None)) for k in("kla_max","Kp","Ti")])
with item("10 lab TKN"):
    c=characterize_influent(A,flow=18446.,total_cod=420.,tkn=40.,ammonia=28.,alkalinity=330.,T=288.15); print("  TKN",float(derived_TKN(c.C[0],A)),"XND",float(c.C[0][A.species_index["XND"]]))
with item("9 IFAS unseeded"):
    p=Plant("i",time_unit="d"); p.add_unit(IFASUnit("r",A,volume=1000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,n_layers=4,conditions={"T":293.15},aeration=Aeration(kla=600.)))
    p.add_influent("feed",A.influent({"SS":60.,"SNH":25.,"XB_H":50.,"SO":2.},Q=500.),to="r.in"); s=p.solve(t_span=(0.,60.),t_eval=jnp.linspace(0,60,3)); print("  SNH",float(s.stream("r.out").C_named("SNH")[-1]))
with item("own asm2d file"):
    m=aquakin.load_model_from_file(D/"own_asm2d.yaml"); C=m.default_concentrations(); print("  TSS",float(derived_TSS(C,m)))
with item("own asm3 file"):
    m=aquakin.load_model_from_file(D/"own_asm3.yaml"); C=m.default_concentrations(); print("  TSS",float(derived_TSS(C,m)))
with item("own adm1 file"):
    m=aquakin.load_model_from_file(D/"own_adm1.yaml"); print("  comp",str(m.composition())[:100]); 
with item("shipped asm2d"): m=aquakin.load_model("asm2d"); print("  TSS",float(derived_TSS(m.default_concentrations(),m)))
with item("n_iter"):
    f=pathlib.Path(aquakin.__file__).parent.parent; print("  asm1 none")
with item("repeated t_eval events"):
    m=A
    from aquakin import solve_with_events
    r=solve_with_events(lambda t,y,a:-y,jnp.ones(1),None,t0=0.,t1=1.,t_eval=jnp.array([0.,.5,.5,1.]),events=[],rtol=1e-6,atol=1e-9); print("  ok")
with item("15 mean Q"):
    t=jnp.linspace(0,2,65); p=Plant("q",time_unit="d"); p.add_unit(CSTRUnit("tank",A,volume=10.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("feed",InfluentSeries(t=t,Q=300+150*jnp.sin(2*jnp.pi*t),C=jnp.tile(A.concentrations(F,base="zero"),(65,1)),model=A),to="tank.in")
    s=p.solve(t_span=(0.,2.),t_eval=t); e=p.evaluate(s,settings=EvaluationSettings(channels=("Q","COD"),roles={"effluent":"tank.out"})); print("  ",str(e.effluent)[:300])
