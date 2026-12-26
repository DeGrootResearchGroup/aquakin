from h import *
import aquakin.plant.design as de, re
from aquakin.plant.measures import measure_map
from aquakin.plant.metrics import *
exec(open(D/"d.py").read().split('for u,span')[0].split("from h import *")[1])
with item("4 eval named hourly"):
    for u,span in(("d",40.),("h",960.)):
        p=plant(A,u); p.register_stream("effluent","settler.overflow"); p.register_stream("wastage","underflow_split.waste"); p.connect if 0 else None
        s=p.solve(t_span=(0.,span),t_eval=jnp.linspace(span*.9,span,5)); e=p.evaluate(s,settings=EvaluationSettings(indices=True) if "indices" in EvaluationSettings.__dataclass_fields__ else None); print("  ",u,e.sludge,e.indices,{k:v.get("load") for k,v in list(e.effluent.items())[:3]},e.notes)
        if u=="h": print("  EQI(stream)",effluent_quality_index(s.stream("effluent")),"stream unit",getattr(s.stream("effluent"),"time_unit","-"))
for f in("ownT_asm2d.yaml","ownT_asm3.yaml"):
  with item("own "+f):
    m=aquakin.load_model_from_file(D/f); C=m.default_concentrations(); print("  derived_TSS",float(derived_TSS(C,m)));
    mm=measure_map(m,["TSS"]); print("  channel TSS",np.asarray(mm(C) if callable(mm) else mm.matrix@C) if not hasattr(mm,"apply") else mm.apply(C))
for n in("asm2d","asm3","asm3_2step"):
  with item("shipped "+n):
    m=aquakin.load_model(n); C=m.default_concentrations(); print("  derived_TSS",float(derived_TSS(C,m)))
    ps=[k for k,v in m.species_phases.items() if v=="particulate"]; ox="SO2" if "SO2" in m.species_index else "SO"
    p=Plant("c",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=6000.,input_port_names=["in","ras"],conditions={"T":293.15},aeration=Aeration(kla=240.,species=ox)))
    p.add_unit(IdealClarifier("settler",m,underflow_Q=18000.,particulate_species=ps)); p.add_unit(RatioSplitter("underflow_split",m,{"waste":.02,"ras":.98}))
    p.connect("tank.out","settler"); p.connect("settler.underflow","underflow_split"); p.connect("underflow_split.ras","tank.ras")
    cc=np.array(C)*.1; p.add_influent("feed",InfluentSeries.constant(m,jnp.asarray(cc),Q=18446.),to="tank.in"); s=p.solve(t_span=(0.,20.),t_eval=jnp.linspace(16,20,5)); q=de.sludge_metrics(p,s,substrate="COD"); print("  mlss %.1f wasted %.1f SRT %.3f FM %.4f"%(q.mlss,q.solids_wasted,q.SRT,q.FM))
with item("12 hourly DO defaults"):
    p=Plant("c",time_unit="h"); p.add_unit(CSTRUnit("tank",A,volume=6000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(do_setpoint=2.)))
    p.add_influent("feed",InfluentSeries.constant(A,F,Q=18446.),to="tank.in"); 
    if OLD: (D/"hr.yaml").unlink(missing_ok=True); p.to_spec(D/"hr.yaml")
    y=p.initial_state(overrides={"tank":A.default_concentrations()}); s=p.solve(t_span=(0.,24.),t_eval=jnp.linspace(0,24,5),y0=y); print("  DO",np.asarray(s.C_named("tank","SO")))
with item("n_iter"):
    t=open("/home/user/aquakin/examples/plantwide/models/plantwide_core.yaml").read() if not OLD else ""
    print("  core block", re.findall(r"n_iter.*",t)[:3])
with item("repeated t_eval events"):
    from aquakin import solve_with_events,Event
    import inspect; print("  ",str(inspect.signature(Event))[:200])
    ev=Event(at_times=[.3],apply=lambda t,y,a:y+1) ; r=solve_with_events(lambda t,y,a:-y,jnp.ones(1),None,t0=0.,t1=1.,t_eval=jnp.array([0.,.5,.5,1.]),events=[ev],rtol=1e-6,atol=1e-9); print("  ok",r.ts if hasattr(r,"ts") else "")
with item("study unused"):
    from aquakin.study import check_study; import shutil
    d=D/"st"; d.mkdir(exist_ok=True); (d/"study.yaml").write_text("study: {kind: simulate, flowsheet: ../mbr.yaml, t_span: [0, 2]}\n"); print("  ",str(check_study(d))[:300])
