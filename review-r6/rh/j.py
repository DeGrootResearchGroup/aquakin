from h import *
import aquakin.plant.design as de
from aquakin.plant import plant_fisher_information
from aquakin.plant.metrics import *
for n in("asm2d","asm3"):
  with item("shipped "+n):
    m=aquakin.load_model(n); C=np.array(m.default_concentrations())
    ps=[k for k,v in m.species_phases.items() if v=="particulate"]
    if OLD and not ps: print("  no phases")
    ox="SO2"
    p=Plant("c",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=6000.,input_port_names=["in","ras"],conditions={"T":293.15},aeration=Aeration(kla=240.,species=ox)))
    p.add_unit(IdealClarifier("settler",m,underflow_Q=18000.,particulate_species=ps)); p.add_unit(RatioSplitter("underflow_split",m,{"waste":.02,"ras":.98}))
    p.connect("tank.out","settler"); p.connect("settler.underflow","underflow_split"); p.connect("underflow_split.ras","tank.ras")
    sc={k:(.05*float(C[i]) if k in ps else float(C[i])) for k,i in m.species_index.items()}
    p.add_influent("feed",InfluentSeries.constant(m,sc,Q=18446.,base="zero"),to="tank.in"); p.register_stream("effluent","settler.overflow"); p.register_stream("wastage","underflow_split.waste")
    s=p.solve(t_span=(0.,20.),t_eval=jnp.linspace(16,20,5)); q=de.sludge_metrics(p,s,substrate="COD"); print("  SRT %.3f MLSS %.1f wasted %.1f FM %.4f"%(q.SRT,q.mlss,q.solids_wasted,q.FM)); x=s.stream("effluent"); print("  effTSS",float(derived_TSS(x.C[-1],m)),"XTSS",[float(x.C_named(k)[-1]) for k in ("XTSS","XSS") if k in m.species_index],"SNH4",[float(x.C_named(k)[-1]) for k in ("SNH4",) if k in m.species_index])
    try: print("  EQI",effluent_quality_index(x))
    except Exception as z: print("  EQI",type(z).__name__,z)
