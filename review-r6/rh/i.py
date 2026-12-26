from h import *
import aquakin.plant.design as de
from aquakin.plant import plant_fisher_information
from aquakin.plant.metrics import *
M=aquakin.load_model("adm1")
with item("1 gas sensor on stream"):
    p=Plant("d",time_unit="d"); p.add_unit(ADM1DigesterUnit("digester",M,volume=3400.)); C=M.default_concentrations()
    p.add_influent("feed",InfluentSeries.constant(M,{s:float(C[i]) for s,i in M.species_index.items() if not s.startswith("S_gas")},Q=170.),to="digester.inlet")
    for nm in("digester","digester.effluent"):
        try: f=plant_fisher_information(p,[(nm,["S_gas_ch4"])],jnp.asarray([.5,1.,2.]),["adm1.k_m_ac"],sigma=.01); print("  ",nm,f.std())
        except Exception as e: print("  ",nm,type(e).__name__,str(e)[:300])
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
    p.add_influent("feed",InfluentSeries.constant(m,sc,Q=18446.),to="tank.in"); p.register_stream("effluent","settler.overflow"); p.register_stream("wastage","underflow_split.waste")
    s=p.solve(t_span=(0.,20.),t_eval=jnp.linspace(16,20,5)); e=p.evaluate(s); print("  ",e.sludge,"effTSS",e.effluent.get("TSS"),"EQI",effluent_quality_index(s.stream("effluent"))); print("  SNH4",float(s.stream("effluent").C_named("SNH4")[-1]) if "SNH4" in m.species_index else "")
