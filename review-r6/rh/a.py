from h import *
A=aquakin.load_model("asm1"); M=aquakin.load_model("adm1")
F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
XS=["XI","XS","XB_H","XB_A","XP"]
def tss(m,C): return .75*sum(float(C[...,m.species_index[k]]) for k in XS)
with item("1 digester gas from stream"):
    p=Plant("d",time_unit="d"); p.add_unit(ADM1DigesterUnit("digester",M,volume=3400.))
    C=np.array(M.default_concentrations()); 
    p.add_influent("feed",InfluentSeries.constant(M,Q=170.,**{s:float(C[i]) for s,i in M.species_index.items() if not s.startswith("S_gas")}) ,to="digester.feed")
    s=p.solve(t_span=(0.,20.),t_eval=jnp.linspace(0,20,5))
    for g in("S_gas_h2","S_gas_ch4","S_gas_co2","S_ch4"): print(g,"stream",float(s.stream("digester.effluent").C_named(g)[-1]),"unit",float(s.C_named("digester",g)[-1]))
def mbr(**k):
    p=Plant("m",time_unit="d"); p.add_unit(MBRUnit("mbr",A,volume=1000.,aeration=Aeration(kla=240.),waste_flow=50.,membrane_area=5000.,conditions={"T":293.15},**k))
    p.add_influent("feed",InfluentSeries.constant(A,Q=2000.,**F),to="mbr.feed"); return p
def showm(p):
    s=p.solve(t_span=(0.,60.),t_eval=jnp.linspace(0,60,4)); C=np.asarray(p.stream(s,"mbr.permeate").C)[-1]; W=np.asarray(p.stream(s,"mbr.waste").C)[-1]
    print("  permeate TSS %.2f SNH %.3f | MLSS %.0f"%(tss(A,C),C[A.species_index["SNH"]],tss(A,W)))
with item("2 MBR no list"): showm(mbr())
with item("2 MBR list"): showm(mbr(particulate_species=XS+["XND"]))
with item("2 saved MBR"):
    f=D/"mbr.yaml"
    if OLD: mbr().to_yaml(f)
    showm(Plant.from_yaml(f))
ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
def sbr(**k):
    p=Plant("s",time_unit="d"); p.add_unit(SBRUnit("sbr",A,ph,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=600.,**k))
    p.add_influent("feed",InfluentSeries.constant(A,Q=769.,**F),to="sbr.feed"); return p
def shows(p):
    T=.65*20; t=np.linspace(T-.65,T,651); s=p.solve(t_span=(0.,T),t_eval=jnp.asarray(t)); x=p.stream(s,"sbr.effluent"); q=np.asarray(x.Q);C=np.asarray(x.C)
    c=np.trapezoid(q[:,None]*C,t,axis=0)/np.trapezoid(q,t); print("  decant TSS %.2f SNH %.3f"%(tss(A,c),c[A.species_index["SNH"]]))
with item("3 SBR no list"): shows(sbr())
with item("3 SBR list"): shows(sbr(particulate_species=XS+["XND"]))
with item("3 saved SBR"):
    f=D/"sbr.yaml"
    if OLD: sbr().to_yaml(f)
    shows(Plant.from_yaml(f))
with item("5 composition"):
    c=M.composition(); print(type(c)); 
    for s in("S_IN","S_IC","S_aa","X_ac","X_c"): print(s,c.get(s) if hasattr(c,"get") else c)
    from aquakin.utils.composition import composition_table; print(composition_table(M).get("S_aa"))
    a=A.composition(); print("asm1 XB_H",a.get("XB_H"))
