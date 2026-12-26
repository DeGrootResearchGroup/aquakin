exec(open("2110/ox.py").read().split('C={"T":293.15}\n')[0]); C={"T":293.15}
import re
D=tempfile.mkdtemp()
def ext(base,extra):
    f=f"{D}/m{time.time_ns()}.yaml"; open(f,"w").write("model: {name: d%d, extends: %s}\n"%(time.time_ns()%100000,base)+extra); return aquakin.load_model_from_file(f)
def steady(tag,m,ox,sat=8.,g=1.,cond=C,feed=None,kla=120.):
    try:
        p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("r",m,2000.,["in"],aeration=Aeration(kla=kla,species=ox,do_sat=sat),conditions=cond))
        p.add_influent("f",InfluentSeries.constant(m,Q=1000.,**feed),to="r.in"); ss=p.steady_state(); s=PlantSolution(t=jnp.zeros(1),state=ss.state[None],plant=p,params=p.default_parameters())
        y=p.named_state(ss.state)["r"]; i=m.species_index[ox]; u=p.units["r"]; Cc=ss.state[:m.n_species]
        # demand: whatever the reactions take, plus what leaves with the water
        r=u._reaction(Cc,p._params_for_unit("r",p.default_parameters()),u._reaction_conditions({"in":p.outputs_at(0.,ss.state)[("r","out")]},None,p._params_for_unit("r",p.default_parameters())))
        show(tag+f" conv={bool(ss.converged)}",p.evaluate(s).oxygen["transferred"],g*(-float(r[i])*2000.+1000.*float(Cc[i]))/1000,1e-5)
    except Exception as e: print("ERR",tag,type(e).__name__,str(e)[:300])
for n in ("asm1","asm3","asm2d","asm3_2step","asm2d_tud","asm3_biop","asmn_n2o","asm2d_chemp"):
    m=aquakin.load_model(n); ox="SO" if "SO" in m.species_index else "SO2"
    f={k:v for k,v in dict(SS=60.,SF=60.,XS=60.,XI=30.,SNH=30.,SNH4=30.,SALK=9.,SPO4=5.,XH=100.,XB_H=100.,XA=10.,XAUT=10.,XB_A=10.,XAOB=10.,XNOB=5.,XB_AOB=10.,XB_NOB=5.).items() if k in m.species_index}
    c=dict(C); 
    if n in("asmn_n2o","asm2d_chemp"): c["pH"]=7.
    steady(n,m,ox,cond=c,feed=f)
yam=lambda u,comp="":f"species:\n  - {{name: GX, units: \"{u}\", default_concentration: 0.0, phase: soluble, description: gas{comp}}}\n"
for u,comp in (("mol/m3",""),("g/m3",""),("g_COD/m3",", composition: {COD: 1.0}"),("mol/m3",", composition: {C: 12.0}"),("mol/m3",", composition: {COD: 64.0}")):
    try:
        m=ext("asm1",yam(u,comp)); p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("a",m,500.,["in"],aeration=Aeration(kla=120.),conditions=C)); p.add_unit(CSTRUnit("strip",m,500.,["in"],aeration=Aeration(kla=100.,species="GX",do_sat=0.),conditions=C))
        p.add_influent("f",InfluentSeries.constant(m,Q=1000.,GX=5.,SS=50.,SNH=20.,SALK=7.),to="a.in"); p.connect("a","strip"); ev=p.evaluate(p.solve((0,1.),t_eval=jnp.linspace(0,1,11))); print("gas stripped by Aeration(species='GX')",u,comp,ev.oxygen,[n for n in ev.notes if "oxygen t" in n])
    except Exception as e: print(u,type(e).__name__,str(e)[:250])
# --- error texts
def msg(f):
    try: f(); return "NO ERROR"
    except Exception as e: return str(e)
for n in ("asm2d","asm3","asm2d_chemp","asm3_2step","asmn_n2o","adm1","wats_sewer","asm3_biop","precipitation_struvite_calcite"):
    m=aquakin.load_model(n); ns=dict(aquakin=aquakin); T={"T":293.15}
    for nm,mk in (("Aeration",lambda **k:CSTRUnit("t",m,10.,["in"],aeration=Aeration(kla=1.,**{**k}),conditions={**T})),
                  ("Ideal",lambda **k:IdealClarifier("c",m,underflow_Q=10.,**k)),("Takacs",lambda **k:TakacsClarifier("c",m,area=10.,height=4.,underflow_Q=10.,**k)),("Primary",lambda **k:PrimaryClarifier("c",m,volume=900.,**k)),("Thickener",lambda **k:IdealThickener("c",m,target_tss_percent=5.,**k))):
        e=msg(mk)
        if nm=="Aeration": a=re.search(r"species='(\w+)'\)",e); kw={"species":a.group(1)} if a else None
        else:
            a=re.search(r"pass (\w+=.*)\.$",e,re.S); kw=eval("dict("+a.group(1)+")") if a else None
        r=msg(lambda:mk(**kw)) if kw is not None else "no advice"
        if nm!="Aeration" and kw and r=="NO ERROR":
            try:
                X=[s for s in m.species if s in (kw.get("particulate_species") or kw.get("settling_species"))]; u=mk(**kw); fp={s:100. for s in X if s not in("XTSS","XSS")}
                from aquakin.plant._constants import lumped_tss_state,tss_weights
                st=lumped_tss_state(m); w=tss_weights(m)
                if st: fp[st]=sum(w[s]*fp[s] for s in fp)
                p=Plant("p",time_unit=m.time_unit); p.add_unit(u); p.add_influent("f",InfluentSeries.constant(m,Q=100.,**fp),to="c"); s=p.solve((0,5.),t_eval=jnp.array([0.,5.])); out=[o for o in u.output_ports]
                tot={o:float(np.asarray(s.stream("c."+o).Q)[-1]*sum(np.asarray(s.stream("c."+o).C)[-1,m.species_index[x]]*w.get(x,0) for x in X)) for o in out}; r+=f" works; TSS in {100*sum(w.get(x,0)*fp[x] for x in fp):.0f} out {tot}"
            except Exception as ex: r+=" BUT "+type(ex).__name__+str(ex)[:200]
        print(f"{n:12s} {nm:10s} {e[-230:] if kw else e[:150]!r}\n      -> {r[:300]}",flush=True)
