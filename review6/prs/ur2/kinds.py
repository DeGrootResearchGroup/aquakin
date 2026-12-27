"""IFAS, MBR, SBR, Takacs + thickener, primary, carbon dosing: the model in g/m3 against the same model in mg/m3 (amounts), and base against branch for the g one."""
src=open("mixed.py").read().split("R=None; out={}")[0]; exec(src)
import aquakin.plant as AP
def feed(P,m,to,Q=5000.): P.add_influent("feed",InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.full(2,Q),C=jnp.stack([F*cv(m)]*2),model=m),to=to)
T={"T":293.15}; S0={"XB_H":1500.,"XB_A":100.,"XI":500.,"XS":60.,"XP":300.,"SNH":5.,"SNO":5.,"SO":1.,"SALK":5.,"SS":3.,"SI":30.}
def so(m): return float(cv(m)[g.species_index["SO"]])
def takacs(m):
    P=Plant("w",time_unit="d"); P.add_unit(PrimaryClarifier("primary",m,volume=500.)); P.add_unit(CSTRUnit("a2",m,2500.,["in","ras"],conditions=T,aeration=Aeration(kla=200.,do_sat=8.*so(m)))); P.add_unit(TakacsClarifier("clarifier",m,area=600.,height=4.,underflow_Q=5000.)); P.add_unit(SetpointSplitter("underflow_split",m,output_port_flows={"waste":100.},remainder_port="ras")); P.add_unit(IdealThickener("thickener",m,target_tss_percent=7.))
    feed(P,m,"primary.in" if "in" in P.units["primary"].input_ports else "primary."+P.units["primary"].input_ports[0]); pp=P.units["primary"].output_ports; P.connect("primary."+[x for x in pp if "over" in x or "eff" in x][0],"a2.in"); P.connect("a2.out","clarifier.inlet"); P.connect("clarifier.underflow","underflow_split.in"); P.connect("underflow_split.ras","a2.ras"); P.connect("underflow_split.waste","thickener."+P.units["thickener"].input_ports[0]); P.register_stream("effluent","clarifier.overflow"); P.register_stream("wastage","underflow_split.waste"); return P
def mbr(m):
    P=Plant("w",time_unit="d"); P.add_unit(MBRUnit("mbr",m,volume=2000.,waste_flow=100.,conditions=T,aeration=Aeration(kla=200.,do_sat=8.*so(m)))); feed(P,m,"mbr.feed"); o=P.units["mbr"].output_ports; P.register_stream("effluent","mbr."+[x for x in o if x!="waste" and "was" not in x][0]); P.register_stream("wastage","mbr."+[x for x in o if "was" in x][0]); return P
def ifas(m,d):
    def b():
        P=Plant("w",time_unit="d"); kw=dict(dynamic_thickness=True,biofilm_density=50000.*float(cv(m)[0])) if d else {}
        P.add_unit(IFASUnit("ifas",m,volume=2000.,input_port_names=["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=3e-4,n_layers=3,conditions=T,aeration=Aeration(kla=200.,do_sat=8.*so(m)),**kw)); P.add_unit(IdealClarifier("clarifier",m,underflow_Q=500.)); feed(P,m,"ifas.in"); P.connect("ifas.out","clarifier.inlet"); P.register_stream("effluent","clarifier.overflow"); P.register_stream("wastage","clarifier.underflow"); return P
    return b
def dose(m):
    P=Plant("w",time_unit="d"); rg=Reagent(m,g.concentrations({"SS":4e5},base="zero")*cv(m),"carbon"); P.add_unit(DosingUnit("dose",rg,flow=2.)); P.add_unit(CSTRUnit("a2",m,2000.,["in"],conditions=T,aeration=Aeration(kla=200.,do_sat=8.*so(m)))); P.add_unit(IdealClarifier("clarifier",m,underflow_Q=500.)); feed(P,m,"dose.in"); P.connect("dose.out","a2.in"); P.connect("a2.out","clarifier.inlet"); P.register_stream("effluent","clarifier.overflow"); P.register_stream("wastage","clarifier.underflow"); return P
def sbr(m):
    P=Plant("w",time_unit="d"); P.add_unit(SBRUnit("sbr",m,[SBRPhase("fill",.05,feed=True,mixed=True),SBRPhase("react",.12,mixed=True,aerated=True) if "aerated" in SBRPhase.__dataclass_fields__ else SBRPhase("react",.12,mixed=True),SBRPhase("settle",.04,settle=True),SBRPhase("decant",.04,decant=True)],full_volume=2000.,feed_flow=5000.,decant_flow=6250.,settling=InterfaceSettling(v_settle=100.,area=400.,remix_rate=200.),particulate_species=[x for x in g.species if x[0]=="X"],conditions=T,do_sat=8.*so(m),feed="storage",storage_volume=1500.)); feed(P,m,"sbr.feed",Q=1000.); P.register_stream("effluent","sbr.effluent"); return P
def run(P):
    o={}; s=P.solve((0.,2.),t_eval=jnp.linspace(0,2.,17),rtol=1e-8)
    def put(n,f):
        try: o.update(flat(f(),n))
        except Exception as e: o[n]=type(e).__name__+": "+str(e)[:220]
    put("evaluate",lambda:P.evaluate(s,settings=EvaluationSettings(indices=True))); put("sludge",lambda:sludge_metrics(P,s)); put("sludge COD",lambda:sludge_metrics(P,s,substrate="COD")); put("balance",lambda:mass_balance(P,s)); e=P.stream(s,"effluent"); put("avg",lambda:effluent_averages(e)); put("eqi",lambda:effluent_quality_index(e))
    if hasattr(e,"load"): [put("load "+q,lambda:e.load(q)) for q in("TSS","COD","BOD","TKN","TN")]
    return o
f=lambda v:np.array([float.fromhex(x) for x in v]); O={}
for n,b in {k:v for k,v in {"takacs+thickener+primary":takacs,"MBR":mbr,"IFAS":None,"IFAS growing":None,"carbon dose":dose,"SBR":sbr}.items() if len(sys.argv)<3 or any(a in k for a in sys.argv[2:])}.items():
    r=[]
    for lab,m in(("g",g),("mg",MG)):
        try: r.append(run((b if b else ifas(None,0) if 0 else (lambda mm:ifas(mm,"growing" in n)()))(m)))
        except Exception as e: r.append(None); print("##",n,lab,type(e).__name__,str(e)[:250])
    if r[0]: O.update({f"{n} {k}":v for k,v in r[0].items()})
    if None in r: continue
    print("##",n,"errors:",{k:v[:130] for k,v in r[0].items() if isinstance(v,str) and "Error" in v},flush=True)
    for k in sorted(set(r[0])|set(r[1])):
        a,c=r[0].get(k),r[1].get(k)
        if a==c or "note" in k: continue
        if isinstance(a,list) and isinstance(c,list) and len(a)==len(c):
            x,y=f(a),f(c); d=np.max(np.abs(x-y)/np.maximum(np.abs(x),1e-6*max(np.abs(x).max(),1e-9)))
            if d>1e-4: print("   ",k,f"rel {d:.2g}",x[-1],y[-1])
        elif c is None or a is None and "Error" not in str(c): pass
        else: print("   ",k,"| g",str(a)[:110],"| mg",str(c)[:150])
json.dump(O,open(sys.argv[1],"w"))
