"""Models with ASM1's names and various compositions; compositions with parameters; renamed species; gives numbers? base vs branch."""
import warnings,json,sys,numpy as np,jax,jax.numpy as jnp,yaml,tempfile,os; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__); from aquakin import *; from aquakin.plant import *; from aquakin.plant import Plant
o={}
def put(k,f):
    try: v=f(); o[k]=[float(x).hex() for x in np.ravel(np.asarray(v,float))]
    except Exception as e: o[k]=type(e).__name__+": "+str(e)[:230]
root=os.path.dirname(aquakin.__file__)+"/models/"; Y=lambda n:yaml.safe_load(open(root+n+".yaml"))
def mk(d): p=os.path.join(tempfile.mkdtemp(),"m.yaml"); h=open(p,"w"); yaml.safe_dump(d,h,sort_keys=False,allow_unicode=True); h.close(); return load_model_from_file(p)
def each(d,f):
    for s in d["species"]: f(s)
    return d
def nocons(d):
    for k in("conserved_for",): d.pop(k,None)
    return d
V={}
V["asm1"]=lambda:Y("asm1")
def f(s): s["composition"]={k:v for k,v in (s.get("composition") or {}).items() if k=="COD"}; 
V["asm1 composition COD only"]=lambda:each(Y("asm1"),f)
def f2(s): s.pop("composition",None)
V["asm1 no composition"]=lambda:each(Y("asm1"),f2)
def f3(s):
    if s["name"] in("XB_H","XB_A") and s.get("composition"): s["composition"].pop("N",None)
V["asm1 biomass without N in composition"]=lambda:each(Y("asm1"),f3)
def f4(s):
    if s["name"]=="XP" and s.get("composition"): s["composition"].pop("COD",None)
V["asm1 XP without COD"]=lambda:each(Y("asm1"),f4)
def f5(s): s["units"]=""
V["asm1 no units"]=lambda:each(Y("asm1"),f5)
def f6(s): s["units"]="mg/L"
V["asm1 all mg/L"]=lambda:each(Y("asm1"),f6)
def plantfig(m,tag):
    x="SO"; sol=[s for s in m.species if s[0]=="X"]; F={k:v for k,v in dict(SS=70.,XS=200.,XI=50.,SI=30.,SNH=30.,SND=7.,XND=10.,XB_H=28.,SALK=7.).items() if k in m.species}
    P=Plant("w",time_unit="d"); T={"T":293.15}
    P.add_unit(CSTRUnit("a1",m,1000.,["in","ras"],conditions=T)); P.add_unit(CSTRUnit("a2",m,2000.,["in"],conditions=T,aeration=Aeration(kla=200.))); P.add_unit(IdealClarifier("cl",m,underflow_Q=6000.)); P.add_unit(SetpointSplitter("sp",m,output_port_flows={"was":80.},remainder_port="ras"))
    P.add_influent("feed",InfluentSeries.constant(m,F,Q=5000.),to="a1.in"); P.connect("a1.out","a2.in"); P.connect("a2.out","cl.inlet"); P.connect("cl.underflow","sp.in"); P.connect("sp.ras","a1.ras"); P.register_stream("effluent","cl.overflow"); P.register_stream("wastage","sp.was")
    s=P.solve((0.,3.),t_eval=jnp.linspace(0,3,13)); e=P.stream(s,"effluent")
    put(tag+" plant averages",lambda:list(effluent_averages(e).values())); put(tag+" plant EQI",lambda:effluent_quality_index(e))
    for sub in("BOD","COD"):
        def g():
            r=sludge_metrics(P,s,substrate=sub); return [v for v in vars(r).values() if isinstance(v,(int,float)) and not isinstance(v,bool)]
        put(tag+f" sludge {sub}",g)
    def bal(): b=P.mass_balance(s); return [getattr(c,a) for c in b.components.values() for a in vars(c) if isinstance(getattr(c,a),float)]
    put(tag+" balance",bal)
    def ev(i):
        v=P.evaluate(s,settings=EvaluationSettings(indices=i)); o[tag+f" notes {i}"]=" ;; ".join(n for n in v.notes); return [x for part in("effluent","influent","sludge") for q in [getattr(v,part)] if isinstance(q,dict) for w in q.values() for x in ([w] if isinstance(w,float) else [z for z in w.values() if isinstance(z,float)] if isinstance(w,dict) else [])]
    put(tag+" evaluate",lambda:ev(False)); put(tag+" evaluate idx",lambda:ev(True))
for n,b in V.items():
    try: m=mk(b())
    except Exception as e: print(n,"LOAD",str(e)[-300:]); continue
    C=jnp.asarray(np.random.default_rng(1).uniform(.1,100.,(4,m.n_species)))
    for a in("derived_COD","derived_BOD","derived_TKN","derived_TSS"): put(f"{n} {a}",lambda:globals()[a](C,m))
    try: plantfig(m,n)
    except Exception as e: o[n+" plant"]=type(e).__name__+str(e)[:200]
json.dump(o,open(sys.argv[1],"w"))
