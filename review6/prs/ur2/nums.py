"""Plants in g/m3 and days (and as shipped): everything reported, base against branch, to the last bit."""
import sys,json,warnings; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__,flush=True); from flat import flat; from pl import *; from aquakin import *
import numpy as np; o={}
def put(k,f):
    try: o.update(flat(f(),k))
    except Exception as e: o[k]=type(e).__name__+": "+str(e)[:250]
def allof(n,P,y0,p,T,te):
    s=P.solve((0.,T),jnp.asarray(te),p,y0=y0,rtol=1e-5); print(n,"solved",flush=True); o[n+" state"]=flat(s.state)[""]
    put(n+" evaluate",lambda:P.evaluate(s,p)); put(n+" evaluate idx",lambda:P.evaluate(s,p,settings=EvaluationSettings(indices=True,limits=(Limit("TSS",30.),Limit("BOD",10.),Limit("TKN",4.)) if False else ())))
    for sub in("BOD","COD"): put(n+" sludge "+sub,lambda:sludge_metrics(P,s,p,substrate=sub))
    put(n+" age",lambda:P.sludge_age(s)); put(n+" balance",lambda:mass_balance(P,s)); 
    for e in P.list_streams() if hasattr(P,"list_streams") else []:
        put(f"{n} {e} avg",lambda:effluent_averages(P.stream(s,e))); put(f"{n} {e} eqi",lambda:effluent_quality_index(P.stream(s,e)))
    for f in("evaluate_bsm1","evaluate_bsm2","design_summary","operating_cost","carbon_footprint"): put(f"{n} {f}",lambda:globals()[f](P,s) if f in globals() else None)
    return s
import aquakin.plant as AP
def b1(): P,y,p=bsm1(); allof("bsm1",P,y,p,14.,np.linspace(0,14,113))
def b1c(): P,y,p=bsm1("rain",True); allof("bsm1cl",P,y,p,2.,np.linspace(0,2,49))
def b2by():
    from aquakin.plant.bsm import bsm2_warm_start,build_bsm2
    from aquakin.plant.bsm.bsm2 import bsm2_asm1_model,bsm2_parameters,InfluentBypass
    from aquakin.plant.influent import load_bsm2_influent
    a,d=bsm2_asm1_model(),aquakin.load_model("adm1"); P=build_bsm2(asm1_model=a,adm1_model=d,bypass=InfluentBypass(threshold=15000.)); P.add_influent("feed",load_bsm2_influent("dry",a)); allof("bsm2by",P,bsm2_warm_start(P),bsm2_parameters(a,d),1.5,np.linspace(0,1.5,37))
def b2(): P,y,p=bsm2(); allof("bsm2",P,y,p,2.,np.linspace(0,2,49))
def a2(): P,y,p=a2o(5.,SPO4=15.,SA=20.); allof("a2oFe",P,y,p,5.,np.linspace(0,5,21))
def an(): P,y,p=pna(); allof("anammox",P,y,p,2.,np.linspace(0,2,49))
for a in sys.argv[2:]: globals()[a]()
json.dump(o,open(sys.argv[1],"w")); print(len(o),{k:v[:120] for k,v in o.items() if isinstance(v,str) and "Error" in v})
