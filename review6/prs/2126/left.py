import sys,warnings,os,tempfile; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__); from aquakin import *
root='/tmp/claude-0/s/258095737608/scratchpad/pr/2126'
import re,yaml,glob
def T(y,tag="m",d=None):
    d=d or tempfile.mkdtemp(); p=os.path.join(d,tag+".yaml"); h=open(p,"w"); h.write(y); h.close()
    try: m=load_model_from_file(p); return str(m.time_unit),d
    except Exception as e: return "ERR "+str(e).replace("\n"," ")[:260],d
# every shipped model as a user's file: in its own clock, moved to hours, and with a factor no unit reads on EVERY rate
for n in sys.argv[1:] or ("precipitation_struvite_calcite","precipitation_metal_phosphate","precipitation_metal_phosphate_equilibrium","asm2d_chemp","wats_sewer","adm1","ozone_bromate","asm1"):
    s=open(f"{root}/aquakin/models/{n}.yaml").read(); a=T(s)[0]
    d=yaml.safe_load(s); H=lambda u:re.sub(r"\bd\b|\bs\b","h",re.sub(r"\b[ds]-1\b|\b[ds]\^-1\b","h-1",u))
    def walk(q):
        if isinstance(q,dict):
            for k,v in q.items():
                if k=="units" and isinstance(v,str): q[k]=H(v)
                else: walk(v)
        elif isinstance(q,list): [walk(v) for v in q]
    walk(d.get("parameters")); [walk(r.get("parameters")) for r in d.get("reactions") or []]; walk(d.get("precipitation"))
    b=T(yaml.safe_dump(d,sort_keys=False,allow_unicode=True))[0]
    if len(sys.argv)>1:
        p=os.path.join(tempfile.mkdtemp(),"m.yaml"); h=open(p,"w"); h.write(yaml.safe_dump(d,sort_keys=False)); h.close(); m=load_model_from_file(p); print({k:v for k,v in m.parameter_units.items()},m.condition_units)
        from aquakin.utils.units import rate_clocks,_reaction_contexts
        print(rate_clocks(m),[(c.reaction,str(r)[:90]) for c,r in _reaction_contexts(m)][:12]); print([r["rate"] for r in d["reactions"]][:12]); sys.exit()
    d=yaml.safe_load(s); d["parameters"]=d.get("parameters") or {}; d["parameters"]["eta_q"]={"value":1.0,"units":"dimensionless"}
    for r in d.get("reactions") or []: r["rate"]=f"eta_q*({r['rate']})"
    c=T(yaml.safe_dump(d,sort_keys=False,allow_unicode=True))[0] if d.get("reactions") else "no reactions block"
    print(n,"| as is",a,"| in hours",b,"| dimensionless factor on every rate",c,flush=True)
# extends
from cases import Y,K
P,d=T(Y([("k*[A]",K("1/d"))]),"parent"); print("parent",P)
for lab,ch in (("child overrides k to 1/h","model: {name: c, version: '1.0', description: x, references: [], extends: parent.yaml}\nparameters:\n  r0.k: {value: 0.1, units: 1/h}\n"),
               ("child overrides, top-level extends","extends: parent.yaml\nmodel: {name: c, version: '1.0', description: x, references: []}\nreactions:\n  - name: r0\n    parameters:\n      k: {value: 0.1, units: 1/h}\n")):
    print(lab,T(ch,"child",d)[0])
