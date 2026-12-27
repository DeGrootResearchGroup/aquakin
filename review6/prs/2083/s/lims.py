"""Limits on an outlet that never flows, one that flows for a day, and the effluent, through studies, files, charts, the editor's results page and the assistant's replies."""
import sys,warnings; warnings.simplefilter("ignore"); import aquakin,jax.numpy as jnp,numpy as np,yaml,pathlib,shutil,json,csv,time; from aquakin import *; from aquakin.plant import *; from aquakin.study import *
tag=aquakin.__file__.split("/")[-3]; print("=====",tag); a=aquakin.load_model("asm1"); w=pathlib.Path("p_"+tag).absolute()
def tr(l,f):
    try: r=f(); print(l,"|",r,flush=True); return r
    except Exception as e: print(l,"| RAISED",type(e).__name__,str(e)[:260].replace("\n"," "),flush=True)
def plant():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",a,volume=500.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.))); p.add_influent("f",InfluentExpression(a,Q=1000.,composition=dict(SS="60+30*sin(2*pi*t)",SNH=30.,XB_H=30.,XS=100.,SALK=7.)),to="t.in")
    p.add_unit(SetpointSplitter("sp",a,{"dry":0.,"pulse":"200*step(t-3.2)*step(4.1-t)"},remainder_port="out")); p.connect("t","sp"); p.register_stream("effluent","sp.out"); return p
L=[{"stream":"effluent","channel":"SNH","max":40.},{"stream":"effluent","channel":"SNH","max":5.,"basis":"max"},{"stream":"sp.dry","channel":"SNH","max":5.},{"stream":"sp.dry","channel":"COD","max":5.,"basis":"load","period":1.},{"stream":"sp.dry","channel":"SNH","max":5.,"basis":"time_above","allowed":.1},{"stream":"sp.pulse","channel":"COD","max":5000.,"period":1.},{"stream":"sp.pulse","channel":"SNH","max":5.,"basis":"percentile","q":95.}]
Tm={"t_span":[0,8],"t_eval":{"start":0,"stop":8,"num":193}}
if "run" in sys.argv:
    shutil.rmtree(w,ignore_errors=True); w.mkdir(); plant().to_spec(w/"flowsheet.yaml"); nm=[n for n in plant().parameter_names() if n.startswith("sp.")]; print(nm)
    dry=[n for n in nm if "dry" in n][0]
    S={"sim":{"kind":"simulate","time":Tm,"streams":["effluent","sp.dry","sp.pulse"]},"ev":{"kind":"evaluate","simulation":"sim","limits":L},"evdry":{"kind":"evaluate","simulation":"sim","limits":L[2:5]},"evwin":{"kind":"evaluate","simulation":"sim","limits":L,"window":[5.0,8.0]},"sc":{"kind":"scenarios","time":Tm,"streams":["effluent"],"limits":L[2:3],"scenarios":{"closed":{},"open":{dry:100.},"open2":{dry:200.}}},"sw":{"kind":"scenarios","time":Tm,"streams":["effluent"],"limits":[L[0],L[2],{**L[4],"allowed":.25}],"sweep":{dry:[0.,50.,100.]}}}
    for n,s in S.items(): f=w/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":s})); tr("run "+n,lambda:run_study(f).state)
    from aquakin.plant.performance import evaluate_plant,EvaluationSettings,Limit
    p=plant(); s=p.solve((0,8.),jnp.linspace(0,8,193)); ev=evaluate_plant(p,s,limits=[Limit(**x) for x in L]) if "limits" in evaluate_plant.__code__.co_varnames else evaluate_plant(p,s,settings=EvaluationSettings(limits=[Limit(**x) for x in L])); print("direct",[(r.value if r.value is None else round(r.value,4),r.passed) for r in ev.compliance],ev.compliant); tr("as_dict to JSON",lambda:len(json.dumps(ev.as_dict(),allow_nan=False)))
def look(w):
    print("--- reading",w.name,"with",tag); S=w/"studies"
    tr("states",lambda:{x["name"]:x["state"] for x in list_studies(w)})
    for n in ("ev","evdry","evwin"):
        tr(n+" compliance",lambda:[(r["value"][:8],r["passed"],r["margin"][:7],r["time_over"][:6]) for r in csv.DictReader(open(S/n/"results/compliance.csv"))])
        R=tr(n+" read",lambda:(study_results(S/n)["table"]["passed"],study_results(S/n)["table"]["value"][2:4],study_results(S/n)["evaluation"].get("compliant")))
        tr(n+" JSON strict",lambda:len(json.dumps(study_results(S/n),allow_nan=False)))
    from aquakin_ui import results as UI
    for n in ("ev","evdry","evwin","sc","sw"):
        def page():
            r=study_results(S/n); v=UI.analysis_view(r); return [x for x in v["lines"] if not x.startswith("Left out: energy") and not x.startswith("Left out: cost")][:9],[t["rows"] for t in v["tables"] if t["title"]=="Limits"][:1],UI.unmet_limits(r)
        tr("page "+n,page)
    for n in ("sc","sw"): tr(n+" comparison",lambda:[{k:v for k,v in r.items() if k.startswith("limit") or k in("scenario","compliant")} for r in csv.DictReader(open(S/n/"results/comparison.csv"))])
    from aquakin.mcp import charts as MC,projects as MP
    from aquakin.study.charts import study_charts,chart_specs
    for n in ("ev","evdry","evwin"): tr(n+" charts",lambda:[(k,s.description[:150]) for k,s in chart_specs(S/n)])
    tr("sweep charts",lambda:[(k,s.references,[list(x.y) if hasattr(x,"y") else str(x)[:120] for x in s.series]) for k,s in chart_specs(S/"sw") if k.startswith("limit")]); tr("sweep drawn",lambda:[len(c.get("svg","")) for c in study_charts(S/"sw")]); tr("ev drawn",lambda:[len(c.get("svg","")) for c in study_charts(S/"ev")])
    tr("assistant chart ev",lambda:str(MC.chart(str(S/"ev")).texts if hasattr(MC.chart(str(S/"ev")),"texts") else {k:v for k,v in vars(MC.chart(str(S/"ev"))).items() if k not in ("svg","png","svgs","images")})[:900]); tr("assistant results",lambda:len(json.dumps(MP.study_results(str(S/"ev")),default=str)))
    tr("freeze",lambda:str(freeze_study(S/"evdry"))[:60]); tr("frozen again",lambda:(run_study(S/"evdry",replace=True).state,unfreeze_study(S/"evdry",discard_results=False) and "unfrozen"))
if "look" in sys.argv: look(pathlib.Path(sys.argv[-1]).absolute())
