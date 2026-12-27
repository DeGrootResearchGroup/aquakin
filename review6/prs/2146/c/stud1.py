"""A project with a storage tank and two digesters: spec, studies, frozen, copied, results reopened, the editor's worker. Figures against a direct evaluate."""
import sys,warnings; warnings.simplefilter("ignore"); src=open("gas.py").read(); exec(src[:src.index('for c in ("d","h"):')])
import yaml,pathlib,shutil,json,csv; from aquakin.study import *; sys.path.append("/tmp/claude-0/s/258095737608/scratchpad/pr/2146b"); TWO=new
w=pathlib.Path("one_"+("new" if new else "base")).absolute(); shutil.rmtree(w,ignore_errors=True); w.mkdir()
def tr(l,f):
    try: r=f(); print(l,r,flush=True); return r
    except Exception as e: print(l,"RAISED",type(e).__name__,str(e)[:300].replace("\n"," "),flush=True)
p,_,_=build("d",head=False,two=False); p.units["st"].initial_concentrations=None; a=aquakin.load_model("asm1"); p.add_unit(CSTRUnit("tank",a,1000.,["in"],conditions={"T":293.15},aeration=Aeration(kla=50.))); p.add_influent("s",InfluentSeries.constant(a,Q=2000.,SNH=30.,SS=60.,XB_H=30.),to="tank.in"); p.register_stream("effluent","tank.out"); p.to_spec(w/"flowsheet.yaml")
q=Plant.from_spec(w/"flowsheet.yaml"); T=np.linspace(0,4,9); s0=p.solve((0,4.),t_eval=jnp.asarray(T)); s1=q.solve((0,4.),t_eval=jnp.asarray(T)); print("spec round trip: states equal",np.array_equal(np.asarray(s0.state),np.asarray(s1.state)))
ev=evaluate_plant(p,s0); print("direct",ev.digester,"mixing",ev.energy.get("mixing"),"level",np.asarray(s0.unit_state("st"))[-1,-1],"steady level",float(np.asarray(p.steady_state().state)[p._state_layout["st"][0]+ad.n_species]))
time={"t_span":[0,4],"t_eval":{"start":0,"stop":4,"num":9}}; L=[{"stream":"effluent","channel":"SNH","max":40.}]
S={"sim":{"kind":"simulate","time":time,"streams":["effluent","st.bypass","st.out"]},"steady":{"kind":"simulate","streams":["effluent","st.bypass"]},"ev":{"kind":"evaluate","simulation":"sim","limits":L},"sc":{"kind":"scenarios","time":time,"streams":["effluent"],"limits":L,"scenarios":{"base":{},"release":{"st.output_flow":20.},"warm":{"A.T":313.15}}}}
for n,st in S.items():
    f=w/"studies"/n; f.mkdir(parents=True); (f/"study.yaml").write_text(yaml.safe_dump({"study":st})); tr(n,lambda:run_study(f).state)
E=lambda n="ev":yaml.safe_load((w/"studies"/n/"results/evaluation.yaml").read_text())
tr("evaluate study",lambda:(E()["digester"],E()["energy"]["mixing"],[x for x in E()["notes"] if "digest" in x])); tr("scenarios",lambda:[(r["scenario"],r.get("digester.methane"),r.get("digester.heating")) for r in csv.DictReader(open(w/"studies/sc/results/comparison.csv"))])
for sc,o in (("release",{"st.output_flow":20.}),("warm",{"A.T":313.15})):
    v=p.default_parameters()
    for k,x in o.items(): v=v.at[p.parameter_index(k)].set(x)
    e=evaluate_plant(p,p.solve((0,4.),t_eval=jnp.asarray(T),params=v),params=v) if "params" in evaluate_plant.__code__.co_varnames else evaluate_plant(p,p.solve((0,4.),t_eval=jnp.asarray(T),params=v)); print("  direct",sc,e.digester)
tr("bypass saved",lambda:[l for l in (w/"studies/sim/results").rglob("*bypass*.csv")][0].read_text().splitlines()[0][:80]); tr("reopened states",lambda:{x["name"]:x["state"] for x in list_studies(w)})
tr("freeze",lambda:str(freeze_study(w/"studies/ev"))[:80]); tr("frozen, run again",lambda:(run_study(w/"studies/ev",replace=True).state,E()["digester"])); tr("copy",lambda:copy_study(w/"studies/sc","sc2").name); tr("read back",lambda:sorted(study_results(w/"studies/ev"))[:6] if "study_results" in globals() else None)
sols=sorted((w/"studies/sim/results").glob("*")); print([x.name for x in sols][:12])
tr("solution saved and loaded",lambda:(s0.save(w/"saved") if hasattr(s0,"save") else None) and None)
from aquakin_ui.worker import AquakinWorker
W=AquakinWorker()
tr("worker check_spec",lambda:str(W.request("check_spec",spec=yaml.safe_load((w/"flowsheet.yaml").read_text()),base_dir=str(w)))[:200]); tr("worker list",lambda:[(x["name"],x["state"]) for x in (lambda r:r if isinstance(r,list) else r.get("studies",r))(W.request("list_studies",project=str(w)))]); tr("worker results",lambda:json.dumps((lambda r:r.get("summary",r))(W.request("study_results",path=str(w/"studies/ev"))),default=str)[:700]); tr("worker charts",lambda:str(W.request("study_charts",path=str(w/"studies/sim")))[:120])
tr("worker form text",lambda:[l for l in json.dumps(W.request("study_form")).split('"') if "digester" in l and "heated" in l]); W.stop()
