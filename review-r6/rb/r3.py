import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/b")
import common; from pathlib import Path; common.B=Path(__file__).parent
from common import *
from aquakin.study import run_study, study_results, read_results, check_study, study_form, create_study
from aquakin_ui.study_form import study_from, draft_for
from aquakin_ui.results import analysis_view
from aquakin.plant.performance import EvaluationSettings, Limit
G=study_form(); F=common.B/"work"/"s"
def forms():
    dr=draft_for(G,"scenarios"); dr["scenarios"]=[{"name":"w","values":[{"name":"asm1_local.muH","value":"3"}]},{"name":"w","values":[{"name":"asm1_local.muH","value":"5"}]}]; print(study_from(G,"scenarios",dr))
    dr=draft_for(G,"simulate"); dr["parameters"]=[{"name":"asm1_local.muH","value":"3"},{"name":"asm1_local.muH","value":"5"}]; print(study_from(G,"simulate",dr))
    dr=draft_for(G,"scenarios"); dr["sweep"]=[{"name":"asm1_local.muH","mode":"list","list":"3, 4"},{"name":"asm1_local.muH","mode":"list","list":"5"}]; print(study_from(G,"scenarios",dr))
def commas():
    shutil.rmtree(F/"studies"/"x",ignore_errors=True)
    def tryit(kind,**over):
        dr=draft_for(G,kind); dr.update(over)
        try: s=study_from(G,kind,dr)
        except Exception as e: print("form refuses",kind,str(e)[:150]); return
        show={k:s.get(k) for k in("t_obs","sigma","sweep","grid","time")}
        s={**s,"kind":kind}
        try: shutil.rmtree(F/"studies/x",ignore_errors=True); d=study(F,"x",s); run_study(d); print("RAN",show, study_results(d).get("table") or list(study_results(d).get("comparison",{})))
        except Exception as e: print("run refuses",show,type(e).__name__,str(e)[-250:])
    ob=[{"stream":"effluent","channels":["SNH","COD"],"measures":{}}]
    base=dict(free=["asm1_local.muH"],observables=ob)
    tryit("fisher",**base,t_obs={"mode":"list","list":"0,5, 1,0"},sigma="0.1")
    tryit("fisher",**base,t_obs={"mode":"list","list":"0,1, 2,3"},sigma="0.1")
    tryit("fisher",**base,t_obs={"mode":"list","list":"0.5, 1"},sigma="0,1, 0,2")
    tryit("scenarios",sweep=[{"name":"asm1_local.muH","mode":"list","list":"2,5, 3,8"}])
    tryit("scenarios",sweep=[{"name":"asm1_local.muH","mode":"list","list":"0,5, 1,0"}])
    tryit("simulate",streams=["effluent"],time={"dynamic":True,"start":"0","stop":"1","unit":"","every":{"mode":"list","list":"0, 0,5, 1,0"}})
def period():
    p=Plant.from_spec(F/"flowsheet.yaml"); sol=p.solve((0,48),t_eval=np.arange(49.),time_unit="h"); s=p.stream(sol,"effluent"); c=np.asarray(s.C)[:,s.model.species_index["SNH"]]
    for L in (Limit("effluent","SNH",20.,basis="max",period=24.),Limit("effluent","SNH",20.,basis="max")):
        e=p.evaluate(sol,None,EvaluationSettings(window=(7,31),limits=(L,))); print(e.window,e.compliance[0])
        e=p.evaluate(sol,None,EvaluationSettings(window=(6.99,31),limits=(L,))); print(e.window,e.compliance[0].value,e.compliance[0].periods)
    g=np.arange(0,24*365+1.); b=g/24/(1/24); b=g*(1/24)/(1/24); print("whole days hit",(b<g)[::24].sum())
def flow():
    t=np.array([3.,6,12,18,24,30,36,42]); p=Plant.from_spec(F/"flowsheet.yaml"); prm=p.parameter_values({"asm1_local.muH":5.0}); 
    st=study(F,"mk",{"kind":"simulate","time":{"t_span":[0,42],"t_eval":t.tolist(),"time_unit":"h"},"parameters":{"asm1_local.muH":5.},"observables":[{"stream":"effluent","channels":["SNH","COD"]}]}); run_study(st); q=read_results(st,"measured")["columns"]; rng=np.random.default_rng(3); a=np.array(q["effluent.SNH"])+rng.normal(0,.1,8); c=np.array(q["effluent.COD"])+rng.normal(0,.5,8)
    base={"observables":[{"stream":"effluent","channels":["SNH","COD"]}],"data":"o.csv","time_unit":"h"}
    for nm,k in (("cal",{"kind":"calibrate","free":["asm1_local.muH"],"laplace":True}),("prf",{"kind":"profile","free":["asm1_local.muH","asm1_local.bH"],"profile":"asm1_local.muH","grid":[4.,4.5,5.,5.5,6.]})):
        for tag,h,f,s in (("native","effluent.COD",1,[.1,.5]),("kg, sigma kg","effluent.COD [kg/m3]",1e-3,[.1,.0005])):
            d=study(F,nm,{**base,**k,"sigma":s}); (d/"o.csv").write_text(f"t,effluent.SNH,{h}\n"+"\n".join(f"{x!r},{y!r},{z*f!r}" for x,y,z in zip(t.tolist(),a.tolist(),c.tolist()))); run_study(d); r=study_results(d)["summary"]; print(nm,tag,{x:r.get(x) for x in("fitted","std","mle","ci","delta")})
def pl():
    d=Path("/tmp/claude-0/s/454775769116/scratchpad/b/work/p3/studies/prof68"); r=study_results(d); r["charts"]=[]; print(r["summary"]); print(analysis_view(r)["lines"])
for fn in (forms,commas,period,pl,flow): probe(fn)
