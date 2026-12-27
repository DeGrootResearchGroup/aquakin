"""The editor in one process. Which uses of SNO / SALK are named; does undo restore everything; late answers; user models."""
import sys,os,json,copy,yaml,tempfile,asyncio,pathlib,time,warnings; warnings.simplefilter("ignore")
import aquakin; R=os.path.dirname(os.path.dirname(aquakin.__file__)); sys.path.insert(0,R); sys.path.insert(0,R+"/tests/ui")
from trame.app import get_server
from aquakin_ui.app import Editor
from tests.ui.inprocess import InProcessWorker
from aquakin_ui.kept_names import undo_model_change
n=[0]
def editor(spec,**files):
    d=pathlib.Path(tempfile.mkdtemp(dir=".")).resolve(); n[0]+=1
    for k,v in files.items(): (d/k.replace("_",".",1)).write_text(v)
    (d/"flowsheet.yaml").write_text(yaml.safe_dump(spec,sort_keys=False)); return Editor(get_server(name=f"kn{n[0]}",client_type="vue3"),worker=InProcessWorker(),path=d/"flowsheet.yaml"),d
def spec(units,conns,models=("asm1",)): return {"format":2,"name":"p","options":{"time_unit":"d"},"models":{m:{"source":"shipped"} for m in models},"units":units,"connections":conns}
def choose(ed,uid,model):
    ed.on_select({"nodes":[uid],"edges":[]}); rows=ed.state.sel_rows; ed.reshape_form(rows,next(i for i,r in enumerate(rows) if r["key"]=="model"),model)
def seen(ed): return ed.state.kept_names_open,[(k["name"],k["used"]) for k in (ed.state.kept_names or [])]
snap=lambda ed:json.dumps(ed.doc.snapshot(),default=str,sort_keys=False)
def t(l,f):
    try: print(f"* {l}:",f(),flush=True)
    except Exception as e: print(f"* {l}: {type(e).__name__}: {str(e)[:300]}",flush=True)
F={"kind":"influent","model":"asm1","Q":1000.,"composition":{"SS":100.,"SNO":3.,"SALK":7.}}
C=dict(volume=500.,conditions={"T":293.15})
U={"feed":F,"tank":dict(kind="cstr",model="asm1",aeration={"kla_signal":"k"},**C),"law":dict(kind="expression_controller",model="asm1",signal_name="k",law="K*step([SNO]-1)",constants={"K":10.}),
"pi":dict(kind="pi_controller",model="asm1",measured_species="SNO",setpoint=1.,Kp=1.,Ti=.1,Tt=.1,offset=0.,out_min=0.,out_max=10.,signal_name="q"),"probe":dict(kind="sensor",model="asm1",measured="SNO",signal_name="s",tau=.01),
"dose":dict(kind="dosing",reagent={"model":"asm1","composition":{"SNO":1000.}},flow=1.),"clar":dict(kind="ideal_clarifier",model="asm1",underflow_Q=100.,particulate_species=["XI","XB_H"])}
K=["feed.out -> dose.in","dose.out -> tank.inlet","tank.out -> clar.inlet","tank.out -> law.measured","tank.out -> pi.measured","tank.out -> probe.measured"]

V={"feed":F,"sbr":dict(kind="sbr",model="asm1",phases=[{"name":"f","duration":.2,"feed":True},{"name":"d","duration":.2,"decant":True}],full_volume=100.,feed_flow=None,decant_flow=100.,feed="continuous",settling={"kind":"interface","v_settle":400.,"area":20.},conditions={"T":293.15}),"tank":dict(kind="cstr",model="asm1",aeration={"kla":100.,"species":"SO","stripped":{"SNO":0.9}},**C)}
def many():
    e2,_=editor(spec(V,["feed.out -> tank.inlet","tank.out -> sbr.feed"])); choose(e2,"tank","asmn_n2o"); x=seen(e2); e2.use_model("asm1","asmn_n2o"); return x,"then",seen(e2)
t("E. aeration stripped, sbr",many)

def m1(): e,_=editor(spec(V,["feed.out -> tank.inlet","tank.out -> sbr.feed"])); choose(e,"tank","asmn_n2o"); return e.doc.units["tank"].settings["model"],e.state.message,e.state.sel_errors,seen(e)
t("tank with stripped",m1)
V2={"feed":F,"b":dict(kind="activated_sludge_tank",model="asm1",zones=[{"name":"z1","volume":100.},{"name":"z2","volume":100.,"aeration":{"kla":100.,"stripped":{"SNO":.9}}}],conditions={"T":293.15})}
def m2(): e,_=editor(spec(V2,["feed.out -> b.inlet"])); choose(e,"b","asmn_n2o"); return e.doc.units["b"].settings["model"],e.state.message,e.state.sel_errors,seen(e)
t("zoned",m2)
def m3(sp,u):
    e,_=editor(sp); e.on_select({"nodes":[u],"edges":[]}); print([(r["key"],r.get("value")) for r in e.state.sel_rows][:14]); choose(e,u,"asmn_n2o"); return {k:getattr(e.state,k,None) for k in ("confirm_open","confirm_text","confirm_lines","message","selected")}
t("why tank",lambda:m3(spec(V,["feed.out -> tank.inlet","tank.out -> sbr.feed"]),"tank"))
t("why zoned",lambda:m3(spec(V2,["feed.out -> b.inlet"]),"b"))
