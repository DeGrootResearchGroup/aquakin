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
ed,d=editor(spec(U,K)); print("units",{u:x.settings.get("model",x.settings.get("reagent")) for u,x in ed.doc.units.items()})
a=snap(ed); choose(ed,"tank","asmn_n2o"); print("tank alone ->",seen(ed)); print("  form offers", [r.get("key") for r in ed.state.sel_rows][:12])
ed.use_model("asm1","asmn_n2o"); print("whole plant ->",seen(ed),"\n  models now",{u:x.settings.get("model",(x.settings.get("reagent") or {}).get("model") if isinstance(x.settings.get("reagent"),dict) else None) for u,x in ed.doc.units.items()}); print("  message",ed.state.message)
undo_model_change(ed); b=snap(ed); ed.undo(); print("undo dialog then undo: identical to the start",snap(ed)==a, "history",len(ed._history)); 
if snap(ed)!=a:
    x,y=json.loads(a),json.loads(snap(ed)); print("   differs in",[k for k in x if x[k]!=y.get(k)] if isinstance(x,dict) else "")
choose(ed,"feed","asmn_n2o"); print("feed alone ->",seen(ed)); undo_model_change(ed); print("  identical",snap(ed)==a)
choose(ed,"feed","asm1"); print("same model ->",seen(ed),snap(ed)==a)
choose(ed,"feed","asmn_n2o"); choose(ed,"feed","asm3"); print("n2o then asm3 ->",seen(ed)); undo_model_change(ed); print("  after one undo feed is",ed.doc.units["feed"].settings["model"],"composition",ed.doc.units["feed"].settings["composition"]); ed.undo(); print("  after two identical",snap(ed)==a)
for w in ("pi","law","probe","dose"): 
    try: choose(ed,w,"asmn_n2o"); print(w,"alone ->",seen(ed)); ed.undo() if snap(ed)!=a else None; ed.state.kept_names_open=False
    except StopIteration: print(w,"has no model row")
t("missing model",lambda:(choose(ed,"feed","nonsense"),seen(ed),ed.state.message)); 
while ed._history and snap(ed)!=a: ed.undo()
# late answer, an edit in between
def late():
    held=[]; real=ed._off_page; ed._off_page=lambda work,done:held.append((work,done)); ed.state.kept_names_open=False
    choose(ed,"feed","asmn_n2o"); s=ed.doc.units["feed"].settings; ed.on_select({"nodes":["clar"],"edges":[]}); rows=ed.state.sel_rows; i=next(i for i,r in enumerate(rows) if r["key"]=="underflow_Q"); ed.apply_form([{**r,"value":250.} if j==i else r for j,r in enumerate(rows)])
    ed._off_page=real; [dn(w()) for w,dn in held]; x=seen(ed); undo_model_change(ed); return x,"after 'Undo the change of model': feed model",ed.doc.units["feed"].settings["model"],"clarifier Q",ed.doc.units["clar"].settings["underflow_Q"],"(was 100, edited to 250)",ed.state.message
t("answer after another edit",late)
while ed._history and snap(ed)!=a: ed.undo()
def late2():
    held=[]; real=ed._off_page; ed._off_page=lambda work,done:held.append((work,done)); choose(ed,"feed","asmn_n2o"); ed.undo(); ed._off_page=real; [dn(w()) for w,dn in held]; x=seen(ed); m=ed.doc.units["feed"].settings["model"]; h=len(ed._history); undo_model_change(ed); return x,"though the feed is already back on",m,"history",h,"identical",snap(ed)==a
t("answer after the user already undid it",late2)
