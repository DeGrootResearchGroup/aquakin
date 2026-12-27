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

ed,d=editor(spec(U,K)); a=snap(ed)
def setrow(uid,key,v): 
    ed.on_select({"nodes":[uid],"edges":[]}); rows=ed.state.sel_rows; ed.apply_form([{**r,"value":v} if r["key"]==key else r for r in rows])
def hold():
    held=[]; ed._off_page_real=ed._off_page; ed._off_page=lambda w,d_:held.append((w,d_)); return held
def rel(held): ed._off_page=ed._off_page_real; [dn(w()) for w,dn in held]
def back():
    ed.state.kept_names_open=False
    while ed._history: ed.undo()
    assert snap(ed)==a
def late():
    h=hold(); choose(ed,"feed","asmn_n2o"); setrow("clar","underflow_Q","250"); rel(h); x=seen(ed); undo_model_change(ed); return x,"after the button: feed model",ed.doc.units["feed"].settings["model"],"clarifier Q",ed.doc.units["clar"].settings["underflow_Q"],"(100, edited to 250)"
t("A. another edit before the answer",late); back()
def late2():
    setrow("clar","underflow_Q","250"); h=hold(); choose(ed,"feed","asmn_n2o"); ed.undo(); rel(h); x=seen(ed); undo_model_change(ed); return x,"clarifier Q after the button",ed.doc.units["clar"].settings["underflow_Q"],"(edited to 250 before)"
t("B. undone before the answer",late2); back()
def close(): choose(ed,"feed","asmn_n2o"); ed.state.kept_names_open=False; setrow("clar","underflow_Q","250"); return len(ed._history)
t("C. close, then edit; history",close); back()
def unap():
    ed.on_select({"nodes":["feed"],"edges":[]}); rows=[{**r,"value":"2000"} if r["key"]=="Q" else r for r in ed.state.sel_rows]; ed.reshape_form(rows,next(i for i,r in enumerate(rows) if r["key"]=="model"),"asmn_n2o"); x=ed.doc.units["feed"].settings["Q"]; undo_model_change(ed); return "Q typed 2000, applied with the model:",x,"after the button",ed.doc.units["feed"].settings["Q"],snap(ed)==a
t("D. an unapplied Q beside the model",unap); back()
# other kinds and other places
V={"feed":F,"mbr":dict(kind="mbr",model="asm1",waste_flow=5.,aeration={"kla":50.},initial_concentrations=None,**C)}
V={"feed":F,"sbr":dict(kind="sbr",model="asm1",phases=[{"name":"f","duration":.2,"feed":True},{"name":"d","duration":.2,"decant":True}],full_volume=100.,feed_flow=None,decant_flow=100.,feed="continuous",settling={"kind":"interface","v_settle":400.,"area":20.},conditions={"T":293.15}),"tank":dict(kind="cstr",model="asm1",aeration={"kla":100.,"species":"SO","stripped":{"SNO":0.9}},**C)}
def many():
    e2,_=editor(spec(V,["feed.out -> tank.inlet","tank.out -> sbr.feed"])); choose(e2,"tank","asmn_n2o"); x=seen(e2); e2.use_model("asm1","asmn_n2o"); return x,"then",seen(e2)
t("E. aeration stripped, sbr",many)
W={"feed":{"kind":"influent","model":"asm1","Q":1000.,"series":"feed.csv"},"tank":dict(kind="cstr",model="asm1",**C)}
for head in ("t,Q,SNO,SS","t,Q,SS"): 
    def tab():
        e3,_=editor(spec(W,["feed.out -> tank.inlet"]),feed_csv=head+"\n0"+",1"*(head.count(","))+"\n1"+",1"*(head.count(","))+"\n"); choose(e3,"feed","asmn_n2o"); return seen(e3)
    t("F. a table with columns "+head,tab)
# expressions in a feed, constants called like a species, unit names
G={"feed":{"kind":"influent","model":"asm1","Q":"1000","composition":{"SS":"100*(1+0*SNO)"},"constants":{"SNO":1.}},"tank":dict(kind="cstr",model="asm1",input_port_names=["SNO"],**C)}
t("G. a constant and a port called SNO",lambda:(lambda e:(choose(e,"feed","asmn_n2o"),seen(e),choose(e,"tank","asmn_n2o"),seen(e)))(editor(spec(G,["feed.out -> tank.SNO"]))[0]))
# activated sludge tank group
def grp():
    e,_=editor(spec({"feed":F,"b":dict(kind="activated_sludge_tank",model="asm1",zones=[{"name":"z1","volume":100.},{"name":"z2","volume":100.,"aeration":{"kla":100.,"stripped":{"SNO":.9}}}],conditions={"T":293.15})},["feed.out -> b.inlet"])); s0=snap(e); choose(e,"b","asmn_n2o"); x=seen(e); undo_model_change(e); return x,"undo identical",snap(e)==s0
t("H. zoned tank",grp)
# undo when the change removes ports / settings
def ports():
    e,_=editor(spec({"feed":F,"b":dict(kind="clarifier",model="asm1",area=1500.,height=4.,underflow_Q=100.,tss_factors={"XI":.75,"XS":.75,"XB_H":.75,"XB_A":.75,"XP":.75})},["feed.out -> b.inlet"])); s0=snap(e); choose(e,"b","asm2d"); return seen(e),e.doc.units["b"].settings.get("tss_factors"),"dropped or moved",(e.undo(),snap(e)==s0)[1]
t("I. a settler's factors",ports)
