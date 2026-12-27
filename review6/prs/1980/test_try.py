"""#1980 + #2200 as a user: save, drop, undo of edited values over a parameter set."""
import copy, pytest, yaml, aquakin
from aquakin.plant import Plant
from tests.ui.test_model_panel import *  # noqa: the bsm1 fixture
def par(d,n): return next(p for p in d["parameters"] if p["name"]==n)
def runs(path):
    p=Plant.from_spec(path); d=p.default_parameters(); out={}
    for m in ("mine","mine2","asm1"):
        for n in ("muH","KS","muA","bH"):
            try: out[m+"."+n]=float(d[p.parameter_index(f"{m}.{n}")])
            except Exception: pass
    return out
def look(ed,tag):
    s=ed.state; print("##",tag,"| err",s.model_dialog_error,"| warn",s.model_dialog_warning,"| own",getattr(s,"model_own_values",None),flush=True)
    for m in ("mine","asm1"):
        try: print("   ",m,ed.doc.model_parameters(m))
        except Exception as e: print("   ",m,type(e).__name__,str(e)[:80])
def edit(ed,model,name,first,**ch):
    ed.open_model(model); d=copy.deepcopy(ed.state.model_draft)
    for n,c in ch.items():
        print("   before",n,par(d,n)); par(d,n).update(c)
    ed.apply_model(d)
    if first: ed.answer_model_dialog("save",name)
def test_flow(bsm1):
    ed,w,path=bsm1; print("start",runs(path))
    edit(ed,"asm1","mine",True,muH={"value":"5"}); look(ed,"muH=5 saved"); ed.save(); print(runs(path))
    ed.open_model("mine"); ed.use_model_value("muH"); look(ed,"dropped"); ed.save(); print(runs(path))
    ed.undo(); look(ed,"undo drop"); ed.save(); print(runs(path))
    ed.undo(); look(ed,"undo edit"); ed.save(); print(runs(path))
def test_all(bsm1):
    ed,w,path=bsm1; edit(ed,"asm1","mine",True,muH={"value":"5"},muA={"value":"0.7"}); ed.save(); print(runs(path))
    ed.open_model("mine"); ed.use_set_values(); look(ed,"all dropped"); ed.save(); print(runs(path)); ed.undo(); ed.save(); print("undone",runs(path))
def test_unit(bsm1):
    ed,w,path=bsm1; edit(ed,"asm1","mine",True,muH={"value":"0.25","units":"1/h"}); look(ed,"muH 0.25 1/h"); ed.save(); print(runs(path)); print((path.parent/"models").exists() and [f.name for f in (path.parent/"models").iterdir()])
def test_unit_only(bsm1):
    ed,w,path=bsm1; edit(ed,"asm1","mine",True,muH={"units":"1/h"}); look(ed,"muH unit alone"); ed.save(); print(runs(path))
def test_edit_twice_then_rename(bsm1):
    ed,w,path=bsm1; edit(ed,"asm1","mine",True,muH={"value":"5"}); edit(ed,"mine","mine",False,bH={"value":"0.4"}); look(ed,"second edit"); ed.save(); print(runs(path))
