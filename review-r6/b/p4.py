from common import *
from aquakin.study import *
from aquakin.study import run_study, study_results, read_results, check_study, freeze_study, unfreeze_study,copy_study, set_csv_style
from aquakin.mcp import projects as mp
from aquakin.utils.result_files import write_trajectory
t=np.arange(0,2.0001,1/24); Q=2000*(1+.4*np.sin(2*np.pi*t)); snh=30*(1+.3*np.cos(2*np.pi*t))
def S(**k): return {"kind":"simulate","streams":["effluent"],"time":{"t_span":[0,1],"t_eval":[0,.5,1]},**k}
def v(d,sc=None,c="effluent.SNH"): return read_results(d,"streams",columns=[c],scenario=sc)["columns"][c]
def ck(d): s=check_study(d); return s.state,s.reasons,s.notes
def stale():
    f=project("p4",t,Q,snh); (f/"models/base.yaml").write_text("model:\n  name: base\n  extends: asm1\n"); (f/"models/asm1_local.yaml").write_text("model:\n  name: asm1_local\n  extends: base.yaml\n")
    d=study(f,"a",S()); run_study(d); print(ck(d),v(d))
    e=study(f,"ev",{"kind":"evaluate","simulation":"a"}); run_study(e)
    d2=copy_study(d,"fr"); freeze_study(d2); print("frozen",ck(d2)); 
    (f/"models/base.yaml").write_text("model:\n  name: base\n  extends: asm1\n  parameters:\n    muH: {value: 3.0}\n") if False else None
    txt=(f/"models/base.yaml").read_text()
    (f/"models/base.yaml").write_text(txt+"parameters:\n  muH: 3.0\n")
    print("base edited",ck(d),ck(e),ck(d2)); 
    try: run_study(d,replace=True); print(v(d))
    except Exception as x: print(x)
    run_study(d2,replace=True); print("frozen rerun",v(d2))
    (f/"models/base.yaml").write_text(txt)
    tab=next(f.glob("**/feed*.csv")); print(tab); old=tab.read_text(); tab.write_text(old.replace("2000.0","2500.0")); print("table",ck(d)); tab.write_text(old)
    fr=yaml.safe_load((f/"flowsheet.yaml").read_text()); fr["models"]["asm1_local"]["parameters"]={"muH":2.0}; (f/"flowsheet.yaml").write_text(yaml.safe_dump(fr,sort_keys=False)); print("override",ck(d)); run_study(d,replace=True); print(v(d)); 
    d3=copy_study(d,"fr2"); freeze_study(d3); print("frozen", ck(d3)); run_study(d3,replace=True); print(v(d3)==v(d),ck(d3))
def influ():
    f=project("p4b",t,Q,snh); d=study(f,"a",S())
    d.joinpath("in.csv").write_text("t,Q,T,SNH,SS\n0,1000,15,30,60\n2,1000,15,30,60\n")
    (d/"study.yaml").write_text(yaml.safe_dump({"study":S(influents={"feed":"in.csv"})}))
    try: print(run_study(d)); print(read_results(d,"streams",stats=True,columns=["feed.T","feed.SNH","effluent.SNH"])["stats"])
    except Exception as x: print(type(x),x)
    d.joinpath("in.csv").write_text("t,Q,SNH,SS\n0,1000,30,60\n2,1000,30,60\n"); run_study(d,replace=True); print(v(d))
    d.joinpath("in.csv").write_text("t,Q,SNH,SS\n0,1500,30,60\n2,1500,30,60\n"); print(ck(d)); run_study(d,replace=True); print(v(d))
    set_csv_style(f,"excel-comma-decimal"); d2=copy_study(d,"b"); run_study(d2,replace=True); print(v(d2)==v(d),(d2/"results/streams.csv").read_text()[:60])
    d.joinpath("in.csv").write_text("t;Q;SNH;SS\n0;1500,0;30,0;60\n2;1500,0;30;60\n");run_study(d,replace=True); print(v(d)==v(d2))
def preview():
    f=project("p4c",t,Q,snh)
    (f/"obs.csv").write_text("t [h],effluent.COD [kg/m3],effluent.T [°C],effluent.SNH [mg/L]\n0,0.4,15,30\n24,0.5,16,31\n")
    r=mp.preview_table(str(f/"obs.csv"),str(f/"flowsheet.yaml")); print(r["table"]); print(r["data"],r["clock"])
for fn in (stale,influ,preview): probe(fn)
