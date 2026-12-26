from mc import *
import shutil, yaml
P=W/"rt"
async def f(call,wait):
    shutil.rmtree(P,ignore_errors=True); shutil.copytree(W/"cp_copy",P); (P/"studies/s/w.csv").write_text("t,Q,A\n0,20,500\n10,10,100\n30,20,300\n")
    s=str(P/"studies/s"); await call("study_status",path=s)
    st=await call("read_study",path=s); await call("update_study",path=s,study=st); await call("study_status",path=s)
    sp=await call("read_flowsheet",path=str(P/"flowsheet.yaml"),_n=300); await call("write_flowsheet",path=str(P/"flowsheet.yaml"),spec=sp,_n=200); await call("write_flowsheet",path=str(P/"flowsheet.yaml"),spec=sp,replace=True,_n=200); await call("study_status",path=s)
    # write to a new folder
    await call("write_flowsheet",path=str(P/"new/flowsheet.yaml"),spec=sp,_n=300)
    await call("write_flowsheet",path=str(P/"new/flowsheet.yaml"),spec=sp,base_dir=str(P),_n=300); print(sorted(str(x.relative_to(P)) for x in (P/"new").rglob("*")))
    # data next to the flowsheet
    (P/"obs.csv").write_text("t [h],eff.A [g/m3],eff.B [mg/L]\n5,250,150\n10,230,200\n20,90,140\n24,95,135\n")
    base={"kind":"calibrate","free":["dec.r.k1"],"observables":[{"stream":"eff","channels":["A","B"]}],"sigma":[5,5]}
    for dd in ("obs.csv","../../obs.csv",str(P/"obs.csv"),"nope.csv"): await call("create_study",project=str(P),name="c"+str(len(dd)),study={**base,"data":dd})
    await call("create_study",project=str(P),name="typo",study={**base,"data":str(P/"obs.csv"),"sigma_flor":1})
    await call("create_study",project=str(P),name="badstream",study={**base,"data":str(P/"obs.csv"),"free":["dec.k1"]})
    c=str(P/"studies"/("c"+str(len(str(P/"obs.csv")))))
    await call("run_study",path=c); await wait(c); r=await call("study_results",path=c,_n=2500)
    await call("query_results",path=c,table="data"); await call("query_results",path=c,table="fitted"); await call("chart",path=c)
    await call("run_study",path=str(P/"studies/badstream")); await wait(str(P/"studies/badstream")); await call("study_results",path=str(P/"studies/badstream"))
    await call("run_study",path=c); 
    for a in ({"t":[5]},{"every":0},{"t":[100,200]},{"t":[20,10]},{"columns":["nope"]}): await call("query_results",path=s,table="streams",**a,_n=500)
    await call("query_results",path=s,table="streams",t=[100,200],stats=True,_n=700)
    await call("set_csv_style",project=str(P),style="excel-comma-decimal"); await call("run_study",path=s,replace=True); await wait(s); await call("query_results",path=s,table="streams",columns=["eff.*"],t=[3,4]); print((P/"studies/s/results/streams.csv").read_text()[:200])
    await call("delete_study",path=s); await call("rename_study",path=s,name="week1"); await call("list_studies",project=str(P),_n=600)
run(f)
