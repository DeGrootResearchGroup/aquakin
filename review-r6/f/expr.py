import sys,pathlib,shutil,warnings,aquakin; warnings.simplefilter("ignore")
from aquakin.study import run_study,study_results
P=pathlib.Path(sys.argv[1]); 
def go(n,chs,hdr,data=True,kind="calibrate"):
    d=P/"studies"/n; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
    import csv,json
    rows=list(csv.DictReader(open(P/"studies/cal/d.csv")))
    lab=hdr
    with open(d/"d.csv","w") as f:
        f.write("t,"+lab+"\n"+"".join(f"{r['t']},{float(r['tank.out.A'])+float(r['tank.out.B'])}\n" for r in rows))
    k="kind: calibrate, free: [dec.k, dec.k2], data: d.csv, sigma: 0.5, use_priors: false" if kind=="calibrate" else "kind: simulate, time: {t_span: [0, 2], t_eval: [0,1,2]}"
    (d/"study.yaml").write_text("study: {%s, flowsheet: ../../plant.yaml, observables: [{stream: tank.out, channels: %s}]}\n"%(k,json.dumps(chs)))
    try:
        run_study(d); print(n,"OK",{k:v for k,v in study_results(d).get("summary",{}).items() if k=="fitted"} if kind=="calibrate" else (d/"results/measured.csv").read_text()[:200])
        r=study_results(d); print("   tables",{t:e.get("columns") for t,e in r["index"]["tables"].items()})
        from aquakin.study import read_results
        try: q=read_results(d,"fitted" if kind=="calibrate" else "measured"); print("   read",str(q)[:300])
        except Exception as e: print("   read ERR",repr(e)[:300])
    except Exception as e: print(n,"ERR",type(e).__name__,str(e)[:400])
go("ex1",["[A] + [B]"],"tank.out.[A] + [B]"); go("ex2",["1*[A] + 1*[B]"],'"tank.out.1*[A] + 1*[B]"')
go("ex3",["total = [A] + [B]"],"tank.out.total"); go("ex4",{"total":"[A] + [B]"},"tank.out.total")
go("ex5",["[A] + [B]"],"x",kind="simulate"); go("ex6",["[A]+[B]","A"],"x",kind="simulate")
