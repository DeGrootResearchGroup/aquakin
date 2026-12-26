import sys,shutil,traceback,warnings,numpy as np,yaml
from pathlib import Path
import aquakin
from aquakin.plant import CSTRUnit,InfluentSeries,InfluentExpression,Plant,characterize_influent,read_influent_csv
from aquakin.plant import read_influent_table
from aquakin.study import create_study,run_study,preview_table,study_mass_balance,read_results,study_results
W=Path("/tmp/claude-0/s/454775769116/scratchpad/rb2/work060"); print(aquakin.__version__,aquakin.__file__)
F=dict(SS=70.,XS=200.,XB_H=28.,SNH=30.,SALK=7.); m=aquakin.load_model("asm1")
def mk(n,feed):
    f=W/n; shutil.rmtree(f,ignore_errors=True); f.mkdir(parents=True)
    p=Plant("z",time_unit="d"); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15})); p.add_influent("feed",feed,to="tank.in"); p.register_stream("eff","tank.out"); p.to_spec(f/"flowsheet.yaml"); return f,p
def go(f,n,s,show=("eff.SS",)):
    d=create_study(f,n,s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r=run_study(d); out=r.state
        except Exception as e: print("  ",n,"ERR",type(e).__name__,str(e)[:420]); return d
    try: c=read_results(d,"streams",columns=list(show))["columns"]
    except Exception as e: c=type(e).__name__
    print("  ",n,out,c,[str(x.message)[:140] for x in w]+list(getattr(r,"warnings",[]) or [])); return d
def P(fn):
    print("=====",fn.__name__,flush=True)
    try: fn()
    except Exception: traceback.print_exc(limit=-3)
con=InfluentSeries.constant(m,Q=2000.,**F)
T={"t_span":[0,2],"t_eval":[0,1,2]}
def two():
    f,p=mk("two",con); s=p.solve((0,2),t_eval=np.linspace(0,2,49)); b=p.mass_balance(s,components=("N","P","TN")); print(b.summary() if callable(getattr(b,"summary",None)) else b); print({q:(b[q].inflow,b[q].notes) for q in ("N","P","TN")},b.closed())
def three():
    ix=m.species_index
    def st(**l):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: c=np.asarray(characterize_influent(m,flow=1000.,tkn=40.,**l).C)[0]
            except Exception as e: print(l,type(e).__name__,e); return
        S=lambda *k:round(float(sum(c[ix[x]] for x in k)),1); print(l,"soluble",S("SI","SS"),"SS",S("SS"),"colloid+part",S("XI","XS","XB_H","XP"),"XS",S("XS"),"tot",S("SI","SS","XI","XS","XB_H","XP"),"warn",[str(x.message)[:50] for x in w])
    for l in (dict(total_cod=400.,filtered_cod=x) for x in (160.,100.,81.,70.,40.,390.,450.)): st(**l)
    st(total_cod=400.,filtered_cod=70.,flocculated_filtered_cod=60.); st(total_cod=400.,filtered_cod=150.,flocculated_filtered_cod=180.); st(total_cod=400.,flocculated_filtered_cod=200.); st(total_cod=400.,filtered_cod=900.); st(total_cod=400.,flocculated_filtered_cod=60.,soluble_inert_cod=80.)
storm="t,Q,SS\n0,1000,50\n2,3000,30\n"
def four():
    nm=InfluentExpression(m,Q="Q0*(1+A*sin(2*pi*t))",composition=F,constants={"Q0":2000.,"A":.2}); f,p=mk("four",nm); (f/"storm.csv").write_text(storm); tb={"feed":str(f/"storm.csv")}
    go(f,"base",{"kind":"simulate","time":T,"streams":["eff"]}); go(f,"sim",{"kind":"simulate","influents":tb,"time":T,"streams":["eff"]})
    go(f,"steady",{"kind":"simulate","influents":tb,"streams":["eff"]})
    go(f,"scn",{"kind":"scenarios","time":T,"streams":["eff"],"scenarios":{"a":{"influents":tb},"b":{}}})
    go(f,"ev",{"kind":"evaluate","simulation":"base"})
    # does deleting constants in flowsheet help; also explicit same table in python
    f2,p=mk("four2",InfluentExpression(m,Q="2000*(1+0.2*sin(2*pi*t))",composition=F)); (f2/"storm.csv").write_text(storm); go(f2,"sim",{"kind":"simulate","influents":{"feed":str(f2/"storm.csv")},"time":T,"streams":["eff"]})
def five():
    f,p=mk("five",con)
    for v in (.05,): 
        go(f,"sim",{"kind":"simulate","time":T,"streams":["eff"],"integrator":{"dtmax":v}})
        go(f,"scn",{"kind":"scenarios","time":T,"streams":["eff"],"integrator":{"dtmax":v},"scenarios":{"a":{"asm1.muH":4.}}})
        fit={"observables":[{"stream":"eff","channels":["SNH"]}],"data":"d.csv","free":["asm1.muH","asm1.bH"],"sigma":1.0,"integrator":{"dtmax":v}}
        (f/"d.csv").write_text("t,eff.SNH\n0.5,29\n1,28\n2,27\n")
        fit["data"]=str(f/"d.csv")
        go(f,"cal",{"kind":"calibrate",**fit}); go(f,"pro",{"kind":"profile","profile":"asm1.muH","grid":[3.,4.,5.],**fit})
        for s in ("forward","reverse"): go(f,"fis"+s,{"kind":"fisher","sensitivity":s,"free":["asm1.muH"],"observables":fit["observables"],"sigma":1.,"t_obs":[1,2],"integrator":{"dtmax":v}})
def six():
    f,p=mk("six",con); raw=storm.encode("utf-8-sig"); (f/"b.csv").write_bytes(raw)
    for nm,fn in (("read_influent_table",lambda:read_influent_table(f/"b.csv",m)),("read_influent_csv",lambda:read_influent_csv(f/"b.csv",m)),("read_influent_csv map",lambda:read_influent_csv(f/"b.csv",m,column_map={"t":"t","Q":"Q","SS":"SS"}))):
        try: r=fn(); print("BOM",nm,"ok",np.asarray(r.t),np.asarray(r.Q))
        except Exception as e: print("BOM",nm,type(e).__name__,str(e)[:300])
    cols="t,Q,"+",".join(m.species); (f/"n.csv").write_text(cols+"\n0,1000,"+",".join(["1"]*13)+"\n1,1000,"+",".join(["1"]*13)+"\n",encoding="utf-8-sig")
    try: r=read_influent_csv(f/"n.csv",m); print("BOM headered csv ok",np.asarray(r.t))
    except Exception as e: print("BOM headered csv",type(e).__name__,str(e)[:300])
    print("preview",str(preview_table(f/"b.csv",f/"flowsheet.yaml"))[:500])
    for nm,tx in (("nan","t,Q,SS\n0,1000,nan\n2,1000,60\n"),("neg","t,Q,SS\n0,1000,-50\n2,1000,-50\n"),("nanlate","t,Q,SS,SNH\n0,1000,50,30\n2,1000,60,30\n50,1000,nan,30\n60,1000,50,30\n")):
        (f/(nm+".csv")).write_text(tx); d=go(f,nm,{"kind":"simulate","influents":{"feed":str(f/(nm+".csv"))},"time":T,"streams":["eff"]},("feed.SS","eff.SS"))
        try: s=read_influent_table(f/(nm+".csv"),m); print("    read ok",np.asarray(s.C)[:,1])
        except Exception as e: print("    read",e)
    try: q=InfluentSeries.constant(m,Q=1000.,SS=-50.); print("constant negative accepted")
    except Exception as e: print("constant neg",e)
def steady():
    t=np.arange(0,20.01,.5); C=np.tile(np.asarray(m.concentrations(F)),(len(t),1)); C[:,m.species_index["SS"]]=np.where(t<7,20.,300.)
    for lab,sh in (("covers0",0.),("starts7",None)):
        k=slice(None) if sh is not None else t>=7
        f,p=mk("st"+lab,InfluentSeries(t=t[k],Q=np.full(len(t[k]),2000.),C=C[k],model=m))
        S={"t_span":[10,12],"t_eval":[10,11,12]}
        go(f,"steady",{"kind":"simulate","initial_state":"steady","time":S,"streams":["eff"]},("eff.SS","eff.XB_H"))
        for it in (0.,10.):
            y=p.steady_state(influent_time=it).state; s=p.stream(p.solve((10,12),t_eval=np.array([10,11,12.]),y0=y),"eff").C; print("   python influent_time",it,np.asarray(s)[:,[1,4]].round(3).tolist())
sel=sys.argv[1:] or ["two","three","four","five","six","steady"]
for n in sel: P(globals()[n])
