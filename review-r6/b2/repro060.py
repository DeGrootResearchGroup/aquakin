from common import *
import json, warnings; warnings.simplefilter("ignore")
from aquakin.study import create_study, run_study, preview_table, study_mass_balance
from aquakin.plant import InfluentExpression, characterize_influent
print(aquakin.__file__)
F=dict(SS=69.5,XS=202.32,XB_H=28.17,SNH=31.56,SALK=7.)
def mk(name,feed):
    f=B/"work"/name; shutil.rmtree(f,ignore_errors=True); f.mkdir(parents=True); m=aquakin.load_model("asm1")
    p=Plant("z",time_unit="d"); p.add_unit(CSTRUnit("tank",m,1000.,["in"],conditions={"T":288.15})); p.add_influent("feed",feed(m),to="tank.in"); p.register_stream("eff","tank.out"); p.to_spec(f/"flowsheet.yaml"); return f,p
def F1_components():
    f,p=mk("r1",lambda m:InfluentSeries.constant(m,Q=2000.,**F)); sol=p.solve((0,2),t_eval=np.linspace(0,2,97))
    for c in ("N","TN","cod","nitrogen","Fe"):
        b=p.mass_balance(sol,components=(c,)); print(repr(c),"inflow",b[c].inflow,"closed",b.closed(),"notes",b[c].notes)
def F2_constants():
    for n,feed in (("no constants",lambda m:InfluentExpression(m,Q="2000*(1+0.2*sin(2*pi*t))",composition=F)),("named constants",lambda m:InfluentExpression(m,Q="Q0*(1+A*sin(2*pi*t))",composition=F,constants={"Q0":2000.,"A":.2}))):
        f,p=mk("r2",feed); (f/"storm.csv").write_text("t,Q,SS\n0,1000,50\n2,3000,30\n"); print(n,"preview:",str(preview_table(f/"storm.csv",f/"flowsheet.yaml")["influents"])[:60])
        d=create_study(f,"storm",{"kind":"simulate","influents":{"feed":str(f/"storm.csv")},"time":{"t_span":[0,2],"t_eval":[0,1,2]},"streams":["eff"]})
        try: print("  run:",run_study(d).state)
        except Exception as e: print("  run:",type(e).__name__,e)
def F3_dtmax():
    f,p=mk("r3",lambda m:InfluentSeries.constant(m,Q=2000.,**F))
    for k,s in {"simulate":{"kind":"simulate","time":{"t_span":[0,2]},"streams":["eff"]},"scenarios":{"kind":"scenarios","time":{"t_span":[0,2]},"streams":["eff"],"scenarios":{"a":{"asm1.muH":4.}}}}.items():
        d=create_study(f,k,{**s,"integrator":{"dtmax":0.05}})
        try: print(k,run_study(d).state)
        except Exception as e: print(k,type(e).__name__,str(e)[:330])
def F4_char():
    m=aquakin.load_model("asm1"); ix=m.species_index
    for lab in (dict(total_cod=600.,tkn=40.,filtered_cod=100.),dict(total_cod=400.,tkn=40.,filtered_cod=450.),dict(total_cod=400.,tkn=40.,filtered_cod=150.,flocculated_filtered_cod=180.)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); c=np.asarray(characterize_influent(m,flow=1000.,**lab).C)[0]
        print(lab,"-> soluble SI+SS =",round(c[ix["SI"]]+c[ix["SS"]],2),"particulate XI+XS+XB_H+XP =",round(sum(c[ix[k]] for k in("XI","XS","XB_H","XP")),2),"warnings",len(w))
def F5_bom():
    f,p=mk("r5",lambda m:InfluentSeries.constant(m,Q=2000.,**F)); (f/"e.csv").write_text("t,Q,SS\n0,1000,50\n2,3000,30\n",encoding="utf-8-sig"); r=preview_table(f/"e.csv",f/"flowsheet.yaml"); print(r["table"],r["influents"])
for fn in (F1_components,F2_constants,F3_dtmax,F4_char,F5_bom): probe(fn)
