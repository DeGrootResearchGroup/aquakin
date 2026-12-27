exec(open("up/a.py").read().split("def tkn")[0])
from aquakin.plant.bsm import *
C="model: {name: dk}\nspecies: [{name: A, units: g/m3, default_concentration: 10.0}]\nparameters: {k: {value: 0.8, units: 1/d}}\nreactions: [{name: r, rate: \"k*[A]\", stoichiometry: {A: -1}}]\n"
def lf(y): f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); return aquakin.load_model_from_file(f)
def cst(**c): return CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15,**c})
def lp(): 
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],aeration=Aeration(do_setpoint=2.),conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(a1,Q=100.,SS=10.,XB_H=100.),to="tank.in"); return p

def ctl():
    p=lp(); f=lambda:float(p.solve((0,2.),t_eval=jnp.array([2.])).C_named("tank","SO")[-1]); a=f(); n=[x for x in p.units if x!="tank"]; p.units[n[0]].setpoint=1.; return n,a,f()
tr("edit controller",ctl)
def own(): p=lp(); f=lambda:float(p.solve((0,2.),t_eval=jnp.array([2.])).C_named("tank","SO")[-1]); a=f(); p.units["tank"].aeration=Aeration(do_setpoint=1.); return a,f()
tr("edit the tank's aeration (must reach 1)",own)
from aquakin.utils.composition import canonical_content
ad=aquakin.load_model("adm1")
tr("adm1 C content",lambda:{s:float(canonical_content(ad,"C")[ad.species_index[s]]) for s in ("S_IC","S_aa","X_pr")}); tr("adm1 N content",lambda:float(canonical_content(ad,"N")[ad.species_index["S_IN"]])); tr("adm1 check_conservation C",lambda:[str(x)[:120] for x in ad.check_conservation()][:3])
from aquakin.plant.bsm import *
b=build_bsm1(a1); b.add_influent("feed",InfluentSeries.constant(a1,Q=18446.,SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.,XB_A=0.,XP=0.,SO=0.,SNO=0.))
r=b.run_to_steady_state(); s=b.solve((0,2.),y0=r.state,t_eval=jnp.linspace(0,2,9))
def fm(sub): x=sludge_metrics(b,s,substrate=sub); return {k:v for k,v in vars(x).items() if "fm" in k.lower() or "f_m" in k.lower() or "food" in k.lower()} or str(x)[:400]
from aquakin.plant.performance import evaluate_plant
try: from aquakin.plant.metrics import sludge_metrics
except ImportError:
    import aquakin.plant as AP; sludge_metrics=AP.sludge_metrics
for q in ("BOD","COD"): tr("F:M "+q,lambda:fm(q))
def ev():
    from aquakin.plant import EvaluationSettings; from aquakin.plant.cost import CostFactors
    e=b.evaluate(s,settings=EvaluationSettings(grid_factor=.4,cost_factors=CostFactors())); return e.cost,{k:v for k,v in e.sludge.items()}
tr("cost",ev)
def sbr():
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("r",a1,[SBRPhase("fill",.1),SBRPhase("a",.1,kla=100.),SBRPhase("s",.02,settle=True),SBRPhase("d",.03,decant=True)],full_volume=1000.,feed_flow=None,decant_flow=1000.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.8,conditions={"T":293.15},feed="continuous",input_port="in")); p.add_influent("f",InfluentSeries.constant(a1,Q=2000.,SS=10.),to="r.in"); y=p.solve((0,1.),t_eval=jnp.array([1.])); return [k for k in y.state[-1][:1]], float(p.units["r"].compartment_volumes(y.state[-1],None).get("",0)) if False else None
tr("NOT ON PAGE: SBR overfills",sbr)
def head():
    st=dict(zip(a1.species,[1.]*len(a1.species))); cols=["t","Q"]+list(reversed(a1.species)); f=tempfile.mktemp(suffix=".csv"); row=lambda t:",".join(map(str,[t,10.]+[float(10+a1.species_index[x]) for x in cols[2:]])); open(f,"w").write(",".join(cols)+"\n"+row(0)+"\n"+row(1)+"\n"); x=read_influent_csv(f,a1); return "Q",float(x.Q[0]),"wrong species",int(sum(float(x.C[0][i])!=10+i for i in range(len(a1.species))))
from aquakin.plant import read_influent_csv
tr("NOT ON PAGE: csv with its own header order",head)
def deli():
    p=lp(); s=p.solve((0,1.),t_eval=jnp.array([0.,1.])); return s.plant is p
tr("sol.plant is plant",deli)
