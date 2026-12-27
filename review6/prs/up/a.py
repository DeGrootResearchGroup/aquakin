import warnings; warnings.simplefilter("ignore")
import aquakin,numpy as np,jax.numpy as jnp,tempfile,yaml,sys
from aquakin.plant import *
print(aquakin.__file__)
def tr(n,f):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"{type(e).__name__}: {str(e)[:330]}"
    print(n,"|",r,"| WARN "+"; ".join(str(w.message)[:200] for w in W if "unclosed" not in str(w.message)) if W else "",flush=True)
a1=aquakin.load_model("asm1")
def tkn():
    from aquakin.plant.characterize import characterize_influent
    from aquakin.plant.metrics import derived_TKN
    s=characterize_influent(a1,flow=1000.,total_cod=400.,tkn=40.,ammonia=28.); return float(derived_TKN(s.C[0],a1))
tr("TKN measured 40",tkn)
def comp():
    m=aquakin.load_model("adm1"); c=m.composition(); return {s:c[s] for s in ("S_IN","S_IC","S_aa")}
tr("adm1.composition",comp)
for mod,par in (("asm3_2step_n2o","pKa_HNO2"),("asm2d_tud","KHCO_A"),("asm3_2step_anammox","K_O2_AMX_inh")): tr(par,lambda:(par in aquakin.load_model(mod).parameters, [p for p in aquakin.load_model(mod).parameters if "HNO2" in p or "KHCO" in p or "AMX" in p]))
def edit():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,SS=100.,XB_H=500.),to="tank.in")
    x=[]
    for V in (1000.,400.): p.units["tank"].volume=V; s=p.solve((0,1.),t_eval=jnp.array([1.])); x.append(float(s.C_named("tank","SS")[-1]))
    return x
tr("edit volume 1000->400: SS (must differ)",edit)
def Qm():
    from aquakin.plant import EvaluationSettings
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15})); t=np.linspace(0,4,401); Q=300+150*np.sin(2*np.pi*t)
    p.add_influent("f",InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray(Q),C=jnp.tile(a1.concentrations({"SS":100.},base="zero"),(401,1)),model=a1),to="tank.in"); s=p.solve((0,4.),t_eval=jnp.asarray(t))
    ev=p.evaluate(s,settings=EvaluationSettings(channels=("Q","SS"),roles={"effluent":"tank"})); return {k:v for k,v in ev.effluent.items() if k=="Q"}
tr("mean Q 300+-150",Qm)
def dose(r):
    p=Plant("p",time_unit="d"); p.add_unit(MixerUnit("m",model=a1,input_port_names=["f","r"])); p.add_unit(DosingUnit("d",Reagent.from_species(a1,SS=1e4),flow_signal="k")); p.add_unit(ExpressionController("law",signal_name="k",law="100*step(t-1)")); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15})); p.add_unit(RatioSplitter("s",a1,{"rec":r,"out":1-r}))
    p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,SS=100.),to="m.f"); p.connect("m","d"); p.connect("d","tank"); p.connect("tank","s"); p.connect("s.rec","m.r"); s=p.solve((0,2.),t_eval=jnp.array([0.,2.])); return float(p.stream(s,"s.out").Q[-1])-1000
for r in (.9,.98): tr(f"dose 100, recycle {r}: arrives",lambda:dose(r))
# fits with a decay
y="model: {name: dk}\nspecies: [{name: A, units: g/m3, default_concentration: 10.0}]\nparameters: {k: {value: 0.8, units: 1/d}}\nreactions: [{name: r, rate: \"k*[A]\", stoichiometry: {A: -1}}]\n"
f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); m=aquakin.load_model_from_file(f); R=aquakin.BatchReactor(m); pn=m.parameters[0]; C0=jnp.array([10.])
def fit(n,**k):
    t=np.linspace(.2,3,n); o=10*np.exp(-.8*t)*(1+.05*np.random.default_rng(1).normal(size=n)); return aquakin.calibrate(R,C0,jnp.asarray(o),jnp.asarray(t),[pn],observed_species=["A"],loss="nll",laplace=True,priors=None,**k)
def lse(n,p):
    r=fit(n,sigma="estimate"); return float(r.params_named_std[pn])
tr("std sigma=estimate n=6, 1 parameter",lambda:lse(6,1))
def pt():
    t=np.linspace(.2,3,12); sg=np.linspace(.05,1.5,12); o=10*np.exp(-.8*t)+sg*np.random.default_rng(3).normal(size=12); r=aquakin.calibrate(R,C0,jnp.asarray(o),jnp.asarray(t),[pn],observed_species=["A"],loss="nll",laplace=True,priors=None,sigma=jnp.asarray(sg))
    from scipy.optimize import minimize_scalar; k=minimize_scalar(lambda k:np.sum((o-10*np.exp(-k*t))**2/sg**2),bounds=(.1,3),method="bounded").x; J=-t*10*np.exp(-k*t)
    return f"{r.params_named[pn]:.4f} +- {r.params_named_std[pn]:.4f} exact {k:.4f} +- {np.sum(J**2/sg**2)**-.5:.4f}"
tr("sigma per time",pt)
tr("C0 integers",lambda:aquakin.calibrate(R,np.array([10]),jnp.asarray(12*np.exp(-.8*np.linspace(0,3,8))),jnp.linspace(0,3,8),[pn],observed_species=["A"],free_ic=aquakin.FreeICConfig(species=["A"])).__dict__.get("C0_fitted"))
