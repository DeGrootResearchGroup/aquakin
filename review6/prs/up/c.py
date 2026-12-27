exec(open("up/a.py").read().split("def tkn")[0])
from aquakin.plant.bsm import *
C="model: {name: dk}\nspecies: [{name: A, units: g/m3, default_concentration: 10.0}]\nparameters: {k: {value: 0.8, units: 1/d}}\nreactions: [{name: r, rate: \"k*[A]\", stoichiometry: {A: -1}}]\n"
def lf(y): f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); return aquakin.load_model_from_file(f)
m=lf(C); R=aquakin.BatchReactor(m,m.default_conditions()); pn=m.parameters[0]; C0=jnp.array([10.]); t=np.linspace(.2,3,8); o=jnp.asarray(10*np.exp(-.8*t))
fc=lambda **k:aquakin.calibrate(R,C0,o,jnp.asarray(t),[pn],observed_species=["A"],**k)
tr("aquakin.fit",lambda:type(aquakin.fit(R,C0,o[:,None],jnp.asarray(t),[pn],observed_species=["A"])).__name__)
tr("check_conservation(tol)",lambda:type(a1.check_conservation(tol=.01)).__name__); tr("check_conservation(atol)",lambda:type(a1.check_conservation(atol=.01)).__name__)
tr("sigma + mse",lambda:fc(loss="mse",sigma=.1).params_named); tr("sigma + wmse",lambda:fc(loss="wmse",sigma=.1).params_named)
u=aquakin.load_model("uv_h2o2"); from aquakin import SpatialConditions
tr("uv_h2o2 old conditions",lambda:type(aquakin.BatchReactor(u,SpatialConditions.uniform(1,**{k:float(v) for k,v in u.default_condition_values.items() if k!="pH"}) if hasattr(u,"default_condition_values") else None)).__name__)
def cst(**c): return CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15,**c})
tr("undeclared condition, unit",lambda:cst(pH=7.).name); tr("undeclared condition, reactor",lambda:aquakin.BatchReactor(a1,SpatialConditions.uniform(1,T=293.15,pH=7.)).model.name)
def pl(two=False,join=False):
    p=Plant("p",time_unit="d"); p.add_unit(cst()); p.add_unit(CSTRUnit("b",a1,10.,["in"],conditions={"T":293.15})); p.add_unit(CSTRUnit("c",a1,10.,["in"],conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(a1,Q=100.,SS=10.),to="tank.in"); p.connect("tank","b.in")
    if two: p.connect("tank","c.in")
    if join: p.add_influent("g",InfluentSeries.constant(a1,Q=100.,SS=10.),to="tank.in")
    return "ok"
tr("one outlet two units",lambda:pl(two=True)); tr("two streams one inlet",lambda:pl(join=True))
tr("feed in C, no unit",lambda:InfluentSeries.constant(a1,Q=1.,T=15.,SS=1.).T if hasattr(InfluentSeries,"constant") else 0); tr("feed in C, units",lambda:InfluentSeries.constant(a1,Q=1.,T=15.,SS=1.,units={"T":"degC"}).T)
tr("a1.influent units",lambda:a1.influent({"SS":1.},Q=1.,T=15.,units={"T":"degC"}).T)
def lp(): 
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],aeration=Aeration(do_setpoint=2.),conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(a1,Q=100.,SS=10.,XB_H=100.),to="tank.in"); return p
def ctl(): p=lp(); p.check(); p.units["tank_aeration"].setpoint=1.; s=p.solve((0,1.),t_eval=jnp.array([1.])); return float(s.C_named("tank","SO")[-1])
tr("edit controller",ctl)
def stream():
    p=lp(); s=p.solve((0,1.),t_eval=jnp.array([0.,1.])); q=p.default_parameters()*1.01; return float(p.stream(s,"tank",q).Q[-1])
tr("stream other params",stream)
def otherp(): s=lp().solve((0,1.),t_eval=jnp.array([0.,1.])); return float(lp().stream(s,"tank").Q[-1])
tr("read through another plant",otherp)
def csv(): p=lp(); s=p.solve((0,1.),t_eval=jnp.array([0.,1.])); return p.stream(s,"tank").to_csv().splitlines()[0][:60]
tr("to_csv header",csv)
def dfr():
    r=aquakin.DispersedFlowReactor(a1,a1.default_conditions(),aquakin.AxialGeometry(10.,n_cells=5),velocity=1.,dispersion=.1) if False else None
    import inspect; return str(inspect.signature(aquakin.DispersedFlowReactor))[:300]
tr("DFR sig",dfr)
tr("species Q",lambda:lf(C.replace("name: A,","name: Q,").replace("[A]","[Q]").replace("{A: -1}","{Q: -1}")).name)
tr("T without units",lambda:lf(C.replace("parameters:","conditions: [{name: T, default: 293.15}]\nparameters:")).name)
# --- not on the page
def pars():
    p=lp(); p.check(); q=p.default_parameters().at[p.parameter_index("asm1.muH")].set(1.); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,5),params=q)
    p2=Plant("p",time_unit="d"); p2.add_unit(CSTRUnit("t",a1,100.,["in"],conditions={"T":293.15})); p2.add_unit(SetpointSplitter("sp",a1,{"w":10.},remainder_port="out")); p2.add_influent("f",InfluentSeries.constant(a1,Q=100.,SS=10.),to="t.in"); p2.connect("t","sp"); p2.check(); n=[x for x in p2.parameters_named(p2.default_parameters())if x.startswith("sp.")] if hasattr(p2,"parameters_named") else ["sp.w"]; q=p2.default_parameters().at[p2.parameter_index(n[0])].set(30.); s=p2.solve((0,1.),t_eval=jnp.array([0.,1.]),params=q); return n,float(p2.stream(s,"sp.w").Q[-1])
tr("NOT ON PAGE: solve(params: wastage 30), then stream without params",pars)
def far(): r=R.solve(jnp.array([1e-4]),(0,3.),t_eval=jnp.array([3.])); return float(r.C[-1,0])/1e-4/np.exp(-2.4)-1
tr("NOT ON PAGE: batch start 1e-5 of default, error",far)
def ro(): x=InfluentSeries.constant(a1,Q=1.,SS=1.); x.Q[:]=5.; return np.asarray(x.Q)
tr("NOT ON PAGE: series.Q[:]=",ro)
def unf():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("t",a1,100.,["in","spare"],conditions={"T":293.15})); p.add_influent("f",InfluentSeries.constant(a1,Q=100.,SS=10.),to="t.in"); return float(p.solve((0,1.),t_eval=jnp.array([1.])).C_named("t","SS")[-1])
tr("NOT ON PAGE: port nothing feeds",unf)
def sbr():
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("r",a1,[SBRPhase("fill",.1,feed=True),SBRPhase("a",.1,kla=100.),SBRPhase("s",.02,settle=True),SBRPhase("d",.03,decant=True)],full_volume=1000.,feed_flow=6000.,decant_flow=6000.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.8,conditions={"T":293.15},feed="storage",storage_volume=5000.,input_port="in")); p.add_influent("f",InfluentSeries.constant(a1,Q=500.,SS=10.),to="r.in"); return float(p.solve((0,.5),t_eval=jnp.array([.5]),rtol=1e-6).state[-1][0])
tr("NOT ON PAGE: SBR overfills",sbr)
def csvh():
    f=tempfile.mktemp(suffix=".csv"); open(f,"w").write("t [h],Q [m3/h],SNH,SS\n0,10,30,60\n24,10,30,60\n"); from aquakin.plant import read_influent_csv; s=read_influent_csv(f,a1); return np.asarray(s.t),np.asarray(s.Q),float(s.C[0][a1.species_index["SNH"]]),float(s.C[0][a1.species_index["SS"]])
tr("NOT ON PAGE: csv header read",csvh)
