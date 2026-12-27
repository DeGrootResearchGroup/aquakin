exec(open("2062/n2o.py").read()); import re
S1={"SN2O":1.0}; D=tempfile.mkdtemp(); m=mm
def ext(base,extra):
    f=f"{D}/m{time.time_ns()}.yaml"; open(f,"w").write("model: {name: d%d, extends: %s}\n"%(time.time_ns()%100000,base)+extra); return aquakin.load_model_from_file(f)
def mk(mod,a,n="r",V=500.): return CSTRUnit(n,mod,V,["in"],aeration=a,conditions=cond(mod) if mod.name!="asm1" and "pH" in mod.conditions_required else {"T":293.15})
# is the species= gas really taken out by the solve?
def prf():
    p=one(mk(m,Aeration(kla=50.,species="SN2O",do_sat=0.)),m); q=one(mk(m,Aeration(kla=50.,species="SO2",stripped=S1)),m); t=jnp.linspace(0,1,201)
    s,w=p.solve((0,1.),t_eval=t),q.solve((0,1.),t_eval=t); g=EvaluationSettings(grid_factor=.4); a,b=evaluate_plant(p,s,settings=g),evaluate_plant(q,w,settings=g)
    return f"species=SN2O: footprint {a.carbon.direct_n2o}, plant's own mass_balance gas_detail {p.mass_balance(s).gas_detail}, direct_n2o_emission {aquakin.plant.bsm.direct_n2o_emission(p,s)}; notes {a.notes}"
def ss(tag,mod,sp="SN2O",ratio=1.,f=None,g=1.):
    def h():
        p=Plant("p",time_unit="d"); p.add_unit(mk(mod,Aeration(kla=120.,species=ox(mod),stripped={sp:ratio}))); c=feed(mod); c.update(f or {}); p.add_influent("f",InfluentSeries.constant(mod,Q=1000.,**c),to="r.in")
        x=p.steady_state(); s=PlantSolution(t=jnp.zeros(1),state=x.state[None],plant=p,params=p.default_parameters()); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); C=float(p.named_state(x.state)["r"][sp]) if isinstance(p.named_state(x.state)["r"],dict) else float(x.state[mod.species_index[sp]])
        return f"conv {bool(x.converged)} direct {ev.carbon.direct_n2o} RIGHT {ratio*120*500*C*g/1000} reason {ev.carbon.n2o_reason!r} notes {ev.notes}"
    tr(tag,h)
Y=lambda n,u,comp=", composition: {N: 1.0}":f"species:\n  - {{name: {n}, units: \"{u}\", default_concentration: 0.0, phase: soluble, description: gas{comp}}}\n"
for n,u,g in (("SN2O","g_N/m3",1.),("SN2O","mg_N/L",1.),("SN2O","kg_N/m3",1e3),("SN2O","mol_N/m3",14.007),("SN2O","mol/m3",28.014),("S_N2O","g_N/m3",1.)):
    def h():
        ss(f"asm1 + {n} in {u}",ext("asm1",Y(n,u)),n,f={n:.5},g=g)
    tr("ext",h)
# standalone + serialization
def ser():
    from aquakin.plant.ghg import carbon_footprint,CarbonFootprint
    print(carbon_footprint(100.)); print(dataclasses.astuple(carbon_footprint(100.,n2o_emission=2.,gwp_n2o=300.,methane_production=10.,ch4_fugitive_fraction=.1,biogas_recovered_kwh=20.)),carbon_footprint(100.,n2o_emission=2.,gwp_n2o=300.).kpis())
    p=one(mk(a1,Aeration(kla=120.)),a1); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,21)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4,cost_factors=CostFactors(ghg_price=.1))); print(json.dumps(ev.as_dict()["carbon"]),ev.as_dict()["units"].get("carbon"),ev.cost.total_per_day); print(ev); print(ev.carbon); print(ev.carbon.kpis()); print(ev._repr_html_()[:200] if hasattr(ev,"_repr_html_") else "")
def aer():
    from aquakin.plant.aeration_system import AerationSystem
    p=one(mk(m,Aeration(kla=120.,species="SO2",stripped=S1)),m); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201)); 
    return f"aeration system: {evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4,aeration_system=AerationSystem(depth=5.))).carbon.direct_n2o} vs {evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)).carbon.direct_n2o}"
tr("aer",aer)
def sigs():  # own SBR convergence
    pass
def neg():
    p=one(mk(m,Aeration(kla=120.,species="SO2",stripped={"SN2O":(1.,2.)})),m,feedkw=dict(n2o=0.)); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,401)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); t=np.asarray(s.t); return f"saturation above the water: direct {ev.carbon.direct_n2o} RIGHT(kLa V (C-sat)) {tz(120*500*(np.asarray(s.C_named('r','SN2O'))-2.),t)/1000}"
tr("neg",neg)
