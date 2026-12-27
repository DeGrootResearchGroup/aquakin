exec(open("2062/a.py").read().split("show(\"DO control\"")[0].rsplit("\n",1)[0].replace("p=one(cs(A(do_setpoint=2.)),m)","")) if False else exec(open("2062/n2o.py").read())
sys.path.insert(0,sys.argv[1]); S1={"SN2O":1.0}; m=mm
def ed():
    from aquakin_ui import results as R
    import yaml
    for x in ("asm1","asm3_2step_n2o"):
        for n in ("ev","sc"):
            from aquakin_ui.worker import AquakinWorker
            w=AquakinWorker(); r=w.request("study_results",path=f"{sys.argv[2]}/{x}/studies/{n}"); w.stop()
            L,T=[],[]; (R._evaluate_view if n=="ev" else R._scenarios_view)(r,{},L,T); print(x,n,[l[:120] for l in L]); print([row for t in T for row in t["rows"] if "n2o" in str(row).lower() or "co2e" in str(row)])
tr("editor",ed)
def bsm1():
    from aquakin.plant.bsm import build_bsm1,direct_n2o_emission
    k=aquakin.load_model("asm3_2step_n2o_nhx"); a=Aeration(do_setpoint=2.,species="SO2",stripped=S1); p=build_bsm1(k,aeration={f"tank{i}":a for i in(3,4,5)})
    c=feed(k); p.add_influent("feed",InfluentSeries.constant(k,Q=18446.,**c)); s=p.solve((0,3.),t_eval=jnp.linspace(0,3,61)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4,window=(1.,3.),cost_factors=CostFactors(ghg_price=.05)))
    g=p.mass_balance(s).gas_detail["stripped_N"]/3/1000; ev3=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); R=ev3.carbon.direct_n2o
    return f"BSM1: direct whole {R} mass balance per day {g} emission() {direct_n2o_emission(p,s)}; window {ev.carbon.direct_n2o}; co2e ratio {ev.carbon.direct_n2o_co2e/ev.carbon.direct_n2o} RIGHT {44/28*273}; ghg cost {ev.cost.ghg_cost} RIGHT {.05*ev.carbon.total_co2e}"
tr("bsm1",bsm1)
def ks(d,s): x=np.mod(d,.25); return np.where((x>=.05)&(x<.15),240.,0.)
sb=lambda:SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("a",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=Cc,feed="storage",storage_volume=600.,input_port="in",oxygen_species=ox(m),aeration=SBRAeration(stripped=S1))
def sbr():
    p=one(sb(),m,Q=500.); o=[]
    for n in (51,201,401,1601,6401):
        s=p.solve((0,1.),t_eval=jnp.linspace(0,1,n),rtol=1e-7); o.append((n,evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)).carbon.direct_n2o,p.mass_balance(s).gas_detail.get("stripped_N")))
    return o
tr("SBR",sbr)
def head():
    y=f"model: {{name: hx, extends: asm3_2step_n2o}}\ngases:\n  - {{species: SN2O, gas: N2O}}\n"; f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); k=aquakin.load_model_from_file(f)
    p=Plant("p",time_unit="d"); p.add_unit(HeadspaceDigesterUnit("dig",k,500.,50.,["in"],conditions=Cc)); p.add_influent("f",InfluentSeries.constant(k,Q=500.,**feed(k)),to="dig.in"); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,41)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); return f"covered: {ev.carbon} {ev.notes} {p.mass_balance(s).gas_detail}"
tr("headspace",head)
def cov():
    y=f"model: {{name: hy, extends: asm3_2step_n2o}}\ngases:\n  - {{species: SN2O, gas: N2O}}\n"; f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); k=aquakin.load_model_from_file(f)
    p=one(CSTRUnit("r",k,500.,["in"],aeration=Aeration(kla=120.,species="SO2",stripped="model"),conditions=Cc),k); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201)); return f"stripped='model': {evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)).carbon.direct_n2o} mass balance {p.mass_balance(s).gas_detail}"
tr("model gases",cov)
