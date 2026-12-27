exec(open("2062/n2o.py").read())
sys.path.insert(0,sys.argv[1])
def f():
    from aquakin_ui import results as R
    ev=evaluate_plant(*(lambda p:(p,p.solve((0,1.),t_eval=jnp.linspace(0,1,11))))(one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=120.),conditions={"T":293.15}),a1)),settings=EvaluationSettings(grid_factor=.4)).as_dict()
    fn=[n for n in dir(R) if "section" in n.lower() or "figure" in n.lower() or "evaluation" in n.lower()]; print(fn)
    for n in fn:
        try: print(n,str(getattr(R,n)(ev))[-900:])
        except Exception as e: print(n,type(e).__name__,str(e)[:150])
tr("editor",f)
def mol():
    exec(open("2062/b2.py").read().split("def mk(")[0].split('import re\n')[1],globals())
    Y=lambda u:f"species:\n  - {{name: SN2O, units: \"{u}\", default_concentration: 0.0, phase: soluble, description: g, composition: {{N: 14.0}}}}\n"
    md=ext("asm1",Y("mol_N/m3")); p=one(CSTRUnit("r",md,500.,["in"],aeration=Aeration(kla=120.,stripped={"SN2O":1.}),conditions={"T":293.15}),md); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); t=np.asarray(s.t)
    print("direct",ev.carbon.direct_n2o,"RIGHT",tz(120*500*np.asarray(s.C_named("r","SN2O")),t)*14.007/1000,"notes",ev.notes); print("check_units",p.check_units()); print("mb gas",p.mass_balance(s).gas_detail)
tr("mol",mol)
