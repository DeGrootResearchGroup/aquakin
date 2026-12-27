exec(open("2062/n2o.py").read())
def go(kind):
    def f():
        for y in ('gases: {SN2O: {gas: N2O}}','gases: {species: {SN2O: {gas: N2O}}}','gases: {species: {SN2O: N2O}}','gases: {SN2O: N2O}'):
            g=tempfile.mktemp(suffix=".yaml"); open(g,"w").write("model: {name: hx%d, extends: asm3_2step_n2o}\n%s\n"%(time.time_ns()%9999,y))
            try: k=aquakin.load_model_from_file(g); break
            except Exception as e: err=str(e)
        else: return err[:300]
        if kind=="head":
            p=Plant("p",time_unit="d"); p.add_unit(HeadspaceDigesterUnit("dig",k,500.,50.,["in"],conditions={"T":308.15,"pH":7.2})); p.add_influent("f",InfluentSeries.constant(k,Q=500.,**feed(k)),to="dig.in")
        else: p=one(CSTRUnit("r",k,500.,["in"],aeration=Aeration(kla=120.,species="SO2",stripped="model"),conditions=Cc),k)
        s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4)); return f"{y} direct {ev.carbon.direct_n2o} {ev.carbon.n2o_reason!r} {[x for x in ev.notes if 'arbon' in x]} mass balance {p.mass_balance(s).gas_detail}"
    return f
tr("stripped=model",go("cstr")); tr("headspace digester",go("head"))
