exec(open("2077n/m.py").read())
for k in ("XB_A","XA","XAUT","XB_AOB","XB_NOB","XAOB","XNOB"): BASE[k]=0.
x=aquakin.load_model("asmn_n2o")
def say(tag,p,y,extra=""):
    C=p.named_state(y)["tank2"]; m=x; E=p.outputs_at(0.,y)[("clarifier","overflow")].C; print(tag,"NOx tank 2",round(float(C["SNO3"]+C["SNO2"]),4),"Qa",round(float(p.signals_at(0.,y)["bsm1_Qa"])),"eff NH",round(float(E[m.species_index["SNH"]]),4),"N2O",round(float(E[m.species_index["SN2O"]]),5),"AOB",round(float(C["XB_AOB"]),3),extra,flush=True)
for given in ({"nitrate_species":"NOx"},{"nitrate_species":"SNO3"}):
    p=build(x,**given); r=p.steady_state(); say(f"{given} steady_state",p,r.state,(getattr(r,"converged",None),getattr(r,"message","")))
    def f(): r=p.run_to_steady_state(); say(f"{given} run_to_steady_state",p,r.state,getattr(r,"converged",None))
    tr("run",f)
    def g():
        s=p.solve((0,200.),t_eval=jnp.array([20.,100.,200.])); [say(f"{given} dynamic d",p,y) for y in s.state]
    tr("dyn",g); jax.clear_caches()
