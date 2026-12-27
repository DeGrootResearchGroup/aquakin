exec(open("2077n/user.py").read().split('t("asm1 + second oxidized"')[0])
for k in ("XB_A","XA","XAUT","XB_AOB","XB_NOB","XAOB","XNOB"): BASE[k]=0.
x=aquakin.load_model("asmn_n2o"); so=("clarifier","overflow")
def rep(tag,p,o=("SNO3","SNO2")):
    y=p.steady_state().state; C=p.named_state(y)["tank2"]; m=p.units["tank1"].model; E=p.outputs_at(0.,y)[so].C; print(tag,"NOx tank 2",round(sum(float(C[s]) for s in o),5),"Qa",round(float(p.signals_at(0.,y)["bsm1_Qa"])),"eff NH",round(float(E[m.species_index["SNH"]]),4),"N2O",round(float(E[m.species_index["SN2O"]]),5),flush=True)
    return y
ps={}
for s in ("ideal","benchmark"):
    def f():
        p=build(x,sensors=s); ps[s]=p; rep(s,p); q=Plant.from_spec(yaml.safe_load(yaml.safe_dump(p.to_spec()))); rep(s+" reopened from its spec",q)
        P,Q=[dict(zip(z.parameter_names() if hasattr(z,"parameter_names") else z.parameters,np.asarray(z.default_parameters()))) for z in (p,q)] if hasattr(p,"parameters") or hasattr(p,"parameter_names") else ({},{}); print("params same by name",len(P),P==Q,[k for k in P if "nitrate" in k])
    tr(s,f); jax.clear_caches()
air={f"tank{i}":Aeration(kla=240.,species="SO",stripped={"SN2O":1.,"SNO":1.}) for i in (3,4)}; import dataclasses
air["tank5"]=dataclasses.replace(bsm1_do_aeration(),stripped={"SN2O":1.,"SNO":1.})
tr("stripping",lambda:(rep("NOx, stripping",build(x,aeration=air)),None)[1])
tr("undeclared nitrate",lambda:(rep("user copy without `oxidized` on SNO3/SNO2, default",build(mk("asmn_n2o","u4",pop("SNO3","SNO2")))),None)[1])
