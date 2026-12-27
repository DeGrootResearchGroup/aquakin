exec(open("2077n/user.py").read().split('t("asm1 + second oxidized"')[0]); import dataclasses
for n in ("asm1","asmn_n2o"):
    def f():
        x=aquakin.load_model(n); o=[]
        for s in ("ideal","benchmark"):
            p=build(x,sensors=s); q=Plant.from_spec(yaml.safe_load(yaml.safe_dump(p.to_spec()))); i=p.initial_state(); j=q.initial_state(); a=np.asarray(p.derivative(i)); b=np.asarray(q.derivative(i)); o.append((s,"state diff",float(np.abs(i-j).max()),"max rel rhs diff",float(np.max(np.abs(a-b)/(np.abs(a)+1e-6))),"params same",np.array_equal(p.default_parameters(),q.default_parameters())))
        return o
    tr("spec "+n,f)
kgm=lambda b,nm,keys:dataclasses.replace(aquakin.load_model(b),name=nm,species_units={**aquakin.load_model(b).species_units,**dict.fromkeys(keys,"kg_N/m3")})
def kgt(b,keys,**k):
    x=kgm(b,"k",keys); p=build(x,use_takacs=False,**k); y=np.asarray(p.initial_state()).copy(); st=p.named_state(jnp.asarray(y)); o=[]
    for g in (.5,2.):   # g N/m3 in tank 2
        y=np.asarray(p.initial_state(overrides={"tank2":x.concentrations({keys[0]:g/1000,**({keys[1]:0.} if len(keys)>1 else {})})})); o.append((f"{g} g N/m3 -> Qa",round(float(p.signals_at(0.,jnp.asarray(y))["bsm1_Qa"]))))
    return p.units["nitrate_control"].measured_species,o
tr("asm1 SNO kg default",lambda:kgt("asm1",["SNO"])); tr("asm1 SNO kg, NOx",lambda:kgt("asm1",["SNO"],nitrate_species="NOx")); tr("asmn kg default",lambda:kgt("asmn_n2o",["SNO3","SNO2"]))
