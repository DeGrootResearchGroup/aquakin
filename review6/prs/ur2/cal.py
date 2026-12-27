"""Channels, calibration to TSS and COD, sensor ranking: the mixed-unit plants, and the g plant base against branch."""
src=open("mixed.py").read().split("R=None; out={}")[0]; exec(src); import aquakin.plant as AP; o={}
def put(k,f):
    try: o.update(flat(f(),k))
    except Exception as e: o[k]=type(e).__name__+": "+str(e)[:250]
for lab,a in (("g",(g,g,g,g)),("settler mg",(g,g,MG,g)),("all mg",(MG,MG,MG,MG))):
    P=plant(*a); te=jnp.linspace(.5,3.,6); s=P.solve((0.,3.),t_eval=te,rtol=1e-7); e=P.stream(s,"effluent"); C=np.asarray(e.C)/np.asarray(cv(e.model)); ix=g.species_index
    tss=.75*C[:,[ix[x] for x in("XI","XS","XB_H","XB_A","XP")]].sum(1); cod=C[:,[ix[x] for x in("SI","SS","XI","XS","XB_H","XB_A","XP")]].sum(1)
    k=[n for n in P.parameter_names() if n.endswith("bH") or n.endswith(".b_H")][:1]; true=float(P.default_parameters()[P.parameter_index(k[0])]) if k else None
    p1=P.default_parameters().at[P.parameter_index(k[0])].set(true*1.4)
    for ch,ob in(("TSS",tss),("COD",cod)):
        def cal():
            r=calibrate_plant(P,ob[:,None],te,k,target="effluent",observed_channels=[ch],observation_units={ch:"g/m3"},t_span=(0.,3.),params=p1,diff=DifferentiationConfig(mode="forward",method="through_solve")); return float(np.asarray(r.params)[P.parameter_index(k[0])]) if hasattr(r,"params") else str(r)[:200]
        put(f"{lab} calibrate {k} to {ch} (right {true})",cal)
    put(f"{lab} rank",lambda:[(c.value if hasattr(c,"value") else str(c)) for c in AP.plant_rank_sensor_sets(P,[SensorSet([PlantObservable("effluent",("TSS",))],sigma=1.,sigma_units={"TSS":"g/m3"}),SensorSet([PlantObservable("effluent",("COD",))],sigma=1.)],te,k,t_span=(0.,3.))])
json.dump(o,open(sys.argv[1],"w"))
for k,v in o.items(): print(k,[float.fromhex(x) for x in v][:3] if isinstance(v,list) else v[:260])
