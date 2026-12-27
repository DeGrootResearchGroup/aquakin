"""Measured channels of every shipped model base against branch, and a small calibration to TSS and COD given in g/m3, in g and mg."""
src=open("mixed.py").read().split("R=None; out={}")[0]; exec(src); from aquakin.schema.loader import shipped_model_names; from aquakin.plant.measures import measure_map; o={}
def put(k,f):
    try: o.update(flat(f(),k))
    except Exception as e: o[k]=type(e).__name__+": "+str(e)[:250]
for n in [*shipped_model_names(),"MG","MC"]:
    m={"MG":MG,"MC":MC}.get(n) or load_model(n); q=m.default_parameters()*1.07
    for c in("TSS","COD","TKN","NOx","TN","TP","TSS+COD"): put(f"{n} {c}",lambda:np.asarray(measure_map(m,[c]).W)); put(f"{n} {c} p",lambda:np.asarray(measure_map(m,[c],q).W))
import time
for lab,m in(("g",g),("mg",MG)):
    P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",m,1000.,["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.*float(cv(m)[g.species_index["SO"]])))); P.add_influent("f",InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.full(2,500.),C=jnp.stack([F*cv(m)]*2),model=m),to="a.in"); P.register_stream("effluent","a.out"); te=jnp.linspace(.5,3.,6); s=P.solve((0.,3.),t_eval=te,rtol=1e-7); C=np.asarray(P.stream(s,"effluent").C)/np.asarray(cv(m)); ix=g.species_index
    k=[n for n in P.parameter_names() if n.split(".")[-1] in("bH","b_H")]; true=float(P.default_parameters()[P.parameter_index(k[0])])
    for ch,w,sp in(("TSS",.75,("XI","XS","XB_H","XB_A","XP")),("COD",1.,("SI","SS","XI","XS","XB_H","XB_A","XP"))):
        ob=w*C[:,[ix[x] for x in sp]].sum(1); t0=time.time()
        put(f"{lab} calibrate {k[0]} to {ch}, right {true}",lambda:[float(np.asarray(calibrate_plant(P,ob[:,None],te,k,target="effluent",observed_channels=[ch],observation_units={ch:"g/m3"},t_span=(0.,3.),params=P.default_parameters().at[P.parameter_index(k[0])].set(true*1.4)).params)[P.parameter_index(k[0])])]); print(time.time()-t0,flush=True)
json.dump(o,open(sys.argv[1],"w")); print({k:([float.fromhex(x) for x in v] if isinstance(v,list) else v) for k,v in o.items() if "calib" in k})
