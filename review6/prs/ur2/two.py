"""Tanks of two different models in one loop (with translators), a feed of another model and changed parameters, chemistry and gas plants: notes and numbers."""
src=open("mixed.py").read().split("R=None; out={}")[0]; exec(src)
def two(m2,mc):
    P=Plant("w",time_unit="d"); T={"T":293.15}
    def tr(a,b): return None if a.name==b.name else (__import__("aquakin.plant.translators",fromlist=["x"]).UnitScalingTranslator(a,b))
    P.add_unit(CSTRUnit("a1",g,1000.,["in","ras"],conditions=T)); P.add_unit(CSTRUnit("a2",m2,2000.,["in"],conditions=T,aeration=Aeration(kla=200.,do_sat=8.*float(cv(m2)[g.species_index["SO"]])))); P.add_unit(IdealClarifier("clarifier",mc,underflow_Q=6000.)); P.add_unit(SetpointSplitter("underflow_split",mc,output_port_flows={"waste":80.},remainder_port="ras"))
    P.add_influent("feed",InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.full(2,5000.),C=jnp.stack([F]*2),model=g),to="a1.in")
    P.connect("a1.out","a2.in",translator=tr(g,m2)); P.connect("a2.out","clarifier.inlet",translator=tr(m2,mc)); P.connect("clarifier.underflow","underflow_split.in"); P.connect("underflow_split.ras","a1.ras",translator=tr(mc,g)); P.register_stream("effluent","clarifier.overflow"); P.register_stream("wastage","underflow_split.waste"); P.register_stream("ras","underflow_split.ras"); return P
f=lambda v:[round(float.fromhex(x),5) for x in v]
for lab,b in(("asm1 + asm1_ammonia_limitation",lambda:two(AL,g)),("asm1 + the other in mg",lambda:two(ALM,g))):
    try: o=fig(b(),"d"); print(lab,"HAND",np.round(o["HAND"],5),{k:(f(v) if isinstance(v,list) else v[:160]) for k,v in o.items() if k in("sludge BOD.SRT","sludge BOD.mlss","sludge BOD.FM","sludge BOD.solids_inventory","sludge BOD","eqi","age.SRT","evaluate","sludge COD.FM")})
    except Exception as e: print(lab,type(e).__name__,str(e)[:300])
if len(sys.argv)>1: sys.exit()
for lab,mf in(("feed g",g),("feed mg",MG)):
    P=plant(g,g,g,mf); p=P.default_parameters().at[P.parameter_index("asm1.f_P")].set(.3); s=P.solve((0.,2.),t_eval=jnp.linspace(0,2,9),params=p); r=sludge_metrics(P,s,p); print(lab,"f_P=0.3: influent BOD load",r.influent_bod_load,"RIGHT",5*.65*(270+.7*28))
for n in("ozone_bromate","precipitation_struvite_calcite","asm2d","asm3_2step_n2o"):
    m=load_model(n); P=Plant("c",time_unit="d"); P.add_unit(CSTRUnit("t",m,100.,["in"],conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()})); C=m.default_concentrations(); P.add_influent("feed",InfluentSeries.constant(m,{x:float(C[i]) for x,i in m.species_index.items()},Q=100.),to="t.in"); P.register_stream("effluent","t.out"); s=P.solve((0.,.01),t_eval=jnp.linspace(0,.01,3))
    for i in(False,True):
        try: e=P.evaluate(s,settings=EvaluationSettings(indices=i)); print(n,i,"channels",list(e.effluent),"notes",[x[:150] for x in e.notes])
        except Exception as ex: print(n,i,type(ex).__name__,str(ex)[:250])
    for q in("TSS","COD","BOD","TKN","TN","TP"):
        try: v=float(P.stream(s,"effluent").reading(q)[-1]); print("   reading",q,round(v,5),end=";")
        except Exception as ex: print("   ",q,type(ex).__name__,str(ex)[:110],end=";")
    print()
