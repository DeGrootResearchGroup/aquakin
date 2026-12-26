src=open("dimless.py").read().split("for u in (")[0]; exec(src)
import jax
for n in("wats_sewer","asm1","uv_h2o2","precipitation_struvite_calcite"):
    m=aquakin.load_model(n)
    try: print(n,float(jax.jit(lambda s:s*{"d":1.,"s":2.}.get(m.time_unit,9.))(1.)),m.time_unit)
    except Exception as e: print(n,type(e).__name__)
f=os.path.join(tempfile.mkdtemp(),"m.yaml"); open(f,"w").write(Y%"dimensionless"); m=aquakin.load_model_from_file(f)
P=Plant("p",time_unit="h"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":303.15})); P.add_influent("f",InfluentSeries.constant(m,{"A":1.},Q=100.),to="t.i")
print("plant.check():",str(P.check())[:900]); print("model.check_units():",m.check_units())
