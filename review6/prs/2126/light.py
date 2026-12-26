"""k in 1/d times a light CONDITION in umol/m2/s (k fitted at that light, unit written loosely), hourly plant, plus the plant's messages."""
src=open("dimless.py").read().split("for u in (")[0]; exec(src.replace("theta**({T}-293.15)","{I}").replace("  - {name: T, description: c, units: K, default: 303.15}","  - {name: T, description: c, units: K, default: 303.15}\n  - {name: I, description: c, units: umol/m2/s, default: 1.0}").replace("      theta: {value: 1.0, units: %s}\n",""))
f=os.path.join(tempfile.mkdtemp(),"m.yaml"); open(f,"w").write(Y); m=aquakin.load_model_from_file(f)
P=Plant("p",time_unit="h")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":303.15,"I":1.})); P.add_influent("f",InfluentSeries.constant(m,{"A":1.},Q=100.),to="t.i")
    A=float(P.solve((0.,12.),jnp.asarray([12.]),y0=jnp.asarray([1.,0.])).C_named("t","A")[-1])
print("time_unit",m.time_unit,"GOT",A,f"RIGHT {1/3+2/3*np.exp(-1.5):.6f}",[str(x.message)[:300] for x in w if 'x64' not in str(x.message)],[str(i) for i in P.check_units().issues])
