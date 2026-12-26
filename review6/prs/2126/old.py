"""save (0.6.0): an hourly plant with a per-day model whose factor is 'dimensionless', as a flowsheet file and saved results; open: any later tree."""
import sys,os; src=open("dimless.py").read().split("for u in (")[0]; exec(src); warnings.simplefilter("ignore")
D=os.path.abspath("old060"); os.makedirs(D,exist_ok=True); mf=D+"/m.yaml"
if sys.argv[1]=="save": open(mf,"w").write(Y%"dimensionless")
def solve(P): return float(P.solve((0.,12.),jnp.asarray([12.]),y0=jnp.asarray([1.,0.])).C_named("t","A")[-1])
if sys.argv[1]=="save":
    m=aquakin.load_model_from_file(mf); P=Plant("p",time_unit="h"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":303.15})); P.add_influent("f",InfluentSeries.constant(m,{"A":1.},Q=100.),to="t.i")
    print("solved in 0.6.0",solve(P)); s=P.solve((0.,12.),jnp.asarray([0.,12.]),y0=jnp.asarray([1.,0.])); s.save(D+"/res"); from_=__import__("aquakin.plant",fromlist=["x"]); from_.write_spec(P.to_spec(),D+"/plant.yaml")
else:
    P=Plant.from_spec(D+"/plant.yaml")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); print("reopened plant GOT",solve(P),"RIGHT 0.482087; said:",[str(x.message)[:120] for x in w])
    R=aquakin.load_results(D+"/res"); r=R.compare if hasattr(R,"compare") else None; print("saved results keys",[a for a in dir(R) if a[0]!="_"][:25])
