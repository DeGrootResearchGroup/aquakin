"""An hourly plant holding a per-day model whose correction factor says 'units: dimensionless'.
RIGHT: closed form of a fed tank, dA/dt = D(1-A) - k A, k = 2 per day, D = 1 per day, over 12 h."""
import warnings,tempfile,os,numpy as np,jax.numpy as jnp
import aquakin; print(aquakin.__file__)
from aquakin.plant import Plant,CSTRUnit,InfluentSeries
Y="""model: {name: u, version: '1.0', description: 'x', references: []}
species:
  - {name: A, description: a, units: g/m3, default_concentration: 1.0}
  - {name: P, description: a, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: c, units: K, default: 303.15}
reactions:
  - name: r0
    description: d
    rate: "k*theta**({T}-293.15)*[A]"
    parameters:
      k: {value: 2.0, units: 1/d}
      theta: {value: 1.0, units: %s}
    stoichiometry: {A: -1, P: 1}
"""
for u in ("'-'","dimensionless","unitless","none"):
    f=os.path.join(tempfile.mkdtemp(),"m.yaml"); open(f,"w").write(Y%u); m=aquakin.load_model_from_file(f)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        P=Plant("p",time_unit="h"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":303.15}))
        P.add_influent("f",InfluentSeries.constant(m,{"A":1.},Q=100.),to="t.i")
        try: A=float(P.solve((0.,12.),jnp.asarray([12.]),y0=jnp.asarray([1.,0.])).C_named("t","A")[-1])
        except Exception as e: A=f"{type(e).__name__}: {str(e)[:200]}"
    print(f"theta units {u}: time_unit={m.time_unit} GOT {A} RIGHT {1/3+2/3*np.exp(-1.5):.6f}  warnings: {[str(x.message)[:260] for x in w if 'x64' not in str(x.message)]}")
    try: print("     check_units:",[str(i)[:260] for i in P.check_units().issues])
    except Exception as e: print("     ",type(e).__name__,e)
