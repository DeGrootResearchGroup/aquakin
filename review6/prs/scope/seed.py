"""The shipped iron-phosphate model in one tank, run at the atol people give plants (1e-3), as a user would, warnings shown.
RIGHT: ferric (2 mol/m3 fed) precipitates; dissolved iron stays near its solubility (1e-9) as at the default atol and at rtol 1e-10."""
import warnings,numpy as np,jax.numpy as jnp,aquakin; print(aquakin.__file__)
from aquakin.plant import Plant,CSTRUnit,InfluentSeries
for name in("precipitation_metal_phosphate","precipitation_metal_phosphate_bounded","precipitation_struvite_calcite"):
    m=aquakin.load_model(name); C=m.default_concentrations(); X="S_Fe3" if "S_Fe3" in m.species else "S_Mg"
    P=Plant("p",time_unit="d"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={k:float(v[0]) for k,v in m.default_conditions().fields.items()}))
    P.add_influent("f",InfluentSeries.constant(m,{n:float(C[i]) for n,i in m.species_index.items() if n[0]=="S"},Q=50.),to="t.i")
    for kw in({},dict(rtol=1e-10,atol=1e-13),dict(atol=1e-3),dict(atol=1e-4),dict(rtol=1e-4,atol=1e-3)):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try: s=P.solve((0.,20.),jnp.asarray([20.]),**kw); r=f"{X}={float(s.C_named('t',X)[-1]):.4g}  "+" ".join(f"{x}={float(s.C_named('t',x)[-1]):.3g}" for x in m.species if x[0]=="X")
            except Exception as e: r=type(e).__name__
        print(name[14:],kw or "default tolerances",r,"| warnings:",[str(x.message)[:150] for x in w if "x64" not in str(x.message)],flush=True)
