"""Shipped precipitation_metal_phosphate, one tank (2 d) from clean water with the model's own seeds; feed 2 mol/m3 Fe and PO4 = 1 + 0.5*max(t-5,0); pH 6. Warnings shown.
RIGHT: rtol 1e-10, atol 1e-13; at these the dissolved iron at 20 d is 1.6e-13, all 2 mol/m3 in X_FePO4."""
import warnings,numpy as np,jax.numpy as jnp,aquakin; print(aquakin.__file__)
from aquakin.plant import Plant,CSTRUnit; from aquakin.plant.influent import InfluentExpression
m=aquakin.load_model("precipitation_metal_phosphate"); y0=m.concentrations({"S_Fe3":0.,"S_Al":0.,"S_PO4":0.},base="defaults")
for po4,pH in(("1.0+0.5*max(t-5,0)",6.),("1.0",6.),("3.0",6.),("1.0",7.)):
  for kw in(dict(rtol=1e-10,atol=1e-13),{},dict(atol=1e-5),dict(atol=1e-4),dict(atol=1e-3),dict(rtol=1e-4,atol=1e-3)):
    P=Plant("p",time_unit="d"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":298.15,"pH":pH})); P.add_influent("f",InfluentExpression(m,Q="50",composition={"S_Fe3":"2.0","S_PO4":po4}),to="t.i")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=P.solve((0.,20.),jnp.asarray([10.,20.]),y0=y0,**kw); r=f"S_Fe3={float(s.C_named('t','S_Fe3')[-1]):.4g} X_FePO4={float(s.C_named('t','X_FePO4')[-1]):.4g} X_FeOH3={float(s.C_named('t','X_FeOH3')[-1]):.3g}"
        except Exception as e: r=type(e).__name__
    print("PO4",po4,"pH",pH,kw or "defaults",r,"| said:",[str(x.message)[:200] for x in w if "x64" not in str(x.message)],flush=True)
