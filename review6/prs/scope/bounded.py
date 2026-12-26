"""Shipped precipitation_metal_phosphate_bounded, one tank (2 d) from clean water with the model's seeds, 20 d; feed 2 mol/m3 Fe, PO4 = 1 + 0.5*max(t-5,0) (rises past the iron at 7 d); pH 7.5. Warnings shown.
RIGHT: rtol 1e-10. 'cured': the same tolerances, but a stage must also have its own equation solved to 1 tolerance (cure.py)."""
import cure,warnings,sys,numpy as np,jax,jax.numpy as jnp,aquakin; print(aquakin.__file__)
from aquakin.plant import Plant,CSTRUnit; from aquakin.plant.influent import InfluentExpression
def one(on,pH,**kw):
    aquakin.clear_model_cache(); jax.clear_caches(); cure.ON[0]=on; m=aquakin.load_model("precipitation_metal_phosphate_bounded"); y0=m.concentrations({"S_Fe3":0.,"S_Al":0.,"S_PO4":0.},base="defaults")
    P=Plant("p",time_unit="d"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions={"T":298.15,"pH":pH})); P.add_influent("f",InfluentExpression(m,Q="50",composition={"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"}),to="t.i"); te=jnp.linspace(2,20,37)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=P.solve((0.,20.),te,y0=y0,**kw); r=" ".join(f"{x}={float(s.C_named('t',x)[-1]):.4g}" for x in("S_Fe3","S_PO4","X_FePO4","X_FeOH3"))+f"  S_Al(8 d)={float(s.C_named('t','S_Al')[12]):.3g}"
        except Exception as e: r=type(e).__name__
    print("pH",pH,"cured  " if on else "default",kw,r,"| said:",[str(x.message)[:130] for x in w if "x64" not in str(x.message)],flush=True)
for pH in(7.5,6.):
    one(False,pH,rtol=1e-10,atol=1e-13)
    for kw in(dict(rtol=1e-4),dict(rtol=1e-4,atol=1e-3),dict(rtol=1e-6,atol=1e-3),dict(atol=1e-4)):
        for on in(False,True): one(on,pH,**kw)
