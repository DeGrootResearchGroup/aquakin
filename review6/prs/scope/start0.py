"""The shipped iron-phosphate models in one tank that STARTS with clean water (no iron, no phosphate) and the models' own mineral seeds, then takes a constant feed of 2 mol/m3 Fe and 2 mol/m3 PO4.
RIGHT: the solve at rtol 1e-10, atol 1e-13 (the default tolerances agree): nearly all iron precipitates. Warnings shown."""
import warnings,numpy as np,jax.numpy as jnp,aquakin; print(aquakin.__file__)
from aquakin.plant import Plant,CSTRUnit,InfluentSeries
for name in("precipitation_metal_phosphate","precipitation_metal_phosphate_bounded","asm2d_chemp"):
    m=aquakin.load_model(name); 
    if name=="asm2d_chemp": feed={"S_Fe3":10.,"SPO4":10.,"SALK":5.}; off=["S_Fe3","SPO4"]; pr="SPO4"
    else: feed={"S_Fe3":2.,"S_PO4":2.}; off=["S_Fe3","S_PO4"]; pr="S_PO4"
    cond={k:float(v[0]) for k,v in m.default_conditions().fields.items()}
    y0=m.concentrations({k:0. for k in off},base="defaults")
    for start in("clean water","default state"):
        P=Plant("p",time_unit="d"); P.add_unit(CSTRUnit("t",model=m,volume=100.,input_port_names=["i"],conditions=cond)); P.add_influent("f",InfluentSeries.constant(m,feed,Q=50.),to="t.i")
        for kw in(dict(rtol=1e-10,atol=1e-13),{},dict(atol=1e-3),dict(rtol=1e-4,atol=1e-3),dict(atol=1e-4),dict(atol=1e-5)):
            if name=="asm2d_chemp" and kw.get("rtol")==1e-10: kw=dict(rtol=1e-8,atol=1e-11)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try: s=P.solve((0.,20.),jnp.asarray([5.,20.]),y0=y0 if start[0]=="c" else m.default_concentrations(),**kw); r=f"S_Fe3={float(s.C_named('t','S_Fe3')[-1]):.4g} {pr}={float(s.C_named('t',pr)[-1]):.4g} "+" ".join(f"{x}={float(s.C_named('t',x)[-1]):.3g}" for x in m.species if x.startswith("X_"))
                except Exception as e: r=type(e).__name__
            print(name[:40],start,kw or "defaults",r,"| said:",[str(x.message)[:110] for x in w if "x64" not in str(x.message)],flush=True)
