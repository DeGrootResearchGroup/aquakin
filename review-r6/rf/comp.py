import warnings,aquakin,sys
print(aquakin.__file__)
def run(unit,val,form,su="g_COD/m3",wcod="1.0",ic="mol_C/m3",co=0.03125):
    t=f"""
model: {{name: x, description: d}}
species:
  - {{name: S, units: {su}, default_concentration: 100, composition: {{COD: {wcod}, C: "{form}"}}}}
  - {{name: IC, units: {ic}, default_concentration: 1, composition: {{C: 12.0}}}}
parameters:
  k: {{value: 1.0, units: 1/d}}
  iC: {{value: {val}, units: "{unit}"}}
  MW: {{value: 12.0, units: g/mol}}
reactions:
  - {{name: r, rate: "k*[S]", stoichiometry: {{S: -1, IC: {co}}}}}
"""
    open("c.yaml","w").write(t)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m=aquakin.load_model_from_file("c.yaml"); r=(m.composition()["S"]["C"], m.check_conservation(quantities=["C"]) if hasattr(m,"check_conservation") else None)
        except Exception as e: r=repr(e)[:250]
    print(f"{su:10s} {val} {unit:14s} {form:8s}",r,[str(x.message)[:260] for x in w])
# 1 g COD holds 0.03125 mol C = 0.375 g C
for u,v in (("mol_C/g_COD",.03125),("kmol_C/kg_COD",.03125),("mmol_C/g_COD",31.25),("mol_C/kg_COD",31.25)):
    for f in ("12 * iC","iC * 12","MW * iC","iC","0.012 * iC","12*iC/1000"): run(u,v,f)
