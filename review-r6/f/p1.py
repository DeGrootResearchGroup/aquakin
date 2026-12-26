import traceback, warnings, os, numpy as np, tempfile, textwrap, pathlib
import aquakin, jax, jax.numpy as jnp
D=pathlib.Path(__file__).parent
def block(f):
    print("=====",f.__name__)
    try: f()
    except Exception: traceback.print_exc(limit=-3)
def load(txt,**k):
    p=tempfile.mktemp(suffix=".yaml",dir=D/"tmp"); (D/"tmp").mkdir(exist_ok=True); open(p,"w").write(textwrap.dedent(txt)); return aquakin.load_model_from_file(p,**k)
@block
def molar_content():
    for unit,val in (("kmol_C/kg_COD",0.03125),("mol_C/g_COD",0.03125),("mmol_C/g_COD",31.25),("mol_C/kg_COD",31.25)):
        for form in ("12 * iC","iC * 12"):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                m=load(f"""
                model: {{name: x, description: d}}
                species:
                  - {{name: S, units: g_COD/m3, default_concentration: 100, composition: {{COD: 1.0, C: "{form}"}}}}
                  - {{name: IC, units: mol_C/m3, default_concentration: 1, composition: {{C: 12.0}}}}
                parameters:
                  k: {{value: 1.0, units: 1/d}}
                  iC: {{value: {val}, units: {unit}}}
                reactions:
                  - {{name: r, rate: "k*[S]", stoichiometry: {{S: -1, IC: {0.03125}}}}}
                """)
            print(unit,form,m.composition()["S"],"consv",m.check_conservation(quantities=["C"]),[str(x.message)[:150] for x in w])
@block
def perms():
    from aquakin.utils.result_files import write_yaml, write_table
    p=D/"tmp"/"a.yaml"; p.unlink(missing_ok=True); write_yaml(p,{"a":1}); print("new",oct(p.stat().st_mode)); p.chmod(0o664); write_yaml(p,{"a":1}); print("rewritten 664 ->",oct(p.stat().st_mode))
@block
def old_models():
    for f in sorted((D/"old/models").glob("*.yaml")):
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                o=aquakin.load_model_from_file(f)
            n=aquakin.load_model(f.stem)
        except Exception as e:
            print(f.stem,"LOAD",type(e).__name__,str(e)[:300]); continue
        msg=[]
        try:
            co=o.composition(); cn=n.composition(params=None)
            d={s:(co.get(s),cn.get(s)) for s in cn if co.get(s)!=cn.get(s)}
            if d: msg.append(("comp",dict(list(d.items())[:4]),len(d)))
        except Exception as e: msg.append(("comperr",repr(e)[:200]))
        try:
            C=n.default_concentrations()
            if o.species==n.species:
                conds={c:jnp.array([n.condition_defaults[c]]) for c in n.conditions_required} if hasattr(n,'condition_defaults') else None
        except Exception as e: msg.append(repr(e)[:200])
        print(f.stem,o.species==n.species,o.reaction_names==n.reaction_names,o.parameters==n.parameters,msg,[str(x.message)[:120] for x in w])
