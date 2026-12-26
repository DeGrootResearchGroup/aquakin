"""Correct and wrong denitrification with nitrate in several units; correct ones must report nothing."""
import warnings,tempfile,aquakin
from pathlib import Path
from aquakin.utils.balance import check_conservation,check_nitrogen
print(aquakin.__file__); d=Path(tempfile.mkdtemp()); Y=0.6; iN=0.08
# (unit, g N per unit, factor unit per g N *in g-equivalents per m3*)
U={'g_N/m3':(1.,1.),'mg_N/L':(1.,1.),'kg_N/m3':(1.,1e-3),'mol/m3':(14.,1/14),'mmol/L':(14.,1/14),'kmol/m3':(14.,1/14e3),'mol/L':(14.,1/14e3),'g/m3':(14/62,62/14),'g_NO3/m3':(14/62,62/14),'mg_NO3/L':(14/62,62/14),'kg_NO3/m3':(14/62,62/14e3)}
def model(u,cod,scale=1.,bio='g_COD/m3'):
    n,f=U[u]; no3=(1-Y)/(40/14*Y)*f*scale; b=1e-3 if bio.startswith('k') else 1.
    comp=f"N: {n}"+(f", COD: {-64/14*n}" if cod else "")
    lab = not cod
    return f"""
model: {{name: m}}
species:
  - {{name: SS, units: {bio}, default_concentration: 1.0, composition: {{COD: 1.0}}}}
  - {{name: XB, units: {bio}, default_concentration: 1.0, phase: particulate, composition: {{COD: 1.0, N: {iN}}}}}
  - {{name: NH, units: g_N/m3, default_concentration: 1.0, composition: {{N: 1.0}}}}
  - {{name: NN, units: {u}, default_concentration: 1.0, nitrogen_form: oxidized, composition: {{{comp}}}}}
parameters:
  mu: {{value: 1.0, units: 1/d}}
reactions:
  - {{name: denit, rate: "mu*[XB]", stoichiometry: {{SS: {-1/Y*b}, XB: {b}, NN: {-no3}, NH: {-iN}}}}}
"""
for u in U:
  for cod in (True,False):
    for bio in ('g_COD/m3','kg_COD/m3'):
      for sc in (1.,1.1):
        (d/'m.yaml').write_text(model(u,cod,sc,bio))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                m=aquakin.load_model_from_file(d/'m.yaml'); comp=m.composition()
                r=check_conservation(m,comp,quantities=['COD','N'] if cod else ['N']); n=check_nitrogen(m,comp)
            except Exception as e: r=type(e).__name__+str(e)[:200]; n=''
        # N: always balanced (N2 leaves); COD only wrong for sc=1.1
        want=0 if (sc==1. or not cod) else 1
        flag='' if isinstance(r,list) and len(r)==want and not n else '  <<<'
        print(f'{u:10} cod={cod!s:5} {bio:9} x{sc}',r,n,[str(x.message)[:200] for x in w],flag)
