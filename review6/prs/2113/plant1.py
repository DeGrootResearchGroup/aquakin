import warnings,tempfile,aquakin,sys,numpy as np
from pathlib import Path
print(aquakin.__file__); d=Path(tempfile.mkdtemp())
def go(tag,text,f=None,**k):
    p=d/f'{tag}.yaml'; p.write_text(text)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m=aquakin.load_model_from_file(p,**k); r=f(m) if f else 'ok'
        except Exception as e: r=type(e).__name__+' '+str(e)[:300]
    print(f'{tag:14}',r); [print('      W',str(x.message)[:460]) for x in w]
    return
def mm(content,unit,extra='',spu='g_COD/m3',q='C'):
    return f"""
model: {{name: m}}
species:
  - {{name: A, units: {spu}, default_concentration: 1.0, composition: {{{q}: "{content}"}}}}
  - {{name: B, units: {spu}, default_concentration: 1.0, composition: {{{q}: "{content}"}}}}
parameters:
  k: {{value: 1.0, units: 1/d}}
  iC: {{value: 0.03, units: {unit}}}
  M: {{value: 12.0, units: g/mol}}
{extra}
reactions:
  - {{name: r, rate: "k*[A]", stoichiometry: {{A: -1, B: 1}}}}
"""
c=lambda m:{s:round(float(v.get('C',v.get('N',-9))),6) for s,v in m.composition().items()}
for t,(e,u) in {'a':('12*iC','mol/g'),'b':('12*iC','kmol/kg'),'c':('12*iC','mmol/g'),'d':('0.012*iC','mmol/g'),'e':('12*iC/1000','mmol/g'),'f':('iC*12','mol/kg'),'g':('M*iC','mmol/g'),'h':('M*iC','mol/kg_COD'),'i':('iC','g_C/g_COD'),'j':('iC','g_C/kg_COD'),'k':('2*iC','g_C/g_COD'),'l':('iC','mmol/g'),'m':('12*iC','kmol_C/kg_COD'),'n':('12*iC','mol_C/kg_COD'),'o':('12*iC/1000','mol/kg'),'p':('-12*iC','mol/g'),'q':('12*(iC+iC)','mol/g'),'r':('12*iC','mmol_C/mg_COD'),'s':('iC/12','mol/g'),'t':('12*iC + 0.1','mol/g'),'u':('M*iC*2','mmol/g'),'v':('12*iC','mol/mol')}.items(): go(f'{t} {e} {u}'.replace('/','|').replace(' ','_').replace('*','x'),mm(e,u),c)
for e,u in (('12*iC','mol/mol'),('12*iC','mmol/mol'),('M*iC','mmol/mol'),('6*iC','mol_C/mol'),('iC','g_C/mol'),('iC','mg/mmol')): go('mol_'+(e+u).replace('/','|').replace('*','x'),mm(e,u,spu='mol/m3'),c)
