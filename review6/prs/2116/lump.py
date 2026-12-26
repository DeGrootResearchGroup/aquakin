import aquakin, warnings, re, sys
from pathlib import Path
print(aquakin.__file__)
root=Path(sys.argv[1])  # models dir of 0.6.0: a copy a user made then
t=(next(root.rglob('asm3.yaml'))).read_text()
p=Path(sys.argv[2]); p.write_text(t.replace('name: asm3','name: my_asm3',1))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    try:
        m=aquakin.load_model(str(p)); 
        C=m.default_concentrations()
        from aquakin.plant import evaluation
        print('species',len(m.species)); print([s for s in m.species if 'SS' in s])
        for n in ('TSS','COD','TKN'):
            try: print(n, float(m.composite(n,C)) if hasattr(m,'composite') else '-')
            except Exception as e: print(n,type(e).__name__,str(e)[:200])
    except Exception as e: print(type(e).__name__,str(e)[:600])
for x in w: print('W',str(x.message)[:500])
