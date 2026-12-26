"""Save a plant whose digester model was loaded with activity_model=, then reopen."""
import warnings,sys,tempfile,shutil,os
from pathlib import Path
import aquakin
from aquakin.plant import Plant,CSTRUnit
print(aquakin.__file__)
warnings.simplefilter('always')
d=Path(tempfile.mkdtemp())
(d/'my_adm1.yaml').write_text("extends: adm1\nmodel: {name: my_adm1}\n")
def pl(m):
    p=Plant('p'); p.add_unit(CSTRUnit('dig',m,volume=100.,input_port_names=['in'],conditions={c:float(m.condition_defaults[c]) for c in m.conditions_required} if hasattr(m,'condition_defaults') else {}))
    p.add_influent('feed',m.influent({},Q=10.)) if 0 else None
    return p
for tag,mk in [('file',lambda:aquakin.load_model_from_file(d/'my_adm1.yaml',activity_model='davies')),('shipped',lambda:aquakin.load_model('adm1',activity_model='davies')),('plain',lambda:aquakin.load_model('adm1'))]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        m=mk(); p=pl(m)
        print(tag,'fp',m._aquakin_source.fingerprint[:10])
        try:
            p.to_spec(d/f'{tag}.yaml'); print(tag,'saved')
            q=Plant.from_spec(d/f'{tag}.yaml'); print(tag,'reopened')
            print(tag,'activity:',q.units['dig'].model.speciation.activity_model if getattr(q.units['dig'].model,'speciation',None) else '?')
        except Exception as e: print(tag,type(e).__name__,str(e)[:300])
        for x in w: print('  W',str(x.message)[:300])
