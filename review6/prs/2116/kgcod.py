"""COD/TKN channel weight sums of models in kgCOD/m3, on a stream of default concentrations."""
import warnings,tempfile,numpy as np,aquakin
from pathlib import Path
print(aquakin.__file__); warnings.simplefilter('ignore')
from aquakin.plant.measures import measure_map
d=Path(tempfile.mkdtemp())
(d/'own.yaml').write_text("""
model: {name: own}
species:
  - {name: S_su, units: kgCOD/m3, default_concentration: 2.0, composition: {COD: 1.0, N: 0.01}}
  - {name: X_b, units: kgCOD/m3, default_concentration: 1.0, composition: {COD: 1.0, N: 0.08, P: 0.02}}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: r, rate: "k*[S_su]", stoichiometry: {S_su: -1, X_b: 0.5}}]
""")
(d/'my_adm1.yaml').write_text("extends: adm1\nmodel: {name: my_adm1}\n")
for tag,m in (('own',aquakin.load_model_from_file(d/'own.yaml')),('extends adm1',aquakin.load_model_from_file(d/'my_adm1.yaml')),('adm1',aquakin.load_model('adm1'))):
    C=np.asarray(m.default_concentrations())
    for c in ('COD','TKN','TN','TP'):
        try: print(tag,c,float(C@np.asarray(measure_map(m,[c]).W)[:,0]))
        except Exception as e: print(tag,c,type(e).__name__,str(e)[:150])
