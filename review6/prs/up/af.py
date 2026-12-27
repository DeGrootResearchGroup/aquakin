import warnings; warnings.simplefilter('ignore')
import aquakin,numpy as np
from aquakin.utils import composition as K
print(aquakin.__file__)
for n in ('asm2d','asm3'):
    m=aquakin.load_model(n); C=m.default_concentrations()
    try: print(n,'derived_TSS',float(K.derived_TSS(C,m)))
    except Exception as e:
        try: print(n,'derived_TSS',float(K.derived_TSS(m,C)))
        except Exception as f: print(n,type(f).__name__,str(f)[:100])
d=aquakin.load_model('adm1'); c=d.composition() if callable(getattr(d,'composition',None)) else d.species_composition; print('S_IC',c.get('S_IC'),'S_IN',c.get('S_IN'))
