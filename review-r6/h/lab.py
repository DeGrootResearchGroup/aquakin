import aquakin
from aquakin.plant import characterize_influent
from aquakin.plant.metrics import derived_TKN
A=aquakin.load_model('asm1')
import inspect;print(inspect.signature(characterize_influent))
i=characterize_influent(A,flow=18446.,total_cod=400.,tkn=40.,ammonia=28.)
import numpy as np
C=np.asarray(i.C)[0] if hasattr(i,'C') else i;print(float(derived_TKN(C,A)) if hasattr(i,'C') else i)
print({s:round(float(C[k]),2) for s,k in A.species_index.items()})
