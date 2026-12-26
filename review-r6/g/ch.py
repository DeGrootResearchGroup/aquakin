import aquakin, warnings, numpy as np
warnings.simplefilter('ignore')
from aquakin.plant.measures import *
import aquakin.plant.measures as M
from pathlib import Path
for m in sorted(Path('/home/user/aquakin/aquakin/models').glob('*.yaml')):
    n=aquakin.load_model(m.stem); print('##',m.stem)
    for k in M.KEYWORDS:
        try:
            w=np.asarray(measure_map(n,[k]).W)[:,0]; print('  ',k,channel_unit(n,k,'d'),{s:round(float(v),4) for s,v in zip(n.species,w) if v})
        except Exception as x: print('  ',k,'ERR',str(x)[:150])
