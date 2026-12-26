import warnings; warnings.simplefilter('ignore')
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant.streams import StreamSeries
from aquakin.plant.metrics import derived_TKN, effluent_quality_index
x=aquakin.load_model_from_file('ext.yaml')
b=dict(SI=30.,SS=.9,XI=4.6,XS=.2,XP=1.8,SO=.5,SNO=10.,SNH=1.7,SND=.7,XND=.015,SALK=4.)
for lab,o in(('all XB_H',dict(XB_H=10.,XB_A=.6)),('half in XN2',dict(XB_H=5.,XN2=5.,XB_A=.6))):
    C=jnp.asarray(x.concentrations({**b,**o},base='zero')); s=StreamSeries(t=jnp.array([0.,1.]),Q=jnp.array([18061.]*2),C=jnp.stack([C,C]),model=x)
    print(lab,'TKN',float(derived_TKN(C,x)),'EQI',effluent_quality_index(s))
try:
    from aquakin.plant.measurements import measure_map
except Exception:
    pass
