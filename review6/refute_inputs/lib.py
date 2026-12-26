import sys,warnings,numpy as np,jax.numpy as jnp,aquakin
from aquakin.plant import *
a=aquakin.load_model('asm1'); b=aquakin.load_model('adm1')
S={'SI':28.07,'SS':48.95,'XI':10361.7,'XS':20375.,'XB_H':10210.,'XB_A':553.3,'XP':3204.6,'SO':.25,'SNO':1.69,'SNH':28.9,'SND':4.68,'XND':906.,'SALK':7.15}
def st(p,ss): return p.outputs_at(0.,ss.state)
def show(tag,s):
    d=dict(zip(a.species,np.asarray(s.C))); print(f"{tag:42s} Q {float(s.Q):7.2f} SALK {d['SALK']:7.2f} SNH {d['SNH']:7.1f} T {float(s.scalars.get('T',np.nan)):.2f}"); return d
