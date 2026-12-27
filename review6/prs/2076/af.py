import warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,numpy as np,inspect
from aquakin.plant.interfaces import ASM1toADM1
from aquakin.plant.streams import Stream
A,D=aquakin.load_model('asm1'),aquakin.load_model('adm1')
S=dict(SI=30.,SS=50.,XI=1500.,XS=300.,XP=900.,XB_H=2000.,SNH=30.,SND=5.,XND=20.,SALK=7.)
c0=jnp.asarray(A.concentrations(S,base='zero')); print(A.species_index['XB_A'],float(c0[A.species_index['XB_A']]),float(c0[A.species_index['SO']]),float(c0[A.species_index['SNO']]))
t=ASM1toADM1(A,D); f=lambda c:t.translate(c,7.0); j=A.species_index['XB_A']; J=np.asarray(jax.jacfwd(f)(c0))[:,j]; h=1e-4; F=np.asarray((f(c0.at[j].add(h))-f(c0))/h)
for i,s in enumerate(D.species):
    if abs(J[i]-F[i])>1e-3*abs(F).max(): print(s,'derivative',J[i],'one-sided',F[i])
