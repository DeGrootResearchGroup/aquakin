import warnings; warnings.simplefilter('ignore')
import aquakin,jax,jax.numpy as jnp,numpy as np,sys,os
from aquakin.plant.interfaces import ASM1toADM1,ADM1toASM1
A,D=aquakin.load_model('asm1'),aquakin.load_model('adm1'); t=ASM1toADM1(A,D); f=jax.jit(lambda c:t.translate(c,7.0)); J=jax.jit(jax.jacfwd(f)); rng=np.random.default_rng(11)
sc=np.array([dict(SI=30.,SS=50.,XI=1500.,XS=300.,XP=900.,XB_H=2000.,XB_A=200.,SNH=30.,SND=5.,XND=20.,SALK=7.,SO=2.,SNO=5.).get(s,1.) for s in A.species])
bad=tot=0; vals=[]; worst=[]
for k in range(300):
    c=sc*10**rng.uniform(-1,1,len(sc))*(rng.random(len(sc))>.35); c=jnp.asarray(c); vals.append(np.asarray(f(c))); j=np.asarray(J(c))
    for i in range(len(sc)):
        if c[i]==0:
            a=(np.asarray(f(c.at[i].set(1e-4)))-vals[-1])/1e-4; b=(np.asarray(f(c.at[i].set(1e-5)))-vals[-1])/1e-5
            if np.abs(a-b).max()>1e-4*np.abs(a).max(): continue   # a kink just above: not comparable
            tot+=1; e=np.abs(j[:,i]-b).max()/max(np.abs(b).max(),1e-12); bad+=e>1e-3
            if e>1e-3: worst.append((A.species[i],round(float(e),3)))
np.save(f"2076/v_{sys.argv[1]}.npy",np.array(vals)); print(sys.argv[1],'wrong columns',bad,'of',tot,worst[:8])
c=jnp.asarray(sc); cg=np.abs(np.asarray(J(c))-np.asarray(jax.jacrev(f)(c))).max(); print('fwd vs rev',cg,'nan',np.isnan(np.array(vals)).any())
