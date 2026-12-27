"""d(dXB_A/dt)/dXB_A of asm1 at XB_A=0: AD against one-sided difference; and which inputs are halved."""
import aquakin, jax, jax.numpy as jnp, numpy as np
m=aquakin.load_model('asm1'); print(aquakin.__file__)
C=m.concentrations(dict(SS=2.,XS=50.,XB_H=2000.,SO=2.,SNO=5.,SNH=5.,SND=1.,XND=3.,SALK=5.,XB_A=0.)) if hasattr(m,'concentrations') else m.default_concentrations()
p=m.default_parameters(); cond=m.default_conditions().fields
i=m.species_index['XB_A']; f=lambda x:m.dCdt(C.at[i].set(x),p,cond,0)[i]
for x in (0.,1e-12,1e-6): print(x,'AD',float(jax.grad(f)(x)),'diff',float((f(x+1e-3)-f(x))/1e-3))
