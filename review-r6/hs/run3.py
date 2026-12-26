import warnings; warnings.simplefilter("ignore")
import numpy as np,jax.numpy as jnp,sys
from aquakin.plant import Plant
def res(f,o,t):
    p=Plant.from_spec(f); s=p.solve(t_span=(0.,t),t_eval=jnp.linspace(0,t,241)); st=s.stream(o); Q=np.asarray(st.Q); return {n:round(float(np.sum(Q*np.asarray(st.C_named(n)))/np.sum(Q)),3) for n in ("SNH","XB_H","SO")}
for f in ("nov.yaml","nov_noremix.yaml"): print(f,res(f,"sbr.effluent",.7*24),flush=True)
print("nodo.yaml",res("nodo.yaml","t.out",48.),flush=True)
