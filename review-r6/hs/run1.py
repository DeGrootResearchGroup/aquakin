import warnings; warnings.simplefilter("ignore")
import sys,glob,pathlib,numpy as np,jax.numpy as jnp
from detect import suspects; from aquakin.plant import Plant
for f in sorted(glob.glob("old/*.yaml")+glob.glob("new/*.yaml")): print(f, suspects(f),flush=True)
def res(f,unit,port,t):
    p=Plant.from_spec(f); s=p.solve(t_span=(0.,t),t_eval=jnp.linspace(0,t,241)); st=s.stream(f"{unit}.{port}"); Q=np.asarray(st.Q); 
    m=lambda n: float(np.sum(Q*np.asarray(st.C_named(n)))/np.sum(Q)); return {n:round(m(n),3) for n in ("SNH","XB_H","SO")}
for lab,f,k in (("0.6.0 file, hours","old/sbr_h.yaml",24.),("same, in days","old/sbr_d.yaml",1.),("saved now, hours","new/sbr_h.yaml",24.)): print("SBR",lab,res(f,"sbr","effluent",.7*k),flush=True)
for lab,f,k in (("0.6.0 file, hours","old/tank_do_h.yaml",24.),("same, in days","old/tank_do_d.yaml",1.),("saved now, hours","new/tank_do_h.yaml",24.)): print("DO tank",lab,res(f,"t","out",2*k),flush=True)
