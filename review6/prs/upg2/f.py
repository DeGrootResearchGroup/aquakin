import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
import aquakin.plant.bsm.bsm2 as b2, aquakin.plant.influent as I, aquakin.plant.bsm as B
from aquakin.plant.influent import InfluentSeries
asm=b2.bsm2_asm1_model(); adm=aquakin.load_model("adm1"); load=getattr(B,"load_bsm2_influent",None) or I.load_bsm2_influent
def mk(f): 
  p=b2.build_bsm2(asm,adm); p.add_influent("f",f,to=p.influent_endpoint); return p
dry=load("dry",asm); print("file",float(dry.t[0]),float(dry.t[-1]),len(dry.t))
def rep(n):
  t=np.asarray(dry.t); per=14.; keep=t<per-1e-9; k=dict(t=jnp.asarray(np.concatenate([t[keep]+i*per for i in range(n)])),Q=jnp.tile(dry.Q[keep],n),C=jnp.tile(dry.C[keep],(n,1)),model=asm)
  if dry.T is not None: k["T"]=jnp.tile(dry.T[keep],n)
  return InfluentSeries(**k)
P=b2.bsm2_parameters(asm,adm)
def show(tag,p,par,y0,T,win=None):
  s=p.solve((0.,T),y0=y0,t_eval=jnp.linspace(0,T,int(T*96)+1),params=par); 
  if win:
    m=(np.asarray(s.t)>=win[0]-1e-9)&(np.asarray(s.t)<=win[1]+1e-9); import dataclasses; s=dataclasses.replace(s,t=s.t[m],state=s.state[m])
  e=B.evaluate_bsm2(p,s,par); c=getattr(e,"sludge_storage_change",0.) or 0.
  print(tag,"OCI %.1f stored %.1f share %.2f%%"%(e.oci,c,100*3*c/e.oci),flush=True)
for tag,par in (("bsm2_parameters",P),("none",None)):
  q=mk(b2.bsm2_constant_influent(asm)); st=q.steady_state(params=par) if par is not None else q.steady_state()
  show(tag+" 7 d from const steady",mk(dry),par,st.state,7.); 
  if par is not None: 
    show(" 14 d",mk(dry),par,st.state,14.); show(" 28-42 d, repeated",mk(rep(3)),par,st.state,42.,(28.,42.))
