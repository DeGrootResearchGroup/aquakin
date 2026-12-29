import sys,warnings; warnings.simplefilter("ignore")
import numpy as np,jax.numpy as jnp,aquakin,dataclasses
from aquakin.plant import *
from aquakin.plant import Plant
import aquakin.plant._flow_split as fs, jax
from aquakin.plant.bsm import build_bsm1,build_bsm2
m=aquakin.load_model("asm1"); F={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
print("split of -5, underflow 3:",fs.split_controlled_flows(None,3.,jnp.asarray(-5.),True),"overflow 3:",fs.split_controlled_flows(3.,None,jnp.asarray(-5.),True))
o={}
def feed(Q,Cx=F):
  f=m.influent(Cx,Q=1.); t=np.array([0.,.5,.6,1.,1.1,3.]); C=np.asarray(f.C); C=C[0] if C.ndim==2 else C
  return InfluentSeries(t=t,Q=np.array([1.,1.,Q/18446.,Q/18446.,1.,1.])*18446.,C=np.tile(C,(6,1)),model=m)
# watch the inlet flows a clarifier sees
seen=[]
for tk in (False,True):
  for Q in (0.,100.,300.):
    p=build_bsm1(m,use_takacs=tk); p.add_influent("feed",feed(Q))
    try: r=p.solve((0.,3.),t_eval=np.linspace(0,3,31)); k=f"bsm1_t{int(tk)}_Q{Q:g}"; o[k]=np.asarray(r.state); c=[n for n in p.units if "clar" in n][0]
    except Exception as e: print(tk,Q,type(e).__name__,str(e)[:200]); continue
    try: q=[float(np.min(np.asarray(r.stream(f"{c}.{x}").Q))) for x in p.units[c].output_ports]
    except Exception as e: q=str(e)[:80]
    print(k,"solved; least clarifier outlet flows",q,flush=True)
np.savez(sys.argv[1],**o)
