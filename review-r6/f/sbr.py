import sys,warnings,numpy as np,aquakin,pathlib
from aquakin.plant import *
import aquakin.plant as ap
from aquakin.utils.result_files import write_named_values,read_named_values
from aquakin.plant.sbr import SBRPhase,SBRUnit
warnings.simplefilter("ignore")
print(aquakin.__file__)

import json,jax.numpy as jnp
from aquakin.plant import settling as S
m=aquakin.load_model("asm1"); out=pathlib.Path(sys.argv[1]); out.mkdir(exist_ok=True)
C=np.array(m.default_concentrations())
XS=("XI","XS","XB_H","XB_A","XP","XND")
print([n for n in dir(S) if "ettl" in n])
for name,cls in vars(S).items():
    if not (isinstance(cls,type) and name.endswith(("Settling","Blanket")) or name in("Ideal",)): continue
    try: mod=cls()
    except Exception as e: print(name,"ctor",e); continue
    try:
        p=ap.Plant("p",time_unit="d")
        p.add_influent("feed",ap.InfluentSeries.constant(m,Q=300.,C=C,T=293.15)) if False else p.add_influent(ap.InfluentSeries.constant(300.,C,m),name="feed")
        ph=[SBRPhase("fill",1/24,feed=True),SBRPhase("react",3/24,kla=200.),SBRPhase("settle",1/24,settle=True),SBRPhase("decant",1/24,decant=True)]
        p.add_unit(SBRUnit("sbr",m,ph,1000.,1800.,1800.,mod,particulate_species=XS,feed="storage",storage_volume=200.,initial_fraction=.4))
        p.connect("feed","sbr.feed")
        f=out/(name+".yaml")
        y=p.initial_state(); print(name,{k:list(v) for k,v in p.named_state(y).items()}["sbr"][-20:])
        if len(sys.argv)>2:
            y=p.state_from_named(read_named_values(pathlib.Path(sys.argv[2])/(name+".yaml")))
            old=read_named_values(pathlib.Path(sys.argv[2])/(name+"_end.yaml"))
        sol=p.solve((0,1.1),y0=y,t_eval=jnp.linspace(0,1.1,12))
        if len(sys.argv)<=2: write_named_values(f,p.named_state(sol.state[-1]))
        s2=p.solve((0,.5),y0=sol.state[-1] if len(sys.argv)<=2 else y,t_eval=jnp.array([0,.25,.5])); 
        if len(sys.argv)<=2: write_named_values(out/(name+"_end.yaml"),p.named_state(s2.state[-1]))
        else:
            n=p.named_state(s2.state[-1])["sbr"]; print("  maxrel old->new",max(((abs(n[k]-old["sbr"].get(k,np.nan))/max(abs(n[k]),1e-6)),k,float(n[k]),old["sbr"].get(k)) for k in n))
    except Exception as e: print(name,"ERR",type(e).__name__,str(e)[:400])
