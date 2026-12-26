import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, time, json, sys, dataclasses
from aquakin.plant import *
from aquakin.plant.bsm import *
from aquakin.plant.performance import evaluate_plant, EvaluationSettings, Limit
print(aquakin.__file__)
def out(tag,p,sol,params=None,lim=()):
    ch=p.check(); t0=time.time(); ev=evaluate_plant(p,sol,params,EvaluationSettings(limits=lim,indices=False))
    print("==",tag,"check.warnings",getattr(ch,"warnings","-")); print("   notes",ev.notes); print("   limits",[(l.limit.channel,l.limit.basis,round(float(l.value),6),l.passed) for l in ev.compliance])
    print("   figures",{k:(round(v["mean"],6)) for k,v in ev.effluent["means"].items()} if "means" in ev.effluent else ev.effluent, ev.sludge, "%.1fs"%(time.time()-t0),flush=True)
    # any concentration whose mean is slightly negative on a healthy plant?
    if "scan" in sys.argv:
        bad=[]
        for u in p.units:
            for port in p.units[u].output_ports:
                try:
                    s=sol.stream(f"{u}.{port}"); m=s.model; C=np.asarray(s.C); Q=np.asarray(s.Q)
                    if Q.sum()<=0: continue
                    mean=(Q[:,None]*C).sum(0)/Q.sum()
                    for i,sp in enumerate(m.species):
                        if mean[i]<-1e-6: bad.append((f"{u}.{port}",sp,float(f"{mean[i]:.2g}")))
                except Exception as e: pass
        print("   negative means",bad[:12])
a1=aquakin.load_model("asm1"); a2=aquakin.load_model("asm2d")
p=build_bsm1(a1); p.add_influent("feed",load_bsm1_influent("dry",a1)) if not p.influents else None
L=(Limit("effluent","TSS",30.),Limit("effluent","SNH",4.,basis="percentile",q=95.),Limit("effluent","TN",18.,period=1.),Limit("effluent","SO",.05,basis="max"),Limit("effluent","COD",100.,basis="time_above"))
sol=p.solve((0,14.),t_eval=jnp.linspace(7,14,337)); out("bsm1 dry",p,sol,lim=L)
from aquakin.plant import build_a2o
try:
    from aquakin.plant import a2o_influent
    q=build_a2o(a2); q.add_influent("feed",a2o_influent(a2)) if not q.influents else None
    s=q.solve((0,30.),t_eval=jnp.linspace(0,30,61)); out("a2o",q,s,lim=(Limit("effluent","TSS",30.),Limit("effluent","SPO4",1.),Limit("effluent","TP",2.,basis="load")))
except Exception as e: print("a2o",type(e).__name__,str(e)[:300])
