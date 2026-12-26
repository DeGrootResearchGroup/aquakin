import aquakin, jax, jax.numpy as jnp, numpy as np, time, sys, traceback, json, warnings
from pathlib import Path
print(aquakin.__file__)
S="/tmp/claude-0/s/258095737608/scratchpad/pr/main"
m=aquakin.load_model_from_file(S+"/examples/ozone_demand.yaml")
r=aquakin.BatchReactor(m,m.default_conditions())
C0=m.concentrations({"O3":50.,"D":15.,"M":1000.})
E=lambda t,u=None,c=C0:aquakin.Experiment(c,np.asarray(t,float),sigma=1.0,observed_species=["O3"],time_unit=u)
fp=["fast.k1","slow.k2"]
L=np.linspace
cases={
"narrow":(E(L(5,900,8)),dict(time_bounds=(1,900),min_spacing=5.)),
"wide":(E(L(5,900,8)),dict(time_bounds=(1,1800),min_spacing=5.,initial_bounds={"O3":(20,150)})),
"nobounds":(E(L(5,900,6)),{}),
"min":(E(L(.1,15,6),"min"),dict(time_bounds=(0,30),min_spacing=.1)),
"h":(E(L(.01,.25,6),"h"),dict(time_bounds=(0,.5),min_spacing=.002)),
"d":(E(L(.0002,.01,6),"d"),dict(time_bounds=(0,.02))),
"start_late":(E(L(100,900,5)),dict(time_bounds=(60,1200),min_spacing=30.)),
"touch":(E([60,90,120,150,180]),dict(time_bounds=(60,180),min_spacing=30.)),
"nearlytouch":(E([60,90,120,150,181]),dict(time_bounds=(60,181),min_spacing=30.)),
"conc_only":(E(L(5,900,6)),dict(optimize_times=False,initial_bounds={"O3":(20,150),"D":(5,40)})),
"many":(E(L(5,900,40)),dict(time_bounds=(1,1800),min_spacing=5.)),
"two":(E([20,600]),dict(time_bounds=(0,3600))),
"twoexp":([E(L(5,900,4)),E(L(5,600,3),None,m.concentrations({"O3":100.,"D":15.,"M":1000.}))],dict(time_bounds=(1,1800),min_spacing=5.,initial_bounds={(1,"O3"):(20,150)})),
"one+base":(E([300.]),dict(time_bounds=(0,3600),base=[E([10.,60.])])),
"huge":(E(L(5,900,6)),dict(time_bounds=(0,1e6),min_spacing=1.)),
"dup":(E([5,5,900,900]),dict(time_bounds=(0,1800))),
"unordered":(E([900,5,300]),dict(time_bounds=(0,1800))),
"outside":(E([5,300,2000]),dict(time_bounds=(0,1800))),
"tooclose":(E([5,6,300]),dict(time_bounds=(0,1800),min_spacing=5.)),
"noroom":(E([5,60,120]),dict(time_bounds=(0,120),min_spacing=70.)),
"maxiter2":(E(L(5,900,8)),dict(time_bounds=(1,900),min_spacing=5.,max_iter=2)),
}
crits=sys.argv[1].split(","); names=sys.argv[2].split(",") if len(sys.argv)>2 else list(cases)
for n in names:
  for c in crits:
    e,k=cases[n]; t0=time.time()
    try:
        q=aquakin.optimize_experiment(r,e,fp,criterion=c,**k)
        ts=[np.round(np.asarray(x.t_obs),4).tolist() for x in q.experiments]
        for x in q.experiments:
            tt=np.asarray(x.t_obs); 
            if k.get("optimize_times",True) and "time_bounds" in k:
                lo,hi=k["time_bounds"]; assert tt[0]>=lo-1e-9*hi and tt[-1]<=hi*(1+1e-9),(tt[0],tt[-1])
                assert np.all(np.diff(tt)>=k.get("min_spacing",0)*(1-1e-9)),np.diff(tt)
        # independently re-score
        exps=(k.get("base")or[])+q.experiments
        F=aquakin.fisher_information(r,exps,fp)
        v=aquakin.design_criterion(np.asarray(F.fim if hasattr(F,'fim') else F.F),c) if hasattr(F,'fim') or hasattr(F,'F') else None
        better=(q.value>=q.initial_value) if c in("D","E") else q.value<=q.initial_value
        print(f"{n:12}{c:11}{q.initial_value:.6g} -> {q.value:.7g} rescore {v} ok={q.success} it={q.n_iter} {'WORSE' if not better else ''} {time.time()-t0:.1f}s {str(ts)[:170]} {[round(float(x.C0[0]),1) for x in q.experiments]}",flush=True)
    except Exception as ex: print(f"{n:12}{c:11}ERR {type(ex).__name__}: {str(ex)[:150]} {time.time()-t0:.1f}s",flush=True)
