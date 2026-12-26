import warnings; warnings.filterwarnings("ignore")
from plant_lib import *
from aquakin.plant import InfluentExpression
import time
for over in ({},dict(muA=0.64,bA=0.15)):
  for n in (1,3):
    p,s,sol,r=design_case(5000.,15000.,20.,9.0,n_aer=n,over=over)
    c={k:float(v) for k,v in zip(model.species,p.influents["feed"].C[0])} if hasattr(p,"influents") else None
    w="(1+0.2*sin(2*pi*t-0.5))/(1+0.03*cos(0.5))"
    p.remove_influent("feed")
    p.add_influent("feed",InfluentExpression(model,Q="14500*(1+0.3*sin(2*pi*t))",T=282.15,composition={k:(v if k in("SALK",) else f"{v}*{w}") for k,v in c.items() if v>0}),to="anoxic.feed")
    par=params(p,**over); t=time.time()
    d=p.solve(t_span=(0.,40.),t_eval=jnp.linspace(30.,40.,241),y0=s.state,params=par,)
    ev=p.evaluate(d); e=d.stream("effluent"); nh=np.array(e.C_named("SNH")); q=np.array(e.Q)
    print(n,over,"steady",r["SNH"],"diurnal fw mean",(nh*q).sum()/q.sum(),"max",nh.max(),"TN",ev.effluent["TN"]["mean"]+1,"alk min",50*np.array(e.C_named("SALK")).min(),"t",time.time()-t,flush=True)
