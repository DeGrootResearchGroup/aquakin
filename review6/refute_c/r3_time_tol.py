"""Time events and samples in a short run (native seconds). Right: superposition of decays after each dose, by hand."""
from m import *
def right(t,doses,k): return np.exp(-k*t)+sum(np.where(d<t,np.exp(-k*(t-d)),0) for d in doses)
def run(span,d,te,k,order=3,t0=0.,unit="1/s",**kw):
    r=aq.BatchReactor(mk(k,unit),aq.SpatialConditions(fields={}),settings=aq.SolverSettings(rtol=1e-9,integrator=aq.IntegratorConfig(order=order)))
    return T(lambda:r.solve(Y,(t0,t0+span),jnp.asarray(te)+t0,events=[aq.Event(at_times=[x+t0 for x in d],apply=lambda t,y,p:y.at[0].add(1.))],**kw))
for span in (1.,1e-6,1e-7,2e-8,5e-9,1e-9):
    k=2/span; d=[.03*span,.6*span]; te=np.array([.1,.7,1.])*span
    for o in (3,5):
        s=run(span,d,te,k,o); print(f"span {span:g} s order {o}:",s if isinstance(s,str) else (np.round(np.asarray(s.C[:,0]),5),[round(t/span,4) for t,_ in s.events_log]),"right",np.round(right(te,d,k),5))
# a sample just after a dose, model in hours / days, sizes a user meets
for unit,span,dt,lab in (("1/s",1e-3,5e-10,"1 ms run, sample 0.5 ns after pulse"),("1/s",1e-6,5e-10,"1 us run, 0.5 ns after"),("1/d",1.,1e-10,"1 d run, 9 us after"),("1/d",1000.,5e-7,"1000 d run, 0.04 s after")):
    s=run(span,[.5*span],[.5*span+dt,span],.1/span,unit=unit); print(lab,"got",float(s.C[0,0]),"right",right(.5*span+dt,[.5*span],.1/span), "relative gap dt/span",dt/span)
# the documented unit conversion: a run of 1e-8 s asked of a per-day model
s=run(1.,[.5],[.4,1.],.1,t0=0.); print("scaled ok",np.asarray(s.C[:,0]))
