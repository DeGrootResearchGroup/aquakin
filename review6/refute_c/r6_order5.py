"""order=5 with a state event. Right: P=x at ln(1/x)/k; then dose +1; compare the time error AND the end state with rtol, beside the
end-state error of a plain solve, of a time event at the exact time, and with a grid."""
from m import *
k=.1; m=mk(k); x=.3; tr=np.log(1/x)/k; E=tr+7.; ex=(x+1)*np.exp(-k*7.); NC=aq.SpatialConditions(fields={})
for o in (3,5):
  for rt in (1e-4,1e-6,1e-8,1e-10):
    r=aq.BatchReactor(m,NC,settings=aq.SolverSettings(rtol=rt,integrator=aq.IntegratorConfig(order=o))); dose=lambda t,y,p:y.at[0].add(1.)
    s=r.solve(Y,(0.,E),events=[aq.Event(cond_fn=lambda t,y,p:y[0]-x,direction=-1,apply=dose)]); g=r.solve(Y,(0.,E),jnp.linspace(0,E,12),events=[aq.Event(cond_fn=lambda t,y,p:y[0]-x,direction=-1,apply=dose)])
    u=r.solve(Y,(0.,E),events=[aq.Event(at_times=[tr],apply=dose)]); st=r.solve(Y,(0.,E),events=[aq.Event(cond_fn=lambda t,y,p:y[0]-x,direction=-1,terminal=True)])
    # state consistency: mass P+W must be 1, and P at the logged time against exp(-k t)
    te=st.events_log[0][0]; e=lambda q:abs(float(q.C[-1,0])/ex-1)/rt
    print(f"order {o} rtol {rt:g}: end error / rtol: state event {e(s):.3g}, with grid {e(g):.3g}, time event {e(u):.3g}; event time off {te-tr:.2e} (={k*abs(te-tr)/rt:.3g} rtol in P); true P at logged time {np.exp(-k*te):.10f} reported {float(st.C[-1,0]):.10f}")
