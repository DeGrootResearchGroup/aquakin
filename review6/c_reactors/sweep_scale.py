"""Same dimensionless problem at concentration scale s (k -> k/s): default tolerances, answers / s must agree."""
from common import *
m=fx("second_order_decay"); cond=m.default_conditions()
te=jnp.array([1.,5.,10.,20.,40.])
def runs(s):
    p=jnp.array([0.5/s]); o={}
    o["batch"]=lambda st:BatchReactor(m,cond,settings=st).solve(jnp.array([s,0.]),(0.,40.),te,params=p).C
    o["batch dose at t0, C0=0"]=lambda st:BatchReactor(m,cond,settings=st).solve(jnp.zeros(2),(0.,40.),te,params=p,events=[Event(at_times=[0.],apply=lambda t,y,q:y.at[0].add(s))]).C
    o["batch dose at t=2, C0=0"]=lambda st:BatchReactor(m,cond,settings=st).solve(jnp.zeros(2),(0.,40.),te,params=p,events=[Event(at_times=[2.],apply=lambda t,y,q:y.at[0].add(s))]).C
    o["tanks"]=lambda st:TanksInSeries(m,cond,4,8.,inlet={"A":s},settings=st).solve(jnp.zeros(2),(0.,40.),te,params=p).C
    o["tanks pulse"]=lambda st:TanksInSeries(m,cond,4,8.,inlet={"A":f"{s}*(step(t-3)-step(t-6))"},settings=st).solve(jnp.zeros(2),(0.,40.),te,params=p).C
    o["disp"]=lambda st:DispersedFlowReactor(m,cond,AxialGeometry(8.,20),1.,dispersion_number=.1,inlet={"A":s},settings=st).solve(jnp.zeros(2),(0.,40.),te,params=p).C
    o["biofilm"]=lambda st:BiofilmReactor(m,cond,n_layers=4,thickness=1e-3,area_per_volume=300.,diffusivity=2e-2,boundary_layer=1e-4,feed=jnp.array([s,0.]),dilution_rate=2e4,settings=st).solve(jnp.array([s,0.]),(0.,40.),te,params=p).C
    return o
ref={k:np.asarray(f(SolverSettings(rtol=1e-10,atol=1e-14))) for k,f in runs(1.).items()}
for s in (1.,1e-3,1e-5,1e-7):
    print(f"scale {s:g}",{k:f"{np.abs(np.asarray(f(SolverSettings()))/s-ref[k]).max()/ref[k].max():.1e}" for k,f in runs(s).items()},flush=True)
