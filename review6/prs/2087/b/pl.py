"""Every place a repeating expression can sit. RIGHT: exact integration of the linear tank on a 6e6-point grid."""
from c import *
from scipy.special import erf
m=tiny()
def lin(a,b,T,t0=0.,n=6_000_000,A0=0.):
    h=(T-t0)/n; s=t0+(np.arange(n)+.5)*h; av=np.broadcast_to(a(s),s.shape); I=np.cumsum(av)*h; return float(np.sum(np.broadcast_to(b(s),s.shape)*np.exp(-(I[-1]-I+av*h/2)))*h+A0*np.exp(-I[-1]))
pu=lambda s,on=.02,P=1.,sh=0.:step(on*P-np.mod(s-sh,P)); X="step(0.02-mod(t-0.3,1))"; S=lambda s:pu(s,.02,1.,.3)
def go(lab,f,w,tol=3e-3):
    try: P,span,k,i=f()
    except Exception as e: print(TREE,lab,"BUILD",type(e).__name__,str(e)[:250]); return
    r,st,dt=run(P,span,**k); rep(lab,r if isinstance(r,str) else float(r[-1,i]),w(),st,dt,tol)
feed=lambda P,to="a.in",**k:P.add_influent("feed",InfluentExpression(m,**({"time_unit":"d"}|k)),to=to)
def flow():
    P=tank(m); feed(P,Q=f"100+2000*{X}",composition={"A":f"50*{X}"}); return P,(0.,20.35),{},0
go("influent flow and composition",flow,lambda:lin(lambda s:1+20*S(s)+.1,lambda s:(1+20*S(s))*50*S(s),20.35))
def inh():
    P=tank(m); feed(P,Q=500./24,composition={"A":"100*step(0.48-mod(t-7.2,24))"},time_unit="h"); return P,(0.,20.35),{},0
go("feed written in hours on a day plant",inh,lambda:lin(lambda s:5.1,lambda s:5*100*S(s),20.35))
def onh():
    P=tank(m,unit="h"); feed(P,Q=500.,composition={"A":f"100*{X}"}); return P,(0.,20.35*24),{},0
go("feed written in days on an hour plant",onh,lambda:lin(lambda s:5.1,lambda s:5*100*S(s),20.35))
def ons():
    P=tank(m,unit="s"); feed(P,Q=500./86400,composition={"A":"100*step(1728-mod(t-25920,86400))"},time_unit="s"); return P,(0.,20.35*86400),{},0
go("clock in seconds",ons,lambda:lin(lambda s:5.1,lambda s:5*100*S(s),20.35))
def spl():
    P=Plant("w",time_unit="d"); P.add_unit(SetpointSplitter("s",m,{"x":f"500*{X}"},remainder_port="r")); P.add_unit(CSTRUnit("a",m,volume=100.,input_port_names=["in","b"],conditions={"T":293.15})); P.connect("s.x","a.in")
    P.add_influent("feed",InfluentSeries.constant(m,{"A":100.},Q=1000.),to="s"); P.add_influent("w",InfluentSeries.constant(m,{},Q=100.),to="a.b"); return P,(0.,20.35),{},0
go("splitter pump",spl,lambda:lin(lambda s:1.1+5*S(s),lambda s:500*S(s),20.35)); splP=spl()[0]
def spec():
    P=Plant.from_spec(splP.to_spec()); return P,(0.,20.35),{},0
go("splitter pump, plant from its own spec",spec,lambda:lin(lambda s:1.1+5*S(s),lambda s:500*S(s),20.35))
def law(ctl,**k):
    def f():
        P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal="k",do_sat=10.,species="A"))); P.add_unit(ExpressionController("c",signal_name="k",law=ctl,**k))
        P.add_influent("w",InfluentSeries.constant(m,{},Q=500.),to="a.in"); return P,(0.,20.35),{},0
    return f
go("aeration law",law(f"100*{X}"),lambda:lin(lambda s:5.1+100*S(s),lambda s:1000*S(s),20.35))
go("aeration law, constants",law("K*step(on*P-mod(t-t0,P))",constants=dict(K=100.,on=.02,P=1.,t0=.3)),lambda:lin(lambda s:5.1+100*S(s),lambda s:1000*S(s),20.35))
go("aeration law with a measurement in the same step",law("100*step(0.02 - mod(t-0.3,1) - 0*[A])",model=m),lambda:lin(lambda s:5.1+100*S(s),lambda s:1000*S(s),20.35))
go("aeration law: cycle times a measured step",law(f"100*{X}*step(50-[A])",model=m),lambda:lin(lambda s:5.1+100*S(s),lambda s:1000*S(s),20.35))
def dose():
    P=Plant("w",time_unit="d"); rg=Reagent.from_species(m,A=1000.); P.add_unit(ExpressionController("c",signal_name="q",law=f"50*{X}")); P.add_unit(DosingUnit("d",rg,flow_signal="q")); P.add_unit(CSTRUnit("a",m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); P.connect("d.out","a.in")
    P.add_influent("w",InfluentSeries.constant(m,{},Q=500.),to="d.in"); return P,(0.,20.35),{},0
go("dosing by a signal",dose,lambda:lin(lambda s:5.1+.5*S(s),lambda s:500*S(s),20.35))
P=tank(m); feed(P,Q=500.,composition={"A":f"100*{X}"}); w=lambda T,t0=0.:lin(lambda s:5.1,lambda s:500*S(s),T,t0)
for lab,span,k in (("ends on a switch (off)",(0.,20.32),{}),("ends on a switch (on)",(0.,20.3),{}),("begins on a switch (on)",(.3,20.35),{}),("begins on a switch (off)",(.32,20.35),{}),
    ("event at a switch",(0.,20.35),dict(events=[Event(at_times=[5.3,20.3,20.32],apply=lambda t,y,p:y)])),("event off a switch",(0.,20.35),dict(events=[Event(at_times=[5.31,20.1],apply=lambda t,y,p:y)])),
    ("state event",(0.,20.35),dict(events=[Event(cond_fn=lambda t,y,p:y[0]-5.,direction=1,apply=lambda t,y,p:y)])),("coloured",(0.,20.35),dict(integrator=IC(colored_jacobian=True))),("persistent",(0.,20.35),dict(integrator=IC(persistent_newton=True))),("time_unit h",(0.,20.35*24),dict(time_unit="h")),("balance",(0.,20.35),dict(balance=True)),("dtmax",(0.,20.35),dict(integrator=IC(dtmax=.05)))):
    r,st,dt=run(P,span,**k); T=span[1]/(24 if "unit" in lab else 1); 
    rep("tank: "+lab,r if isinstance(r,str) else float(r[-1,0]),w(T,span[0]),st,dt)
for o in ({},{"integrator":IC(order=5)},{"forward_fast":True}):
    te=np.array([0.,.3,.32,1.3,1.32,5.3,5.31,5.32,5.5,20.3,20.32,20.35]); r,st,dt=run(P,(0.,20.35),te,**o)
    e=max(abs(float(a)-w(t))/1. for a,t in zip(r[1:,0],te[1:])); print(TREE,"saves on switches",list(o),"worst abs err",f"{e:.1e}","of peak",f"{r[:,0].max():.3g}",st,flush=True)
gm=AxialGeometry(length=100.,n_cells=20); co=SpatialConditions.uniform(1,T=293.15)
for u,ex,T in (("d",f"100*{X}",20.35),("h","100*step(0.48-mod(t-7.2,24))",20.35*24)):
    R=DispersedFlowReactor(m,co,gm,2000.,dispersion=5000.); f=lambda ex:(lambda s:float(np.asarray(s.C)[-1,0]))(R.solve(jnp.zeros(2),(0.,T),jnp.array([0.,T]),inlet={"A":ex},time_unit=u))
    a=f(ex); n=20.3 if u=="d" else 20.3*24; b=f(f"100*(step(t-{n})-step(t-{n+(.02 if u=='d' else .48)}))"); rep(f"dispersed inlet clock {u} (RIGHT: the last pulse alone)",a,b,None,0)
