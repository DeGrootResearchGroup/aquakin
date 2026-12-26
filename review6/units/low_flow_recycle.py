"""CSTR -> clarifier -> waste/RAS split -> CSTR, with an influent that stops at night (below the waste flow).
RIGHT: water in = water out (all volumes fixed) at every instant, and tracer conservation, by hand from the boundary streams."""
from common import *
m=tiny(k=0.0,kh=0.0)
def run(cl,order,Q):
    p=Plant("p",time_unit="d")
    p.add_unit(CSTRUnit("tank",m,500.,["in","ras"],conditions={"T":293.15}))
    if cl=="ideal": p.add_unit(IdealClarifier("cl",m,underflow_Q=1000.,capture_efficiency=.99,particulate_species=["X","XI"]))
    else: p.add_unit(TakacsClarifier("cl",m,area=200.,height=4.,underflow_Q=1000.,particulate_species=["X","XI"],tss_factors={"X":.75,"XI":.75},soluble_holdup=True))
    p.add_unit(SetpointSplitter("sp",m,{"waste":50.},"ras") if order else SetpointSplitter("sp",m,{"ras":950.},"waste"))
    p.connect("tank.out","cl.inlet");p.connect("cl.underflow","sp.in");p.connect("sp.ras","tank.ras")
    p.add_influent("in",InfluentExpression(m,Q=Q,composition={"A":100.,"X":200.}),to="tank.in")
    t=np.unique(np.concatenate([np.linspace(0,2,4001),np.arange(1,8)*.25-1e-8,np.arange(1,8)*.25+1e-8]))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); s=p.solve((0.,2.),t_eval=jnp.asarray(t))
    qi=np.asarray(p.influents["in"].at(0.0).Q) if False else np.array([float(p.influents["in"].at(x).Q) for x in t[::200]])
    o=p.stream(s,"cl.overflow");w1=p.stream(s,"sp.waste");r=p.stream(s,"sp.ras");tk=p.stream(s,"tank.out")
    Qo=np.asarray(o.Q)+np.asarray(w1.Q)
    print(cl,order,Q,[str(x.message)[:80] for x in w])
    print("  t",t[::400]);print("  Qin",qi[::2]);print("  GOT Qout",Qo[::400],"RIGHT=Qin");print("  ras",np.asarray(r.Q)[::400],"tank",np.asarray(tk.Q)[::400])
    print(p.mass_balance(s).summary().splitlines()[2])
Q="2000*(1-step(t-0.25)+step(t-0.5)-step(t-0.75)+step(t-1)-step(t-1.25)+step(t-1.5)-step(t-1.75))"
run("ideal",1,Q+"+20");run("tak",1,Q+"+20");run("ideal",1,Q);run("ideal",0,Q);run("tak",1,Q);run("ideal",1,Q+"+100")
