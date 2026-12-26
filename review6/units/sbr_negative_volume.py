"""An SBR whose real inflow is below what it decants: the tank's volume goes negative with no error or warning.
(a) feed='storage', inflow 900 m3/d, cycle 0.25 d (225 m3/cycle in), decant 280 m3/cycle; (b) feed='continuous' behind a mixer (an influent directly on
the feed port IS refused). RIGHT: a tank cannot hold < 0 m3, and at V=0 the decant is limited to what is there, so the effluent volume over the run
<= initial tank + initial storage + inflow (conservation of water)."""
from common import *
m=tiny(2.,.5)
def run(feed,T=5.):
    ph=[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,mixed=True),SBRPhase("settle",.04,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.01)]
    kw=dict(feed_flow=280/.05,storage_volume=300.) if feed=="storage" else dict(feed_flow=None)
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=280/.05,settling=InterfaceSettling(v_settle=60.,area=200.),feed=feed,initial_fraction=.5,conditions={"T":293.15},**kw))
    inf=InfluentExpression(m,Q=900.,composition={"A":100.,"X":200.})
    if feed=="storage": p.add_influent("in",inf,to="s.feed")
    else:
        p.add_unit(MixerUnit("mx",["a"],m)); p.connect("mx.out","s.feed"); p.add_influent("in",inf,to="mx.a")
    g=jnp.linspace(0,T,int(T*4000)+1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=p.solve((0.,T),t_eval=g)
        except Exception as e: print(feed,"T",T,type(e).__name__,str(e)[:100]); return
    y=np.asarray(s.state); V=y[:,5]; e=p.stream(s,"s.effluent")
    v0=500+(150 if feed=="storage" else 0)
    neg=np.asarray(g)[V<0]
    print(feed,"T",T,"warnings",[str(x.message)[:90] for x in w],"\n  GOT min V",V.min(),"first negative at t=",neg[0] if len(neg) else None,"RIGHT >=0","| effluent volume GOT",np.trapezoid(np.asarray(e.Q),g),"RIGHT <=",v0+900*T,"| effluent A range",np.asarray(e.C)[:,0].min(),np.asarray(e.C)[:,0].max(), "check()",p.check().ok)
for T in(2.2,2.24,5.): run("storage",T)
for T in(2.2,2.24,2.49,5.): run("continuous",T)
