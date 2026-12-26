"""An SBR that takes in more than it decants, fed through its holding volume or by another unit (a primary clarifier, a mixer).
RIGHT: V <= full_volume = 1000 m3. An influent wired straight to the same tank IS refused ('overfills'). V expected without a limit: by hand, 500 + (in-out)*t."""
from common import *
m=tiny(2.,.5)
def run(feed,direct=False,T=5.):
    ph=[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,mixed=True),SBRPhase("settle",.04,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.01)]
    kw=dict(feed_flow=400/.05,storage_volume=300.) if feed=="storage" else dict(feed_flow=None)
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=280/.05,settling=InterfaceSettling(v_settle=60.,area=200.),feed=feed,initial_fraction=.5,conditions={"T":293.15},**kw))
    inf=InfluentExpression(m,Q=1500.,composition={"A":100.,"X":200.})
    if feed=="storage" or direct: p.add_influent("in",inf,to="s.feed")
    else: p.add_unit(MixerUnit("mx",["a"],m)); p.connect("mx.out","s.feed"); p.add_influent("in",inf,to="mx.a")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=p.solve((0.,T),t_eval=jnp.linspace(0,T,2001))
        except Exception as e: print(feed,direct,type(e).__name__,str(e)[:120]); return
    V=np.asarray(s.state)[:,5]; print(feed,"direct" if direct else"","GOT max V",V.max(),"RIGHT <= 1000 ; warnings",[str(x.message)[:90] for x in w],"check ok",p.check().ok)
run("continuous",True);run("continuous");run("storage")
