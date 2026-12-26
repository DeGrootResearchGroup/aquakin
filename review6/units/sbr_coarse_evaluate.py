"""plant.evaluate of one asm1 SBR saved hourly / every 15 min, over whole cycles: effluent COD.
RIGHT: the effluent COD the solve itself integrates (solve(balance=True) -> mass_balance outflow through the effluent port), and a fine grid by hand.
#1902's fragment says coarse saves no longer throw the averages off; the points added at the switches leave one trapezoid across each decant."""
from common import *
m=aquakin.load_model("asm1")
def run(v,st=None):
    ph=[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,kla=120.),SBRPhase("settle",.04,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.01)]
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,feed_flow=None,decant_flow=375/.05,settling=st or InterfaceSettling(v_settle=v,area=200.),feed="continuous",initial_fraction=.55,conditions={"T":293.15}))
    p.add_influent("in",InfluentExpression(m,Q=1500.,composition=dict(SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,SI=30.,XB_H=20.,XB_A=1.)),to="s.feed")
    p.effluent_endpoint="s.effluent"; p.register_stream("effluent","s.effluent"); T=2.0-1e-9*0
    g=jnp.linspace(0,T,20001); s=p.solve((0.,T),t_eval=g); e=p.stream(s,"effluent"); Q=np.asarray(e.Q)
    cod=np.asarray(e.C)@np.array([1. if x in("SI","SS","XI","XS","XB_H","XB_A","XP") else 0. for x in m.species]); right=np.trapezoid(Q*cod,g)/np.trapezoid(Q,g)
    for n,l in((49,"hourly"),(193,"15 min"),(2001,"1.4 min")):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); r=p.evaluate(p.solve((0.,T),t_eval=jnp.linspace(0,T,n)))
        c=r.effluent["COD"]; print(type(p.units["s"].settling).__name__,f"v_settle {v}: {l}: GOT COD {c['mean']:.1f}, TSS {r.effluent['TSS']['mean']:.1f}  RIGHT COD {right:.1f}; notes",[x for x in r.notes if 'sav' in x or 'phase' in x])
import sys
run(30.)
if len(sys.argv)>1: run(60.);run(200.)
run(200.,LayeredSettling(n_layers=6,v_settle=200.,area=200.))
