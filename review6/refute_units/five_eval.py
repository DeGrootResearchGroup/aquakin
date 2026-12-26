"""Finding 5: evaluate's effluent COD of an SBR at coarse saves against three routes: the solve's own integrals (balance=True), a fine grid by hand on the decant,
and the COD balance: effluent COD = COD in - oxygen used - change held is not needed since the tiny model conserves COD: out = in - change held (closed)."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
m=aquakin.load_model("asm1")
W=np.array([1. if x in("SI","SS","XI","XS","XB_H","XB_A","XP") else 0. for x in m.species])
def build(st,kw=None):
    ph=[SBRPhase("fill",.05,feed=True),SBRPhase("react",.1,kla=120.),SBRPhase("settle",.04,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.01)]
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,feed_flow=None,decant_flow=375/.05,settling=st,feed="continuous",initial_fraction=.55,conditions={"T":293.15}))
    p.add_influent("in",InfluentExpression(m,Q=1500.,composition=dict(SS=60.,XS=150.,XI=40.,SNH=30.,SALK=7.,SI=30.,XB_H=20.,XB_A=1.)),to="s.feed")
    p.effluent_endpoint="s.effluent"; p.register_stream("effluent","s.effluent"); return p
T=1.0
which=sys.argv[1]
st={"i30":InterfaceSettling(v_settle=30.,area=200.),"i200":InterfaceSettling(v_settle=200.,area=200.),"lay":LayeredSettling(n_layers=6,v_settle=200.,area=200.),"doc":InterfaceSettling(v_settle=400.,area=200.)}[which]
p=build(st); g=np.linspace(0,T,20001)
s=p.solve((0.,T),t_eval=jnp.asarray(g)); e=p.stream(s,"effluent"); q=np.asarray(e.Q); on=q>0; cod=np.asarray(e.C)@W
# hand: simple mean over the decant points of each cycle (constant flow, equal spacing)
print(which,"hand mean COD during decant",cod[on].mean(), "profile over 1st decant",cod[on][:: max(1,on.sum()//32)][:9].round(1))
for n in (25,49,97,193,2001):
    r=p.evaluate(p.solve((0.,T),t_eval=jnp.linspace(0,T,n))); c=r.effluent
    print(f"  saves every {T*1440/(n-1):.1f} min: COD {c['COD']['mean']:.1f} TSS {c['TSS']['mean']:.1f}",[x for x in r.notes if 'sav' in x or 'phase' in x])
s=p.solve((0.,T),t_eval=jnp.linspace(0,T,25),balance=True); b=p.mass_balance(s); print("  integrated beside the solve, hourly saves:"); print(b.summary())
