"""Finding 1, smallest cases: is dy/dt=0 meaningful? Hand: nothing leaves at t=0's phase (react) so the 'steady' effluent flow is 0, while water over a
whole cycle must balance: mean effluent = feed volume per cycle / period."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
m=tiny(2.,.5)
S=lambda:InterfaceSettling(v_settle=60.,area=200.)
R=[SBRPhase("react",.1,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("fill",.05,feed=True)]
F=[R[3],R[0],R[1],R[2]]
def go(name,ph,feed,Q,kw,**ss):
    p=Plant("p",time_unit="d"); p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=200/.05,settling=S(),feed=feed,initial_fraction=.8 if ph is R else .5,conditions={"T":293.15},**dict(dict(feed_flow=None),**kw)))
    p.add_influent("in",InfluentExpression(m,Q=Q,composition={"A":100.,"X":200.}),to="s.feed"); p.register_stream("effluent","s.effluent"); p.effluent_endpoint="s.effluent"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=p.steady_state(**ss)
        except Exception as e: print(name,"raised",type(e).__name__,str(e)[:200]); return
    print(name,"converged",r.converged,r.method,"V",round(float(r.state[5]),2),"A,X",np.asarray(r.state)[[0,2]],"warn",[str(x.message)[:80] for x in w]); return p,r
bQ=lambda off:f"4000*step(mod(t,0.25)-{off}+1e-12)*(1-step(mod(t,0.25)-{off+.05}+1e-12))"
stor=dict(feed_flow=4000.,storage_volume=400.)
a=go("batch, react first",R,"batch",bQ(.2),dict(feed_flow=4000.))
go("batch, fill first",F,"batch",bQ(0.),dict(feed_flow=4000.))
go("storage, react first",R,"storage",800.,stor); go("storage, fill first",F,"storage",800.,stor)
go("storage, fill first, influent_time in react",F,"storage",800.,stor,influent_time=.1)
go("continuous react first",R,"continuous",800.,{})
if a and hasattr(a[0],"solve"):
    p,r=a; g=jnp.linspace(5.,10.,20001); s=p.solve((0.,10.),t_eval=g); e=p.stream(s,"s.effluent"); q=np.asarray(e.Q); print("cyclic: mean Q",np.trapezoid(q,g)/5,"hand 200/.25=800; flow-mean A",np.trapezoid(q*np.asarray(e.C)[:,0],g)/np.trapezoid(q,g),"V range",np.asarray(s.state)[:,5].min(),np.asarray(s.state)[:,5].max())
    try: p.run_to_steady_state()
    except Exception as e: print("run_to_steady_state:",type(e).__name__,e)
