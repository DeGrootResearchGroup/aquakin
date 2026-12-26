"""SBR in three feed modes, events with and without direction, compiled vs live vs hand values; two compiled plants sharing units; edits of the SBR."""
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression
from aquakin.integrate.events import Event
print(aquakin.__file__); M=tiny(); 
def mk(feed="batch",vs=2.,remix=1.,dec=10.,phases=None,Q=None):
    ph=phases or [SBRPhase("fill",5.,feed=True),SBRPhase("react",10.,mixed=True,aerated=False) if False else SBRPhase("react",10.,mixed=True),SBRPhase("settle",5.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
    ph=[SBRPhase(p.name,p.duration/27.,feed=p.feed,mixed=p.mixed,settle=p.settle,decant=p.decant) for p in ph]
    kw=dict(batch=dict(feed_flow=270.),continuous=dict(feed_flow=None),storage=dict(feed_flow=270.,storage_volume=60.))[feed]
    u=SBRUnit("sbr",M,ph,full_volume=100.,decant_flow=dec*27,settling=InterfaceSettling(v_settle=vs*27,area=10.,remix_rate=27.*remix),particulate_species=["X","XI"],initial_fraction=.5,conditions={"T":293.15},feed=feed,**kw)
    p=Plant("s",time_unit="d"); p.add_unit(u)
    q=Q or ("270*(1-step(mod(t,1)-%r))"%(5/27) if feed=="batch" else 50.)
    p.add_influent("f",InfluentExpression(M,Q=q,composition={"A":100.,"X":50.,"XI":20.}),to=f"sbr.{u.input_ports[0]}"); p.effluent_endpoint="sbr."+u.output_ports[0]; return p
te=jnp.linspace(0,3.,28)
def num(p,**k):
    s=p.solve((0.,3.),t_eval=te,**k); z=p.stream(s,p.effluent_endpoint); b=p.mass_balance(s,components=("COD",))["COD"]
    o=[np.asarray(s.state).ravel(),np.asarray(z.Q),np.asarray(z.C).ravel(),np.array([b.inflow,b.outflow,b.accumulation])]
    return np.concatenate(o)
rel=lambda a,b:"shape" if a.shape!=b.shape else float(np.max(np.abs(a-b))/np.max(np.abs(a)))
def tr(n,f):
    try: r=f()
    except Exception as e: r=f"RAISES {type(e).__name__}: {str(e)[:250]}"
    print(n,r,flush=True)
for fd in("batch","continuous","storage"):
    def go():
        p=mk(fd); c=p.compile(); b=num(p); a=num(c); p.units["sbr"].settling.v_settle=5.4; p.units["sbr"].decant_flow=290.
        return dict(compiled_live=rel(b,a),after=rel(b,num(c)),live_fresh=rel(num(mk(fd,vs=.2,dec=290/27)),num(p)),recompiled=rel(num(p),num(p.compile())),moved=rel(b,num(p)))
    tr(fd,go)
# events: no-direction event on tank with a reset that leaves the monitored quantity (#1979)
def one(V=100.):
    p=Plant("e",time_unit="d"); p.add_unit(CSTRUnit(name="a",model=M,volume=V,input_port_names=["in"],conditions={"T":293.15}))
    p.add_influent("f",InfluentExpression(M,Q="20*(1+sin(6.283185307179586*t))",composition={"A":100.,"XI":5.}),to="a.in"); return p
def ev(p,d=0):
    n=[]
    e=Event(cond_fn=lambda t,y,a:y[0]-30.,direction=d,apply=lambda t,y,a:y.at[4].add(10.))
    s=p.solve((0.,3.),t_eval=te,events=[e]); return np.asarray(s.state),len(s.events_log), s
def go():
    p=one(); c=p.compile(); a,n,_=ev(p); b,m,s=ev(c); p.units["a"].volume=60.; b2,m2,_=ev(c); w,k,_=ev(one(60.)); r,k2,_=ev(p)
    # independent count of crossings from a dense solve (dose of SI does not act on A)
    d=np.asarray(one().solve((0.,3.),t_eval=jnp.linspace(0,3,3001)).state)[:,0]-30.
    return rel(a,b),n,m,"dense crossings",int(np.sum(np.diff(np.sign(d))!=0)),"after edit",rel(a,b2),m2,"live-fresh",rel(w,r),k,k2,[x[:2] if isinstance(x,tuple) else x for x in s.events_log][:3]
tr("events",go)
# shared unit objects between two plants, both compiled, one clock differs
u=mk().units["sbr"]
def on(cl):
    F={"d":1.,"h":24.}[cl]; p=Plant(cl,time_unit=cl); t=CSTRUnit; p.add_unit(sh); p.add_influent("f",InfluentExpression(M,Q=f"{20/F}",composition={"A":100.,"X":50.}),to="a.in"); return p,F
sh=CSTRUnit(name="a",model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15})
def go():
    (d,_),(h,_)=on("d"),on("h"); cd,ch=d.compile(),h.compile(); f=lambda p,F:float(np.asarray(p.solve((0.,F)).state)[-1,0])
    v=[f(cd,1.),f(ch,24.),f(cd,1.),f(d,1.),f(h,24.),f(d,1.)]; sh.volume=50.; return v,[f(cd,1.),f(ch,24.)],[f(d,1.),f(h,24.),f(d.compile(),1.),f(h.compile(),24.)]
tr("two plants one unit",go)
