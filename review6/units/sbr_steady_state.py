"""plant.steady_state() of a plant with an SBR (it cycles, so no steady state exists).
RIGHT: a tank of full_volume 1000 m3 can hold at most 1000 m3; the periodic solution stays in 500..1000 (volume by hand)."""
from common import *
m=tiny(2.,.5)
for feed in("continuous","storage"):
    ph=[SBRPhase("fill",.08,feed=True),SBRPhase("react",.1,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.05)]
    p=Plant("p",time_unit="d")
    kw=dict(feed_flow=None) if feed=="continuous" else dict(feed_flow=300/.08,storage_volume=400.)
    p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=297/.05,settling=InterfaceSettling(v_settle=30.,area=200.),feed=feed,initial_fraction=.5,conditions={"T":293.15},**kw))
    p.add_influent("in",InfluentExpression(m,Q=900.,composition={"A":100.,"X":200.}),to="s.feed")
    print(p.check())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=p.steady_state()
        except Exception as e: print(feed,"raised",type(e).__name__,str(e)[:300]); continue
    print(feed,"GOT V",float(r.state[5]),"RIGHT <=1000; result:",{k:(v if not hasattr(v,'shape') or getattr(v,'size',2)<2 else '...') for k,v in vars(r).items() if k not in('plant','state')}); print("  warnings",[str(x.message)[:200] for x in w])
print("--- cycle listed from the react phase, storage fed")
ph=[SBRPhase("react",.1,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True),SBRPhase("idle",.05),SBRPhase("fill",.08,feed=True)]
p=Plant("p",time_unit="d")
p.add_unit(SBRUnit("s",m,ph,full_volume=1000.,decant_flow=297/.05,settling=InterfaceSettling(v_settle=30.,area=200.),feed="storage",feed_flow=300/.08,storage_volume=400.,initial_fraction=.8,conditions={"T":293.15}))
p.add_influent("in",InfluentExpression(m,Q=900.,composition={"A":100.,"X":200.}),to="s.feed")
for nm in("steady_state","run_to_steady_state"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); 
        try: r=getattr(p,nm)()
        except Exception as e: print(nm,"raised",type(e).__name__,str(e)[:300]); continue
    ou=p.outputs_at(0.0,r.state) if hasattr(p,"outputs_at") else None
    print(nm,"GOT converged",r.converged,"V",float(r.state[5]),"A,X in tank",float(r.state[0]),float(r.state[2]),[str(x.message)[:200] for x in w])
    f=lambda k:(float(ou[k].Q),np.asarray(ou[k].C)[:3]) 
    try: print({str(k):(float(v.Q),np.asarray(v.C)[:3].round(2).tolist()) for k,v in (ou.items() if not isinstance(list(ou.values())[0],dict) else [(f"{a}.{b}",x) for a,d in ou.items() for b,x in d.items()])})
    except Exception as e: print(e)
g=jnp.linspace(18,19.98,4001); s=p.solve((0.,19.98),t_eval=g); e=p.stream(s,"s.effluent"); q=np.asarray(e.Q); print("RIGHT (cyclic, long solve): mean effluent flow",np.trapezoid(q,g)/1.98,"mean A,X",np.trapezoid(q[:,None]*np.asarray(e.C)[:,[0,2]],g,axis=0)/np.trapezoid(q,g))
