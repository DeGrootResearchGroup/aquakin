import sys; sys.argv.append("x") if len(sys.argv)<2 else None
exec(open("2062/d.py").read().split("def ks(d,s)")[0].split("def ed()")[0])
def G(w=None): return EvaluationSettings(grid_factor=.4,window=w)
def mk(name,full=1000.,flow=2500.,cyc=.25,offset=0.,k=1.,kla=240.,strip=S1,inp="in"):
    # phases on the plant's clock: k clock units per day
    c=cyc*k; kw={"offset":offset*k} if offset else {}
    return SBRUnit(name,m,[SBRPhase("fill",.2*c,feed=True),SBRPhase("a",.4*c,kla=kla/k),SBRPhase("settle",.2*c,settle=True),SBRPhase("decant",.2*c,decant=True)],full_volume=full,feed_flow=flow/k,decant_flow=flow/k,settling=InterfaceSettling(v_settle=200./k,area=200.),initial_fraction=.5,conditions=Cc,feed="storage",storage_volume=600.,input_port=inp,oxygen_species=ox(m),aeration=SBRAeration(stripped=strip),**kw)
def fd(p,to,Q=500.,nm="f",osc=.3):
    tt=np.linspace(0,6,601); C=np.tile(np.asarray(m.concentrations(feed(m),base="zero")),(601,1))
    p.add_influent(nm,InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(Q*(1+osc*np.sin(2*np.pi*tt))),C=jnp.asarray(C),model=m),to=to)
def ev(p,s,w=None): return evaluate_plant(p,s,settings=G(w))
def note(e): return any("approximate" in x for x in e.notes)
def oth(e): return [x for x in e.notes if ("arbon" in x or "N2O" in x) and "approximate" not in x]
def ln(tag,e,R): 
    g=e.carbon.direct_n2o; er=None if g is None or not R else g/R-1
    print(f"{tag:46s} GOT {g if g is None else round(g,6)} RIGHT {R:.6f} err {er if er is None else format(er,'+.2%')} note {note(e)} {oth(e)}",flush=True)
