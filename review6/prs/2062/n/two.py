exec(open("2062/n/h.py").read()); part=sys.argv[2]
def cs(name,V=500.,kla=120.,port="in",strip=S1,do=None): return CSTRUnit(name,m,V,[port],aeration=Aeration(species=ox(m),stripped=strip,**({"do_setpoint":do} if do else {"kla":kla})),conditions=Cc)
def run(tag,p,T=2.,grids=(9,25,49,97,193,769),w=None,k=1.):
    b=p.solve((0,T*k),t_eval=jnp.linspace(0,T*k,9),balance=True,rtol=1e-8); eb=ev(p,b,w)
    R=p.solve((0,T*k),t_eval=jnp.linspace(0,T*k,int(T*3200)+1),rtol=1e-8); rr=ev(p,R,w).carbon.direct_n2o
    print("==",tag); ln("balance, 9 saves",eb,rr)
    for n in grids: s=p.solve((0,T*k),t_eval=jnp.linspace(0,T*k,n),rtol=1e-7); ln(f"{n} saves",ev(p,s,w),rr)
if "a" in part:
    p=Plant("p",time_unit="d"); p.add_unit(mk("r")); p.add_unit(cs("c")); fd(p,"r.in"); fd(p,"c.in",Q=1000.,nm="g"); run("SBR + CSTR separate feeds",p)
if "b" in part:
    p=Plant("p",time_unit="d"); p.add_unit(mk("r")); p.add_unit(dataclasses.replace(mk("q",cyc=.2,flow=2000.),cycle_origin=.03)); fd(p,"r.in"); fd(p,"q.in",nm="g"); run("two SBRs, cycles .25 and .2 offset .03",p)
if "c" in part:
    # one short burst per cycle: aeration 5 % of the cycle
    def short(o=0.): return SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("a",.0125,kla=240.),SBRPhase("wait",.0875,mixed=True),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=Cc,feed="storage",storage_volume=600.,input_port="in",oxygen_species=ox(m),aeration=SBRAeration(stripped=S1),cycle_origin=o)
    p=Plant("p",time_unit="d"); p.add_unit(short()); fd(p,"r.in"); run("short burst, cycle .25",p)
    p=Plant("p",time_unit="d"); p.add_unit(short(.0371)); fd(p,"r.in"); run("short burst, origin .0371",p)
