exec(open("2062/n/h.py").read())
def cs(n,V=500.,inp="in",**a): return CSTRUnit(n,m,V,[inp],aeration=Aeration(species=ox(m),stripped=S1,**a),conditions=Cc)
def go(tag,p,T,ns,w=None):
    R=ev(p,p.solve((0,T),t_eval=jnp.linspace(0,T,int(T*24)+1),balance=True,rtol=1e-8),w).carbon.direct_n2o
    F=ev(p,p.solve((0,T),t_eval=jnp.linspace(0,T,int(T*2880)+1),rtol=1e-8),w).carbon.direct_n2o; print("==",tag,"integral",R,"30 s saves",F)
    for n in ns: ln(f"{tag} {T*1440/n:.0f} min",ev(p,p.solve((0,T),t_eval=jnp.linspace(0,T,n+1)),w),R)
# timed kLa: on half the time, period 2 h
p=Plant("p",time_unit="d"); p.add_unit(ExpressionController("timer",signal_name="k",law="240*step(sin(2*pi*12*t))")); p.add_unit(cs("r",kla_signal="k")); fd(p,"r.in",Q=1000.); go("timed kLa 2 h",p,2.,(12,24,36,48,72,96,192,576))
# storm: flow x3 for 6 h at day 1.0-1.25 in a 4 d run
p=Plant("p",time_unit="d"); p.add_unit(cs("r",do_setpoint=2.)); tt=np.r_[0,1.,1.01,1.25,1.26,4.]; q=np.r_[1000.,1000,4000,4000,1000,1000]; c=np.tile(np.asarray(m.concentrations(feed(m),base="zero")),(6,1)); p.add_influent("f",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(q),C=jnp.asarray(c),model=m),to="r.in"); go("storm",p,4.,(4,8,16,48,96))
# opposite tanks: SBRs in antiphase (half a cycle apart), and one tank aerated while the other is not (timed, antiphase)
p=Plant("p",time_unit="d"); p.add_unit(mk("r")); p.add_unit(dataclasses.replace(mk("q"),cycle_origin=.125)); fd(p,"r.in"); fd(p,"q.in",nm="g"); go("antiphase SBRs",p,2.,(24,32,40,80,96,160,192,320))
p=Plant("p",time_unit="d")
for i,s in (("a",""),("b","-")): p.add_unit(ExpressionController("t"+i,signal_name="k"+i,law=f"240*step({s}sin(2*pi*12*t))")); p.add_unit(cs(i,kla_signal="k"+i)); fd(p,i+".in",Q=1000.,nm="f"+i)
go("antiphase timed tanks",p,2.,(12,24,36,48,96,192))
