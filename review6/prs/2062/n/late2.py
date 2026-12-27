exec(open("2062/n/h.py").read())
def P(o=0.): 
    p=Plant("p",time_unit="d"); p.add_unit(dataclasses.replace(mk("r"),cycle_origin=o)); p.add_influent("f",InfluentSeries.constant(m,Q=500.,**feed(m)),to="r.in"); return p
for a,o,T in ((1000.,0.,1.),(1000.,1000.,1.),(0.,1000.,1.),(100000.,0.,1.)):
    p=P(o); R=ev(p,p.solve((a,a+T),t_eval=jnp.linspace(a,a+T,3),balance=True,rtol=1e-8)).carbon.direct_n2o
    for n in (21,41,81,577): s=p.solve((a,a+T),t_eval=jnp.linspace(a,a+T,n)); ln(f"start {a:.0f} origin {o:.0f}, {n} saves",ev(p,s),R)
