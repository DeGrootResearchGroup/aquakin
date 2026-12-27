exec(open("2062/n/h.py").read()); exec(open("2062/n/cure.py").read())
# whole cycles late on the clock, feed constant: same SBR, start 0 / 100 / 1000 d
p=Plant("p",time_unit="d"); p.add_unit(mk("r")); p.add_influent("f",InfluentSeries.constant(m,Q=500.,**feed(m)),to="r.in")
for a in (0.,100.,1000.):
    R=ev(p,p.solve((a,a+1),t_eval=jnp.linspace(a,a+1,3),balance=True,rtol=1e-8)).carbon.direct_n2o
    s=p.solve((a,a+1),t_eval=jnp.linspace(a,a+1,21))
    for nm,f in (("as is",OLDN),("cure, window tolerance",curef("window")),("cure, split's own offset",curef("clock"))): nn._rests_on_spacing=f; ln(f"start {a:.0f} d, 72 min, {nm}",ev(p,s),R)
