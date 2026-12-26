exec(open("2112/kinds.py").read().split("for mn in")[0])
m=aquakin.load_model("asm1"); p=Plant("p",time_unit="d"); p.add_unit(unit("ifas",m)); p.add_influent("f",InfluentSeries.constant(m,Q=300.,**comp(m)),to="r.in"); p.register_stream("effluent","r.out")
for rtol in (None,1e-6,1e-8):
    sol=p.solve((0,5.),t_eval=jnp.linspace(0,5,201),**({} if rtol is None else dict(rtol=rtol,atol=1e-8)))
    s=np.asarray(sol.stream("effluent").C_named("SNH")); print(rtol,"mean",s.mean(),"min",s.min(),"end",s[-1])
    print({q:round(float(np.asarray(sol.stream("effluent").C_named(q)).mean()),6) for q in ("SO","SNO","SS","SND","SNH")})
