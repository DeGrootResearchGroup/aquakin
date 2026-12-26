from h import *
A=aquakin.load_model("asm1")
with item("CSV reactor"):
    m=aquakin.load_model("asm1"); r=aquakin.BatchReactor(m,m.default_conditions()); s=r.solve(m.default_concentrations(),t_span=(0.,1.),t_eval=jnp.linspace(0,1,3)); print("  ",s.to_csv().splitlines()[0][:120]); print("  index",s.to_dataframe().index.name, list(s.to_dataframe().columns)[:3])
with item("CSV stream"):
    f=InfluentSeries.constant(A,Q=100.,SNH=30.); p=Plant("x",time_unit="d"); p.add_unit(CSTRUnit("tank",A,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("feed",f,to="tank.in")
    s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3)); x=s.stream("tank.out")
    print("  stream csv",x.to_csv().splitlines()[0][:150]); print("  df",x.to_dataframe().index.name,list(x.to_dataframe().columns)[:4]); print("  unit csv",s.to_csv(unit="tank").splitlines()[0][:100])
    f=InfluentSeries.constant(A,Q=100.,T=288.15,SNH=30.);p.influents["feed"]=f
    p=Plant("x2",time_unit="d"); p.add_unit(CSTRUnit("tank",A,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("feed",f,to="tank.in")
    s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,3)); x=s.stream("tank.out"); print("  with T:",x.to_csv().splitlines()[0][:150]); print("  df",list(x.to_dataframe().columns)[:4])
    import pandas as pd,io; d=pd.read_csv(io.StringIO(x.to_csv())); 
    for c in("t","Q"): 
        try: d[c]; print("  read",c,"ok")
        except KeyError as e: print("  KeyError",e)
def two(): 
    p=Plant("w",time_unit="d")
    for n in("t1","t2"): p.add_unit(CSTRUnit(n,A,volume=100.,input_port_names=["in"],conditions={"T":293.15}))
    p.add_influent("feed",InfluentSeries.constant(A,Q=100.,SNH=30.),to="t1.in"); return p
with item("wiring fan-out"):
    p=two(); p.add_unit(CSTRUnit("t3",A,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("t1.out","t2.in"); p.connect("t1.out","t3.in")
    if OLD: (D/"fan.yaml").unlink(missing_ok=True); p.to_spec(D/"fan.yaml")
    s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,2)); print("  Q t2,t3",float(s.stream("t2.out").Q[-1]),float(s.stream("t3.out").Q[-1]))
with item("wiring fan-out saved"): Plant.from_spec(D/"fan.yaml"); print("  opened")
with item("two feeds one port"):
    p=two(); p.add_influent("feed2",InfluentSeries.constant(A,Q=50.,SNH=30.),to="t2.in"); p.connect("t1.out","t2.in")
    if OLD: (D/"dup.yaml").unlink(missing_ok=True); p.to_spec(D/"dup.yaml")
    s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,2)); print("  Q t2",float(s.stream("t2.out").Q[-1]))
with item("two feeds saved"): Plant.from_spec(D/"dup.yaml"); print("  opened")
with item("T in degC feed"): InfluentSeries.constant(A,Q=100.,T=15.,SNH=30.); print("  ok constant")
with item("T in degC series"): InfluentSeries(t=jnp.array([0.,1.]),Q=jnp.ones(2),C=jnp.zeros((2,A.n_species)),model=A,T=jnp.full(2,15.)); print("  ok series")
with item("undeclared condition"): CSTRUnit("t",A,volume=1.,input_port_names=["in"],conditions={"T":293.15,"pH":7.}); print("  ok")
with item("read at other params"):
    p=two(); p.connect("t1.out","t2.in"); q=p.default_parameters(); i=0; q2=q.at[p.parameter_index("asm1.muA")].set(.3) if hasattr(p,"parameter_index") else q*1.01
    s=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,2),params=q2); p.stream(s,"t2.out",q); print("  ok")
with item("read other plant"):
    p2=two(); p2.connect("t1.out","t2.in"); p2.stream(s,"t2.out",q2); print("  ok")
with item("unit edited after solve"):
    p=two(); p.connect("t1.out","t2.in"); a=p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,2)).C_named("t1","SNH")[-1]; p.units["t1"].volume=1000.; print("  ",float(a),float(p.solve(t_span=(0.,1.),t_eval=jnp.linspace(0,1,2)).C_named("t1","SNH")[-1]))
m=aquakin.load_model("asm1"); r=aquakin.BatchReactor(m,m.default_conditions()); C0=m.concentrations({"SNH":30.,"SO":8.,"XB_A":50.})
t=np.linspace(0.02,.2,8); y=np.asarray(r.solve(C0,t_span=(0.,.2),t_eval=jnp.asarray(t)).C_named("SNH"))+np.array([.3,-.2,.1,-.4,.2,.3,-.1,-.2])
def fit(**k):
    c=aquakin.calibrate(r,C0,jnp.asarray(y),jnp.asarray(t),["muA"],observed_species=["SNH"],**k)
    print("  ",c.params_named,c.params_named_std)
P=aquakin.PriorConfig
with item("sigma+mse"): fit(sigma=.3,loss="mse",priors=None)
with item("sigma estimate"): fit(sigma="estimate",loss="nll",priors=None,laplace=True)
with item("1-D sigma"): fit(sigma=jnp.asarray([.1]*4+[1.]*4),loss="nll",priors=None,laplace=True)
with item("repeated t_eval"): aquakin.solve_with_events(r,C0,t_span=(0.,1.),t_eval=jnp.array([0.,.5,.5,1.]),events=[]); print("  ok")
