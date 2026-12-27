exec(open("2062/n2o.py").read())
S1={"SN2O":1.0}
m=mm; A=lambda **k:Aeration(species=ox(m),**{**dict(stripped=S1),**k}); cs=lambda a,n="r",mod=mm,V=500.:CSTRUnit(n,mod,V,["in"],aeration=a,conditions=cond(mod))
p=one(cs(A(do_setpoint=2.)),m); show("DO control",p,lambda d,s:np.interp(d,d[::40],[float(next(iter(p.signals_at(float(t),y).values()))) for t,y in zip(d[::40],s.state[::40])]),500.)
show("window .3-.8",one(cs(A(kla=120.)),m),120.,500.,window=(.3,.8))
show("uneven saves",one(cs(A(kla=120.)),m),120.,500.,te=np.unique(np.r_[0,np.geomspace(1e-3,1,120)])); show("hour clock",one(cs(A(kla=5.)),m,clock="h"),5.,500.,k=24.)
show("Aeration(species=SN2O)",one(cs(Aeration(kla=50.,species="SN2O",do_sat=0.)),m),50.,500.)
show("not stripped",one(cs(Aeration(kla=120.,species=ox(m))),m),120.,500.); show("no air, N2O model",one(cs(None),m),0.,500.); show("stripped but kla 0",one(cs(A(kla=0.)),m),0.,500.)
show("MBR",one(MBRUnit("r",m,500.,aeration=A(kla=120.),waste_flow=50.,conditions=Cc,input_port="in",particulate_species=[s for s in m.species if s[0]=="X"]),m),120.,500.)
show("IFAS",one(IFASUnit("r",m,500.,["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,aeration=A(kla=120.),conditions=Cc),m),120.,500.)
def ks(d,s): x=np.mod(d,.25); return np.where((x>=.05)&(x<.15),240.,0.)
sb=lambda:SBRUnit("r",m,[SBRPhase("fill",.05,feed=True),SBRPhase("a",.1,kla=240.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=Cc,feed="storage",storage_volume=600.,input_port="in",oxygen_species=ox(m),aeration=SBRAeration(stripped=S1))
show("SBR",one(sb(),m,Q=500.),ks,lambda s:s[:,m.n_species],n=401)
p=Plant("p",time_unit="d"); [p.add_unit(cs(A(kla=k) if k else None,f"t{i}",V=300.)) for i,k in enumerate((100.,0,60.))]; p.add_unit(cs(Aeration(kla=80.,species=ox(m)),"hold",V=200.)); p.add_unit(CSTRUnit("asm",a1,200.,["in"],aeration=Aeration(kla=50.),conditions={"T":293.15}))
q=one(cs(None,"x"),m); f=q.influents["f"]; p.add_influent("f",f,to="t0.in"); p.connect("t0","t1"); p.connect("t1","t2"); p.connect("t2","hold"); p.add_influent("g",InfluentSeries.constant(a1,Q=100.,SS=50.,SNH=20.,SALK=7.),to="asm.in")
def many():
    s=p.solve((0,1.),t_eval=jnp.linspace(0,1,201)); ev=evaluate_plant(p,s,settings=EvaluationSettings(grid_factor=.4,cost_factors=CostFactors(ghg_price=100.) if False else CostFactors(ghg_price=.1))); t=np.asarray(s.t); R=sum(tz(k*300*np.asarray(s.C_named(n,"SN2O")),t) for n,k in (("t0",100.),("t2",60.)))/1000
    # species balance over the whole: fed + made - left - stored = stripped
    return f"direct {ev.carbon.direct_n2o} RIGHT {R} total {ev.carbon.total_co2e} cost ghg {getattr(ev.cost,'ghg_cost',None)} RIGHT {ev.carbon.total_co2e*.1} notes {[x for x in ev.notes if 'N2O' in x]} mass balance N stripped {p.mass_balance(s).gas_detail}"
tr("several tanks + second model",many)
