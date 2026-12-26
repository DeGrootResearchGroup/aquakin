from levels import *
def rp(rec=30.,Q=lambda t:100+0*t,**kw):
    p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit("r",m,100.,["feed","back","by"],conditions={"T":293.15})); p.add_unit(SetpointSplitter("sp",m,{"rec":rec},remainder_port="eff")); p.add_unit(StorageTank("store",m,volume=50.,**kw))
    tt=np.linspace(0,200,2001); p.add_influent("f",InfluentSeries(t=jnp.asarray(tt),Q=jnp.asarray(Q(tt)),C=jnp.asarray(np.tile((1.,0.),(len(tt),1))),model=m,T=jnp.asarray(290+3*np.sin(tt/9))),to="r.feed"); p.connect("r","sp"); p.connect("sp.rec","store"); p.connect("store.out","r.back"); p.connect("store.bypass","r.by"); return p
def rp2(**kw):  # tank in the main line, a fraction of whose release returns to it: its inflow depends on its own outflow
    p=Plant("p",time_unit="s"); p.add_unit(Mixer("mx",m,["a","b"]) if False else CSTRUnit("mx",m,5.,["a","b"],conditions={"T":293.15})); p.add_unit(StorageTank("store",m,volume=50.,**kw)); p.add_unit(FlowSplitter("fs",m,{"back":.5,"eff":.5}) if "FlowSplitter" in globals() else SetpointSplitter("fs",m,{"back":5.},remainder_port="eff"))
    p.add_influent("f",InfluentSeries(t=jnp.array([0.,1e4]),Q=jnp.array([10.,10.]),C=jnp.array([[1.,0.]]*2),model=m,T=jnp.array([290.,290.])),to="mx.a"); p.connect("mx","store"); p.connect("store.out","fs"); p.connect("fs.back","mx.b"); return p
for heat in (0,1):
  for nm,mk in (("r",rp),("line",rp2)):
    for tag,k in (("closed",dict(output_flow=0.)),("above full",dict(output_flow=5.,initial_fraction=1.)),("drain",dict(output_flow=60.)),("level .5",dict(level_setpoint=25.,level_gain=3.,output_flow_bias=20.)),("level .895",dict(level_setpoint=44.75,level_gain=3.,output_flow_bias=20.))):
        try:
            p=mk(**k); 
            if heat: p.temperature_model=HeatBalanceTemperature()
            t=np.linspace(0,60,12001); s0=time.time(); s=p.solve((0,60.),t_eval=jnp.asarray(t),rtol=1e-7,atol=1e-9); y=np.asarray(s.unit_state("store")); V=y[:,2]; I=lambda f:np.trapezoid(np.asarray(f),t)
            outs=["sp.eff"] if nm=="r" else ["fs.eff","store.bypass"]; o=[s.stream(x) for x in outs]; inf=p.influents["f"]; q=np.interp(t,inf.t,inf.Q); Ti=np.interp(t,inf.t,inf.T); rr=np.asarray(s.unit_state("r" if nm=="r" else "mx")); vv=100. if nm=="r" else 5.
            msg=f"V {V[0]:.1f}->{V[-1]:.4f} water {I(q)-sum(I(x.Q) for x in o)-(V[-1]-V[0]):.1e} mass {I(q)-sum(I(np.asarray(x.Q)*np.asarray(x.C).sum(1)) for x in o)-(V[-1]*y[-1,:2].sum()-V[0]*y[0,:2].sum())-vv*(rr[-1].sum()-rr[0].sum()):.1e}"
            if heat:
                nm2=p.temperature_model.tracked_units(p); T=np.asarray(s.state)[:,-len(nm2):]; iS,iR=nm2.index("store"),nm2.index("r" if nm=="r" else "mx"); msg+=f" heat {I(q*Ti)-sum(I(np.asarray(x.Q)*np.asarray(x.T)) for x in o)-(V[-1]*T[-1,iS]-V[0]*T[0,iS])-vv*(T[-1,iR]-T[0,iR]):.1e} of {I(q*Ti):.0f}"
            print(nm,"heat" if heat else "",tag,msg,f"[{time.time()-s0:.0f}s]",flush=True)
        except Exception as e: print(nm,heat,tag,"ERR",type(e).__name__,str(e)[:160],flush=True)
