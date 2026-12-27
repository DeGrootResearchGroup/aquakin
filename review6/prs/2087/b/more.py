"""Measured laws, temperature, SBR, constants changed after compiling, steady solvers with a repeating input, step recovery, asm1 for a year."""
from c import *
m=tiny(); from numpy import mod
src=open("pl.py").read(); exec(src[src.index("def lin("):src.index("def flow():")])
def law(ctl,**k):
    def f():
        P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal="k",do_sat=10.,species="A"))); P.add_unit(ExpressionController("c",signal_name="k",law=ctl,model=m,**k)); P.connect("a.out","c.measured")
        P.add_influent("w",InfluentSeries.constant(m,{},Q=500.),to="a.in"); return P,(0.,20.35),{},0
    return f
R=lambda:lin(lambda s:5.1+100*S(s),lambda s:1000*S(s),20.35)
go("law: measurement inside the same step",law("100*step(0.02 - mod(t-0.3,1) - 0*[A])"),R)
go("law: cycle times a measured step",law(f"100*{X}*step(50-[A])"),R)
# a step whose two periods agree when compiled and not in the run, and the reverse
for d0,run_ in (((1.,1.),(1.,1.5)),((1.,1.5),(1.,1.)),((0.,1.),(1.,1.))):
    P=tank(m); feed(P,Q=500.,composition={"A":"100*step(mod(t,P)+mod(t,Q)-1.96)"},constants={"P":d0[0],"Q":d0[1]}); v=P.default_parameters(); q=v.at[P.parameter_index("feed.P")].set(run_[0]).at[P.parameter_index("feed.Q")].set(run_[1])
    T=30.01 if run_==(1.,1.) else 30.; r,st,dt=run(P,(0.,T),params=q); rep(f"two mods, compiled {d0}, run {run_}",r if isinstance(r,str) else float(r[-1,0]),conv("100*step(mod(t,P)+mod(t,Q)-1.96)",0,T,5.1,5.,n=2000000,P=run_[0],Q=run_[1]) if True else 0,st,dt)
# temperature by an expression (heat balance)
a=load_model("asm1")
P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",a,volume=100.,input_port_names=["in"],conditions={"T":293.15}))
P.add_influent("feed",InfluentExpression(a,Q=500.,composition={"SI":30.},T=f"283.15+20*{X}",time_unit="d"),to="a.in")
try:
    P.set_temperature_model(HeatBalanceTemperature()); s=P.solve((0.,20.35),t_eval=jnp.array([0.,20.35]),y0=P.initial_state()); y=np.asarray(s.state)[-1]; print(TREE,"heat balance: temperature states",[float(z) for z in y if 280<z<305],"RIGHT",283.15+lin(lambda s:5.,lambda s:100*S(s),20.35),"plus the start's remainder e^-100")
except Exception as e: print(TREE,"heat balance",type(e).__name__,str(e)[:200])
# steady solvers with a repeating input
P=tank(m); feed(P,Q=500.,composition={"A":f"100*{X}"})
for n,f in (("steady_state t=0",lambda:P.steady_state(y0=y0(P))),("steady_state t=0.31",lambda:P.steady_state(y0=y0(P),influent_time=.31)),("run_to_steady_state",lambda:P.run_to_steady_state(y0=y0(P)))):
    STEPS.clear(); t=time.time()
    try:
        with warnings.catch_warnings(record=True) as w: warnings.simplefilter("always"); r=f(); jax.effects_barrier()
        print(TREE,n,np.asarray(r.state),"conv",bool(r.converged),STEPS,f"{time.time()-t:.0f}s",[str(x.message)[:150] for x in w][:2],flush=True)
    except Exception as e: print(TREE,n,type(e).__name__,str(e)[:300],f"{time.time()-t:.0f}s",flush=True)
# asm1, aerated in cycles
F=dict(SI=30.,SS=60.,XS=100.,SNH=30.,XB_H=30.,XB_A=.5,SALK=7.)
for pd,on,T in (("1/24",.5,100.),("1/144",.5,100.),("1/144",.1,20.)):
    P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal="k",do_sat=8.))); P.add_unit(ExpressionController("c",signal_name="k",law=f"100*step({on}*{pd}-mod(t,{pd}))"))
    P.add_influent("feed",a.influent(F,Q=1000.),to="a.in"); 
    for o in ({},dict(forward_fast=True)):
        t=time.time(); STEPS.clear()
        try: r=np.asarray(P.solve((0.,T),t_eval=jnp.linspace(T-1,T,97),**o).state); jax.effects_barrier(); print(TREE,"asm1 cycle",pd,on,T,list(o),"mean SNH SNO XB_A",[round(float(r[:,a.species_index[k]].mean()),4) for k in("SNH","SNO","XB_A")],STEPS[-1:],f"{time.time()-t:.0f}s",flush=True)
        except Exception as e: print(TREE,"asm1 cycle",pd,on,T,list(o),type(e).__name__,str(e)[:90],f"{time.time()-t:.0f}s",flush=True)
