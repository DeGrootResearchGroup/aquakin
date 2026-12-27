"""asm1 tank aerated in cycles: where does the step budget end, and is base right where the branch is refused? RIGHT: the branch with a larger budget at rtol 1e-7."""
from c import *
a=load_model("asm1"); F=dict(SI=30.,SS=60.,XS=100.,SNH=30.,XB_H=30.,XB_A=.5,SALK=7.)
P=Plant("w",time_unit="d"); P.add_unit(CSTRUnit("a",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal="k",do_sat=8.))); P.add_unit(ExpressionController("c",signal_name="k",law="K*step(on*P-mod(t,P))",constants=dict(K=100.,on=.5,P=1/24)))
P.add_influent("feed",a.influent(F,Q=1000.),to="a.in"); v=P.default_parameters(); ix=jnp.array([P.parameter_index("c."+n) for n in("K","on","P")])
def go(K,on,p,T,**o):
    t=time.time(); STEPS.clear(); 
    try: r=np.asarray(P.solve((0.,T),t_eval=jnp.linspace(T-1,T,97),params=v.at[ix].set(jnp.array([K,on,p])),**o).state); jax.effects_barrier(); z=[round(float(r[:,a.species_index[k]].mean()),3) for k in("SNH","SNO","XB_A")]
    except Exception as e: z=type(e).__name__
    print(TREE,f"kLa {K} on {on} period 1/{1/p:.0f} d, {T} d",{k:(x if not isinstance(x,IC) else x.max_steps) for k,x in o.items()},"mean SNH SNO XB_A",z,STEPS[-1:],f"{time.time()-t:.0f}s",flush=True)
for c in ((100.,.5,1/24,20.),(100.,.5,1/24,40.),(100.,.5,1/24,60.),(10.,.5,1/24,60.),(100.,.1,1/144,20.),(100.,.1,1/144,60.),(20.,.5,1/144,20.),(20.,.5,1/144,60.),(100.,.5,1/6,100.)):
    go(*c)
    if TREE=="cs" and c[1:]in((.1,1/144,20.),(.1,1/144,60.),(.5,1/144,20.),(.5,1/144,60.)): go(*c,integrator=IC(max_steps=3_000_000))
