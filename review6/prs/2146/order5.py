from levels import *
import dataclasses
FWD=aquakin.DifferentiationConfig(mode="forward",method="through_solve"); C=aquakin.IntegratorConfig
for nm,ic in (("default",C(max_steps=50000)),("order 5",C(order=5,max_steps=50000))):
    for tag,T,k in (("fills",30.,dict(output_flow=5.)),("above",30.,dict(output_flow=5.,initial_fraction=1.)),("empties",20.,dict(output_flow=40.)),("ctl",20.,dict(level_setpoint=44.75,level_gain=2.,output_flow_bias=10.))):
        for heat in (0,1):
            try:
                p=build(size_parameters=True,temp=bool(heat),T=295.,**k); q=p.default_parameters(); i=p.parameter_index("store.volume"); f=lambda v,**kk:p.solve((0.,T),params=q.at[i].set(v),t_eval=jnp.array([0.,T]),rtol=1e-7,atol=1e-8,integrator=ic,**kk).state[-1]
                J=(np.asarray(f(50.005))-np.asarray(f(49.995)))/.01; print(nm,tag,"heat" if heat else "","state",np.asarray(f(50.)).round(5),"FD",J.round(4),"rev",np.asarray(jax.jacrev(f)(50.)).round(4),"fwd",np.asarray(jax.jvp(lambda v:f(v,diff=FWD),(50.,),(1.,))[1]).round(4),flush=True)
            except Exception as e: print(nm,tag,heat,type(e).__name__,str(e)[:160],flush=True)
p=build(size_parameters=True,output_flow=5.)
for m in ("solve_sensitivity",):
    try: r=p.solve_sensitivity(p.default_parameters(),t_span=(0.,30.),t_eval=jnp.array([0.,30.]),wrt=["store.volume","store.output_flow"]); print("solve_sensitivity",{k:np.asarray(v).shape for k,v in vars(r).items() if hasattr(v,"shape")}, np.asarray(getattr(r,"sensitivity",getattr(r,"S",0)))[-1])
    except Exception as e: print(m,type(e).__name__,str(e)[:300])
