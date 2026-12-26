from levels import *
import dataclasses
FWD=aquakin.DifferentiationConfig(mode="forward",method="through_solve")
def case(tag,T,wrt,temp=False,**kw):
    try:
        p=build(size_parameters=True,**kw) if not temp else build(size_parameters=True,temp=True,T=295.,**kw)
        q=p.default_parameters(); idx=[p.parameter_index(w) for w in wrt]; y0=p.initial_state()
        if temp: y0=y0.at[-1].set(280.)
        kws=dict(y0=y0,t_eval=jnp.array([0.,T]),rtol=1e-9,atol=1e-10,integrator=aquakin.IntegratorConfig(max_steps=100000))
        f=lambda x,**k:p.solve((0.,T),params=q.at[jnp.array(idx)].set(x),**kws,**k).state[-1]
        x=q[jnp.array(idx)]; J=np.array([(f(x.at[i].set(x[i]*(1+1e-5)))-f(x.at[i].set(x[i]*(1-1e-5))))/(2e-5*x[i]) for i in range(len(wrt))]).T
        R=np.asarray(jax.jacrev(f)(x))
        try: F=np.array([np.asarray(jax.jvp(lambda z:f(z,diff=FWD),(x,),(jnp.eye(len(wrt))[i],))[1]) for i in range(len(wrt))]).T
        except Exception as e: F=np.full_like(R,np.nan); print("   fwd",type(e).__name__,str(e)[:100])
        e=lambda A:np.max(np.abs(A-J)/(np.abs(J).max()+1e-12))
        print(f"{tag:26s} V row FD {J[2].round(5)} rev {R[2].round(5)} fwd {F[2].round(5)}  worst rel err rev {e(R):.1e} fwd {e(F):.1e}",flush=True)
        s=p.steady_state(); SS=np.asarray(p.steady_state_sensitivity(q,output_fn=lambda y:y,wrt=wrt,state=s.state)) ; print(f"      steady V {float(s.state[2]):.4f} dV/dp {SS[2].round(5)}",flush=True)
    except Exception as e: print(tag,"ERR",type(e).__name__,str(e)[:200],flush=True)
VQ=["store.volume","store.output_flow"]
case("filled rel 5",30.,VQ,output_flow=5.); case("still filling",2.,VQ,output_flow=5.); case("in the band",3.98,VQ,output_flow=5.)
case("spilled from above",30.,VQ,output_flow=5.,initial_fraction=1.); case("spilling",.05,VQ,output_flow=5.,initial_fraction=1.)
case("empty rest",20.,VQ,output_flow=40.); case("near empty fill",.05,VQ,output_flow=40.,initial_fraction=.05); case("unfed rest",20.,VQ,Q=0.,output_flow=40.)
case("level ctl",20.,["store.volume","store.level_setpoint","store.level_gain"],level_setpoint=20.,level_gain=2.,output_flow_bias=10.)
case("T filled",30.,VQ,temp=True,output_flow=5.); case("T draining",.5,VQ,temp=True,output_flow=40.); case("T spilled",30.,VQ,temp=True,output_flow=5.,initial_fraction=1.)
