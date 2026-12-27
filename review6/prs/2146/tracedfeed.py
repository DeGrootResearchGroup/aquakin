"""Derivatives of the final state (A,B,V[,T]) and of the time integrals of out / bypass in volume, release settings, feed and start: reverse, forward, FD. RIGHT: central differences at rtol 1e-9 (step 1e-4)."""
from levels import *
import sys
FWD=aquakin.DifferentiationConfig(mode="forward",method="through_solve")
def go(tag,T,names,heat=False,Q=10.,osc=0.,te=None,**kw):
    p=build(size_parameters=True,temp=heat,T=295.,**kw); q=p.default_parameters(); V0=kw.get("initial_fraction",.5)*50.
    ts=np.linspace(0,400,2001) if osc else np.array([0.,1e5]); shape=1+osc*np.sin(ts/2) if osc else np.ones(2); infl=p.influents["f"]
    x0=jnp.array([{"feed":Q,"start":V0}.get(n) if n in("feed","start") else float(q[p.parameter_index("store."+n)]) for n in names])
    tt=jnp.linspace(0,T,5)
    def f(x,rt=1e-9,**k):
        pp=q; y=p.initial_state(); y=y.at[-1].set(280.) if heat else y; Qs=Q
        for n,v in zip(names,x):
            if n=="feed": Qs=v
            elif n=="start": y=y.at[2].set(v)
            else: pp=pp.at[p.parameter_index("store."+n)].set(v)
        z=build(size_parameters=True,temp=heat,T=295.,**kw); s=dataclasses.replace(z.influents["f"],t=jnp.asarray(ts),Q=Qs*jnp.asarray(shape),C=jnp.tile(jnp.array([[1.,2.]]),(len(ts),1)),T=jnp.full(len(ts),295.)); z.remove_influent("f"); z.add_influent("f",s,to="store.in")
        sol=z.solve((0.,T),params=pp,y0=y,t_eval=tt,rtol=rt,atol=rt*.1,integrator=aquakin.IntegratorConfig(max_steps=50000),**k)
        return sol.state[-1]
    J=np.array([(np.asarray(f(x0.at[i].multiply(1+1e-4)))-np.asarray(f(x0.at[i].multiply(1-1e-4))))/(2e-4*x0[i]) for i in range(len(names))])
    out=[]
    for nm,g in (("rev 1e-6",lambda:np.asarray(jax.jacrev(lambda x:f(x,1e-6))(x0)).T),("rev 1e-9",lambda:np.asarray(jax.jacrev(f)(x0)).T),("fwd 1e-6",lambda:np.array([np.asarray(jax.jvp(lambda x:f(x,1e-6,diff=FWD),(x0,),(jnp.eye(len(names))[i],))[1]) for i in range(len(names))]))):
        try: A=g()
        except Exception as e: out.append(f"{nm} {type(e).__name__} {str(e)[:90]}"); continue
        sc=np.maximum(np.abs(J),1e-3*np.abs(J).max(0)+1e-6); E=np.abs(A-J)/sc; i=np.unravel_index(E.argmax(),E.shape); out.append(f"{nm}: {E.max():.1e}"+("" if E.max()<5e-3 else f" ({names[i[0]]}->{'ABVT'[i[1]]} got {A[i]:.5g} right {J[i]:.5g})"))
    print(f"{tag:34s}",f"V_end {float(f(x0)[2]):.4f}"," | ".join(out),flush=True)
import dataclasses
N=["volume","output_flow","feed","start"]; L=["volume","level_setpoint","level_gain","feed","start"]
go("in the first run: 4 at once",3.,["volume","output_flow","feed","start"],False,output_flow=5.); go("feed+volume",3.,["volume","feed"],False,output_flow=5.); go("feed alone after",3.,["feed"],False,output_flow=5.)
