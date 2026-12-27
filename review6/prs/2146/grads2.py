"""Derivatives of the final state (A,B,V[,T]) in volume, release settings, start volume, start A: reverse, forward, FD on one plant. RIGHT: central differences at rtol 1e-9."""
from levels import *
import sys,dataclasses
FWD=aquakin.DifferentiationConfig(mode="forward",method="through_solve")
def go(tag,T,names,heat=False,Q=10.,osc=0.,**kw):
    t0=time.time(); Qf=(lambda t:Q*(1+osc*np.sin(t/2))) if osc else Q
    p=build(size_parameters=True,temp=heat,T=295.,Q=Qf,**kw); q=p.default_parameters(); y0=p.initial_state(); y0=y0.at[-1].set(280.) if heat else y0
    par=[n for n in names if n not in("V0","A0")]; ip=jnp.array([p.parameter_index("store."+n) for n in par]); x0=jnp.concatenate([q[ip],y0[2:3],y0[0:1]]); names=par+["V0","A0"]; k=len(par)
    def f(x,rt=1e-9,**kk): return p.solve((0.,T),params=q.at[ip].set(x[:k]),y0=y0.at[2].set(x[k]).at[0].set(x[k+1]),t_eval=jnp.linspace(0,T,3),rtol=rt,atol=rt*.1,integrator=aquakin.IntegratorConfig(max_steps=50000),**kk).state[-1]
    J=np.array([(np.asarray(f(x0.at[i].multiply(1+1e-4)))-np.asarray(f(x0.at[i].multiply(1-1e-4))))/(2e-4*x0[i]) for i in range(len(names))]); out=[]
    for nm,g in (("rev 1e-6",lambda:np.asarray(jax.jacrev(lambda x:f(x,1e-6))(x0)).T),("rev 1e-9",lambda:np.asarray(jax.jacrev(f)(x0)).T),("fwd 1e-6",lambda:np.array([np.asarray(jax.jvp(lambda x:f(x,1e-6,diff=FWD),(x0,),(jnp.eye(len(names))[i],))[1]) for i in range(len(names))]))):
        try: A=g()
        except Exception as e: out.append(f"{nm} {type(e).__name__} {str(e)[:120]}"); continue
        yy=np.abs(np.asarray(f(x0)))+1e-9; W=np.abs(np.asarray(x0))[:,None]/yy[None]; E=np.abs(A-J)*W; i=np.unravel_index(E.argmax(),E.shape); out.append(f"{nm}: {E.max():.1e}"+("" if E.max()<2e-3 else f" ({names[i[0]]}->{'ABVT'[i[1]]} got {A[i]:.5g} right {J[i]:.5g})"))
    print(f"{('heat ' if heat else '')+tag:34s}",f"V_end {float(f(x0)[2]):.4f}"," | ".join(out),f"[{time.time()-t0:.0f}s]",flush=True)
N=["volume","output_flow"]; L=["volume","level_setpoint","level_gain"]
for heat in ([False,True] if len(sys.argv)<2 else [sys.argv[1]=="heat"]):
    go("rests at full",30.,N,heat,output_flow=5.); go("rests at full, closed",30.,["volume"],heat,output_flow=0.); go("spills to full, rests",30.,N,heat,output_flow=5.,initial_fraction=1.)
    go("starts exactly at full",30.,N,heat,output_flow=5.,initial_fraction=.9)
    go("still spilling",.05,N,heat,output_flow=5.,initial_fraction=1.); go("in the band",3.98,N,heat,output_flow=5.); go("empties, rests",20.,N,heat,output_flow=40.)
    go("level ctl .895",20.,L,heat,level_setpoint=44.75,level_gain=2.,output_flow_bias=10.); go("level ctl at full 45",20.,L,heat,level_setpoint=45.,level_gain=2.,output_flow_bias=10.); go("level ctl, fills",20.,L,heat,level_setpoint=46.,level_gain=2.,output_flow_bias=5.)
    go("varying feed at full",30.,N,heat,osc=.4,output_flow=5.); go("passes full, drains, refills",30.,N,heat,osc=.95,output_flow=9.)
