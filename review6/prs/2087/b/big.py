"""Large clocks and periods that are not round, through constants (one compile). Start state 0 or 20 g/m3 (which sets the default atol)."""
from c import *
m=tiny(); P=tank(m); x="100*step(on*P - mod(t + s, P))"
P.add_influent("feed",InfluentExpression(m,Q=500.,composition={"A":x},time_unit="d",constants={"on":.25,"P":1.,"s":0.}),to="a.in")
v=P.default_parameters(); ix={n:P.parameter_index("feed."+n) for n in("on","P","s")}
bad={}
for start in (0.,20.):
  for order in (3,5):
    for t0 in (0.,1e2,1e3,1e4,1e5,7.4e5):
        for p in (.1,1/24,.7,1.,1/3):
            for on in (.25,.1):
                span=(t0+.03*p,t0+12*p+.013); q=v.at[ix["on"]].set(on).at[ix["P"]].set(p)
                Y=y0(P).at[0].set(start); STEPS.clear()
                try:
                    r=float(P.solve(span,t_eval=jnp.array(span),y0=Y,params=q,integrator=IC(order=order)).state[-1,0]); jax.effects_barrier(); st=STEPS[-1]
                    T=span[1]; w=conv(x,span[0],T,5.1,5.,n=600000,on=on,P=p,s=0.)+start*np.exp(-5.1*(T-span[0])); o="ok" if abs(r-w)<3e-3*w+1e-6 else f"WRONG {r:.5g}/{w:.5g}"
                except Exception as e: o=type(e).__name__; st=None
                if o!="ok": print(TREE,f"start {start} order {order} t0 {t0:g} P {p:.4g} on {on}",o,st,flush=True)
                bad.setdefault((start,order,t0),[]).append(o.split()[0])
for k,o in bad.items(): print(TREE,k,{a:o.count(a) for a in set(o)})
