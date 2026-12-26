"""Many forms of one crossing (A=0.5 at ln2/k), all must give the same time."""
from common import *
m=fx("simple_model"); k=0.1; tr=np.log(2)/k
C0=jnp.array([1.0,0.0])
forms={
 "A-0.5":lambda t,y,p:y[0]-0.5,
 "log":lambda t,y,p:jnp.log(y[0]/0.5),
 "tanh50":lambda t,y,p:jnp.tanh(50*(y[0]-0.5)),
 "tanh5":lambda t,y,p:jnp.tanh(5*(y[0]-0.5)),
 "where":lambda t,y,p:jnp.where(y[0]>0.5,1.0,-1.0),
 "sign":lambda t,y,p:jnp.sign(y[0]-0.5),
 "sqrtsign":lambda t,y,p:jnp.sign(y[0]-0.5)*jnp.sqrt(jnp.abs(y[0]-0.5)),
 "cube":lambda t,y,p:(y[0]-0.5)**3,
 "cbrt":lambda t,y,p:jnp.cbrt(y[0]-0.5),
 "min":lambda t,y,p:jnp.minimum(y[0]-0.5,0.01),
 "max":lambda t,y,p:jnp.maximum(y[0]-0.5,-0.01),
 "ratio":lambda t,y,p:y[0]/y[1]-1.0 ,
 "inv":lambda t,y,p:1/y[0]-2,
 "time":lambda t,y,p:t-tr,
 "floor":lambda t,y,p:0.5-jnp.floor(t/tr),
 "small":lambda t,y,p:1e-12*(y[0]-0.5),
 "clipdead":lambda t,y,p:jnp.clip(y[0]-0.5,-0.1,0.1),
 "bool":lambda t,y,p:y[0]<0.5,
}
for order in (3,5):
  r=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-9,integrator=IntegratorConfig(order=order)))
  r6=BatchReactor(m,m.default_conditions(),settings=SolverSettings(integrator=IntegratorConfig(order=order)))
  for n,f in forms.items():
    for lab,rr in (("1e-9",r),("1e-6",r6)):
      def go():
        s=rr.solve(C0,(0.,30.),events=[Event(cond_fn=f,apply=lambda t,y,p:y.at[0].add(1.0),name="e")])
        te=s.events_log[0][0] if s.events_log else None
        # exact: after dose at tr 1.5 decays; next crossing at tr+ln3/k=17.9
        return [round(x[0]-e,8) for x,e in zip(s.events_log,[tr,tr+np.log(3)/k,tr+2*np.log(3)/k])], len(s.events_log)
      print(order,lab,n,tryit(go))
