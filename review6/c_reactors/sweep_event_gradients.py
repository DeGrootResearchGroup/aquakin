"""d(solution at t_eval)/d(k, dose, A0, frac) through time events, every AD route, vs finite differences of the closed form."""
from common import *
from scipy.linalg import expm
m=fx("two_rate_decay") if False else fx("simple_model")
te=np.array([0.,3.,5.,5.0001,7.,10.,12.])
# events: t=0 dose d; t=5: y0 -> f*y0 + d*k ; t=10: decant halves y, adds t*0.1 to B
def exact(q):
    k,d,A0,f=q; out=[]; y=np.array([A0,0.]); t=0.
    def adv(y,dt): a=y[0]*np.exp(-k*dt); return np.array([a,y[1]+y[0]-a])
    res={5.:lambda y:np.array([f*y[0]+d*k,y[1]]),10.:lambda y:np.array([y[0]/2,y[1]*.5+1.0])}
    ev=[5.,10.,1e9]; out=[]
    out.append(y); y=y+np.array([d,0]); 
    i=0
    for tt in te[1:]:
        while ev[i]<tt: y=adv(y,ev[i]-t); t=ev[i]; y=res[ev[i]](y); i+=1
        out.append(adv(y,tt-t))
    return np.array(out)
q0=np.array([0.1,0.7,1.0,0.3])
J=np.stack([(exact(q0+h)-exact(q0-h))/2e-6 for h in np.eye(4)*1e-6],-1)
def sol(r,q,tu=None,fac=1.,te=te):
    k,d,A0,f=q
    ev=[Event(at_times=[0.],apply=lambda t,y,p:y.at[0].add(d)),
        Event(at_times=[5./fac],apply=lambda t,y,p:y.at[0].set(f*y[0]+d*p[0])),
        Event(at_times=[10./fac],apply=lambda t,y,p:(y*.5).at[1].add(0.1*t*fac))]
    return r.solve(jnp.array([A0,0.]),(0.,12./fac),None if te is None else jnp.asarray(te)/fac,params=jnp.array([k]),events=ev,time_unit=tu)
q=jnp.asarray(q0)
for order in (3,5):
  for pn in (False,True):
    I=IntegratorConfig(order=order,persistent_newton=pn)
    R=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-10,integrator=I))
    F=BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-10,integrator=I,diff=DifferentiationConfig(mode="forward",method="through_solve")))
    s=sol(R,q); print(order,pn,"value",np.abs(s.C-exact(q0)).max(),"log",s.events_log)
    print("  rev",np.abs(jax.jacrev(lambda q:sol(R,q).C)(q)-J).max(),"fwd",np.abs(jax.jacfwd(lambda q:sol(F,q).C)(q)-J).max(),
     "rev min",np.abs(jax.jacrev(lambda q:sol(R,q,"min",60.).C)(q)-J).max(),
     "jit rev",np.abs(jax.jit(jax.jacrev(lambda q:sol(R,q).C))(q)-J).max(),
     "vmap",np.abs(jax.vmap(lambda q:sol(R,q).C)(jnp.stack([q,q*1.1]))-np.stack([exact(q0),exact(q0*1.1)])).max(),
     "end",np.abs(jax.jacrev(lambda q:sol(R,q,te=None).C[0])(q)-J[-1]).max())
    # wrt t_eval
    g=jax.jacrev(lambda t:sol(R,q,te=t).C[4,0])(jnp.asarray(te)); print("  dC/dt_eval",g, -0.1*exact(q0)[4,0])
r=BatchReactor(m,m.default_conditions())
print("state event grad:",tryit(lambda:jax.grad(lambda k:r.solve(jnp.array([1.,0.]),(0.,30.),params=jnp.array([k]),events=[Event(cond_fn=lambda t,y,p:y[0]-.5,direction=-1,apply=lambda t,y,p:y.at[0].add(1.))]).C[-1,0])(0.1)))
print("state event, dose closure:",tryit(lambda:jax.grad(lambda d:r.solve(jnp.array([1.,0.]),(0.,30.),events=[Event(cond_fn=lambda t,y,p:y[0]-.5,direction=-1,apply=lambda t,y,p:y.at[0].add(d))]).C[-1,0])(1.)))
print("state event, dose closure, terminal:",tryit(lambda:jax.grad(lambda d:r.solve(jnp.array([1.,0.]),(0.,30.),events=[Event(cond_fn=lambda t,y,p:y[0]-.5,direction=-1,terminal=True,apply=lambda t,y,p:y.at[0].add(d))]).C[-1,0])(1.)))
print("event time grad:",tryit(lambda:jax.grad(lambda d:r.solve(jnp.array([1.,0.]),(0.,30.),events=[Event(at_times=[d],apply=lambda t,y,p:y.at[0].add(1.))]).C[-1,0])(5.)))
print("t_span grad:",tryit(lambda:jax.grad(lambda d:r.solve(jnp.array([1.,0.]),(0.,d)).C[-1,0])(5.)))
print("threshold param traced concrete C0:",tryit(lambda:jax.grad(lambda c:r.solve(jnp.array([1.,0.]),(0.,30.),events=[Event(cond_fn=lambda t,y,p:y[0]-c,direction=-1,apply=lambda t,y,p:y.at[0].add(1.))]).C[-1,0])(.5)))
