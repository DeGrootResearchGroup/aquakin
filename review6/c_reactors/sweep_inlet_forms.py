"""Tracer mass out / mass in for many inlet expressions into a quiet basin; right = trapz of the expression on a fine grid."""
from common import *
from aquakin.core.time_expr import compile_time_expression
m=fx("simple_model"); p0=jnp.array([0.0])
ex=["step(t-50)-step(t-50.2)","exp(-((t-50)/0.2)**2)","exp(-((t-50)/2)**2)","step(mod(t,24)-20)","step(sin(t/3)-0.99)","max(0,sin(t/4)-0.98)","max(0,1-abs(t-50)/0.5)","step(1-abs(t-50))","step(t-50)*exp(-(t-50)/0.3)","step(t-50)*step(50.2-t)","floor(t/40)","step((t-50)*(50.3-t))","exp(-((mod(t,30)-15)/0.5)**2)","step(t-49.9)-2*step(t-50)+step(t-50.1)+0.0","1/(1+((t-50)/0.05)**2)","mod(floor(t/7),2)","step(floor(t/50)-1)"]
fine=np.linspace(0,120,2400001)
for e in ex:
    row=[]
    f=tryit(lambda:compile_time_expression(e,what="x")); 
    if isinstance(f,str): print(e,f); continue
    v=np.asarray(jax.vmap(f)(jnp.asarray(fine))); cum=np.trapezoid(v,fine)
    # conserved: A in = A out + A stored; k=0. single tank: dA/dt=(in-A)/tau  -> exact by convolution
    tau=6.; T=TanksInSeries(m,m.default_conditions(),1,tau,inlet={"A":e})
    te=np.array([49.,51.,55.,75.,100.,120.]); g=np.exp(fine/tau); c=np.concatenate([[0],np.cumsum((v[1:]*g[1:]+v[:-1]*g[:-1])/2*np.diff(fine))])/tau
    right=np.interp(te,fine,c)*np.exp(-te/tau)
    s=tryit(lambda:T.solve(jnp.zeros(2),(0.,120.),te,params=p0))
    got=s if isinstance(s,str) else np.asarray(s.C[:,0])
    print(f"{e:45s} max|C| right {np.abs(right).max():.4g} err {np.abs(got-right).max() if not isinstance(got,str) else got}")
