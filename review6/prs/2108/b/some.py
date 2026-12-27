exec(open("2108/b/pre.py").read()); break_(); p=tiny(); d=tiny(); q=p.default_parameters()
L=lambda P,i:(lambda w:jax.grad(lambda x:w*end(P,i)(x))(q))
W=jnp.array([0.,1.,0.,2.]); D=np.stack([L(d,DEN)(w) for w in W]); r,w,n=rec(lambda:jax.jit(jax.vmap(L(p,COL)))(W)); print("vmap, members 1 and 3 miss:",err(r,D),"warnings",n,[x[60:130] for x in w]); print(np.asarray(r)[:,0])
from aquakin.integrate.design import optimize_design
def des(P,i): return optimize_design(lambda x:(end(P,i)(q.at[0].set(x[0]*1e-3))-20.)**2,[(1.,100.)],x0=[30.],constraint_tol=1e-4)
r,w,n=rec(lambda:des(p,COL)); print("optimize_design",r if isinstance(r,Exception) else (r.x,des(d,DEN).x),n)
# float: state of NaN: params that make the solve fail
r,w,n=rec(lambda:jax.grad(end(p))(q.at[0].set(jnp.nan))); print("nan params",str(r)[:200],n)
