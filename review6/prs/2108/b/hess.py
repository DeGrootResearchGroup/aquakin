exec(open("2108/b/pre.py").read())
if sys.argv[1]=="broken": break_()
p,d=tiny(),tiny(); q=p.default_parameters(); g2=lambda P,i:(lambda x:jax.grad(lambda z:jnp.sum(jax.grad(end(P,i))(z)**2))(x))
W=[]
def run(tag,f,right):
    def h():
        r,w,n=rec(f); 
        if isinstance(r,Exception): return f"RAISED {type(r).__name__} {str(r)[:200]}"
        return f"relerr {err(r,right):.1e} warnings {n} distinct {len(set(w))}"
    T(tag,h)
G=np.asarray(g2(d,DEN)(q)); f=lambda x:float(jnp.sum(jax.grad(end(d,DEN))(x)**2)); h=1e-3*float(q[0]); fd=(f(q.at[0].add(h))-f(q.at[0].add(-h)))/2/h; print(sys.argv[1],"dense",G[0],"central difference",fd)
run("grad(grad^2)",lambda:g2(p,COL)(q),G)
run("jacrev(jacrev)",lambda:jax.jacrev(jax.jacrev(end(p,COL)))(q),np.asarray(jax.jacrev(jax.jacrev(end(d,DEN)))(q)))
run("vmap of grad(grad) members 1,3 weigh 0",lambda:jax.vmap(lambda w:jax.grad(lambda z:jnp.sum(w*jax.grad(end(p,COL))(z)))(q))(jnp.array([1.,0.,2.])),np.stack([np.asarray(jax.grad(lambda z:jnp.sum(w*jax.grad(end(d,DEN))(z)))(q)) for w in (1.,0.,2.)]))
