exec(open("2108/b/pre.py").read()); break_()
p=tiny(); q=p.default_parameters(); d=tiny(); G=jax.grad(end(d,DEN))(q)
def rep(tag,mk,want):
    def f():
        r,w,n=rec(mk)
        if isinstance(r,Exception): return f"RAISED {type(r).__name__} {str(r)[:200]}"
        return f"relerr {err(r,want):.1e} warnings (returned,ready,barrier) {n} {[x[70:200] for x in w[:3]]}"
    T(tag,f)
print("states",p._total_state_size)
g=jax.grad(end(p)); rep("grad 1",lambda:g(q),G); rep("grad 2",lambda:g(q),G); rep("grad 3 (no block)",lambda:g(1.0*q),G)
rep("value_and_grad",lambda:jax.value_and_grad(end(p))(q)[1],G)
many=lambda s,e:s.state[:,e:e+2].ravel(); Jd=jax.jacrev(end(d,DEN,many))(q); rep("jacrev 4 outputs",lambda:jax.jacrev(end(p,COL,many))(q),Jd)
j=jax.jit(g); [rep(f"jit call {i}",lambda:j(q),G) for i in (1,2,3)]
